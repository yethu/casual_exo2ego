from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "third_party/engine"
WEIGHTS = ROOT / "weights"
RENDER_VIDEOS = ('prior.mp4', 'lattice.mp4', 'body4d.mp4', 'camera_frustum.mp4')
REUSE_CLI_RESULTS = False

# Fewer fragmentation OOMs when block swapping churns allocations. Read by
# PyTorch at the first CUDA allocation, and inherited by every stage process.
if 'PYTORCH_ALLOC_CONF' not in os.environ and 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
    os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

def bootstrap():
    paths = [ROOT/'src', ENGINE, ROOT/'third_party/h3/src',
             ENGINE/'sam_body4d/models/sam3', ENGINE/'sam_body4d/models/sam_3d_body',
             ENGINE/'sam_body4d/models/diffusion_vas']
    sys.path[:0] = [str(p) for p in paths]

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

def matches_identity(receipt, identity):
    # A verified layout migration can record a new reuse key while preserving
    # the original identity of the code and inputs that produced the files.
    return identity in (receipt.get('identity'), receipt.get('relocated_identity'))

def video_output_directory(output_root, name):
    if not name or Path(name).name != name or name == '..':
        raise ValueError(f'Invalid video name: {name!r}')
    return resolve(output_root, name)

def resolve(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root): raise ValueError(f'Artifact escapes data root: {relative}')
    return p

def source_playback_timing(path, start, count):
    """Capture the display duration of each selected source frame in stream ticks."""
    from itertools import islice
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # One frame past the window supplies the last duration for an interior crop.
        stamps = [(frame.pts, frame.duration) for frame in
                  islice(container.decode(stream), start, start + count + 1)]
        if len(stamps) < count or any(pts is None for pts, _ in stamps):
            raise ValueError('Missing source frames or presentation timestamps')
        pts = [stamp for stamp, _ in stamps]
        if len(pts) == count:
            last_pts, last_duration = stamps[-1]
            if last_duration and last_duration > 0:
                end = last_pts + last_duration
            elif stream.duration is not None:
                end = (stream.start_time or 0) + stream.duration
            else:
                end = last_pts + (pts[-1] - pts[-2])
            pts.append(end)
        durations = [b - a for a, b in zip(pts, pts[1:])]
        if any(duration <= 0 for duration in durations):
            raise ValueError('Source frame timestamps must increase throughout the selected window')
        return dict(time_base=str(stream.time_base), durations=durations)

def model(name):
    names = {'base':'minimax_h3_ref2va_pruned_bf16.safetensors',
             'vae':'minimax_h3_video_vae_fp16.safetensors',
             'dmd':'minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors',
             'qwen':'qwen3vl_32b_minimax_h3_bf16.safetensors'}
    return WEIGHTS/'h3'/names[name]

# Qwen3-VL encoder files, in order of preference. bf16 is the configuration the
# authors tested; the Comfy-Org NVFP4/AWQ file is about a quarter of the size.
QWEN_CHECKPOINTS = (('qwen3vl_32b_minimax_h3_bf16.safetensors', 'none'),
                    ('qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'nvfp4_awq'))

def qwen_checkpoint():
    """Return (path, quantization) for the Qwen3-VL encoder present under weights/h3."""
    for name, quantization in QWEN_CHECKPOINTS:
        path = WEIGHTS / 'h3' / name
        if path.is_file():
            return path, quantization
    names = ' or '.join(name for name, _ in QWEN_CHECKPOINTS)
    raise FileNotFoundError(f'No Qwen3-VL encoder found: put {names} in {WEIGHTS / "h3"}')

# H3 ref2va transformer files, in order of preference. bf16 is the configuration
# the authors tested; the INT8 ConvRot file is the pre-quantized Comfy-Org variant.
H3_CHECKPOINTS = (('minimax_h3_ref2va_pruned_bf16.safetensors', False),
                  ('minimax_h3_ref2va_pruned_int8_convrot.safetensors', True))

def h3_checkpoint():
    """Return (path, int8_convrot) for the H3 transformer present under weights/h3."""
    for name, int8_convrot in H3_CHECKPOINTS:
        path = WEIGHTS / 'h3' / name
        if path.is_file():
            return path, int8_convrot
    names = ' or '.join(name for name, _ in H3_CHECKPOINTS)
    raise FileNotFoundError(f'No H3 transformer found: put {names} in {WEIGHTS / "h3"}')

_BLOCK_KEY = re.compile(r'(?:^|\.)blocks\.(\d+)\.')

def h3_block_sizes(path):
    """Bytes per transformer block and outside the blocks, read from the safetensors header."""
    with open(path, 'rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    blocks, other = {}, 0
    for key, value in header.items():
        if key == '__metadata__':
            continue
        size = value['data_offsets'][1] - value['data_offsets'][0]
        match = None if 'token_refiner' in key else _BLOCK_KEY.search(key)
        if match:
            blocks[int(match.group(1))] = blocks.get(int(match.group(1)), 0) + size
        else:
            other += size
    if not blocks:
        raise ValueError(f'No transformer blocks found in {path}')
    return max(blocks.values()), other, len(blocks)

def plan_block_swap(total_vram, block_bytes, other_bytes, num_blocks, extra_bytes, reserve_bytes):
    """Blocks to stream from RAM so resident weights + extras + reserve fit in VRAM."""
    # The streaming ring holds two more blocks on the GPU besides the resident ones.
    budget = total_vram - other_bytes - extra_bytes - reserve_bytes - 2 * block_bytes
    resident = max(0, budget // block_bytes)
    # The whole-block ring keeps at least two blocks resident.
    return int(min(num_blocks - 2, max(1, num_blocks - resident)))

def code_identity():
    # Paths are relative so moving a complete project does not invalidate its data.
    paths = sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'third_party').rglob('*.py'))
    return digest({str(p.relative_to(ROOT)):sha(p) for p in paths})

bootstrap()


# --- Progress reporting -------------------------------------------------------

def elapsed(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f'{hours}h{minutes:02d}m{seconds:02d}s'
    return f'{minutes}m{seconds:02d}s' if minutes else f'{seconds}s'

def progress(message):
    """Timestamped, unbuffered status line."""
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)

@contextmanager
def step(message):
    """Print when a step starts and how long it took (or that it failed)."""
    began = time.monotonic()
    progress(f'{message} ...')
    try:
        yield
    except BaseException:
        progress(f'{message}: FAILED after {elapsed(time.monotonic() - began)}')
        raise
    progress(f'{message}: done in {elapsed(time.monotonic() - began)}')

_LINE_END = re.compile(rb'[\r\n]')

def run_logged(command, log_path, *, prefix, env=None, heartbeat=30, redraw_every=5):
    """Run a command, writing its full output to log_path and echoing it live.

    Lines are echoed with a prefix. Carriage-return redraws (tqdm bars) are
    shown at most every redraw_every seconds. When the child is silent for
    heartbeat seconds, a "still running" line is printed so a long model load
    does not look like a hang. Returns the exit code.
    """
    env = dict(os.environ if env is None else env, PYTHONUNBUFFERED='1')
    began = time.monotonic()
    last_output = [began]
    with open(log_path, 'wb') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)

        def pump():
            pending = b''
            last_redraw = 0.0
            while chunk := os.read(process.stdout.fileno(), 65536):
                log.write(chunk)
                log.flush()
                last_output[0] = time.monotonic()
                pending += chunk
                while (match := _LINE_END.search(pending)):
                    line, end = pending[:match.start()], pending[match.start():match.end()]
                    pending = pending[match.end():]
                    if not line.strip():
                        continue
                    if end == b'\r':
                        now = time.monotonic()
                        if now - last_redraw < redraw_every:
                            continue
                        last_redraw = now
                    print(f'{prefix} {line.decode(errors="replace").rstrip()}', flush=True)
            if pending.strip():
                print(f'{prefix} {pending.decode(errors="replace").rstrip()}', flush=True)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            while True:
                try:
                    return_code = process.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    quiet = time.monotonic() - last_output[0]
                    if quiet >= heartbeat:
                        progress(f'{prefix} still running: {elapsed(time.monotonic() - began)} elapsed, '
                                 f'no output for {elapsed(quiet)} (log: {log_path})')
                        last_output[0] = time.monotonic()
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            reader.join()
            process.stdout.close()
    return return_code
