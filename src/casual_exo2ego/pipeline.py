"""Stage orchestration. Each GPU-heavy stage runs in a separate process."""
import argparse
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from .common import RENDER_VIDEOS, REUSE_CLI_RESULTS, ROOT, read, write, sha, digest, resolve, code_identity, matches_identity, video_output_directory, elapsed, progress, run_logged, qwen_checkpoint

from .offload import add_cpu_offload_argument, cpu_offload_args, resolve_cpu_offload
from .resolution import output_dimensions

from EgoX.datasets.davis.video import probe

STAGES = ('body', 'scene', 'camera', 'render', 'vae', 'qwen', 'validate')

# 17n + 5 frames with n = 0: the shortest H3 video, 2 latent frames (22 frames is 7).
MIN_FRAMES = 5

def choose_window(total, start, frames, *, max_frames=107):
    if start < 0: raise ValueError('Start frame must be nonnegative')
    if max_frames < MIN_FRAMES or (max_frames-5)%17: raise ValueError('Frame limit must have the form 17n + 5')
    frames = frames if frames is not None else min(max_frames,5+17*((total-start-5)//17))
    if frames not in range(MIN_FRAMES,max_frames+1,17) or start+frames > total:
        raise ValueError(f'Window must fit the source and contain 17n + 5 frames, from {MIN_FRAMES} to {max_frames}')
    return frames

@contextmanager
def preparation_lock(directory, mode):
    # A run holds this through inference so its manifest and tensors stay together.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)

def save_body_preview(body_folder, output):
    output.mkdir(parents=True, exist_ok=True)
    filenames = ('overlay.jpg', 'overlay.mp4')
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary)
        for name in filenames:
            shutil.copyfile(body_folder / name, staged / name)
        with (output / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for name in filenames:
                (staged / name).replace(output / name)

def prepare(video, data_root=None, **options):
    """Prepare inputs for programmatic callers, including the two-phase browser worker."""
    with prepared_video(video, data_root, **options) as manifest:
        return manifest

@contextmanager
def prepared_video(video, data_root=None, *, output_root=None, track=1, start=0, frames=None, until='validate', output_size=640, max_frames=107, ego_fov_degrees=100, tracking_cache=None, cpu_offload=None, reuse=True, failure_log=None, worker_env=None):
    video = Path(video).resolve()
    if not video.is_file(): raise FileNotFoundError(video)
    if track not in (1,2,3): raise ValueError('Person ID must be 1, 2, or 3')
    width, height = output_dimensions(output_size)
    # Keep the saved size and recipe compatible with earlier square preparations.
    size_key = str(width) if width == height else f'{width}x{height}'
    output_size = width if width == height else [width, height]
    ego_fov_degrees=float(ego_fov_degrees)
    if not 0<ego_fov_degrees<180: raise ValueError('FOV must be between 0 and 180 degrees')
    info = probe(video)
    preset = read(ROOT/'configs/inference.json')
    cpu_offload = resolve_cpu_offload(cpu_offload, preset)
    fps = preset['fps']
    frames = choose_window(info['frames'], start, frames, max_frames=max_frames)
    name = video.stem
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('Use a video filename containing letters, numbers, underscores or hyphens')
    if data_root is None:
        if output_root is None:
            output_root = ROOT/'outputs'
        folder = video_output_directory(output_root, name) / 'intermediates'
    else:
        folder = Path(data_root).resolve() / name
    folder.mkdir(parents=True,exist_ok=True)
    with preparation_lock(folder, fcntl.LOCK_EX):
        input_sha=sha(video)
        config=dict(schema='casual_exo2ego_sample_v1',name=name,track=track,start_frame=start,
                    frames=frames,fps=fps,source=info,source_sha256=input_sha,
                    recipe=f'davis_{size_key}_hands_first_frame_v1')
        if output_size!=640:config['output_size']=output_size
        if ego_fov_degrees!=100:config['ego_fov_degrees']=ego_fov_degrees
        if tracking_cache is not None:
            tracking_cache=Path(tracking_cache).resolve()
            config['tracking_cache']={name:sha(tracking_cache/name) for name in ('tracking.json','tracking.npz')}
        plan=folder/'sample.json'
        if reuse and plan.exists():
            saved = read(plan)
            if saved.get('schema') == 'casual_ego2exo_sample_v1':
                # Keep the original format when resuming an existing preparation.
                config['schema'] = saved['schema']
            if saved != config:
                raise ValueError(f'Input, selection or code changed: choose a new data root ({folder})')
        source=folder/'source.mp4'
        if not reuse:
            # A partial or failed run must not advertise an older, complete preparation.
            for marker in ('manifest.json', 'validation.json', f'body/{name}/complete.json', f'scene/{name}/complete.json'):
                (folder / marker).unlink(missing_ok=True)
            for stage in STAGES:
                (folder / 'stages' / f'{stage}.json').unlink(missing_ok=True)
                (folder / 'stages' / f'{stage}.outputs.json').unlink(missing_ok=True)
            if video != source.resolve():
                with TemporaryDirectory(dir=folder) as tmp:
                    staged_source = Path(tmp) / 'source.mp4'
                    shutil.copy2(video, staged_source)
                    staged_source.replace(source)
        elif not source.exists():
            shutil.copy2(video, source)
        if sha(source)!=input_sha: raise ValueError('Stored source video differs')
        if tracking_cache is not None:
            for artifact_name, checksum in config['tracking_cache'].items():
                destination=folder/artifact_name
                if not destination.exists():shutil.copyfile(tracking_cache/artifact_name,destination)
                if sha(destination)!=checksum:raise ValueError('Stored tracking cache differs')
        write(plan,config)
        dependencies={'source.mp4':input_sha}
        dependencies.update(config.get('tracking_cache',{}))
        implementation=code_identity()
        planned=STAGES[:STAGES.index(until)+1]
        progress(f'{name}: preparing frames {start}-{start+frames-1} of {info["frames"]}, person {track}, '
                 f'{len(planned)} stages ({", ".join(planned)}), working folder {folder}')
        prepared_began=time.monotonic()
        for number,stage in enumerate(planned,1):
            receipt=folder/'stages'/f'{stage}.json'
            stage_key = dict(config=config, stage=stage, dependencies=dependencies, implementation=implementation)
            if stage == 'qwen' and cpu_offload:
                stage_key['cpu_offload'] = True
            if stage == 'qwen' and (quantization := qwen_checkpoint()[1]) != 'none':
                # Different encoder weights give different caches; bf16 keeps its original key.
                stage_key['qwen_quantization'] = quantization
            identity = digest(stage_key)
            old=read(receipt) if reuse and receipt.exists() else None
            if old and matches_identity(old, identity) and all(resolve(folder,p).is_file() and sha(resolve(folder,p))==h for p,h in old['outputs'].items()):
                progress(f'{name}: [{number}/{len(planned)}] {stage}: reusing earlier result')
            else:
                receipt.unlink(missing_ok=True)
                log=folder/'logs'/f'{stage}.log';log.parent.mkdir(exist_ok=True)
                progress(f'{name}: [{number}/{len(planned)}] {stage}: started (log: {log})')
                began=time.monotonic()
                command = [sys.executable, '-B', '-m', 'casual_exo2ego.stages', stage, str(folder)]
                if stage == 'qwen':
                    command.extend(cpu_offload_args(cpu_offload))
                returncode=run_logged(command,log,prefix=f'  [{name}:{stage}]',env=worker_env)
                if returncode:
                    progress(f'{name}: [{number}/{len(planned)}] {stage}: FAILED after {elapsed(time.monotonic()-began)} (exit code {returncode})')
                    if failure_log is not None:
                        shutil.copyfile(log, failure_log)
                        raise RuntimeError(f'{stage} failed')
                    print(log.read_text()[-8000:],file=sys.stderr)
                    raise RuntimeError(f'{stage} failed; rerun the same command after fixing the cause: {log}')
                outputs=read(folder/'stages'/f'{stage}.outputs.json')
                old=dict(identity=identity,outputs={p:sha(resolve(folder,p)) for p in outputs},seconds=time.monotonic()-began)
                write(receipt,old)
                (folder/'stages'/f'{stage}.outputs.json').unlink()
                progress(f'{name}: [{number}/{len(planned)}] {stage}: done in {elapsed(old["seconds"])}')
            if stage == 'body' and output_root is not None:
                output = video_output_directory(output_root, name)
                save_body_preview(folder / 'body' / name, output)
                if until == 'body':
                    print(f"Person-ID preview: {output / 'overlay.jpg'}", flush=True)
            dependencies.update(old['outputs'])
        manifest=folder/'manifest.json'
        progress(f'{name}: preparation finished in {elapsed(time.monotonic()-prepared_began)}')
        if until=='validate': print(f'Prepared {manifest}',flush=True)
        yield manifest

@contextmanager
def clip_workspace(output):
    work = output / '.work'
    if work.is_symlink():
        raise ValueError(f'Expected a workspace directory at {work}')
    work.mkdir(exist_ok=True)
    try:
        # The clip directory lock excludes another CLI writer. Reclaim our own
        # workspaces left behind by a killed process, preserving unrelated files.
        for old in work.glob('run-*'):
            if not old.is_symlink() and (old / '.casual-exo2ego').is_file():
                shutil.rmtree(old)
        with TemporaryDirectory(prefix='run-', dir=work) as temporary:
            workspace = Path(temporary)
            (workspace / '.casual-exo2ego').touch()
            try:
                yield workspace
            except BaseException as exc:
                failure_log = workspace / 'error.log'
                with failure_log.open('a') as log:
                    traceback.print_exception(exc, file=log)
                failure_log.replace(output / 'error.log')
                print(f"Error log: {output / 'error.log'}", file=sys.stderr, flush=True)
                raise
    finally:
        if not any(work.iterdir()):
            work.rmdir()

def publish_media(media, output, *, generated):
    for path in media:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Coordinate with the detailed inference writer too. The CLI holds the
    # directory lock through the entire preparation and publication.
    lock_path = output / '.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            retired = ['error.log']
            receipt = output / 'result.json'
            if generated and receipt.is_file():
                try:
                    record = read(receipt)
                except (ValueError, UnicodeError):
                    record = None
                if isinstance(record, dict) and isinstance(record.get('outputs'), dict):
                    if {'generated.mp4', 'generated.safetensors'} <= record['outputs'].keys():
                        retired.extend(('result.json', 'config.json', 'generated.safetensors'))
            # Keep the last successful media set recoverable until all replacements succeed.
            with TemporaryDirectory(dir=media[0].parent) as backup, ExitStack() as rollback:
                for name in [path.name for path in media] + retired:
                    destination = output / name
                    if destination.is_dir():
                        raise IsADirectoryError(destination)
                    if destination.exists() or destination.is_symlink():
                        previous = Path(backup) / name
                        destination.replace(previous)
                        rollback.callback(previous.replace, destination)
                for path in media:
                    destination = output / path.name
                    path.replace(destination)
                    rollback.callback(destination.unlink, missing_ok=True)
                rollback.pop_all()
        finally:
            lock_path.unlink()

def process_cli_video(video, data_root, output_root, *, generate, cpu_offload, **selection):
    video = Path(video).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    output = resolve(output_root, video.stem)
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        # Serialize publication for a clip, even when each run has its own workspace.
        # prepared_video already locks this directory when --data-root equals --output-root.
        if data_root is None or (Path(data_root) / video.stem).resolve() != output:
            locks.enter_context(preparation_lock(output, fcntl.LOCK_EX))
        if data_root is not None or (not generate and selection.get('until') != 'body'):
            with prepared_video(video, data_root, output_root=output_root, cpu_offload=cpu_offload,
                                reuse=REUSE_CLI_RESULTS, **selection) as manifest:
                if generate:
                    infer(manifest, output_root, cpu_offload=cpu_offload)
            return

        with clip_workspace(output) as workspace:
            failure_log = workspace / 'error.log'
            worker_env = dict(os.environ, TMPDIR=str(workspace), TMP=str(workspace), TEMP=str(workspace))
            with prepared_video(video, workspace, cpu_offload=cpu_offload, reuse=False,
                                failure_log=failure_log, worker_env=worker_env, **selection) as manifest:
                prepared = manifest.parent
                body = prepared / 'body' / video.stem
                media = [body / 'overlay.jpg', body / 'overlay.mp4']
                if generate:
                    with failure_log.open('w') as stderr:
                        infer(manifest, workspace, cpu_offload=cpu_offload, video_only=True, stderr=stderr, worker_env=worker_env)
                    media.extend(prepared / 'renders' / name for name in RENDER_VIDEOS)
                    media.append(prepared / 'generated.mp4')
                publish_media(media, output, generated=generate)
        print(f"Generated {output / 'generated.mp4'}" if generate
              else f"Person-ID preview: {output / 'overlay.jpg'}", flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(prog='casual-exo2ego',description='DAVIS MP4 → geometry → H3 conditions → ego video')
    sub=p.add_subparsers(dest='command',required=True)
    for command in ('prepare','run'):
        s=sub.add_parser(command)
        add_cpu_offload_argument(s)
        s.add_argument('--video',type=Path,required=True)
        s.add_argument('--data-root',type=Path,help='Store intermediates separately under DIR/<video>',metavar='DIR')
        s.add_argument('--person-id', type=int, choices=(1, 2, 3), default=1,
                       help='Choose whose first-person view to generate (default: 1)')
        s.add_argument('--track', dest='person_id', type=int, choices=(1, 2, 3),
                       default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        s.add_argument('--start-frame',type=int,default=0)
        s.add_argument('--frames',type=int)
        s.add_argument('--until',choices=STAGES,default='validate')
        s.add_argument('--output-root',type=Path,default=ROOT/'outputs')
    d=sub.add_parser('demo')
    add_cpu_offload_argument(d)
    d.add_argument('--data-root',type=Path,help='Store intermediates separately under DIR/<video>',metavar='DIR')
    d.add_argument('--output-root',type=Path,default=ROOT/'outputs')
    d.add_argument('--prepare-only',action='store_true')
    for command in ('infer','validate'):
        s=sub.add_parser(command);s.add_argument('--manifest',type=Path,required=True)
        if command=='infer':
            add_cpu_offload_argument(s)
            s.add_argument('--output-root',type=Path,default=ROOT/'outputs')
            s.add_argument('--steps',type=int,default=50)
            s.add_argument('--seed',type=int,default=42)
            s.add_argument('--reference-replay',action='store_true')
    sub.add_parser('doctor')
    a=p.parse_args(argv)
    if a.command in ('prepare','run'):
        process_cli_video(a.video, a.data_root, a.output_root, track=a.person_id,
                          start=a.start_frame, frames=a.frames, until=a.until, cpu_offload=a.cpu_offload,
                          generate=a.command == 'run' and a.until == 'validate')
    elif a.command == 'demo':
        examples=read(ROOT/'examples/manifest.json')['examples']
        for number,example in enumerate(examples,1):
            progress(f'Example {number}/{len(examples)}: {example["video"]}')
            process_cli_video(ROOT/'examples'/example['video'], a.data_root, a.output_root,
                              track=example['track'], start=example['start_frame'], frames=example['frames'],
                              cpu_offload=a.cpu_offload, generate=not a.prepare_only)
    elif a.command == 'infer':
        with preparation_lock(a.manifest.resolve().parent, fcntl.LOCK_SH):
            infer(a.manifest, a.output_root, steps=a.steps, seed=a.seed,
                  replay=a.reference_replay, cpu_offload=a.cpu_offload)
    elif a.command == 'validate':
        from .stages import validate
        folder = a.manifest.resolve().parent
        with preparation_lock(folder, fcntl.LOCK_EX):
            if ((folder/'stages').is_dir() and not a.manifest.is_file()
                    and not (folder/'stages/qwen.json').is_file()):
                raise ValueError('Prepare this clip through the qwen stage before validating it.')
            validate(folder)
    elif a.command=='doctor':
        from .doctor import main as doctor
        doctor()

def infer(manifest,output,steps=50,seed=42,replay=False,*,cpu_offload=None,video_only=False,stderr=None,worker_env=None):
    command=[sys.executable,'-B','-m','casual_exo2ego.inference','--manifest',str(Path(manifest).resolve()),'--output-root',str(Path(output).resolve()),'--steps',str(steps),'--seed',str(seed)]
    command.extend(cpu_offload_args(cpu_offload))
    if video_only:command.append('--video-only')
    if replay:command.append('--reference-replay')
    progress(f'Generation: started ({steps} denoising steps, seed {seed})')
    began=time.monotonic()
    env=dict(os.environ if worker_env is None else worker_env,PYTHONUNBUFFERED='1')
    try:
        subprocess.run(command,check=True,stderr=stderr,env=env)
    except subprocess.CalledProcessError:
        progress(f'Generation: FAILED after {elapsed(time.monotonic()-began)}'
                 +(f' (details: {stderr.name})' if stderr is not None else ''))
        raise
    progress(f'Generation: done in {elapsed(time.monotonic()-began)}')

if __name__=='__main__':main()
