"""Upload detection and selected-person preprocessing in the original model runtime."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time
from casual_exo2ego.offload import add_cpu_offload_argument
from settings import DEMO_MAX_STEPS, DEMO_MIN_STEPS, DEMO_OUTPUT_SIZE, DEMO_STEPS, DEFAULT_FOV, checked_fov


# Demo upload policy only; the standalone inference pipeline keeps its own defaults.
DEMO_MAX_LONG_SIDE = 1920
DEMO_MIN_FRAMES = 5
DEMO_MAX_FRAMES = 100
DEMO_MAX_OUTPUT_FRAMES = 5 + 17 * ((DEMO_MAX_FRAMES - 5) // 17)


class InputError(ValueError):
    """Messages safe to show in the interface."""


def check_video(info):
    if not DEMO_MIN_FRAMES <= info['frames'] <= DEMO_MAX_FRAMES:
        raise InputError(f'Use a clip with {DEMO_MIN_FRAMES}–{DEMO_MAX_FRAMES} frames.')
    if min(info['width'], info['height']) < 64:
        raise InputError('Use a video at least 64 pixels wide and tall.')


def ffmpeg_executable():
    binary = shutil.which('ffmpeg')
    if binary:
        return binary
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def frame_durations(timing):
    tick = Fraction(timing['time_base'])
    return [duration * tick for duration in timing['durations']]


def encode_mp4(source, destination, time_base, video_filter, *, audio=False):
    subprocess.run([
        ffmpeg_executable(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
        '-threads', '2', '-i', str(source), '-map', '0:v:0',
        *(['-map', '0:a:0?', '-c:a', 'aac'] if audio else ['-an']), '-sn', '-dn',
        '-vf', video_filter, '-filter_threads', '2', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        # Keep each presentation timestamp and the last frame's duration.
        '-pix_fmt', 'yuv420p', '-threads:v', '2', '-vsync', '0', '-enc_time_base:v', time_base,
        '-bf:v', '0', '-map_metadata', '-1', str(destination),
    ], check=True, timeout=120)


def browser_preview(source):
    import av

    # When Gradio needs a different codec it transcodes in place. Give the player
    # a compatible preview and keep the uploaded file for detection and generation.
    try:
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            if stream.codec_context.name == 'h264':
                return str(source), None
            time_base = str(stream.time_base)
    except (OSError, ValueError, IndexError):
        raise InputError('The MP4 could not be read. Try another video.') from None
    with tempfile.NamedTemporaryFile(dir=source.parent, suffix='.mp4', delete=False) as file:
        preview = Path(file.name)
    try:
        encode_mp4(source, preview, time_base, 'pad=ceil(iw/2)*2:ceil(ih/2)*2', audio=True)
    except (OSError, subprocess.SubprocessError):
        # Let the player try its normal fallback on a copy of the upload.
        try:
            shutil.copyfile(source, preview)
        except OSError:
            preview.unlink(missing_ok=True)
            raise
    return str(preview), {'preview': str(preview), 'original': str(source)}


def prepare_video(source):
    """Normalize the job copy once, before detection, retaining both input hashes."""
    from casual_exo2ego.common import sha, source_playback_timing
    from casual_exo2ego.pipeline import probe

    try:
        uploaded = probe(source)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
        raise InputError('The MP4 could not be read. Try another video.') from None
    check_video(uploaded)
    original_sha = sha(source)
    info = uploaded
    resized = max(uploaded['width'], uploaded['height']) > DEMO_MAX_LONG_SIDE
    if resized:
        if min(uploaded['width'], uploaded['height']) * DEMO_MAX_LONG_SIDE / max(uploaded['width'], uploaded['height']) < 64:
            raise InputError('The video is too narrow to resize. Use a less extreme aspect ratio.')
        temporary = source.with_name('clip-resized.mp4')
        try:
            timing = source_playback_timing(source, 0, uploaded['frames'])
            scale = (f'scale={DEMO_MAX_LONG_SIDE}:{DEMO_MAX_LONG_SIDE}:'
                     'force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1')
            encode_mp4(source, temporary, timing['time_base'], scale)
            info = probe(temporary)
            check_video(info)
            resized_timing = source_playback_timing(temporary, 0, info['frames'])
            if (max(info['width'], info['height']) > DEMO_MAX_LONG_SIDE or
                    frame_durations(resized_timing) != frame_durations(timing)):
                raise InputError('Resizing could not preserve the video timing. Try another MP4.')
            temporary.replace(source)
        except InputError:
            raise
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
            raise InputError('The video could not be resized. Try a smaller MP4.') from None
        finally:
            temporary.unlink(missing_ok=True)
    return dict(uploaded_source=uploaded, upload_sha256=original_sha, resized=resized,
                source=info, source_sha256=sha(source) if resized else original_sha)


def verify_person(expected, actual, track):
    """Fail closed if detector ordering changed between preview and tracking."""
    if expected['seed_frame'] != actual['seed_frame'] or expected['tracking_image_hw'] != actual['tracking_image_hw']:
        raise InputError('Person detections changed. Detect people again before generating.')
    before = {p['track_id']: p for p in expected['people']}
    after = {p['track_id']: p for p in actual['people']}
    if track in actual.get('unreconstructed_track_ids', []):
        raise InputError(f'Person {track} could not be reconstructed. Choose another person.')
    if track not in before or track not in after:
        raise InputError('The selected person is unavailable. Detect people again.')
    a, b = before[track]['seed_box_xyxy'], after[track]['seed_box_xyxy']
    if max(abs(x - y) for x, y in zip(a, b)) > 1:
        raise InputError('Person detections changed. Detect people again before generating.')


def detect(folder):
    from casual_exo2ego.common import progress, step
    source = folder / 'clip.mp4'
    with step('Detect: checking and normalizing the uploaded video'):
        video = prepare_video(source)
    info = video['source']
    progress(f"Detect: video is {info['width']}x{info['height']}, {info['frames']} frames")

    import cv2
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from casual_exo2ego.common import ENGINE, WEIGHTS, write
    from EgoX.datasets.davis.body4d import inference, run
    from EgoX.datasets.davis.body4d.selection import largest_people
    from sam3.model.sam3_image_processor import Sam3Processor

    args = run.parse_args([])
    cfg = OmegaConf.load(ENGINE / 'sam_body4d/configs/body4d.yaml')
    cfg.paths.ckpt_root = str(WEIGHTS / 'body')
    with step('Detect: loading SAM3'):
        resources = inference.Resources('cuda:0')
        resources.initialize()
        model, _ = resources.sam3(cfg)
    processor = Sam3Processor(model.detector, confidence_threshold=args.person_score, device=args.device)
    h, w = inference.resized_hw(info['height'], info['width'], args.input_long_side)
    capture = cv2.VideoCapture(str(source))
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for index in range(info['frames']):
                if index % 10 == 0:
                    progress(f"Detect: searching for people, frame {index + 1}/{info['frames']}")
                ok, bgr = capture.read()
                if not ok:
                    raise InputError('The video could not be decoded completely.')
                rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(rgb)
                detection = processor.set_text_prompt('person', processor.set_image(frame))
                people = largest_people(detection['boxes'].float().cpu().numpy(),
                                        detection['scores'].float().cpu().numpy(),
                                        (h, w), args.min_person_area, args.person_score, args.max_people)
                if people:
                    progress(f'Detect: found {len(people)} people on frame {index + 1}')
                    frame.save(folder / 'frame.png')
                    write(folder / 'selection.json', dict(**video,
                          seed_frame=index, tracking_image_hw=[h, w], people=people))
                    return resources
    finally:
        capture.release()
    raise InputError('No qualifying person was detected. Try a clip with a clearly visible person.')


def track_upload(folder, resources=None):
    from omegaconf import OmegaConf
    from casual_exo2ego.common import ENGINE, WEIGHTS, read, sha
    from casual_exo2ego import tracking
    from EgoX.datasets.davis.body4d import inference, run
    selection = read(folder / 'selection.json')
    source = folder / 'clip.mp4'
    if sha(source) != selection['source_sha256']:
        raise InputError('The uploaded video changed. Detect people again.')
    args = run.parse_args([])
    info = dict(selection['source'], num_frames=selection['source']['frames'])
    cfg = OmegaConf.load(ENGINE / 'sam_body4d/configs/body4d.yaml')
    cfg.paths.ckpt_root = str(WEIGHTS / 'body')
    from casual_exo2ego.common import progress, step
    if resources is None:
        with step('Track: loading SAM3'):
            resources = inference.Resources('cuda:0')
            resources.initialize()
    with step('Track: reading frames'):
        frames = inference.read_frames(source, args.input_long_side, info)
    with step(f"Track: tracking {len(selection['people'])} people over {info['frames']} frames"):
        masks, actual = inference.track(args, source, frames, cfg, resources)
    if len(actual['people']) != len(selection['people']):
        raise InputError('Person detections changed. Detect people again before generating.')
    for person in selection['people']:
        verify_person(selection, actual, person['track_id'])
    tracking.save(folder, source, info, args, masks, actual)


def session(folder, idle_seconds):
    from casual_exo2ego.common import write
    began = time.monotonic()
    resources = detect(folder)
    print(f'SAM3 ready: pid={os.getpid()}, detection_seconds={time.monotonic()-began:.2f}', flush=True)
    write(folder / 'sam-ready.json', dict(pid=os.getpid()))
    # A bounded pause for the UI selection. EOF also exits if the server closes.
    if select.select([sys.stdin], [], [], idle_seconds)[0] and sys.stdin.readline().strip() == 'track':
        began = time.monotonic()
        track_upload(folder, resources)
        print(f'SAM3 tracking complete: pid={os.getpid()}, tracking_seconds={time.monotonic()-began:.2f}', flush=True)
    # Process exit releases the full CUDA context, including library allocations.


def generate(folder, track, start, frames, seed, fov=DEFAULT_FOV, steps=DEMO_STEPS, output_size=DEMO_OUTPUT_SIZE, cpu_offload=None):
    from casual_exo2ego.common import read, sha
    from casual_exo2ego.pipeline import prepare, infer
    from casual_exo2ego.tracking import implementation
    fov = checked_fov(fov)
    selection = read(folder / 'selection.json')
    if sha(folder / 'clip.mp4') != selection['source_sha256']:
        raise InputError('The uploaded video changed. Detect people again.')
    if track not in [p['track_id'] for p in selection['people']]:
        raise InputError('Select one of the detected people.')
    options = dict(track=track, start=start, frames=frames, output_size=output_size,
                   max_frames=DEMO_MAX_OUTPUT_FRAMES, ego_fov_degrees=fov, cpu_offload=cpu_offload)
    # An already-running older UI can still finish its original two-process path.
    receipt = folder / 'tracking.json'
    if receipt.is_file() and read(receipt)['implementation'] == implementation():
        options['tracking_cache'] = folder
    from casual_exo2ego.common import progress
    progress(f'Generate: person {track}, start frame {start}, {frames or "longest"} frames, {steps} steps, seed {seed}')
    # Preserve the numerical pipeline, including fitting all tracks in their original order.
    progress('Generate: phase 1/3, body reconstruction')
    prepare(folder / 'clip.mp4', folder / 'data', until='body', **options)
    actual = read(folder / 'data/clip/body/clip/people.json')
    verify_person(selection, actual, track)
    progress('Generate: phase 2/3, scene, camera, render and condition caches')
    manifest = prepare(folder / 'clip.mp4', folder / 'data', **options)
    if read(manifest)['sample'] != 'clip/track_' + str(track):
        raise RuntimeError('Prepared conditioning does not belong to the selected person')
    progress('Generate: phase 3/3, video generation')
    infer(manifest, folder / 'output', steps=steps, seed=seed, cpu_offload=cpu_offload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from sam_session import IDLE_SECONDS, guard_parent
    if 'CASUAL_DEMO_PARENT_PID' in os.environ:
        guard_parent()
    parser.add_argument('action', choices=['detect', 'session', 'track', 'generate'])
    parser.add_argument('--idle-seconds', type=float, default=IDLE_SECONDS)
    parser.add_argument('--folder', required=True, type=Path)
    parser.add_argument('--track', type=int)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--frames', type=int, help='Defaults to the longest fitting 17n + 5 window')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, choices=range(DEMO_MIN_STEPS, DEMO_MAX_STEPS + 1), default=DEMO_STEPS)
    parser.add_argument('--output-width', '--output-size', type=int, default=DEMO_OUTPUT_SIZE)
    parser.add_argument('--output-height', type=int)
    parser.add_argument('--fov', type=float, default=DEFAULT_FOV)
    add_cpu_offload_argument(parser)
    args = parser.parse_args()
    error = args.folder / 'error.json'
    error.unlink(missing_ok=True)
    try:
        if args.action == 'session':
            session(args.folder, args.idle_seconds)
        elif args.action == 'track':
            track_upload(args.folder)
        elif args.action == 'detect':
            detect(args.folder)
        else:
            height = args.output_width if args.output_height is None else args.output_height
            generate(args.folder, args.track, args.start_frame, args.frames, args.seed, args.fov,
                     args.steps, (args.output_width, height), args.cpu_offload)
    except InputError as exc:
        error.write_text(json.dumps({'message': str(exc)}))
        raise


if __name__ == '__main__':
    main()
