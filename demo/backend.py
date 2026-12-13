"""Local Gradio interface to the inference package."""
import json
import hashlib
import fcntl
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from casual_exo2ego.common import read, video_output_directory
from casual_exo2ego.offload import cpu_offload_args
from casual_exo2ego.resolution import output_dimensions
from settings import DEMO_MAX_STEPS, DEMO_MIN_STEPS, DEMO_OUTPUT_SIZE, DEMO_STEPS, DEFAULT_FOV
from person_worker import DEMO_MAX_FRAMES, DEMO_MAX_OUTPUT_FRAMES, DEMO_MIN_FRAMES
from sam_session import Worker, Workers


EXAMPLES = ("horsejump-high", "parkour", "dog-control")
WINDOWS = tuple(range(DEMO_MIN_FRAMES, DEMO_MAX_OUTPUT_FRAMES + 1, 17))


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def integer(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not minimum <= value <= maximum or int(value) != value:
        raise ValueError(f'{label} must be an integer from {minimum} to {maximum}.')
    return int(value)


def frame_windows(total, start=0):
    start = integer(start, 'Start frame', 0, total - WINDOWS[0])
    return [n for n in WINDOWS if n <= total - start]


def person_at(people, x, y):
    matches = [p['track_id'] for p in people if p['seed_box_xyxy'][0] <= x <= p['seed_box_xyxy'][2]
               and p['seed_box_xyxy'][1] <= y <= p['seed_box_xyxy'][3]]
    if len(matches) > 1:
        raise ValueError('These person boxes overlap. Choose the person from the dropdown.')
    if not matches:
        raise ValueError('Click inside a numbered person box.')
    return matches[0]


def person_id(value):
    if isinstance(value, str) and value in ('1', '2', '3'):
        value = int(value)
    return integer(value, 'Person', 1, 3)


class DemoBackend:
    def __init__(self, package, work, *, preview_only=False):
        self.package = Path(package).resolve()
        self.work = Path(work).resolve()
        if self.work.is_relative_to(self.package):
            raise ValueError("Demo working files must be outside the inference export.")
        self.media = self.work / "media"
        self.uploads = self.work / "uploads"
        self.diagnostics = self.work / "diagnostics"
        self.media.mkdir(parents=True, exist_ok=True)
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.diagnostics.mkdir(parents=True, exist_ok=True)
        self.preview_only = preview_only
        self.workers = Workers()
        self.example_videos = {}
        for name in EXAMPLES:
            source = self.package / 'examples/videos' / (name + '.mp4')
            destination = self.media / (name + '-input.mp4')
            shutil.copyfile(source, destination)
            self.example_videos[name] = str(destination)

    def model_environment(self):
        engine = self.package / "third_party/engine"
        paths = [str(self.package / "src"), str(engine),
                 str(self.package / "third_party/h3/src"),
                 str(engine / "sam_body4d/models/sam3"),
                 str(engine / "sam_body4d/models/sam_3d_body"),
                 str(engine / "sam_body4d/models/diffusion_vas")]
        env = dict(os.environ, PYTHONPATH=":".join(paths), PYTHONNOUSERSITE="1",
                   PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   H3_CONTROL_ATTENTION_BACKEND="sdpa", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   PYTHONHASHSEED="0", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYOPENGL_PLATFORM="egl", MOMENTUM_ENABLED="0", TOKENIZERS_PARALLELISM="false")
        # An inaccessible PATH entry makes probes for optional tools (such as
        # nvcc in TorchInductor) raise PermissionError even when the tool is absent.
        bins = [entry for entry in os.get_exec_path(env)
                if os.path.isdir(entry) and os.access(entry, os.X_OK)]
        env['PATH'] = os.pathsep.join([str(Path(sys.executable).parent), *bins])
        return env

    def upload_path(self, token):
        if not isinstance(token, str) or len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
            raise ValueError('Upload a video and detect people first.')
        folder = self.uploads / token
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError('This upload expired. Upload the video and detect people again.')
        return folder

    def upload_selection(self, token):
        return read(self.upload_path(token) / 'selection.json')

    def uploaded_video(self, video):
        if not video:
            raise ValueError('Upload a video first.')
        path = Path(video).resolve()
        if not path.is_relative_to(self.work / 'gradio-cache') or not path.is_file():
            raise ValueError('Use the video upload field.')
        if path.suffix.lower() != '.mp4' or not 0 < path.stat().st_size <= 100 * 1024 * 1024:
            raise ValueError('Upload an MP4 no larger than 100 MB.')
        return path

    def discard_upload(self, token):
        if not token:
            return
        try:
            folder = self.upload_path(token)
            with self.workers.lock:
                (folder / '.discard').touch()
                self.workers.stop(token)
                self.workers.owners = {owner: value for owner, value in self.workers.owners.items() if value != token}
            with (folder / '.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(folder)
            for image in self.media.glob('selection-' + token + '-*.png'):
                image.unlink(missing_ok=True)
        except BlockingIOError:
            # A clear/upload event must also invalidate a result still being computed.
            (folder / '.discard').touch()
        except (ValueError, FileNotFoundError):
            pass

    def discard_owner(self, owner):
        # The UI may be cleared before detection has returned its upload token.
        with self.workers.lock:
            self.discard_upload(self.workers.owners.pop(owner, None))

    def _start_worker(self, action, folder, *args, warm=False):
        command = [sys.executable, '-B', str(Path(__file__).with_name('person_worker.py')),
                   action, '--folder', str(folder), *map(str, args)]
        with self.workers.lock:
            if (folder / '.discard').exists():
                raise ValueError('This upload was cleared. Upload the video again.')
            (folder / 'error.json').unlink(missing_ok=True)
            worker = Worker(command, folder, cwd=self.package, env=self.model_environment())
            self.workers.active[folder.name] = worker
            if warm:
                self.workers.warm = folder.name
            return worker

    def _worker_error(self, folder, message='Processing was interrupted or failed. Try again; details are in the local diagnostic log.'):
        log = folder / 'worker.log'
        if log.is_file():
            shutil.copyfile(log, self.diagnostics / 'latest-upload.log')
        error = folder / 'error.json'
        if error.is_file():
            message = read(error)['message']
        raise RuntimeError(message)

    def _run_worker(self, action, folder, *args):
        worker = self._start_worker(action, folder, *args)
        try:
            if worker.wait():
                self._worker_error(folder)
            worker.log_path.unlink(missing_ok=True)
        finally:
            self.workers.stop(folder.name)

    def _detect_worker(self, folder):
        self.workers.close_warm()
        (folder / 'sam-ready.json').unlink(missing_ok=True)
        worker = self._start_worker('session', folder, warm=True)
        try:
            worker.wait_ready()
        except RuntimeError as error:
            self._worker_error(folder, str(error))

    def _track_upload(self, folder):
        with self.workers.lock:
            if self.workers.warm != folder.name:
                self.workers.close_warm()
                worker = None
            else:
                worker = self.workers.active.get(folder.name)
                self.workers.warm = None
        if (folder / 'tracking.json').is_file():
            self.workers.stop(folder.name)
            return  # The body stage validates both cache files against video/settings/code.
        if worker is not None:
            try:
                worker.track()
                result = worker.wait()
                if result or worker.cancelled:
                    self._worker_error(folder)
                shutil.copyfile(worker.log_path, self.diagnostics / 'latest-sam3.log')
            finally:
                self.workers.stop(folder.name)
        if not (folder / 'tracking.json').is_file():
            # Idle timeout / another queued GPU job evicted the warm worker.
            self._run_worker('track', folder)

    def detect_people(self, video, previous=None, owner=None):
        if self.preview_only:
            raise ValueError('Detection is disabled in preview mode.')
        source = self.uploaded_video(video)
        if owner is not None:
            self.discard_owner(owner)
        self.discard_upload(previous)
        for folder in self.uploads.iterdir():
            if folder.is_dir() and time.time() - folder.stat().st_mtime > 3600:
                self.discard_upload(folder.name)
        if len(list(self.uploads.iterdir())) >= 16:
            raise ValueError('The upload workspace is full. Close unused sessions and try again.')
        token = uuid.uuid4().hex
        folder = self.uploads / token
        folder.mkdir()
        if owner is not None:
            with self.workers.lock:
                self.workers.owners[owner] = token
        try:
            with (folder / '.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.copyfile(source, folder / 'clip.mp4')
                self._detect_worker(folder)
                if (folder / '.discard').exists():
                    raise ValueError('This upload was cleared. Upload the video again.')
                selection = self.upload_selection(token)
                choices = [('Person ' + str(p['track_id']), str(p['track_id'])) for p in selection['people']]
                windows = frame_windows(selection['source']['frames'])
                return token, self.selection_image(token), choices, windows
        except BaseException:
            self.discard_upload(token)
            raise

    def selection_image(self, token, track=None):
        from PIL import Image
        from EgoX.datasets.davis.body4d.selection import draw_person_boxes
        folder = self.upload_path(token)
        selection = self.upload_selection(token)
        if track is not None:
            track = person_id(track)
            if track not in [p['track_id'] for p in selection['people']]:
                raise ValueError('Choose one of the detected people.')
        destination = self.media / ('selection-' + token + '-' + str(track or 0) + '.png')
        if destination.is_file():
            return str(destination)
        with Image.open(folder / 'frame.png') as source:
            frame = source.convert('RGB')
        draw_person_boxes(frame, selection, track)
        frame.save(destination)
        return str(destination)

    def select_person(self, token, track=None, point=None):
        if point is not None:
            track = person_at(self.upload_selection(token)['people'], *point)
        if track is None:
            raise ValueError('Select a person first.')
        return self.selection_image(token, track), str(track), 'Selected Person ' + str(track) + '.'

    def generate_video(self, token, video, track, start, frames, seed, owner,
                       steps=DEMO_STEPS, output_size=DEMO_OUTPUT_SIZE, cpu_offload=None):
        if token:
            return self.generate_upload(token, video, track, start, frames, seed, steps=steps, output_size=output_size, cpu_offload=cpu_offload)
        steps = integer(steps, 'Denoising steps', DEMO_MIN_STEPS, DEMO_MAX_STEPS)
        output_size = output_dimensions(output_size)
        token, _, _, _ = self.detect_people(video, owner=owner)
        try:
            return self.generate_upload(token, video, track or '1', start, frames, seed, steps=steps, output_size=output_size, cpu_offload=cpu_offload)
        finally:
            self.discard_upload(token)

    def generate_upload(self, token, video, track, start, frames, seed, *,
                        steps=DEMO_STEPS, output_size=DEMO_OUTPUT_SIZE, cpu_offload=None):
        if self.preview_only:
            raise ValueError('Generation is disabled in preview mode.')
        steps = integer(steps, 'Denoising steps', DEMO_MIN_STEPS, DEMO_MAX_STEPS)
        width, height = output_dimensions(output_size)
        folder = self.upload_path(token)
        track = person_id(track)
        start = integer(start, 'Start frame', 0, DEMO_MAX_FRAMES - WINDOWS[0])
        seed = integer(seed, 'Seed', 0, 2147483647)
        selection = self.upload_selection(token)
        windows = frame_windows(selection['source']['frames'], start)
        frames = windows[-1] if frames is None else integer(frames, 'Frame count', WINDOWS[0], WINDOWS[-1])
        if track not in [p['track_id'] for p in selection['people']]:
            raise ValueError('Select one of the detected people.')
        if frames not in windows:
            raise ValueError('Choose a supported frame window that fits the uploaded video.')
        if file_sha(self.uploaded_video(video)) != selection.get('upload_sha256', selection['source_sha256']):
            raise ValueError('The upload changed. Detect people again before generating.')
        began = time.monotonic()
        with (folder / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self._track_upload(folder)
                self._run_worker('generate', folder, '--track', track, '--start-frame', start,
                                 '--frames', frames, '--seed', seed, '--fov', DEFAULT_FOV, '--steps', steps,
                                 '--output-width', width, '--output-height', height, *cpu_offload_args(cpu_offload))
                if (folder / '.discard').exists():
                    raise ValueError('The upload changed during processing; its result was discarded.')
                output = video_output_directory(folder / 'output', 'clip')
                receipt = json.loads((output / 'result.json').read_text())
                if not receipt.get('complete'):
                    raise RuntimeError('Generation did not complete.')
                destination = self.media / ('run-' + uuid.uuid4().hex + '.mp4')
                shutil.copyfile(output / 'generated.mp4', destination)
                self.trim_videos()
                return str(destination), f'Generated Person {track}’s view: {width}×{height}, {steps} steps, {DEFAULT_FOV}° FOV, {frames} frames in {time.monotonic() - began:.1f} seconds.'
            finally:
                for directory in ('data', 'output'):
                    shutil.rmtree(folder / directory, ignore_errors=True)
                if (folder / '.discard').exists():
                    shutil.rmtree(folder)
                    for image in self.media.glob('selection-' + token + '-*.png'):
                        image.unlink(missing_ok=True)
                    with self.workers.lock:
                        self.workers.owners = {owner: value for owner, value in self.workers.owners.items() if value != token}
                else:
                    os.utime(folder, None)

    def trim_videos(self):
        previous = sorted(self.media.glob('run-*.mp4'), key=lambda path: path.stat().st_mtime)
        for old in previous[:-16]:
            old.unlink()
