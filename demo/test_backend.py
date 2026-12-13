"""Test public-serving boundaries without importing any model implementation."""
import json
import ast
from fractions import Fraction
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from backend import DemoBackend, file_sha, person_at, frame_windows
from person_worker import InputError, browser_preview, check_video, ffmpeg_executable, prepare_video, verify_person
from settings import checked_fov


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.package = self.root / "public"
        for name in ('horsejump-high', 'parkour', 'dog-control'):
            source = self.package / "examples/videos" / (name + ".mp4")
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"source video")
        self.backend = DemoBackend(self.package, self.root / "work")
        self.addCleanup(self.backend.workers.close)

    def test_bundled_examples_serve_copied_inputs(self):
        self.assertEqual(list(self.backend.example_videos), ['horsejump-high', 'parkour', 'dog-control'])
        for name, path in self.backend.example_videos.items():
            self.assertEqual(Path(path), self.backend.media / (name + '-input.mp4'))
            self.assertEqual(Path(path).read_bytes(), b'source video')

    def test_worker_uses_current_interpreter_and_package_dependencies(self):
        stale_path = str(self.root / 'unavailable-bin')
        with patch.dict(os.environ, {'PYTHONPATH': '/other-project',
                                     'PATH': stale_path + os.pathsep + os.environ['PATH']}), \
                patch('backend.Worker') as worker:
            self.backend._start_worker('generate', self.root)
        command = worker.call_args.args[0]
        env = worker.call_args.kwargs['env']
        self.assertEqual(command[:4], [sys.executable, '-B', str(Path(__file__).with_name('person_worker.py')), 'generate'])
        self.assertEqual(env['PATH'].split(os.pathsep)[0], str(Path(sys.executable).parent))
        self.assertNotIn(stale_path, env['PATH'].split(os.pathsep))
        self.assertIn(str(self.package / 'src'), env['PYTHONPATH'].split(os.pathsep))
        self.assertTrue(all(Path(path).is_relative_to(self.package) for path in env['PYTHONPATH'].split(os.pathsep)))

    def test_detection_reports_the_cause_and_releases_the_worker(self):
        source = self.backend.work / 'gradio-cache/clip.mp4'
        source.parent.mkdir()
        source.write_bytes(b'upload')
        timeout = 'Person detection timed out. Try a shorter clip.'
        no_person = 'No qualifying person was detected.'
        for failure, detail in [(RuntimeError(timeout), None), (RuntimeError('interrupted'), no_person),
                                (KeyboardInterrupt(), None)]:
            with self.subTest(failure=failure, detail=detail), patch('backend.Worker') as worker:
                def fail_detection():
                    folder = worker.call_args.args[1]
                    (folder / 'worker.log').write_text('diagnostic')
                    if detail:
                        (folder / 'error.json').write_text(json.dumps({'message': detail}))
                    raise failure
                worker.return_value.wait_ready.side_effect = fail_detection
                with self.assertRaises(type(failure)) as caught:
                    self.backend.detect_people(source, owner='browser')
                self.assertEqual(str(caught.exception), detail or str(failure))
                worker.return_value.close.assert_called_once()
                self.assertEqual(list(self.backend.uploads.iterdir()), [])
                self.assertIsNone(self.backend.workers.warm)
                if isinstance(failure, RuntimeError):
                    self.assertEqual((self.backend.diagnostics / 'latest-upload.log').read_text(), 'diagnostic')

    def test_camera_fov_changes_focal_length_and_preserves_default(self):
        import numpy as np
        from casual_exo2ego.stages import ego_intrinsics
        for size in (512, 640, (640, 384), (384, 640)):
            width, height = (size, size) if isinstance(size, int) else size
            focal = .5 * width / np.tan(np.deg2rad(100) / 2)
            original = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1.]])
            np.testing.assert_array_equal(ego_intrinsics(size), original)
            for fov in (75, 80, 100, 110):
                K = ego_intrinsics(size, checked_fov(fov))
                recovered = 2 * np.rad2deg(np.arctan(.5 * width / K[0, 0]))
                self.assertAlmostEqual(recovered, fov)
                self.assertEqual(K[0, 0], K[1, 1])
                self.assertEqual(K[0, 2], (width-1)/2)
                self.assertEqual(K[1, 2], (height-1)/2)
            self.assertGreater(ego_intrinsics(size, 80)[0, 0], ego_intrinsics(size, 110)[0, 0])

    def test_preview_mode_never_starts_inference(self):
        self.backend.preview_only = True
        with patch.object(self.backend, '_start_worker') as start:
            for token in (None, 'selected'):
                with self.assertRaisesRegex(ValueError, 'disabled in preview mode'):
                    self.backend.generate_video(token, 'clip.mp4', '1', 0, 39, 42, 'browser')
            start.assert_not_called()

    def upload(self, resized=False):
        from PIL import Image
        from casual_exo2ego.tracking import implementation
        source = self.backend.work / 'gradio-cache/incoming/people.mp4'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'uploaded video')
        def detect(folder):
            Image.new('RGB', (200, 120), 'gray').save(folder / 'frame.png')
            record = dict(source=dict(frames=56, fps=30, width=200, height=120),
                          source_sha256=file_sha(source), seed_frame=0, tracking_image_hw=[120, 200],
                          people=[dict(track_id=1, seed_box_xyxy=[5, 5, 90, 110]),
                                  dict(track_id=2, seed_box_xyxy=[110, 10, 190, 110])])
            if resized:
                (folder / 'clip.mp4').write_bytes(b'resized video')
                record.update(upload_sha256=file_sha(source), source_sha256=file_sha(folder / 'clip.mp4'),
                              resized=True, uploaded_source=dict(frames=56, fps=30, width=3840, height=2160))
            (folder / 'selection.json').write_text(json.dumps(record))
            # Simulated completed tracking; model/cache validation is tested separately.
            (folder / 'tracking.json').write_text(json.dumps({'implementation': implementation()}))
        with patch.object(self.backend, '_detect_worker', side_effect=detect):
            token, image, choices, windows = self.backend.detect_people(source)
        self.assertEqual(choices, [('Person 1', '1'), ('Person 2', '2')])
        self.assertEqual(windows, [5, 22, 39, 56])
        return token, source

    def test_click_and_dropdown_select_same_nondefault_person(self):
        token, source = self.upload()
        click = self.backend.select_person(token, point=(150, 50))
        dropdown = self.backend.select_person(token, '2')
        self.assertEqual(click, dropdown)
        self.assertEqual(click[1], '2')
        self.assertNotEqual(Path(click[0]).read_bytes(), Path(self.backend.selection_image(token)).read_bytes())
        people = self.backend.upload_selection(token)['people']
        with self.assertRaises(ValueError):
            person_at(people, 100, 115)
        overlap = [people[0], dict(track_id=2, seed_box_xyxy=[5, 5, 90, 110])]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            person_at(overlap, 40, 40)

    def test_auto_window_keeps_the_longest_valid_remaining_clip(self):
        from casual_exo2ego.pipeline import choose_window
        for total in range(5, 101):
            for start in range(total - 4):
                frames = frame_windows(total, start)[-1]
                self.assertEqual((frames - 5) % 17, 0)
                self.assertLessEqual(start + frames, total)
                self.assertLess(total - start - frames, 17)
                self.assertEqual(choose_window(total, start, None, max_frames=90), frames)
                self.assertEqual(choose_window(total, start, frames, max_frames=90), frames)
        self.assertEqual(frame_windows(100)[-1], 90)
        self.assertEqual(choose_window(150, 0, None), 107)
        with self.assertRaises(ValueError):
            choose_window(150, 0, 141)
        for start in (-1, 96, 1.5, None):
            with self.assertRaises(ValueError):
                frame_windows(100, start)

    def test_direct_generation_detects_person_one_and_cleans_up_on_failure(self):
        token, source = self.upload()
        with patch.object(self.backend, 'detect_people', return_value=(token, None, [], [])) as detect, \
                patch.object(self.backend, 'generate_upload', side_effect=RuntimeError('failed')) as generate:
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                self.backend.generate_video(None, source, None, 0, None, 42, 'session')
        detect.assert_called_once_with(source, owner='session')
        generate.assert_called_once_with(token, source, '1', 0, None, 42, steps=50, output_size=(512, 512), cpu_offload=None)
        self.assertFalse((self.backend.uploads / token).exists())

    def test_selected_person_reaches_worker_and_large_artifacts_are_cleaned(self):
        token, source = self.upload(resized=True)
        calls = []
        def generate(action, folder, *args):
            calls.append((action, args))
            self.assertEqual((folder / 'clip.mp4').read_bytes(), b'resized video')
            self.assertEqual(source.read_bytes(), b'uploaded video')
            (folder / 'data').mkdir()
            (folder / 'data/body.npz').write_bytes(b'geometry')
            output = folder / 'output/clip'
            output.mkdir(parents=True)
            (output / 'generated.mp4').write_bytes(b'Person 2 view')
            (output / 'result.json').write_text(json.dumps({'complete': True}))
        with patch.object(self.backend, '_run_worker', side_effect=generate):
            video, message = self.backend.generate_video(token, source, '2', 10, 39, 17, 'session',
                                                        steps=18, output_size=(640, 384), cpu_offload=True)
        self.assertEqual(calls, [('generate', ('--track', 2, '--start-frame', 10, '--frames', 39, '--seed', 17,
                                               '--fov', 100, '--steps', 18, '--output-width', 640, '--output-height', 384, '--cpu-offload'))])
        self.assertEqual(Path(video).read_bytes(), b'Person 2 view')
        self.assertIn('Person 2', message)
        self.assertIn('640×384, 18 steps', message)
        self.assertIn('100° FOV', message)
        folder = self.backend.upload_path(token)
        self.assertFalse((folder / 'data').exists())
        self.assertFalse((folder / 'output').exists())
        self.assertTrue((folder / 'clip.mp4').exists())
        source.write_bytes(b'changed original')
        with patch.object(self.backend, '_run_worker') as run:
            with self.assertRaisesRegex(ValueError, 'upload changed'):
                self.backend.generate_upload(token, source, '2', 10, 39, 17)
            run.assert_not_called()

    def test_invalid_steps_are_rejected_before_detecting_people(self):
        with patch.object(self.backend, 'detect_people') as detect:
            for steps in (17, 51, 25.5, True):
                with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, 'Denoising steps'):
                    self.backend.generate_video(None, 'clip.mp4', None, 0, None, 42, 'session', steps=steps)
            detect.assert_not_called()

    def test_unsupported_output_resolution_is_rejected_before_detection(self):
        with patch.object(self.backend, 'detect_people') as detect:
            for size, suggestion in (((640, 704), '576 × 704'), ((320, 480), '384 × 448'),
                                     ((768, 384), '768 × 448'), ((384, 768), '448 × 768'),
                                     ((640.4, 384), '640 × 384'), ((None, 512), 'Enter both')):
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, suggestion):
                    self.backend.generate_video(None, 'clip.mp4', None, 0, None, 42, 'session', output_size=size)
            detect.assert_not_called()

    def test_changed_upload_invalid_window_and_unselected_person_never_start_gpu(self):
        token, source = self.upload()
        with patch.object(self.backend, '_run_worker') as run:
            for person, start, frames, seed in [(None, 0, 39, 42), ('3', 0, 39, 42),
                                                 ('2', 30, 39, 42), ('2', 0, 40, 42),
                                                 (1.5, 0, 39, 42), ('2', 0, 39, -1)]:
                with self.assertRaises(ValueError):
                    self.backend.generate_upload(token, source, person, start, frames, seed)
            with self.assertRaisesRegex(TypeError, 'fov'):
                self.backend.generate_upload(token, source, '1', 0, 39, 42, fov=110)
            source.write_bytes(b'different uploaded video')
            with self.assertRaisesRegex(ValueError, 'upload changed'):
                self.backend.generate_upload(token, source, '2', 0, 39, 42)
            run.assert_not_called()

    def test_selection_identity_is_checked_before_camera_and_conditioning(self):
        token, source = self.upload()
        expected = self.backend.upload_selection(token)
        verify_person(expected, expected, 2)
        remaining = dict(expected, people=expected['people'][1:], unreconstructed_track_ids=[1])
        verify_person(expected, remaining, 2)
        with self.assertRaisesRegex(InputError, 'Person 1 could not be reconstructed'):
            verify_person(expected, remaining, 1)
        swapped = json.loads(json.dumps(expected))
        swapped['people'][1]['seed_box_xyxy'] = expected['people'][0]['seed_box_xyxy']
        with self.assertRaises(InputError):
            verify_person(expected, swapped, 2)
        swapped['seed_frame'] = 1
        with self.assertRaises(InputError):
            verify_person(expected, swapped, 1)

    def test_upload_worker_passes_demo_size_and_steps_to_pipeline(self):
        from person_worker import generate
        token, source = self.upload()
        folder = self.backend.upload_path(token)
        manifest = folder / 'data/clip/manifest.json'
        selection = self.backend.upload_selection(token)
        def prepare(video, data, **options):
            self.assertEqual(video, folder / 'clip.mp4')
            self.assertEqual(options['max_frames'], 90)
            self.assertEqual(options['track'], 2)
            self.assertEqual(options['tracking_cache'], folder)
            people = folder / 'data/clip/body/clip/people.json'
            people.parent.mkdir(parents=True, exist_ok=True)
            people.write_text(json.dumps(selection))
            manifest.write_text(json.dumps({'sample': 'clip/track_2'}))
            return manifest
        for fov, steps, size, offload in ((100, 18, 512, None), (75, 32, (640, 384), True), (110, 50, (384, 640), False)):
            with patch('casual_exo2ego.pipeline.prepare', side_effect=prepare) as prep, \
                    patch('casual_exo2ego.pipeline.infer') as infer:
                generate(folder, 2, 0, 39, 17, fov, steps, size, offload)
            self.assertEqual(prep.call_count, 2)
            for call in prep.call_args_list:
                self.assertEqual(call.kwargs['ego_fov_degrees'], fov)
                self.assertEqual(call.kwargs['output_size'], size)
                self.assertIs(call.kwargs['cpu_offload'], offload)
            infer.assert_called_once_with(manifest, folder / 'output', steps=steps, seed=17, cpu_offload=offload)

    def test_full_default_and_demo_preparation_cannot_share_wrong_cache(self):
        from casual_exo2ego.pipeline import prepare
        from casual_exo2ego.stages import conditioning_sizes
        video = self.root / 'clip.mp4'
        video.write_bytes(b'test input')
        def stage(command, **kwargs):
            folder = Path(command[-1])
            (folder / 'body.bin').write_bytes(b'test body')
            (folder / 'stages').mkdir(exist_ok=True)
            (folder / 'stages/body.outputs.json').write_text(json.dumps(['body.bin']))
            return subprocess.CompletedProcess(command, 0)
        info = dict(width=1920, height=1080, frames=22, fps=30)
        with patch('casual_exo2ego.pipeline.probe', return_value=info), \
                patch('casual_exo2ego.pipeline.code_identity', return_value='test-code'), \
                patch('casual_exo2ego.pipeline.subprocess.run', side_effect=stage):
            prepare(video, self.root / 'full', until='body')
            original = json.loads((self.root / 'full/clip/sample.json').read_text())
            self.assertEqual(conditioning_sizes(original)['prior'], (640, 640))
            self.assertEqual(conditioning_sizes(original)['body4d'], (320, 320))
            self.assertNotIn('output_size', original)
            self.assertNotIn('ego_fov_degrees', original)
            with self.assertRaisesRegex(ValueError, 'Input, selection or code changed'):
                prepare(video, self.root / 'full', until='body', output_size=512)
            prepare(video, self.root / 'demo', until='body', output_size=512)
            smaller = json.loads((self.root / 'demo/clip/sample.json').read_text())
            self.assertEqual(conditioning_sizes(smaller)['prior'], (512, 512))
            self.assertEqual(conditioning_sizes(smaller)['body4d'], (256, 256))
            self.assertEqual(conditioning_sizes(smaller)['lattice'], (256, 256))
            self.assertNotEqual(original['recipe'], smaller['recipe'])
            self.assertNotIn('ego_fov_degrees', smaller)
            with self.assertRaisesRegex(ValueError, 'Input, selection or code changed'):
                prepare(video, self.root / 'demo', until='body', output_size=512, ego_fov_degrees=85)
            prepare(video, self.root / 'fov85', until='body', output_size=512, ego_fov_degrees=85)
            custom = json.loads((self.root / 'fov85/clip/sample.json').read_text())
            self.assertEqual(custom['ego_fov_degrees'], 85)
            for width, height in ((640, 384), (384, 640)):
                data = self.root / f'{width}x{height}'
                prepare(video, data, until='body', output_size=(width, height))
                config = json.loads((data / 'clip/sample.json').read_text())
                self.assertEqual(config['output_size'], [width, height])
                sizes = conditioning_sizes(config)
                self.assertEqual(sizes['prior'], (width, height))
                self.assertEqual(sizes['lattice'], sizes['body4d'])
                self.assertEqual(sizes['body4d'], (width // 2, height // 2))
                with self.assertRaisesRegex(ValueError, 'Input, selection or code changed'):
                    prepare(video, data, until='body', output_size=(height, width))

    def test_upload_paths_and_expired_sessions_are_rejected(self):
        token, source = self.upload()
        with self.assertRaises(ValueError):
            self.backend.uploaded_video(self.package / 'examples/videos/parkour.mp4')
        with self.assertRaises(ValueError):
            self.backend.upload_path('../../public')
        folder = self.backend.upload_path(token)
        self.backend.discard_upload(token)
        self.assertFalse(folder.exists())
        self.assertFalse(list(self.backend.media.glob('selection-' + token + '-*.png')))
        with self.assertRaises(ValueError):
            self.backend.select_person(token, '1')

    def test_video_limits_fail_before_loading_models(self):
        for fps in (12, 24, 30000 / 1001, 30, 60):
            check_video(dict(fps=fps, frames=5, width=640, height=480))
            check_video(dict(fps=fps, frames=22, width=640, height=480))
            check_video(dict(fps=fps, frames=100, width=3840, height=2160))
        for invalid in [dict(fps=24, frames=4, width=640, height=480),
                        dict(fps=30, frames=101, width=640, height=480),
                        dict(fps=30, frames=22, width=640, height=32)]:
            with self.assertRaises(InputError):
                check_video(invalid)

    def test_clearing_upload_during_generation_discards_old_result(self):
        token, source = self.upload()
        folder = self.backend.upload_path(token)
        def clear_while_running(*args):
            self.backend.discard_upload(token)
            self.assertTrue((folder / '.discard').is_file())
        with patch.object(self.backend, '_run_worker', side_effect=clear_while_running):
            with self.assertRaisesRegex(ValueError, 'result was discarded'):
                self.backend.generate_upload(token, source, '2', 0, 39, 42)
        self.assertFalse(folder.exists())
        self.assertFalse(list(self.backend.media.glob('run-*.mp4')))

    def test_camera_validator_accepts_roundoff_but_rejects_changed_geometry(self):
        import numpy as np
        from casual_exo2ego.common import ROOT
        source = ROOT / 'third_party/engine/EgoX/datasets/davis/diagnostics/body_support_trial.py'
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_hybrid')
        namespace = dict(np=np, run=SimpleNamespace(verify=lambda arrays: None))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
        baseline = dict(valid=np.array([[False, True]]), ego_c2w=np.zeros((1, 2, 4, 4)),
                        body_to_world=np.zeros((1, 2, 4, 4)), eye_centers_world=np.zeros((1, 2, 2, 3)))
        hybrid = {k: v.copy() for k, v in baseline.items()}
        hybrid['body_supported'] = np.array([[True, False]])
        hybrid['ego_c2w'][0, 0, :3, 3] = .2
        hybrid['eye_centers_world'][0, 0] = .2 + 8e-8
        data = dict(body=dict(observed=np.ones((1, 2), bool)), chosen=[0])
        verify = namespace['verify_hybrid']
        verify(baseline, hybrid, data)
        hybrid['eye_centers_world'][0, 0] = .201
        with self.assertRaises(AssertionError):
            verify(baseline, hybrid, data)
        hybrid['eye_centers_world'][0, 0] = .2
        hybrid['ego_c2w'][0, 1, 0, 3] = 1e-8
        with self.assertRaises(AssertionError):
            verify(baseline, hybrid, data)


class ResizeTests(unittest.TestCase):
    """Exercise the runtime's real encoder and probe without loading GPU models."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name) / 'clip.mp4'

    def video(self, size, rate='30'):
        subprocess.run([ffmpeg_executable(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                        '-f', 'lavfi', '-i', f'testsrc2=size={size}:rate={rate}',
                        '-frames:v', '22', '-c:v', 'libx264', '-preset', 'ultrafast',
                        '-threads', '2', str(self.source)], check=True, timeout=60)

    def test_landscape_and_portrait_preserve_timing_and_aspect(self):
        for size, rate, expected in [('2048x1152', '24', (1920, 1080)), ('3840x2160', '30', (1920, 1080)),
                                     ('2160x3840', '30000/1001', (1080, 1920)), ('2560x1920', '60', (1920, 1440))]:
            with self.subTest(size=size, rate=rate):
                self.video(size, rate)
                before = file_sha(self.source)
                record = prepare_video(self.source)
                info = record['source']
                self.assertEqual((info['width'], info['height']), expected)
                self.assertEqual((info['frames'], info['fps']), (22, float(Fraction(rate))))
                self.assertEqual(record['upload_sha256'], before)
                self.assertNotEqual(record['source_sha256'], before)
                self.assertEqual(record['source_sha256'], file_sha(self.source))
                self.assertFalse(self.source.with_name('clip-resized.mp4').exists())
                # This file is also what the downstream pipeline will consume.
                import av
                with av.open(str(self.source)) as container:
                    self.assertEqual(sum(1 for _ in container.decode(video=0)), 22)

    def test_resize_preserves_variable_frame_durations(self):
        import numpy as np
        from casual_exo2ego.common import source_playback_timing
        from casual_exo2ego.inference import write_generated_video

        durations = [3003, 3101, 5012, 2709, 1700] * 4 + [3811, 5105]
        pixels = np.zeros((len(durations), 128, 2048, 3), dtype=np.uint8)
        write_generated_video(self.source, pixels, dict(time_base='1/90000', durations=durations))
        record = prepare_video(self.source)
        self.assertTrue(record['resized'])
        timing = source_playback_timing(self.source, 0, len(durations))
        self.assertEqual([Fraction(timing['time_base']) * d for d in timing['durations']],
                         [Fraction(d, 90000) for d in durations])

    def test_clip_within_limit_is_not_reencoded(self):
        for size in ('640x480', '1920x1080', '1080x1920'):
            with self.subTest(size=size):
                self.video(size, '60')
                original = self.source.read_bytes()
                with patch('person_worker.subprocess.run', wraps=subprocess.run) as run:
                    self.assertEqual(browser_preview(self.source), (str(self.source), None))
                    record = prepare_video(self.source)
                run.assert_not_called()
                self.assertFalse(record['resized'])
                self.assertEqual(self.source.read_bytes(), original)
                self.assertEqual(record['upload_sha256'], record['source_sha256'])

    def test_converted_browser_preview_preserves_timing_and_original_upload(self):
        import av
        from casual_exo2ego.common import source_playback_timing

        subprocess.run([ffmpeg_executable(), '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=25',
                        '-vf', r'select=not(eq(mod(n\,4)\,2))', '-vsync', '0', '-frames:v', '22',
                        '-c:v', 'mpeg4', '-bf', '0', '-threads', '2', str(self.source)], check=True, timeout=60)
        before = file_sha(self.source)
        preview, mapping = browser_preview(self.source)
        self.assertEqual(mapping, {'preview': preview, 'original': str(self.source)})
        self.assertEqual(file_sha(self.source), before)
        with av.open(preview) as container:
            self.assertEqual(container.streams.video[0].codec_context.name, 'h264')
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 22)
        source_timing = source_playback_timing(self.source, 0, 22)
        self.assertGreater(len(set(source_timing['durations'])), 1)
        preview_timing = source_playback_timing(preview, 0, 22)
        self.assertEqual([Fraction(preview_timing['time_base']) * d for d in preview_timing['durations']],
                         [Fraction(source_timing['time_base']) * d for d in source_timing['durations']])

    def test_encoder_failure_keeps_source_and_removes_partial_output(self):
        self.video('2048x1152')
        original = self.source.read_bytes()
        def fail(*args, **kwargs):
            self.source.with_name('clip-resized.mp4').write_bytes(b'partial')
            raise subprocess.TimeoutExpired('ffmpeg', 120)
        with patch('person_worker.subprocess.run', side_effect=fail):
            with self.assertRaisesRegex(InputError, 'could not be resized'):
                prepare_video(self.source)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse(self.source.with_name('clip-resized.mp4').exists())


if __name__ == "__main__":
    unittest.main()
