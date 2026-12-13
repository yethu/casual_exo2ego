"""Gradio review interface for the public inference package."""
import argparse
import json
import logging
import os
from pathlib import Path

from casual_exo2ego.offload import add_cpu_offload_argument, resolve_cpu_offload
from casual_exo2ego.resolution import MAX_PIXELS, MIN_SIDE, SIZE_STEP, VALID_SIZES
from backend import DemoBackend, frame_windows
from settings import DEMO_MAX_STEPS, DEMO_MIN_STEPS, DEMO_OUTPUT_SIZE, DEMO_STEPS
from person_worker import DEMO_MAX_FRAMES, DEMO_MIN_FRAMES, browser_preview

logger = logging.getLogger(__name__)


def build_app(backend, *, cpu_offload=None):
    import gradio as gr

    preset = json.loads((backend.package / 'configs/inference.json').read_text())
    default_offload = resolve_cpu_offload(cpu_offload, preset)

    def checked(function, *args):
        try:
            return function(*args)
        except (ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from None
        except Exception:
            logger.exception("Unexpected error in Gradio callback %s", function.__qualname__)
            raise gr.Error("Processing failed. Check the local runtime and retry.") from None

    def use_upload(path):
        source = checked(backend.uploaded_video, path)
        return checked(browser_preview, source)

    def original_video(video, preview):
        if preview and video == preview['preview']:
            return preview['original']
        return video

    def reset_upload(token, request: gr.Request):
        backend.discard_owner(request.session_hash)
        backend.discard_upload(token)
        return (None, None, gr.Dropdown(choices=[], value=None), gr.Button(interactive=not backend.preview_only),
                None, gr.Dropdown(choices=[], value=None, interactive=False),
                gr.Number(value=0, interactive=False, maximum=DEMO_MAX_FRAMES - DEMO_MIN_FRAMES))

    def detect(video, token, preview, request: gr.Request):
        token, image, choices, windows = checked(backend.detect_people, original_video(video, preview), token, request.session_hash)
        selection = backend.upload_selection(token)
        person = '1' if any(value == '1' for _, value in choices) else None
        if person is not None:
            image, person, _ = checked(backend.select_person, token, person)
        return (token, image, gr.Dropdown(choices=choices, value=person),
                gr.Dropdown(choices=windows, value=windows[-1], interactive=True),
                gr.Button(interactive=person is not None and not backend.preview_only), None,
                gr.Number(value=0, maximum=selection['source']['frames'] - DEMO_MIN_FRAMES, interactive=True))

    def update_window(token, start):
        if not token:
            return gr.Dropdown(choices=[], value=None, interactive=False)
        selection = checked(backend.upload_selection, token)
        windows = checked(frame_windows, selection['source']['frames'], start)
        return gr.Dropdown(choices=windows, value=windows[-1], interactive=True)

    def choose(token, person):
        if not token or not person:
            image = checked(backend.selection_image, token) if token else None
            return image, gr.Button(interactive=False)
        image, _, _ = checked(backend.select_person, token, person)
        return image, gr.Button(interactive=not backend.preview_only)

    def click_person(token, event: gr.SelectData):
        image, person, _ = checked(backend.select_person, token, None, event.index)
        return image, person, gr.Button(interactive=not backend.preview_only)

    def generate_video(token, video, preview, person, start, frames, seed, request: gr.Request,
                       steps=DEMO_STEPS, width=DEMO_OUTPUT_SIZE, height=DEMO_OUTPUT_SIZE, cpu_offload=default_offload):
        path, _ = checked(backend.generate_video, token, original_video(video, preview), person, start, frames, seed,
                          request.session_hash, steps, (width, height), cpu_offload)
        return path

    def generate_square(token, video, preview, person, start, frames, seed, request: gr.Request,
                        steps=DEMO_STEPS, output_size=DEMO_OUTPUT_SIZE, cpu_offload=default_offload):
        return generate_video(token, video, preview, person, start, frames, seed, request, steps, output_size, output_size, cpu_offload)

    def unload(request: gr.Request):
        backend.discard_owner(request.session_hash)

    with gr.Blocks(title="casual_exo2ego", analytics_enabled=False, delete_cache=(600, 3600)) as app:
        gr.Markdown(
            "# casual_exo2ego\nGenerate a first-person view from a third-person video.\n\n"
            "On an NVIDIA H200 GPU, the default **horsejump-high** example takes about **1 minute** "
            "to detect people and **15 minutes** to generate the first-person video.",
            elem_id="demo-intro",
        )
        token = gr.State(value=None, time_to_live=3600, delete_callback=backend.discard_upload)
        preview = gr.State(value=None)
        source = gr.Video(value=backend.example_videos['horsejump-high'], label='Source video',
                          height=280, interactive=False, buttons=[], elem_id='upload-video')
        gr.Examples(examples=list(backend.example_videos.values()), inputs=source,
                    example_labels=list(backend.example_videos), label='Example videos',
                    cache_examples=False, preload=False)
        upload = gr.UploadButton('Upload your own MP4', file_types=['.mp4'], interactive=not backend.preview_only)
        gr.Markdown(f'Upload an MP4 with {DEMO_MIN_FRAMES}–{DEMO_MAX_FRAMES} frames, up to 100 MB. Any frame rate is supported.')
        with gr.Accordion('Choose a person and frame range', open=True):
            detect_button = gr.Button('Detect people', interactive=not backend.preview_only)
            with gr.Row():
                frame = gr.Image(label='Click a person', type='filepath', interactive=False, elem_id='person-preview')
                person = gr.Dropdown(choices=[], value=None, label='Person', elem_id='person-choice')
            with gr.Row():
                start = gr.Number(value=0, precision=0, minimum=0, maximum=DEMO_MAX_FRAMES - DEMO_MIN_FRAMES, interactive=False,
                                  label='Start frame (0-based)')
                frames = gr.Dropdown(choices=[], value=None, label='Output frames', interactive=False)
        with gr.Accordion('Generation settings', open=True):
            gr.Markdown(f'**Output resolution** · Multiples of {SIZE_STEP}, at least {MIN_SIDE} px per side. '
                        f'Up to {MAX_PIXELS:,} pixels total.')
            with gr.Row():
                width = gr.Number(label='Width (px)', value=DEMO_OUTPUT_SIZE, step=SIZE_STEP, interactive=True,
                                  elem_id='output-width')
                height = gr.Number(label='Height (px)', value=DEMO_OUTPUT_SIZE, step=SIZE_STEP, interactive=True,
                                   elem_id='output-height')
            gr.HTML('<output id="resolution-feedback" aria-live="polite"></output>')
            steps = gr.Slider(minimum=DEMO_MIN_STEPS, maximum=DEMO_MAX_STEPS, step=1, value=DEMO_STEPS,
                              label='Denoising steps', info='More steps take longer.')
            offload = gr.Checkbox(label='CPU offload', value=default_offload,
                                  info='Use more host RAM to reduce GPU memory use for Qwen and H3.')
            seed = gr.Number(value=42, label='Seed', precision=0, minimum=0, maximum=2147483647)
        gr.Markdown('Generate uses Person 1 by default.')
        with gr.Row():
            run = gr.Button('Generate first-person view', variant='primary', interactive=not backend.preview_only,
                            elem_id='generate-person')
            cancel = gr.Button('Cancel and clear selection')
        result = gr.Video(label='First-person view', interactive=False, elem_id='upload-output',
                          width='min(100%, 640px)')

        upload.upload(use_upload, upload, [source, preview], api_name='use_upload', queue=False)
        detection = detect_button.click(detect, [source, token, preview],
                                        [token, frame, person, frames, run, result, start],
                                        api_name='detect_people', concurrency_limit=1, concurrency_id='gpu')
        start.input(update_window, [token, start], frames, api_visibility='private', queue=False)
        person.input(choose, [token, person], [frame, run], api_name='select_person', queue=False)
        frame.select(click_person, token, [frame, person, run], api_visibility='private', queue=False)
        size_controls = Path(__file__).with_name('resolution.js').read_text()
        app.load(fn=None, js=f'() => ({size_controls})({json.dumps(VALID_SIZES)}, {MAX_PIXELS})')
        generation_inputs = [token, source, preview, person, start, frames, seed, steps, width]
        generation = run.click(generate_video, [*generation_inputs, height, offload], result,
                               api_name='generate_video', concurrency_limit=1, concurrency_id='gpu')
        # Existing API clients pass one square size to /generate_selected.
        square = gr.on([], generate_square, [*generation_inputs, offload], result, api_name='generate_selected',
                       concurrency_limit=1, concurrency_id='gpu')
        for event in (source.change, cancel.click):
            event(reset_upload, token, [token, frame, person, run, result, frames, start],
                  cancels=[detection, generation, square], api_visibility='private', queue=False)
        app.unload(unload)
        if backend.preview_only:
            gr.Markdown('Preview mode: detection and generation are disabled.')
    return app.queue(default_concurrency_limit=1, max_size=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link to this demo.")
    add_cpu_offload_argument(parser)
    args = parser.parse_args()
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    work = Path(os.environ["CASUAL_EXO2EGO_DEMO_WORK"])
    cache = work / "gradio-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["GRADIO_TEMP_DIR"] = str(cache)
    package = os.environ["CASUAL_EXO2EGO_PACKAGE"]
    backend = DemoBackend(package, work, preview_only=args.preview_only)
    # Gradio permits files under the working directory; make that directory media-only.
    os.chdir(backend.media)
    build_app(backend, cpu_offload=args.cpu_offload).launch(server_name=args.host, server_port=args.port, share=args.share,
                             css="""#demo-intro p { font-size: 1.25rem; line-height: 1.5; }
                                    #upload-output { aspect-ratio: 1; contain: size; }""",
                             show_error=False, allowed_paths=[str(backend.media)],
                             max_file_size='100mb',
                             blocked_paths=[str(backend.package), str(work / "jobs"),
                                            str(backend.uploads), str(backend.diagnostics),
                                            str(work / "example-geometry"),
                                            str(Path(__file__).resolve().parent), str(work / "ui-deps")])


if __name__ == "__main__":
    main()
