"""H3 inference with the training conditioning packer and masked RGB/control attention."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from fractions import Fraction
from itertools import accumulate, chain
from tempfile import TemporaryDirectory
import shutil
import fcntl
import gc
import time

from .offload import add_cpu_offload_argument, resolve_cpu_offload
from .common import RENDER_VIDEOS, REUSE_CLI_RESULTS, ROOT, WEIGHTS, read, write, sha, resolve, digest, model, code_identity, source_playback_timing, matches_identity, video_output_directory, elapsed, progress, step, h3_checkpoint, h3_block_sizes, plan_block_swap

def conditioning(item,root):
    import torch
    from safetensors.torch import load_file
    from musubi_tuner.minimax_h3.cache import logical_cache_key
    from musubi_tuner.minimax_h3.packing import patchify_video_latents
    refs={r:load_file(str(resolve(root,item['paths'][r])))['latents'] for r in ('prior','exo','body4d','lattice')}
    text={logical_cache_key(k):v for k,v in load_file(str(resolve(root,item['paths']['qwen']))).items()}
    tags=text['mmh3_token_tags'];batch={k:[v] for k,v in text.items()}
    batch.update({k:[v] for k,v in dict(
        mmh3_attention_mask=torch.ones(tags.shape,dtype=torch.bool),mmh3_body_present=torch.tensor(item['body_present']),
        mmh3_body_latents=refs['body4d'],mmh3_lattice_latents=refs['lattice'],mmh3_conditioning_task=torch.tensor(3),
        mmh3_aligned_guide_count=torch.tensor(1),mmh3_reference_temporal_contract=torch.tensor(1),
        mmh3_reference_kinds=torch.tensor([1,1]),mmh3_reference_video_shapes=torch.tensor([refs[r].shape[1:] for r in ('prior','exo')]),
        mmh3_reference_audio_lengths=torch.zeros(2,dtype=torch.long),mmh3_reference_aligned_to_target=torch.tensor([True,False]),
        mmh3_reference_video_rows=torch.cat([patchify_video_latents(refs[r][None],(1,2,2))[0] for r in ('prior','exo')]),
        mmh3_reference_audio_rows=torch.empty(0,32,dtype=torch.bfloat16)).items()})
    return batch

@contextmanager
def replay_draws(draws):
    import torch
    original=torch.randn_like;count=0
    def draw(t,*args,**kwargs):
        nonlocal count
        if args or kwargs or count>=len(draws):raise ValueError('Conditioning RNG contract changed')
        v=draws[count];count+=1
        if v.shape!=t.shape or v.dtype!=t.dtype:raise ValueError('Conditioning RNG shape/dtype changed')
        return v.to(t.device)
    if draws is not None:torch.randn_like=draw
    try:
        yield
        if draws is not None and count!=len(draws):raise ValueError('Conditioning RNG count changed')
    finally:torch.randn_like=original

def playback_timing(item, root):
    if 'playback_timing' in item:
        return item['playback_timing']
    # Older preparation folders retained the source. Standalone reference
    # manifests recorded the constant rate of their original DAVIS clips.
    if (root/'source.mp4').is_file():
        return source_playback_timing(root/'source.mp4', item['source_frame_numbers'][0], item['frames'])
    return dict(time_base=str(1 / Fraction(str(item['fps']))), durations=[1] * item['frames'])

def write_generated_video(path, frames, timing, *, sample_aspect_ratio=None):
    import av

    tick = Fraction(timing['time_base'])
    durations = timing['durations']
    if (tick <= 0 or not durations or
            any(type(duration) is not int or duration <= 0 for duration in durations)):
        raise ValueError('Invalid source playback timing for the generated frames')
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError('Cannot encode an empty video')
    rate = len(durations) / (sum(durations) * tick)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=rate)
        stream.height, stream.width = first.shape[:2]
        stream.pix_fmt = 'yuv444p' if stream.width % 2 or stream.height % 2 else 'yuv420p'
        if sample_aspect_ratio:
            stream.codec_context.sample_aspect_ratio = sample_aspect_ratio
        stream.options = {'crf': '18', 'preset': 'fast'}
        starts = list(accumulate(durations, initial=0))[:-1]
        variable_rate = len(set(durations)) > 1
        if variable_rate:
            # MP4 sample durations follow decoding order. Avoid frame reordering
            # so the final variable-duration sample also gets its source length.
            stream.codec_context.max_b_frames = 0
            stream.time_base = stream.codec_context.time_base = tick
        duration_at = dict(zip(starts, durations))

        def mux(packets):
            for packet in packets:
                if variable_rate:
                    packet.duration = duration_at[packet.pts]
                container.mux(packet)

        for start, pixels in zip(starts, chain([first], frames), strict=True):
            frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
            frame.pts, frame.time_base = start, tick
            mux(stream.encode(frame))
        mux(stream.encode())
    return float(rate)

def copy_render_videos(prepared, output, clip_name=None):
    relative_dir = Path('renders') if (prepared / 'renders').is_dir() else Path('.')
    with TemporaryDirectory(dir=output) as temporary:
        for name in RENDER_VIDEOS:
            source = resolve(prepared, relative_dir / name)
            destination = output / name
            if source == destination:
                continue
            if not source.is_file():
                destination.unlink(missing_ok=True)
                continue
            if destination.is_file() and sha(source) == sha(destination):
                continue
            staged = Path(temporary) / name
            shutil.copyfile(source, staged)
            staged.replace(destination)
    # Older preparations retain both camera tracks but predate the frustum MP4.
    if clip_name and not (output / 'camera_frustum.mp4').is_file():
        video = resolve(prepared, 'source.mp4')
        ego = resolve(prepared, 'renders/cameras.npz')
        exo = resolve(prepared, Path('scene') / clip_name / 'cameras.npz')
        if video.is_file() and ego.is_file() and exo.is_file():
            from .camera_frustum import write_camera_frustum
            write_camera_frustum(video, output / 'camera_frustum.mp4', ego, exo)

GiB = 1 << 30

def gpu_memory(device):
    import torch
    free, total = torch.cuda.mem_get_info(device)
    return (f'GPU memory: {torch.cuda.memory_allocated(device)/GiB:.2f} GiB allocated, '
            f'{torch.cuda.max_memory_allocated(device)/GiB:.2f} GiB peak, '
            f'{free/GiB:.2f} of {total/GiB:.2f} GiB free')

def estimate_h3_tokens(item, batch):
    """Packed H3 sequence length from the conditioning, before the transformer is loaded:
    target video + prior/exo reference rows + body + lattice + text tokens (2x2 spatial patches)."""
    def video_tokens(shape):
        frames, height, width = shape[-3:]
        return int(frames) * (int(height) // 2) * (int(width) // 2)
    tokens = video_tokens(item['output_shape'])
    tokens += int(batch['mmh3_reference_video_rows'][0].shape[0])
    tokens += video_tokens(batch['mmh3_body_latents'][0].shape) + video_tokens(batch['mmh3_lattice_latents'][0].shape)
    tokens += int(batch['mmh3_token_tags'][0].numel())
    return tokens

# Measured with scripts/probe_two_gpu.py on one int8 block (bf16, Triton int8 path):
# 1.70-2.05e-4 GiB of activations per token. Rounded up to cover DMD and adapter hooks.
ACTIVATION_GIB_PER_TOKEN = 2.2e-4
BASE_RESERVE_GIB = 2.0  # CUDA context, cuBLAS/Triton workspaces, full-sequence tensors

def choose_blocks_to_swap(checkpoint, device, tokens, attention_backend):
    """Stream as few H3 blocks as fit this GPU at this sequence length.
    Overrides: H3_BLOCKS_TO_SWAP (block count), H3_VRAM_RESERVE_GB (fixed reserve)."""
    import os
    import torch
    block_bytes, other_bytes, num_blocks = h3_block_sizes(checkpoint)
    if os.environ.get('H3_BLOCKS_TO_SWAP'):
        swap = int(os.environ['H3_BLOCKS_TO_SWAP'])
        progress(f'H3 offload: swapping {swap} of {num_blocks} blocks (H3_BLOCKS_TO_SWAP)')
        return swap
    # Plan against what is actually free: other programs (desktop, browser) can hold
    # gigabytes of this GPU. A run on 05:11 OOMed with ~2.1 GiB held by other processes.
    free, capacity = torch.cuda.mem_get_info(device)
    total = free + torch.cuda.memory_reserved(device)
    if capacity - total > 0.25 * GiB:
        progress(f'H3 offload: {(capacity-total)/GiB:.1f} GiB of this GPU is used by other programs; '
                 f'planning with {total/GiB:.1f} GiB')
    # DMD projections and the ego adapter stay on the GPU in bf16.
    extra = model('dmd').stat().st_size + (WEIGHTS/'ego_adapter.safetensors').stat().st_size
    if os.environ.get('H3_VRAM_RESERVE_GB'):
        reserve = int(float(os.environ['H3_VRAM_RESERVE_GB']) * GiB)
        how = 'H3_VRAM_RESERVE_GB'
    else:
        # The sdpa backend materializes a dense token x token bool mask; flex uses a block mask.
        mask = tokens * tokens if attention_backend == 'sdpa' else 0
        reserve = int((BASE_RESERVE_GIB + ACTIVATION_GIB_PER_TOKEN * tokens) * GiB) + mask
        how = f'~{tokens} tokens'
    swap = plan_block_swap(total, block_bytes, other_bytes, num_blocks, extra, reserve)
    progress(f'H3 offload: {total/GiB:.1f} GiB GPU, {block_bytes/GiB:.2f} GiB per block, '
             f'{other_bytes/GiB:.2f} GiB outside blocks, {extra/GiB:.2f} GiB adapters, '
             f'{reserve/GiB:.1f} GiB reserve ({how}) -> swapping {swap} of {num_blocks} blocks, '
             f'{num_blocks-swap} resident (override: H3_BLOCKS_TO_SWAP, H3_VRAM_RESERVE_GB)')
    fixed = other_bytes + extra + reserve + (num_blocks - swap + 2) * block_bytes
    if fixed > total:
        progress(f'H3 offload WARNING: even with {swap} blocks swapped this needs about {fixed/GiB:.1f} GiB '
                 f'of {total/GiB:.1f} GiB; expect out-of-memory. Use fewer frames or a smaller output size.')
    return swap

def use_pinned_swap(checkpoint, blocks_to_swap):
    """Pinned masters copy at ~13 GiB/s instead of ~3 GiB/s (measured by scripts/probe_two_gpu.py),
    but lock blocks_to_swap x block size of RAM. Off with H3_PINNED_SWAP=0; skipped if RAM is short."""
    import os
    if os.environ.get('H3_PINNED_SWAP', '1') == '0':
        progress('H3 offload: pinned swap off (H3_PINNED_SWAP=0); using staged pageable copies')
        return False
    block_bytes, _, _ = h3_block_sizes(checkpoint)
    needed = blocks_to_swap * block_bytes
    available = None
    with open('/proc/meminfo') as handle:
        for line in handle:
            if line.startswith('MemAvailable:'):
                available = int(line.split()[1]) * 1024
    # Keep 6 GiB for the conditioning tensors, the VAE decoder and the rest of the system.
    if available is None or available < needed + 6 * GiB:
        shown = 'unknown' if available is None else f'{available/GiB:.1f} GiB'
        progress(f'H3 offload: pinned swap needs {needed/GiB:.1f} GiB + 6 GiB spare RAM, available {shown}; '
                 f'using staged pageable copies instead')
        return False
    progress(f'H3 offload: pinned swap on, locking {needed/GiB:.1f} GiB of RAM '
             f'({available/GiB:.1f} GiB available; disable with H3_PINNED_SWAP=0)')
    return True

def generate(manifest,output_root,steps=50,seed=42,replay=False,*,cpu_offload=None,video_only=False):
    import torch
    from safetensors.torch import load_file,save_file
    from musubi_tuner.minimax_h3.component_loader import load_video_vae_decoder
    from musubi_tuner.minimax_h3.model_loader import load_transformer
    from musubi_tuner.minimax_h3.integration import _NativeTrainingBackend
    from musubi_tuner.minimax_h3.inference import DataWardStepper,shifted_flow_schedule
    from musubi_tuner.networks import lora_minimax_h3
    from .dmd_rgb_only import RGBOnlyDMD
    from .dmd_rgb_text import RGBTextDMD, merge_refiner_dmd
    manifest=Path(manifest).resolve();root=manifest.parent;item=read(manifest)
    if item.get('schema') not in ('casual_exo2ego_conditions_v1', 'casual_ego2exo_conditions_v1'):
        raise ValueError('Unknown conditions manifest')
    if steps<1:raise ValueError('Steps must be positive')
    preset=read(ROOT/'configs/inference.json')
    if replay:
        # The bundled reference videos used DMD on text and the token refiner.
        preset.update(text_dmd_multiplier=1.0, token_refiner_dmd_multiplier=1.0)
    rgb_dmd = preset['rgb_dmd_multiplier']
    text_dmd = preset['text_dmd_multiplier']
    if text_dmd not in (0.0, rgb_dmd):
        raise ValueError('Text DMD must be zero or match RGB DMD for shared projection hooks')
    dmd_type = RGBTextDMD if text_dmd else RGBOnlyDMD
    cpu_offload = resolve_cpu_offload(cpu_offload, preset)
    base_checkpoint, int8_convrot = h3_checkpoint()
    for role,p in item['paths'].items():
        if sha(resolve(root,p))!=item['sha256'][role]:raise ValueError(f'Conditioning changed: {role}')
    timing = playback_timing(item, root)
    output=video_output_directory(output_root, item['name'])
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock, TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not video_only:
            config=dict(preset,cpu_offload=cpu_offload,playback_timing=timing,seed=seed,model_evaluations=steps,reference_replay=replay,inputs=item['sha256'],
                checkpoint_sha256=sha(WEIGHTS/'ego_adapter.safetensors'),implementation=code_identity())
            if int8_convrot:
                # bf16 runs keep their original identity.
                config['transformer_quantization']='int8_convrot'
            identity=digest(config)
            receipt=output/'result.json'
            config_path=output/'config.json'
            if REUSE_CLI_RESULTS and receipt.exists():
                old=read(receipt)
                if not matches_identity(old, identity):
                    raise ValueError(f'{output} contains a different run. Choose another --output-root.')
                if all((output/p).is_file() and sha(output/p)==h for p,h in old['outputs'].items()):
                    copy_render_videos(root, output, item['name'])
                    print('Reused',output/'generated.mp4',flush=True);return
            elif REUSE_CLI_RESULTS and config_path.exists() and read(config_path)!=config:
                raise ValueError(f'{output} contains an unfinished run with different settings. Choose another --output-root.')
            write(staged/'config.json',config)
        device=torch.device('cuda:0');torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.benchmark=False
        progress(f"Inference: {item['name']}, {item['frames']} frames, {steps} steps, seed {seed}, "
                 f"CPU offload {'on' if cpu_offload else 'off'}")
        with step('Inference: loading conditioning caches'):
            batch=conditioning(item,root)
        estimated_tokens=estimate_h3_tokens(item,batch)
        progress(f'H3 sequence estimate: {estimated_tokens} tokens')
        draws=None
        if replay:
            if seed!=42 or steps!=50:raise ValueError('Reference replay requires seed 42 and 50 steps')
            reference = root if (root/'randomness.json').is_file() else ROOT/'reference'/item['name']
            record=read(reference/'randomness.json')
            reference_item=read(reference/'manifest.json')
            if item['sha256']!=reference_item['sha256']:raise ValueError('Reference replay requires the recorded conditioning caches')
            frozen=load_file(str(reference/record['schedule_file']),device=str(device))
            video=frozen['initial_noise'].clone();sigmas=frozen['sigmas'];timesteps=frozen['timesteps']
            tensors=load_file(str(reference/record['draws_file']),device=str(device));draws=[tensors[f'draw_{i}'] for i in range(len(tensors))]
        else:
            generator=torch.Generator(device=device).manual_seed(seed)
            video=torch.randn((1,*item['output_shape']),device=device,dtype=torch.float32,generator=generator)
            sigmas,timesteps=shifted_flow_schedule(steps+1,preset['shift'],device)
        began=time.monotonic()
        with torch.no_grad():
            progress(f'Loading H3 base, task adapters, and DMD (RGB {rgb_dmd}, text {text_dmd}, '
                     f'refiner {preset["token_refiner_dmd_multiplier"]})')
            loading_began=time.monotonic()
            load_options = dict(loading_device=device)
            if cpu_offload:
                blocks_to_swap = choose_blocks_to_swap(base_checkpoint, device, estimated_tokens,
                                                       preset['attention_backend'])
                load_options = dict(loading_device='cpu', target_device=device, blocks_to_swap=blocks_to_swap,
                                    block_swap_h2d_only=True)
            with step(f'Inference: loading H3 transformer {base_checkpoint.name}'):
                transformer = load_transformer(base_checkpoint, mode='ref2va', attention_mode='torch',
                                               int8_convrot=int8_convrot, **load_options)
            transformer.requires_grad_(False).eval()
            if cpu_offload:
                from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
                swap = BlockSwapConfig(device=device, supports_backward=False, h2d_only=True, ring_size=2,
                                       use_pinned_memory=use_pinned_swap(base_checkpoint, blocks_to_swap))
                transformer.enable_block_swap(blocks_to_swap, swap)
                transformer.move_to_device_except_swap_blocks(device)
                transformer.switch_block_swap_for_inference()
            transformer.enable_varlen_padding()
            transformer.enable_rgb_control_window(
                preset['rgb_control_window_radius'], backend=preset['attention_backend'],
            )
            progress('Inference: loading DMD and ego-view adapter weights')
            dmd_weights = load_file(str(model('dmd')))
            if preset['token_refiner_dmd_multiplier']:
                dmd_weights = merge_refiner_dmd(transformer, dmd_weights, preset['token_refiner_dmd_multiplier'], device)
            weights=load_file(str(WEIGHTS/'ego_adapter.safetensors'))
            network=lora_minimax_h3.create_arch_network_from_weights(.8,weights,unet=transformer,for_inference=True)
            network.apply_to(None,transformer,apply_text_encoder=False,apply_unet=True);network.load_state_dict(weights,strict=True)
            network.to(device=device,dtype=torch.bfloat16).requires_grad_(False).eval()
            for adapter in network.unet_loras:adapter.bank_multipliers=(.8,1.,1.)
            del weights
            dmd = dmd_type(transformer, dmd_weights, rgb_dmd, device)
            del dmd_weights
            backend=_NativeTrainingBackend(transformer,mode='ref2va');backend.body_token_mode=backend.lattice_token_mode='aligned'
            stepper=DataWardStepper('euler')
            progress(f'Inference: models ready in {elapsed(time.monotonic()-loading_began)}; denoising {len(timesteps)} steps')
            progress(gpu_memory(device))
            denoise_began=time.monotonic()
            for index,timestep in enumerate(timesteps):
                with torch.random.fork_rng(devices=[0]),replay_draws(draws):
                    torch.manual_seed(seed+1)
                    prepared=backend._prepare_training_forward(transformer,batch,video.to(torch.bfloat16),None,timestep.reshape(1),timestep.reshape(1))
                if prepared.kwargs['audio_indices'].numel():raise ValueError('Unexpected audio tokens')
                if index==0:progress(f"H3 sequence: {prepared.kwargs['position_ids'].shape[0]} tokens "
                                     f"(estimate was {estimated_tokens})")
                with dmd.route(prepared.kwargs) as routed,torch.autocast('cuda',dtype=torch.bfloat16):
                    prediction=prepared.decode(transformer(**routed)).video
                video=stepper(video,prediction,timestep,sigmas[index],sigmas[index+1])
                if not torch.isfinite(video).all():raise ValueError(f'Nonfinite latent at step {index+1}')
                done=index+1;spent=time.monotonic()-denoise_began
                progress(f'Denoising {done}/{len(timesteps)}: {spent/done:.1f}s/step, '
                         f'{elapsed(spent)} elapsed, about {elapsed(spent/done*(len(timesteps)-done))} left')
                if done==1:progress(gpu_memory(device))
            if not video_only:
                save_file({'latents':video.cpu().contiguous()},str(staged/'generated.safetensors'))
            # `del` alone left ~9.5 GiB allocated: hooks or the block-swap offloader
            # keep the modules reachable. Drop their GPU storage explicitly instead.
            dmd.close();dmd.projections.clear()
            offloader=getattr(transformer,'offloader',None)
            if hasattr(offloader,'close'):offloader.close()
            elif hasattr(getattr(offloader,'copier',None),'close'):offloader.copier.close()
            network.to('meta');transformer.to('meta')
            del backend,network,transformer,prepared,prediction,dmd,routed,offloader
            gc.collect();torch.cuda.synchronize(device);torch.cuda.empty_cache()
            progress('Before VAE decode, '+gpu_memory(device))
            with step('Inference: loading VAE decoder'):
                decoder=load_video_vae_decoder(model('vae'),device).to(device).requires_grad_(False).eval()
            with step('Inference: decoding latents to frames'):
                pixels=decoder.decode(video)
            frames=(pixels[0].permute(1,2,3,0).cpu().numpy()*255).clip(0,255).round().astype('uint8')
        if len(frames)!=item['frames']:raise ValueError(f'Decoded {len(frames)} frames, expected {item["frames"]}')
        expected_hw=tuple(int(n)*16 for n in item['output_shape'][-2:])
        if frames.shape[1:3]!=expected_hw:raise ValueError('Decoded resolution differs from the conditioning')
        with step(f'Inference: writing {len(frames)}-frame video'):
            output_fps = write_generated_video(staged/'generated.mp4', frames, timing)
        if video_only:
            (staged/'generated.mp4').replace(output/'generated.mp4')
            return
        report=dict(complete=True,identity=identity,frames=len(frames),fps=output_fps,processing_fps=item['fps'],seconds=time.monotonic()-began,
            gpu=torch.cuda.get_device_name(),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            outputs={n:sha(staged/n) for n in ('generated.mp4','generated.safetensors')})
        copy_render_videos(root, staged, item['name'])
        # Install a complete result under the output lock, publishing its receipt last.
        receipt.unlink(missing_ok=True)
        for filename in ('generated.mp4', 'generated.safetensors', 'config.json'):
            (staged / filename).replace(output / filename)
        for name in RENDER_VIDEOS:
            if (staged / name).is_file():
                (staged / name).replace(output / name)
            else:
                (output / name).unlink(missing_ok=True)
        write(receipt,report);print('Generated',output/'generated.mp4',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--steps',type=int,default=50);p.add_argument('--seed',type=int,default=42);p.add_argument('--reference-replay',action='store_true')
    p.add_argument('--video-only',action='store_true',help=argparse.SUPPRESS)
    add_cpu_offload_argument(p)
    a=p.parse_args()
    generate(a.manifest,a.output_root,a.steps,a.seed,a.reference_replay,cpu_offload=a.cpu_offload,video_only=a.video_only)
