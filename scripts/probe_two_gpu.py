"""Measure whether a second GPU can speed up the H3 denoising stage.

Loads the real H3 transformer into RAM once, then times ONE real block:
  1. weight transfer per block: RAM->main GPU (pageable and pinned) and
     helper GPU->main GPU (what ComfyUI-MultiGPU/DisTorch "donor VRAM" does);
  2. block compute on the main GPU (bf16) for each int8 path;
  3. block compute on the helper GPU (fp16 and bf16) for each int8 path;
  4. activation transfer main<->helper (what a layer split sends per step).
Every test catches its own error and reports it, so one failing path does not
hide the others. Nothing is written to disk.

Run from the repository root:  python scripts/probe_two_gpu.py
"""
import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casual_exo2ego.common import h3_checkpoint, progress  # noqa: E402  (also adds third_party paths)

GiB = 1024 ** 3


def sync_all(torch):
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def timed(torch, function, repeats):
    """Median wall time of `function` in seconds, after one warm-up call."""
    function()
    sync_all(torch)
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        function()
        sync_all(torch)
        times.append(time.perf_counter() - began)
    times.sort()
    return times[len(times) // 2]


def short_error(error):
    text = f"{type(error).__name__}: {error}".strip().splitlines()
    return text[0][:220] if text else type(error).__name__


def tensors_of(module):
    return [t for t in list(module.parameters()) + list(module.buffers())]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", default="8192,16384,24576",
                        help="comma-separated sequence lengths to time (the real run logs its own length)")
    parser.add_argument("--main", type=int, default=None, help="CUDA index of the main GPU (default: newest architecture)")
    parser.add_argument("--helper", type=int, default=None, help="CUDA index of the helper GPU (default: the other one)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block", type=int, default=10, help="which H3 block to time")
    parser.add_argument("--no-mask", action="store_true",
                        help="time attention without a dense mask (the real run uses a masked SDPA path)")
    args = parser.parse_args()

    import torch
    from musubi_tuner.minimax_h3 import int8_convrot
    from musubi_tuner.minimax_h3.model_loader import load_transformer
    from musubi_tuner.modules import convrot_int8_kernels

    count = torch.cuda.device_count()
    progress(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {count} GPU(s) visible, "
             f"Triton available to H3: {convrot_int8_kernels.HAS_TRITON}")
    for index in range(count):
        p = torch.cuda.get_device_properties(index)
        progress(f"  cuda:{index} {p.name}, sm_{p.major}{p.minor}, {p.total_memory / GiB:.1f} GiB")
    if count < 2:
        raise SystemExit("Need two visible GPUs. Unset CUDA_VISIBLE_DEVICES and run again.")
    capability = {i: torch.cuda.get_device_capability(i) for i in range(count)}
    main_index = args.main if args.main is not None else max(range(count), key=lambda i: capability[i])
    helper_index = args.helper if args.helper is not None else next(i for i in range(count) if i != main_index)
    main_device, helper_device = torch.device(f"cuda:{main_index}"), torch.device(f"cuda:{helper_index}")
    progress(f"Main GPU cuda:{main_index}, helper GPU cuda:{helper_index}")
    progress(f"Peer-to-peer access main<->helper: {torch.cuda.can_device_access_peer(main_index, helper_index)}")

    checkpoint, int8 = h3_checkpoint()
    progress(f"Loading {checkpoint.name} into RAM (about a minute; needs ~25 GB free RAM)")
    began = time.monotonic()
    transformer = load_transformer(checkpoint, mode="ref2va", loading_device="cpu",
                                   attention_mode="torch", int8_convrot=int8)
    transformer.requires_grad_(False).eval()
    progress(f"Loaded in {time.monotonic() - began:.0f}s")

    block = transformer.blocks[args.block]
    block_bytes = sum(t.numel() * t.element_size() for t in tensors_of(block))
    progress(f"Block {args.block}: {block_bytes / GiB:.3f} GiB of weights; "
             f"50 blocks = {50 * block_bytes / GiB:.1f} GiB")
    int8_layers = [m for m in block.modules() if hasattr(m, "_convrot_fwd_mode")]
    progress(f"Block has {len(int8_layers)} int8 ConvRot layers" if int8_layers else
             "Block has no int8 layers (bf16 checkpoint): only the 'dense' path applies")

    results = []

    def record(name, seconds=None, error=None, note=""):
        results.append((name, seconds, error, note))
        if error is None:
            progress(f"  {name}: {seconds * 1000:.1f} ms {note}")
        else:
            progress(f"  {name}: FAILED ({error})")

    # ---- 1. weight transfer per block -------------------------------------------------
    progress("1/4 Weight transfer for one block")
    cpu_tensors = [t.detach().contiguous() for t in tensors_of(block)]
    try:
        record("RAM (pageable) -> main", timed(torch, lambda: [t.to(main_device) for t in cpu_tensors], args.repeats))
    except Exception as e:  # noqa: BLE001
        record("RAM (pageable) -> main", error=short_error(e))
    try:
        pinned = [t.pin_memory() for t in cpu_tensors]
        record("RAM (pinned) -> main",
               timed(torch, lambda: [t.to(main_device, non_blocking=True) for t in pinned], args.repeats))
        del pinned
    except Exception as e:  # noqa: BLE001
        record("RAM (pinned) -> main", error=short_error(e))
    try:
        on_helper = [t.to(helper_device) for t in cpu_tensors]
        record("helper GPU -> main", timed(torch, lambda: [t.to(main_device) for t in on_helper], args.repeats))
        del on_helper
    except Exception as e:  # noqa: BLE001
        record("helper GPU -> main", error=short_error(e))
    for name, seconds, error, _ in results:
        if error is None:
            progress(f"    {name}: {block_bytes / GiB / seconds:.1f} GiB/s")
    gc.collect(); torch.cuda.empty_cache()

    # ---- inputs -----------------------------------------------------------------------
    hidden_size = transformer.config.hidden_size
    timestep_embedding_cpu = transformer._time_embedding(torch.tensor([0.5])).float()
    modality_rows = 3

    def make_inputs(tokens, device, dtype):
        generator = torch.Generator().manual_seed(0)
        hidden = (torch.randn(1, tokens, hidden_size, generator=generator) * 0.5).to(device, dtype)
        index = torch.arange(tokens)
        position_ids = torch.stack((index // 1024, (index // 32) % 32, index % 32), dim=1)
        cos, sin = transformer.rope(position_ids)
        rotary = (cos.to(device, dtype), sin.to(device, dtype))
        adaln = torch.randint(0, modality_rows, (tokens,), generator=generator).to(device)
        mask = None if args.no_mask else torch.ones(1, tokens, tokens, dtype=torch.bool, device=device)
        return hidden, timestep_embedding_cpu.to(device), adaln, rotary, mask

    paths = {
        # name: (fwd_mode, allow Triton)
        "int8 cuBLAS (torch._int_mm)": ("int8", False),
        "dense (dequantize weight, then matmul)": ("bf16", True),
        # Last: stock Triton cannot compile int8 dot for Turing and might abort the process.
        "int8 Triton": ("int8", True),
    } if int8_layers else {"dense": (None, True)}
    original_fused = int8_convrot._fused_int8_available

    def run_block(device, dtype, tokens, path):
        fwd_mode, allow_triton = paths[path]
        for layer in int8_layers:
            layer._convrot_fwd_mode = fwd_mode
        int8_convrot._fused_int8_available = original_fused if allow_triton else (lambda tensor: False)
        inputs = make_inputs(tokens, device, dtype)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            def call():
                with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                    output = block(*inputs)
                return output
            seconds = timed(torch, call, args.repeats)
            output = call()
            finite = bool(torch.isfinite(output).all())
            peak = torch.cuda.max_memory_allocated(device) / GiB
            return seconds, f"(peak {peak:.1f} GiB{'' if finite else ', NON-FINITE OUTPUT'})"
        finally:
            del inputs
            int8_convrot._fused_int8_available = original_fused

    def cleanup():
        # Called after the except clause has ended: only then is a failed test's
        # traceback (and the activations it references) released.
        gc.collect(); torch.cuda.empty_cache()

    def named_tensors():
        return list(block.named_parameters()) + list(block.named_buffers())

    # 16-bit weights follow the compute dtype; int8 weights and fp32 scales stay as they are.
    # Always cast from the original copy, so fp16 rounding never reaches the bf16 tests.
    originals = {name: t.detach().clone() for name, t in named_tensors()
                 if t.dtype in (torch.bfloat16, torch.float16)}

    def cast_block(dtype):
        for name, t in named_tensors():
            if name in originals:
                t.data = originals[name].to(device=t.device, dtype=dtype)

    token_counts = [int(x) for x in args.tokens.split(",") if x.strip()]
    mask_note = "no mask" if args.no_mask else "dense bool mask like the real run"

    # ---- 2. main GPU ------------------------------------------------------------------
    progress(f"2/4 Block compute on main GPU cuda:{main_index} (bf16, {mask_note})")
    block.to(main_device); cast_block(torch.bfloat16)
    for tokens in token_counts:
        for path in paths:
            name = f"main  {tokens:>6} tokens  {path}"
            try:
                seconds, note = run_block(main_device, torch.bfloat16, tokens, path)
                record(name, seconds, note=note)
            except Exception as e:  # noqa: BLE001
                record(name, error=short_error(e))
            cleanup()
    block.to("cpu"); gc.collect(); torch.cuda.empty_cache()

    # ---- 3. helper GPU ----------------------------------------------------------------
    for dtype in (torch.float16, torch.bfloat16):
        label = "fp16" if dtype is torch.float16 else "bf16"
        progress(f"3/4 Block compute on helper GPU cuda:{helper_index} ({label}, {mask_note})")
        block.to(helper_device); cast_block(dtype)
        for tokens in token_counts:
            for path in paths:
                name = f"helper {label} {tokens:>6} tokens  {path}"
                try:
                    seconds, note = run_block(helper_device, dtype, tokens, path)
                    record(name, seconds, note=note)
                except Exception as e:  # noqa: BLE001
                    record(name, error=short_error(e))
                cleanup()
        block.to("cpu"); gc.collect(); torch.cuda.empty_cache()
    cast_block(torch.bfloat16)

    # ---- 4. activation hand-off -------------------------------------------------------
    progress("4/4 Activation hand-off between GPUs (once per step in a layer split)")
    for tokens in token_counts:
        try:
            hidden = torch.randn(1, tokens, hidden_size, device=main_device, dtype=torch.bfloat16)
            record(f"hand-off {tokens:>6} tokens main->helper->main",
                   timed(torch, lambda: hidden.to(helper_device).to(main_device), args.repeats))
            del hidden
        except Exception as e:  # noqa: BLE001
            record(f"hand-off {tokens:>6} tokens", error=short_error(e))
        cleanup()

    # ---- summary ----------------------------------------------------------------------
    print()
    print("=" * 100)
    print(f"SUMMARY  (block {args.block}: {block_bytes / GiB:.3f} GiB; main cuda:{main_index}, helper cuda:{helper_index})")
    for name, seconds, error, note in results:
        value = f"{seconds * 1000:9.1f} ms" if error is None else "   FAILED"
        print(f"  {name:<70} {value}  {note if error is None else error}")
    print("=" * 100)
    print("Paste this whole summary back. The real run's sequence length is printed as 'H3 sequence: N tokens'.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
