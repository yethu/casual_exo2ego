"""DMD on exo, projected-ego and target RGB rows, with shared base attention."""
from contextlib import contextmanager
import re

import torch
from torch.nn import functional as F

from musubi_tuner.networks import lora_minimax_h3


class RGBOnlyDMD:
    """Route block projections and modulation without modifying base weights.

    Duplicate timestep entries allow RGB and conditioning rows at the same
    timestep to select different AdaLN parameters. Only the duplicate entries
    receive DMD, and only RGB rows select those entries. This also
    handles the final layer's timestep modulation. Text-refiner adapters are
    intentionally excluded because the refiner never processes RGB targets.
    """

    def __init__(self, transformer, weights, multiplier, device):
        if any(getattr(block.mlp, "chunk_rows", 0) for block in transformer.blocks):
            raise ValueError("RGB-only DMD requires unchunked inference projections")
        self.multiplier = multiplier
        self.layout = None
        self.handles = []
        self.excluded = []
        self.projections = {}
        self.bias_count = 0
        paths = {"lora_unet_" + path.replace(".", "_"): (path, module)
                 for path, module in transformer.named_modules() if isinstance(module, torch.nn.Linear)}
        ordinary = {k: v for k, v in weights.items() if not k.endswith(".bias.diff")}
        converted = lora_minimax_h3.convert_foreign_lora(ordinary, allow_full_targets=True)
        groups = {key.split(".", 1)[0] for key in converted}
        consumed = set()
        for name in sorted(groups):
            if name not in paths:
                raise ValueError(f"Unknown DMD projection: {name}")
            path, module = paths[name]
            keys = [name + suffix for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha")]
            if any(key not in converted for key in keys):
                raise ValueError(f"Incomplete DMD adapter: {name}")
            down, up, alpha = (converted[key] for key in keys)
            consumed.update(keys)
            if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1] or (up.shape[0], down.shape[1]) != module.weight.shape:
                raise ValueError(f"DMD shape mismatch: {path}")
            if any(not torch.isfinite(t).all() for t in (down, up, alpha)):
                raise ValueError(f"Nonfinite DMD projection: {path}")
            if path.startswith("token_refiner."):
                self.excluded.append(path)
                continue
            modulation = bool(re.fullmatch(r"(?:blocks\.\d+|final_layer)\.adaln_proj\.linear", path))
            if not modulation and not re.fullmatch(r"blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))", path):
                raise ValueError(f"Unsupported RGB-only DMD projection: {path}")
            # INT8 ConvRot layers store int8 weights; keep the adapter in bf16 there.
            dtype = torch.bfloat16 if module.weight.dtype is torch.int8 else module.weight.dtype
            self.projections[path] = dict(module=module,
                                          down=down.to(device=device, dtype=dtype),
                                          up=up.to(device=device, dtype=dtype),
                                          scale=float(alpha) / down.shape[0], bias=None, modulation=modulation)
        if consumed != set(converted):
            raise ValueError(f"Unconsumed DMD tensors: {sorted(set(converted) - consumed)}")
        for key, delta in weights.items():
            if not key.endswith(".bias.diff"):
                continue
            path = key.removeprefix("diffusion_model.").removesuffix(".bias.diff")
            projection = self.projections.get(path)
            if projection is None or not projection["modulation"]:
                raise ValueError(f"Unsupported RGB-only DMD bias: {key}")
            if delta.shape != projection["module"].bias.shape or not torch.isfinite(delta).all():
                raise ValueError(f"Invalid DMD bias: {key}")
            projection["bias"] = delta.to(device)
            self.bias_count += 1
        # All targets are validated before installing any hooks.
        for projection in self.projections.values():
            self.handles.append(projection["module"].register_forward_hook(self._hook(projection)))

    def _hook(self, projection):
        def forward(module, args, output):
            if self.layout is None:
                return output
            rgb_indices, sequence_length, original_times = self.layout
            x = args[0]
            if projection["modulation"]:
                if x.ndim != 2 or x.shape[0] != 2 * original_times:
                    raise ValueError("Unexpected RGB-only DMD timestep layout")
                start, end = original_times, 2 * original_times
                selected = x[start:end]
            elif x.ndim != 3 or x.shape[-2] != sequence_length:
                raise ValueError("Unexpected RGB-only DMD packed projection layout")
            else:
                selected = x.index_select(-2, rgb_indices)
            # Respect FP32 CPU tests and the model's BF16 CUDA autocast policy.
            down = projection["down"].to(selected.dtype)
            up = projection["up"].to(selected.dtype)
            delta = F.linear(F.linear(selected, down), up) * projection["scale"]
            if projection["bias"] is not None:
                delta = delta + projection["bias"].to(delta.dtype)
            if projection["modulation"]:
                updated = (output[start:end] + self.multiplier * delta).to(output.dtype)
                return torch.cat((output[:start], updated, output[end:]), dim=0)
            # In place: the out-of-place gather + add + index_copy held two extra full-size copies
            # of the projection output (0.7 GB each for fc1 at 24k tokens). Same bf16 addition.
            # Inference-only (no autograd through the hook), so mutating the fresh output is safe.
            return output.index_add_(-2, rgb_indices, (self.multiplier * delta).to(output.dtype))
        return forward

    @contextmanager
    def route(self, kwargs):
        if self.layout is not None:
            raise RuntimeError("RGB-only DMD cannot nest forwards")
        # Video rows contain prior, exo, body, lattice, and noisy ego. Remove
        # only the explicitly packed body/lattice ranges. Text is not in these
        # indices and therefore cannot accidentally receive a DMD update.
        video_indices = kwargs["video_indices"]
        keep = torch.ones_like(video_indices, dtype=torch.bool)
        for start, end, bank in kwargs["token_lora_ranges"]:
            if bank not in (1, 2):
                raise ValueError("Unknown body/lattice adapter bank")
            keep &= (video_indices < start) | (video_indices >= end)
        rgb_indices = video_indices[keep]
        if not rgb_indices.numel():
            raise ValueError("RGB-only DMD requires RGB video rows")
        n = kwargs["timestep"].numel()
        indices = kwargs["timestep_indices"].clone()
        indices[rgb_indices] += n
        routed = {**kwargs, "timestep": torch.cat((kwargs["timestep"], kwargs["timestep"])),
                  "timestep_indices": indices}
        self.layout = (rgb_indices, kwargs["position_ids"].shape[0], n)
        try:
            yield routed
        finally:
            self.layout = None

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
