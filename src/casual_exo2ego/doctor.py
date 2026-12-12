from .common import ROOT,WEIGHTS,read,write,model,qwen_checkpoint,h3_checkpoint
import importlib
import importlib.metadata
import sys

def check_masked_attention(backend):
    import torch
    from musubi_tuner.minimax_h3.same_frame_body_attention import (
        make_same_frame_body_mask, same_frame_body_attention,
    )

    # Three frames in each stream, ordered RGB, body, lattice. Only the two
    # frame-2 control values are nonzero, and zero logits give uniform weights.
    frames = torch.arange(3, device='cuda').repeat(3)
    base = torch.ones((1, 9, 9), dtype=torch.bool, device='cuda')
    base[:, -1] = False
    mask = make_same_frame_body_mask(
        frames[:, None], torch.arange(3, device='cuda'), [(3, 6, 1), (6, 9, 2)],
        base, batch_size=1, backend=backend, control_window_radius=1,
    )
    q = torch.zeros((1, 9, 1, 128), device='cuda', dtype=torch.bfloat16)
    v = torch.zeros_like(q)
    v[:, [5, 8]] = 1
    out = same_frame_body_attention(q, q, v, mask)
    expected = q.new_tensor([0, 2/9, 2/7] + [2/9] * 5 + [0]).view(1, 9, 1)
    torch.testing.assert_close(out, expected.expand_as(out), atol=0.002, rtol=0.01)

def main():
    import torch
    report=dict(python=sys.version,packages={},checks={})
    for mod in ['torch','cv2','numba','scipy','smplx','pytorch3d','av','transformers']:
        m=importlib.import_module(mod);report['packages'][mod]=getattr(m,'__version__','available')
    for role in ('vae','dmd'):
        if not model(role).is_file():raise FileNotFoundError(model(role))
    report['h3']=h3_checkpoint()[0].name
    report['qwen']=qwen_checkpoint()[0].name
    for p in [WEIGHTS/'ego_adapter.safetensors',WEIGHTS/'body-models/smplx/SMPLX_NEUTRAL.npz',WEIGHTS/'body/sam3/sam3.pt',WEIGHTS/'body/sam-3d-body-dinov3/model.ckpt',WEIGHTS/'body/moge-2-vitl-normal/model.pt',WEIGHTS/'pi3x/model.safetensors']:
        if not p.is_file():raise FileNotFoundError(p)
    if not torch.cuda.is_available():raise RuntimeError('A CUDA GPU is required')
    report['gpu']=torch.cuda.get_device_name();report['checks']['cuda']=True
    backend = read(ROOT/'configs/inference.json')['attention_backend']
    check_masked_attention(backend)
    report['checks'][f'masked_{backend}_attention']=True
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
    vertices=torch.tensor([[-.5,-.5,1.],[.5,-.5,1.],[0.,.5,1.]],device='cuda')
    faces=torch.tensor([[0,1,2]],device='cuda',dtype=torch.int64)
    mesh=Meshes(verts=[vertices],faces=[faces])
    pix_to_face,zbuf,_,_=rasterize_meshes(mesh,image_size=16,faces_per_pixel=1)
    torch.cuda.synchronize()
    if not (pix_to_face>=0).any() or not torch.isfinite(zbuf).all():
        raise ValueError('PyTorch3D CUDA rasterization failed')
    report['checks']['pytorch3d_cuda_rasterization']=True
    from EgoX.datasets.davis.body4d.inference import Resources
    from sam_body4d.scripts.offline_app import OfflineApp
    from pi3.models.pi3x import Pi3X
    report['checks']['reconstruction_imports']=True
    import json
    print(json.dumps(report,indent=2),flush=True)
    print(f"\nGPU setup PASSED — {report['gpu']} ({len(report['checks'])} checks).", file=sys.stderr, flush=True)
