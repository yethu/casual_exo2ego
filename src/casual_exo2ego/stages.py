"""Numerical stages, with the original DAVIS algorithms and a portable manifest."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import shutil
from contextlib import ExitStack

from .common import ROOT, ENGINE, WEIGHTS, read, write, sha, resolve, model, source_playback_timing, progress, step, qwen_checkpoint

from .offload import add_cpu_offload_argument, resolve_cpu_offload
from .resolution import output_dimensions

from EgoX.datasets.davis.video import decode_rgb, video_writer, write_exo_window

def saved(folder, paths):
    return [str(p.relative_to(folder)) for p in paths]

def conditioning_sizes(config):
    width, height = output_dimensions(config.get('output_size', 640))
    half = (width // 2, height // 2)
    return dict(exo=(896, 512), prior=(width, height), body4d=half, lattice=half)

def ego_intrinsics(size, fov_degrees=100):
    import numpy as np
    fov=float(fov_degrees)
    if not np.isfinite(fov) or not 0<fov<180:raise ValueError('FOV must be between 0 and 180 degrees')
    width, height = size if isinstance(size, (list, tuple)) else (size, size)
    # FOV is horizontal. Square pixels use the same focal length on both axes.
    focal=.5*width/np.tan(np.deg2rad(fov)/2)
    return np.array([[focal,0,(width-1)/2],[0,focal,(height-1)/2],[0,0,1.]])

def body(folder):
    from EgoX.datasets.davis.body4d import run, inference
    c=read(folder/'sample.json');args=run.parse_args([])
    args.sam_checkpoint_root=WEIGHTS/'body';args.body_model_root=WEIGHTS/'body-models'
    output=folder/'body'/c['name'];output.mkdir(parents=True,exist_ok=True)
    with step('Body: loading SAM-Body4D models'):
        resources=inference.Resources('cuda:0');resources.initialize()
    info=dict(c['source'],num_frames=c['source']['frames'])
    tracking=None
    if 'tracking_cache' in c:
        from .tracking import load
        tracking=load(folder,folder/'source.mp4',info,args)
        print('Using saved SAM3 masks; body reconstruction does not load SAM3',flush=True)
    # Tracking receipts describe the original file. Geometry uses the working timeline.
    info['fps'] = c['fps']
    with step(f"Body: tracking and reconstructing people over {c['source']['frames']} frames"):
        inference.infer(args,folder/'source.mp4',output,resources,info,tracking=tracking)
    with step('Body: rendering overlay preview'):
        inference.render(args,folder/'source.mp4',output)
    with step('Body: verifying outputs'):
        checks=inference.verify(args,output,info)
    write(output/'complete.json',dict(source=str(folder/'source.mp4'),signature=c['source_sha256'],**checks))
    return saved(folder,[output/n for n in ('body.npz','camera.npz','masks.npz','people.json','overlay.mp4','overlay.jpg','complete.json')])

def scene(folder):
    from EgoX.datasets.davis.pi3x import inference
    c=read(folder/'sample.json');output=folder/'scene'/c['name'];output.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(checkpoint=WEIGHTS/'pi3x',device='cuda:0',pixel_limit=255000,head_chunk_size=8,
                         confidence_threshold=.1,max_cloud_points=500000)
    info=dict(c['source'],num_frames=c['source']['frames'],fps=c['fps'])
    with step('Scene: loading Pi3X'):
        resources=inference.Resources(args)
    with step(f"Scene: estimating geometry over {c['source']['frames']} frames"):
        inference.infer(args,folder/'source.mp4',output,resources,info)
    with step('Scene: exporting point cloud and depth preview'):
        inference.export(args,folder/'source.mp4',output)
    with step('Scene: verifying outputs'):
        checks=inference.verify(output,info)
    write(output/'complete.json',dict(source=str(folder/'source.mp4'),signature=c['source_sha256'],**checks))
    return saved(folder,[output/n for n in ('points.npy','depth.npy','confidence.npy','cameras.npz','scene.ply','depth_preview.jpg','complete.json')])

def camera(folder):
    import numpy as np
    from EgoX.datasets.davis.ego_camera import run
    from EgoX.datasets.davis.ego_camera.geometry import HeadModel
    from EgoX.datasets.davis.diagnostics import body_support_trial as trial
    from EgoX.datasets.davis.diagnostics.review_body_support_trial import combine
    c=read(folder/'sample.json');output=folder/'camera';output.mkdir(exist_ok=True)
    args=run.parse_args(['--no-preview']);args.body_root=folder/'body';args.pi3x_root=folder/'scene'
    if c['source']['frames'] < 22:
        # Very short uploads (e.g. a photo repeated as a 5-frame clip): the default needs
        # 5 frames agreeing on the person's scale, so one bad frame would fail the clip.
        args.min_scale_frames = min(args.min_scale_frames, 3)
    args.body_model=WEIGHTS/'body-models/smplx/SMPLX_NEUTRAL.npz'
    with step('Camera: loading body and scene results'):
        head=HeadModel(args.body_model)
        data=run.load_inputs(args,c['name'],head)
    # Fit all tracks in their original order: RANSAC seeds depend on this order.
    with step('Camera: fitting head cameras for all people'):
        all_tracks=run.fit_tracks(args,data,run.collect_samples(args,data,head))
        run.verify(all_tracks)
    ids=list(all_tracks['track_ids'])
    progress(f"Camera: people found {ids}; using person {c['track']}")
    if c['track'] not in ids:
        raise ValueError(f"Person ID {c['track']} is unavailable. Available person IDs: {ids}")
    index=ids.index(c['track'])
    keys={'track_ids','ego_c2w','body_to_world','eye_centers_world','raw_eye_midpoint_world','scale','frame_scale','valid','reliable','interpolated','observed','head_samples','head_inliers','head_inlier_fraction','head_residual_median','head_reprojection_median_px'}
    baseline={k:v[index:index+1].copy() if k in keys else v.copy() for k,v in all_tracks.items()}
    if not baseline['valid'].any() or not np.isfinite(baseline['scale'][0]):
        raise ValueError('Selected person has insufficient head support for camera/scale fitting')
    np.savez_compressed(output/'baseline.npz',**baseline)
    args.tracks=[c['track']];args.tolerance=.10
    data=run.load_inputs(args,c['name'],head)
    # A different person or clip can change which fallback files this stage produces.
    fallback_files = []
    for mode in ('torso', 'body'):
        (output / f'{mode}_hybrid.npz').unlink(missing_ok=True)
        for previous in output.glob(f'track_[123]_{mode}_head_scale_candidates.npz'):
            previous.unlink()
    if (~baseline['valid']).any():
        progress(f"Camera: {int((~baseline['valid']).sum())} frames lack head support; fitting torso/body fallback")
        samples=trial.collect_body_samples(args,data,head)
        for mode in ('torso','body'):
            fits=trial.fit_body_sequence(args,samples[0],mode,baseline['scale'][0])
            hybrid=trial.make_hybrid(baseline,data,[fits]);trial.verify_hybrid(baseline,hybrid,data)
            hybrid_file = output / f'{mode}_hybrid.npz'
            np.savez_compressed(hybrid_file,**hybrid)
            fixed=fits['head_scale'];world=np.einsum('nij,nj->ni',data['pc']['c2w'][:,:3,:3],fixed['centers'])+data['pc']['c2w'][:,:3,3]
            candidates_file = output / f"track_{c['track']}_{mode}_head_scale_candidates.npz"
            np.savez_compressed(candidates_file,accepted=fixed['accepted'],centers_world=world,scale=fixed['scale'])
            fallback_files.extend((hybrid_file, candidates_file))
        combined=combine(output,baseline);trial.verify_hybrid(baseline,combined,data)
    else:
        combined=dict(baseline,body_supported=np.zeros_like(baseline['valid']),
            fallback_region=np.full(baseline['valid'].shape,'none',dtype='U16'))
    progress(f"Camera: {int(combined['valid'].sum())}/{c['source']['frames']} valid frames, "
             f"{int(combined['reliable'].sum())} reliable, {int(combined['body_supported'].sum())} from fallback")
    np.savez_compressed(output/'ego_cameras.npz',**combined)
    write(output/'alignment.json',dict(track=c['track'],scale=float(combined['scale'][0]),
        reliable_frames=int(combined['reliable'].sum()),fallback_frames=int(combined['body_supported'].sum()),
        valid_frames=int(combined['valid'].sum()),frames=c['source']['frames']))
    return saved(folder, [output/'baseline.npz', output/'ego_cameras.npz', output/'alignment.json', *fallback_files])

def render(folder):
    import numpy as np
    import torch
    from EgoX.datasets.davis.ego_camera.run import load_npz
    from EgoX.datasets.davis.ego_camera.geometry import HeadModel,resize_intrinsics,depth_edges,rasterize
    from EgoX.datasets.davis.ego_body.render import load_track
    from EgoX.datasets.davis.stabilized.render import scene_camera,body_camera
    from EgoX.datasets.davis.ego_projection.projection import render_frame
    from EgoX.datasets.egoexo.render_views.renderers import Resources,LATTICE_STYLE,smooth_render
    from EgoX.datasets.egoexo.smplx_rendering.cameras import CameraRenderer
    from .lattice import LatticeRenderer
    from .camera_frustum import write_camera_frustum
    c=read(folder/'sample.json');name=c['name'];tid=c['track'];start=c['start_frame'];n=c['frames']
    fps = c['fps']
    output=folder/'renders';output.mkdir(exist_ok=True)
    bf=folder/'body'/name;pf=folder/'scene'/name
    archive=load_npz(folder/'camera/ego_cameras.npz')
    source={k:v[0] if k in ('ego_c2w','valid','reliable','interpolated','body_supported') else v for k,v in archive.items()}
    poses,valid,new,gaps=scene_camera(source)
    if not valid[start]:raise ValueError('The first selected frame needs a valid camera for the lattice anchor')
    pc=load_npz(pf/'cameras.npz');bc=load_npz(bf/'camera.npz');b=load_npz(bf/'body.npz')
    head=HeadModel(WEIGHTS/'body-models/smplx/SMPLX_NEUTRAL.npz')
    bd=load_track(bf,tid,head);c2b,b2c=body_camera(bd,pc['c2w'])
    person=list(b['track_ids']).index(tid);scale=float(archive['scale'][0])
    width, height = conditioning_sizes(c)['prior']
    hw = (height, width)
    support = np.ones(hw, bool)
    K=ego_intrinsics((width, height),c.get('ego_fov_degrees',100))
    progress(f'Render: loading renderers for {n} frames at {width}x{height}')
    resources=Resources('cuda:0');resources.body4d_hands=True
    args=resources.body_args();assert args.no_hands is False
    assets=resources.body4d_assets()
    body_renderer=CameraRenderer(dict(model='pinhole',image_hw=hw,Ks=K[None],mask=support,distortion=None),args)
    yy,xx=np.mgrid[:height,:width];rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T
    rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
    lattice=LatticeRenderer(rays,LATTICE_STYLE,'cuda:0')
    world_to_lattice=np.linalg.inv(poses[start]);relative=world_to_lattice@poses[start:start+n];relative[0]=np.eye(4)
    points,depth,confidence=(np.load(pf/f'{key}.npy',mmap_mode='r') for key in ('points','depth','confidence'))
    total,sh,sw=depth.shape;rgb=decode_rgb(folder/'source.mp4',total,sh,sw)
    body_K=resize_intrinsics(bc['intrinsics'],bc['image_hw'],(sh,sw))
    # A still photo looped into a clip still gets a fresh estimate per frame (points, body,
    # head camera), so the conditioning shakes. When the window's frames are identical, render
    # every frame from the first one so all three conditioning videos are static too.
    window=rgb[start:start+n].astype(np.int16)
    static=n>1 and float(np.abs(window-window[:1]).mean(axis=(1,2,3)).max())<1.0
    if static:
        if not bd['observed'][start] and bd['observed'][start:start+n].any():
            raise ValueError('Static clip: the person is not detected in the first frame')
        poses=poses.copy();c2b=c2b.copy();b2c=b2c.copy()
        bd=dict(bd,observed=bd['observed'].copy());bd['observed'][start:start+n]=bd['observed'][start]
        poses[start:start+n]=poses[start];c2b[start:start+n]=c2b[start];b2c[start:start+n]=b2c[start]
        relative=world_to_lattice@poses[start:start+n];relative[0]=np.eye(4)
        progress('Render: source frames are identical; using frame 1 for every frame (static clip)')
    masks=np.zeros((n,2,height,(width+7)//8),np.uint8);counts=np.zeros((n,2),np.int64)
    magenta=(255.,0.,255.)
    with torch.inference_mode(),ExitStack() as stack:
        writers={r:stack.enter_context(video_writer(output/(r+'.mp4'),hw,fps,faststart=True)) for r in ('prior','body4d','lattice')}
        for j,i in enumerate(range(start,start+n)):
            i=start if static else i
            body_image=np.full((*hw,3),255,np.uint8)
            if bd['observed'][i]:
                body_rgb,alpha=body_renderer.render(bd['vertices'][i],b2c[i],assets)
                a=alpha[...,None].clip(0,1)
                body_image=np.clip(body_image*(1-a)+body_rgb*a,0,255).astype(np.uint8)
                body_image=smooth_render(body_image,support,(255,255,255),args.smooth_sigma_px)
                masks[j,1]=np.packbits(alpha>0,axis=-1,bitorder='little');counts[j,1]=(alpha>0).sum()
            grid=np.zeros((*hw,3),np.uint8);projection=np.full((*hw,3),magenta,np.uint8)
            if valid[i]:
                grid=smooth_render(lattice.render(relative[j]),support,(0,0,0),LATTICE_STYLE['smooth_sigma_px'])
                _,owner,region=rasterize(b['vertices'][:,i],head.faces,head.regions,b['observed'][:,i],body_K[i],sh,sw)
                base=np.isfinite(points[i]).all(-1)&np.isfinite(confidence[i])&(confidence[i]>=.1)&~depth_edges(depth[i],.03)
                projection,mask,_,_=render_frame(points[i],rgb[i],depth[i],pc['intrinsics'][i],pc['c2w'][i],poses[i],K,hw,base,(owner==person)&(region==1),scale,target_support=support,radius_source_px=1.5,dist_thresh_px=5.,exclusion_radius=10.,neighbor_filter=True,background=magenta)
                masks[j,0]=np.packbits(mask,axis=-1,bitorder='little');counts[j,0]=mask.sum()
            for r,frame in [('prior',projection),('body4d',body_image),('lattice',grid)]:writers[r](frame)
            if j%10==0 or j==n-1:progress(f'Render: frame {j+1}/{n}')
    progress('Render: writing exo window, camera files and frustum video')
    write_exo_window(folder/'source.mp4', output/'exo.mp4', start, n, fps)
    common=dict(frame_indices=np.arange(start,start+n),output_frame_indices=np.arange(n),
                timestamps=np.arange(n)/fps,source_timestamps=np.arange(start,start+n)/fps,fps=fps)
    np.savez_compressed(output/'cameras.npz',ego_c2w=poses[start:start+n],valid=valid[start:start+n],camera_to_lattice=relative,ego_intrinsics=K,ego_image_hw=hw,reference_frame_index=start,**common)
    np.savez_compressed(output/'body_cameras.npz',ego_to_body=c2b[start:start+n],body_to_ego=b2c[start:start+n],observed=bd['observed'][start:start+n],intrinsics=K,image_hw=hw,**common)
    np.savez_compressed(output/'coverage.npz',projection_mask_bits=masks[:,0],body_mask_bits=masks[:,1],projection_coverage=counts[:,0]/(width*height),body_visible_pixels=counts[:,1],image_hw=hw,bitorder='little',frame_indices=np.arange(start,start+n))
    write_camera_frustum(folder/'source.mp4', output/'camera_frustum.mp4', output/'cameras.npz', pf/'cameras.npz')
    files = ('body4d.mp4', 'body_cameras.npz', 'camera_frustum.mp4', 'cameras.npz', 'coverage.npz',
             'exo.mp4', 'lattice.mp4', 'prior.mp4')
    return saved(folder, [output / name for name in files])

def decode_video(path,size=None,nearest=False):
    import av
    import numpy as np
    from PIL import Image
    frames=[]
    with av.open(str(path)) as container:
        container.streams.video[0].thread_count=4
        for frame in container.decode(video=0):
            im=frame.to_image().convert('RGB')
            if size:im=im.resize(size,Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
            frames.append(np.asarray(im))
    return np.stack(frames)

def vae(folder):
    import torch
    from safetensors.torch import save_file
    from musubi_tuner.minimax_h3.component_loader import load_video_vae_encoder
    c=read(folder/'sample.json');output=folder/'cache';output.mkdir(exist_ok=True)
    with step('VAE: loading encoder'):
        encoder=load_video_vae_encoder(model('vae'),'cuda:0').eval().requires_grad_(False)
    sizes=conditioning_sizes(c)
    files=[]
    for number,(role,size) in enumerate(sizes.items(),1):
        progress(f'VAE: encoding {role} ({number}/{len(sizes)}) at {size[0]}x{size[1]}')
        frames=decode_video(folder/'renders'/(role+'.mp4'),size,role=='prior')
        assert len(frames)==c['frames']
        pixels=torch.from_numpy(frames).permute(3,0,1,2)[None].to('cuda',torch.float32)/255
        mean=pixels.new_tensor([.485,.456,.406]).view(1,3,1,1,1);std=pixels.new_tensor([.229,.224,.225]).view(1,3,1,1,1)
        pixels=((pixels-mean)/std).to(torch.float16)
        with torch.inference_mode():value=(encoder.encode_reference(pixels,image=False) if role in ('exo','prior') else encoder.encode(pixels))[0].to('cpu',torch.bfloat16).contiguous()
        expected=[24,2+5*((c['frames']-5)//17),size[1]//16,size[0]//16]
        if list(value.shape)!=expected or not torch.isfinite(value).all():raise ValueError('Invalid VAE output')
        path=output/(role+'.safetensors');save_file({'latents':value},str(path),metadata={'source_sha256':sha(folder/'renders'/(role+'.mp4')),'recipe':c['recipe']})
        files.append(path);print(role,expected,flush=True)
    return saved(folder,files)

def qwen(folder, *, cpu_offload=None):
    import torch
    from safetensors.torch import save_file
    from musubi_tuner.minimax_h3.conditioning import MiniMaxH3ConditioningEncoder,load_text_conditioner
    from musubi_tuner.minimax_h3.references import H3PreparedReference,H3ReferenceKind
    c=read(folder/'sample.json');torch.manual_seed(42)
    assets=ROOT/'third_party/h3/src/musubi_tuner/minimax_h3/assets/text_encoder'
    preset = read(ROOT/'configs/inference.json')
    streaming = {}
    if resolve_cpu_offload(cpu_offload, preset):
        streaming = dict(blocks_to_stream=28, stream_ring_size=2)
        print('Qwen CPU offload enabled (28 blocks)', flush=True)
    checkpoint,quantization=qwen_checkpoint()
    with step(f'Qwen: loading text/vision encoder {checkpoint.name} (quantization: {quantization})'):
        proc,net=load_text_conditioner(checkpoint,assets,device='cuda:0',dtype=torch.bfloat16,quantization=quantization,**streaming)
    encoder=MiniMaxH3ConditioningEncoder(proc,net,torch.bfloat16,'ref2va',text_visual_max_pixels=0)
    w,h=c['source']['width'],c['source']['height'];size=tuple(max(32,round(d*512/min(w,h)/32)*32) for d in (w,h))
    pixels=decode_video(folder/'renders/exo.mp4',size)
    ref=H3PreparedReference(kind=H3ReferenceKind.VIDEO,frames=pixels,sample_fps=c['fps'])
    job=encoder._build_presentation(preset['prompt'],references=(ref,))
    with step(f'Qwen: encoding prompt and {len(pixels)}-frame exo reference'),torch.inference_mode():hidden=encoder._run_presentation_jobs([job])[0]
    if not torch.isfinite(hidden).all():raise ValueError('Nonfinite Qwen output')
    path=folder/'cache/qwen.safetensors'
    save_file({'varlen_mmh3_hidden_states_bfloat16':hidden.cpu().to(torch.bfloat16).contiguous(),
               'varlen_mmh3_token_tags_int64':job['tags'].cpu().long().contiguous()},str(path))
    write(path.with_suffix('.layout.json'),dict(token_ids=job['token_ids'],tags=job['tags'].tolist(),grid=job['video_grid_thw'].tolist()))
    encoder.close()
    return saved(folder,[path,path.with_suffix('.layout.json')])

def validate(folder):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from musubi_tuner.minimax_h3.cache import logical_cache_key
    from .pipeline import probe
    c=read(folder/'sample.json');n=c['frames'];t=2+5*((n-5)//17)
    sizes=conditioning_sizes(c)
    paths={};hashes={};shapes={}
    for role,(w,h) in sizes.items():
        p=folder/'cache'/(role+'.safetensors');v=load_file(str(p))['latents']
        if list(v.shape)!=[24,t,h//16,w//16] or v.dtype!=torch.bfloat16 or not torch.isfinite(v).all():raise ValueError(f'Invalid {role} cache')
        paths[role]=str(p.relative_to(folder));hashes[role]=sha(p);shapes[role]=list(v.shape)
        video=probe(folder/'renders'/(role+'.mp4'))
        if video['frames']!=n or video['fps']!=c['fps']:raise ValueError('Rendered video timeline mismatch')
    p=folder/'cache/qwen.safetensors';text={logical_cache_key(k):v for k,v in load_file(str(p)).items()}
    hidden=text['mmh3_hidden_states'];tags=text['mmh3_token_tags']
    if hidden.ndim!=2 or hidden.shape[1]!=5120 or hidden.dtype!=torch.bfloat16 or tags.shape!=hidden.shape[:1] or not torch.isfinite(hidden).all():raise ValueError('Invalid Qwen cache')
    paths['qwen']=str(p.relative_to(folder));hashes['qwen']=sha(p)
    cameras=np.load(folder/'renders/cameras.npz');body=np.load(folder/'renders/body_cameras.npz');coverage=np.load(folder/'renders/coverage.npz')
    ids=np.arange(c['start_frame'],c['start_frame']+n)
    for a in (cameras,body,coverage):np.testing.assert_array_equal(a['frame_indices'],ids)
    for sidecar in (cameras,body):
        np.testing.assert_equal(sidecar['fps'], c['fps'])
        np.testing.assert_allclose(sidecar['timestamps'], np.arange(n)/c['fps'])
        np.testing.assert_allclose(sidecar['source_timestamps'], ids/c['fps'])
    expected_hw = sizes['prior'][::-1]
    for actual_hw in (cameras['ego_image_hw'], body['image_hw'], coverage['image_hw']):
        np.testing.assert_array_equal(actual_hw, expected_hw)
    np.testing.assert_array_equal(cameras['camera_to_lattice'][0],np.eye(4))
    valid=cameras['valid'];poses=cameras['ego_c2w']
    np.testing.assert_allclose(poses[0]@cameras['camera_to_lattice'][valid],poses[valid],atol=1e-8)
    if coverage['body_visible_pixels'][~body['observed']].any():raise ValueError('Unobserved bodies were rendered')
    manifest=dict(schema='casual_exo2ego_conditions_v1',name=c['name'],sample=f"{c['name']}/track_{c['track']}",frames=n,fps=c['fps'],body_present=bool(body['observed'].any()),
        output_shape=shapes['prior'],paths=paths,sha256=hashes,shapes=shapes,source_frame_numbers=ids.tolist(),
        playback_timing=source_playback_timing(folder/'source.mp4', c['start_frame'], n),
        source_sha256=c['source_sha256'],recipe=c['recipe'],ground_truth_ego_available=False,
        sidecars={k:'renders/'+k+'.npz' for k in ('cameras','body_cameras','coverage')})
    write(folder/'manifest.json',manifest)
    write(folder/'validation.json',dict(complete=True,frames=n,fps=c['fps'],lattice_first_pose_identity=True,aligned_timelines=True,finite_bfloat16=True))
    print('Validated',manifest['sample'],flush=True)
    return ['manifest.json','validation.json']

if __name__=='__main__':
    from .pipeline import STAGES
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('folder', type=Path)
    add_cpu_offload_argument(parser)
    args = parser.parse_args()
    stage, folder = args.stage, args.folder.resolve()
    outputs = qwen(folder, cpu_offload=args.cpu_offload) if stage == 'qwen' else globals()[stage](folder)
    write(folder/'stages'/f'{stage}.outputs.json',outputs)
