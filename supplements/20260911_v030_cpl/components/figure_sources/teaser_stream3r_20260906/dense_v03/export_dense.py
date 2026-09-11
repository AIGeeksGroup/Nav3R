"""Save accepted original metric predictions before navigation compression.

The observer does not modify the original model, gates, map or streaming state.
All pre-existing paths are read-only under bwrap. Only RUN is writable.
"""
from pathlib import Path
import ast, hashlib, importlib.util, json, math, os, sys, traceback
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
PREVIOUS=ROOT/'runtime/publication/teaser_stream3r_20260906_002'
CODE=ROOT/'code'
WEIGHTS=ROOT/'runtime/zplusm/checkpoints/model.safetensors'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def record(name,data):
    with (RUN/name).open('x') as f:json.dump(data,f,indent=2)

def watch():
    files=[WEIGHTS]+[PREVIOUS/n for n in ['worker_snapshot.py','zplusm_geometry_snapshot.py','stream_session_snapshot.py',
       'inference.json','observations.json','camera_poses.npz','completion.json']]
    files+=sorted((PREVIOUS/'observations').glob('*'))+sorted((PREVIOUS/'predictions').glob('*.npz'))
    return {str(p):{'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns,'size':p.stat().st_size} for p in files if p.is_file()}

def main():
    import numpy as np, cv2, torch
    from PIL import Image
    from typing import Any
    before=watch();record('original_before.json',before)
    assert before[str(WEIGHTS)]['sha256']=='68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
    os.chdir(CODE);sys.path.insert(0,str(CODE))
    for name,filename in [('nav3r.stream_session','stream_session_snapshot.py'),('teaser_provider','zplusm_geometry_snapshot.py')]:
        spec=importlib.util.spec_from_file_location(name,PREVIOUS/filename)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    provider_class=sys.modules['teaser_provider'].ZPlusMGeometryProvider
    tree=ast.parse((PREVIOUS/'worker_snapshot.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CumulativeZPlusM')
    ns={'np':np,'cv2':cv2,'math':math,'Any':Any}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(PREVIOUS/'worker_snapshot.py'),'exec'),ns)
    provider=provider_class(weights_path=WEIGHTS,mvsplat_checkpoint=ROOT/'runtime/mvsplat/checkpoints/re10k.ckpt',
       mvsplat_encoder_config=CODE/'mvsplat/config/model/encoder/costvolume_re10k.yaml',device='cuda:0',stream_mode='window',sensor_hfov_deg=42.0)
    assert not provider.load_message.missing_keys and not provider.load_message.unexpected_keys
    nav=ns['CumulativeZPlusM'](provider=provider,maximum_points=131072,voxel_m=.02,minimum_scale_matches=128,
                             maximum_median_depth_error_m=.1,maximum_p90_depth_error_m=.2)
    original_merge=nav._merge
    captured={}
    def observe_merge(points,colors,confidence):
        # Copies only: preserve every finite accepted prediction and its color.
        captured.update(points=points.copy(),colors=colors.copy(),confidence=confidence.copy())
        return original_merge(points,colors,confidence)
    nav._merge=observe_merge
    poses=np.load(PREVIOUS/'camera_poses.npz')['poses']
    prior=json.loads((PREVIOUS/'inference.json').read_text())['rows']
    out=RUN/'dense';out.mkdir(exist_ok=False)
    torch.manual_seed(20260906);np.random.seed(20260906)
    rows=[];total=0
    for i in range(len(poses)):
        captured.clear()
        rgb=np.asarray(Image.open(PREVIOUS/'observations'/f'rgb_{i:03d}.png'))
        depth=np.load(PREVIOUS/'observations'/f'depth_{i:03d}.npz')['depth']
        depth=np.where((depth>=.5)&(depth<5),depth,0).astype(np.float32)
        snapshot=provider.snapshot_stream_state()
        try:
            runtime=nav.update(rgb[None],depth,poses[i],poses[i:i+1],depth[None]);accepted=True;error=None
        except ValueError as exc:
            runtime=dict(nav.last_attempt_runtime);accepted=False;error=str(exc);provider.restore_stream_state(snapshot)
        assert accepted==prior[i]['accepted'],('Admission differs from previous sequence',i,accepted,prior[i]['accepted'])
        if accepted:
            assert set(captured)=={'points','colors','confidence'}
            assert len(captured['points'])==runtime['window_points']
        else:
            captured=dict(points=np.empty((0,3),np.float32),colors=np.empty((0,3),np.uint8),confidence=np.empty(0,np.float32))
        np.savez_compressed(out/f'view_{i:03d}.npz',**captured)
        with np.load(PREVIOUS/'predictions'/f'cloud_{i:03d}.npz') as old:
            exact=all(np.array_equal(old[k],v) for k,v in dict(points=nav.points,colors=nav.colors,
                       confidence=nav.confidence,counts=nav.observation_count).items())
        total+=len(captured['points'])
        row=dict(index=i,accepted=accepted,error=error,dense_new_points=len(captured['points']),dense_cumulative_points=total,
            navigation_points=len(nav.points),navigation_output_equal_to_previous=exact,runtime=runtime,
            file=f'dense/view_{i:03d}.npz',sha256=sha(out/f'view_{i:03d}.npz'))
        rows.append(row);print('FRAME',i+1,'new',len(captured['points']),'dense',total,'nav_exact',exact,flush=True)
    after=watch();record('original_after.json',after);assert before==after,'Original files changed'
    manifest=dict(model='ZPlusM / CC-STream3R',weights_sha256=sha(WEIGHTS),scene='5cdEh9F2hJL',observations=40,
       source_sequence=str(PREVIOUS),display_source='Accepted metric-calibrated original predictions before navigation voxelization and point cap',
       calibration='Original RGB-D robust affine calibration and simulator poses',
       display_voxel_downsample=False,display_point_count_cap=None,nav_map_algorithm_unchanged=True,
       all_navigation_outputs_exactly_reproduced=all(r['navigation_output_equal_to_previous'] for r in rows),
       navigation_admission_unchanged=True,source_files_unchanged=True,rows=rows)
    record('manifest.json',manifest)
    record('completion.json',dict(completed=True,frames=40,accepted=sum(r['accepted'] for r in rows),dense_points=total,
       all_navigation_outputs_exactly_reproduced=manifest['all_navigation_outputs_exactly_reproduced'],original_files_unchanged=True))

if __name__=='__main__':
    try:main()
    except BaseException:
        record('failure.json',dict(traceback=traceback.format_exc()));raise
