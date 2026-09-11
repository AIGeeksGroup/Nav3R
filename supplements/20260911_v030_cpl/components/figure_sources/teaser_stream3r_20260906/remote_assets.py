"""Isolated source-grounded teaser export; invoked with separate existing environments."""
from pathlib import Path
import argparse, hashlib, json, os, sys

RUN = Path(__file__).resolve().parent
ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
CODE = ROOT / 'code'
SCENE = '5cdEh9F2hJL'
ARCHIVE = ROOT / 'runtime/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train' / SCENE
MESH = ROOT / 'runtime/habitat/data/scene_datasets/hm3d/val/00853-5cdEh9F2hJL/5cdEh9F2hJL.basis.glb'
WEIGHTS = ROOT / 'runtime/zplusm/checkpoints/model.safetensors'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(p,v):
    with open(RUN/p,'x') as f:json.dump(v,f,indent=2)

def watch():
    files=[MESH, WEIGHTS, ARCHIVE/'provenance.json', ARCHIVE/'zplusm_scene_input.npz',
           CODE/'nav3r/navigation/zplusm_geometry.py', CODE/'nav3r/stream_session.py',
           CODE/'scripts/mtu3d_objectnav_worker.py']
    return {str(p):{'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns,'size':p.stat().st_size} for p in files}

def render():
    import numpy as np
    import habitat_sim, quaternion
    from PIL import Image, ImageDraw
    before=watch();write_json('source_before.json',before)
    assert before[str(WEIGHTS)]['sha256']=='68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
    meta=json.loads((ARCHIVE/'provenance.json').read_text())
    archive=np.load(ARCHIVE/'zplusm_scene_input.npz')
    names=sorted(set(meta['selected_frame_names']))
    ids=[meta['selected_frame_names'].index(n) for n in names]
    poses=archive['poses_c2w'][ids]
    # These recorded poses are Habitat/OpenGL camera-to-world, not agent base poses.
    cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(MESH);cfg.gpu_device_id=0
    cfg.enable_physics=False
    sensors=[]
    for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
        s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind
        s.resolution=[360,640];s.position=[0.0,0.0,0.0];s.hfov=42.0;sensors.append(s)
    agent_cfg=habitat_sim.agent.AgentConfiguration();agent_cfg.sensor_specifications=sensors
    sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent_cfg]))
    out=RUN/'observations';out.mkdir(exist_ok=False)
    rows=[]
    try:
        for i,(name,pose) in enumerate(zip(names,poses)):
            state=habitat_sim.AgentState();state.position=pose[:3,3]
            state.rotation=quaternion.from_rotation_matrix(pose[:3,:3])
            sim.get_agent(0).set_state(state,reset_sensors=True)
            obs=sim.get_sensor_observations()
            rgb=obs['rgb'][...,:3];depth=obs['depth'].astype(np.float32)
            Image.fromarray(rgb).save(out/f'rgb_{i:03d}.png')
            np.savez_compressed(out/f'depth_{i:03d}.npz',depth=depth)
            rows.append({'index':i,'source_frame_name':name,'pose_c2w_opengl':pose.tolist(),
                         'valid_depth_fraction':float(((depth>.05)&(depth<5)).mean())})
    finally:sim.close()
    np.savez_compressed(RUN/'camera_poses.npz',poses=poses)
    sheet=Image.new('RGB',(960, len(rows[::3])*102),'white');d=ImageDraw.Draw(sheet)
    for j,i in enumerate(range(0,len(rows),3)):
        for k in range(3):
            q=i+k
            if q>=len(rows):break
            im=Image.open(out/f'rgb_{q:03d}.png');im.thumbnail((176,99))
            x=k*320;sheet.paste(im,(x,j*102));d.text((x+180,j*102+20),f'{q+1}: {names[q]}',fill='black')
    sheet.save(RUN/'input_contact.png')
    write_json('observations.json',{'scene':SCENE,'split':'HM3D validation scene, qualitative scripted camera sequence',
        'sensor_hfov_deg':42,'resolution_wh':[640,360],'camera_frame':'OpenGL',
        'input_poses_source':str(ARCHIVE/'zplusm_scene_input.npz'),'rows':rows,
        'not_a_navigation_policy_rollout':True,'not_a_benchmark':True})
    print('RENDER_COMPLETE',len(rows),flush=True)

def infer():
    import ast, math, time, importlib.util
    import numpy as np, cv2, torch
    from typing import Any
    from PIL import Image
    os.chdir(CODE);sys.path.insert(0,str(CODE))
    for name,filename in [('nav3r.stream_session','stream_session_snapshot.py'),('teaser_provider','zplusm_geometry_snapshot.py')]:
        spec=importlib.util.spec_from_file_location(name,RUN/filename)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    ZPlusMGeometryProvider=sys.modules['teaser_provider'].ZPlusMGeometryProvider
    # Execute the original class body verbatim, without loading unrelated policy weights.
    src=(RUN/'worker_snapshot.py').read_text()
    tree=ast.parse(src);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CumulativeZPlusM')
    ns={'np':np,'cv2':cv2,'math':math,'Any':Any}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(CODE/'scripts/mtu3d_objectnav_worker.py'),'exec'),ns)
    provider=ZPlusMGeometryProvider(weights_path=WEIGHTS,mvsplat_checkpoint=ROOT/'runtime/mvsplat/checkpoints/re10k.ckpt',
        mvsplat_encoder_config=CODE/'mvsplat/config/model/encoder/costvolume_re10k.yaml',
        device='cuda:0',stream_mode='window',sensor_hfov_deg=42.0)
    if provider.load_message.missing_keys or provider.load_message.unexpected_keys:
        raise RuntimeError(str(provider.load_message))
    cloud=ns['CumulativeZPlusM'](provider=provider,maximum_points=131072,voxel_m=.02,
        minimum_scale_matches=128,maximum_median_depth_error_m=.1,maximum_p90_depth_error_m=.2)
    meta=json.loads((RUN/'observations.json').read_text());poses=np.load(RUN/'camera_poses.npz')['poses']
    out=RUN/'predictions';out.mkdir(exist_ok=False)
    torch.manual_seed(20260906);np.random.seed(20260906)
    rows=[]
    for i in range(len(poses)):
        rgb=np.asarray(Image.open(RUN/'observations'/f'rgb_{i:03d}.png'))
        depth=np.load(RUN/'observations'/f'depth_{i:03d}.npz')['depth']
        depth=np.where((depth>=.5)&(depth<5),depth,0).astype(np.float32)
        snapshot=provider.snapshot_stream_state()
        try:
            runtime=cloud.update(rgb[None],depth,poses[i],poses[i:i+1],depth[None])
            accepted=True;error=None
        except ValueError as exc:
            runtime=dict(cloud.last_attempt_runtime);accepted=False;error=str(exc)
            provider.restore_stream_state(snapshot)
        np.savez_compressed(out/f'cloud_{i:03d}.npz',points=cloud.points,colors=cloud.colors,
            confidence=cloud.confidence,counts=cloud.observation_count)
        rows.append({'index':i,'accepted':accepted,'error':error,'runtime':runtime,
                     'points':int(len(cloud.points))})
        print('FRAME',i+1,len(poses),'accepted',accepted,'points',len(cloud.points),error,flush=True)
    write_json('inference.json',{'model':'CC-STream3R','weights_sha256':sha(WEIGHTS),
        'input':'current RGB + current validity-masked simulator depth; C=M on valid samples',
        'stream_mode':'window: anchor + recent five-view feature cache',
        'geometry':'original CumulativeZPlusM: predicted depth, current sensor affine metric calibration, simulator pose, admission and voxel merge',
        'no_future_rgbd_used_for_inference':True,'no_ground_truth_cloud_substitution':True,
        'no_navigation_policy_or_claim':True,'mvsplat_used':False,'rows':rows})
    write_json('source_snapshots.json',{n:sha(RUN/n) for n in ['worker_snapshot.py','zplusm_geometry_snapshot.py','stream_session_snapshot.py']})
    after=watch();write_json('source_after.json',after)
    assert after==json.loads((RUN/'source_before.json').read_text()),'Original source changed'
    write_json('completion.json',{'completed':True,'frames':len(rows),'accepted':sum(r['accepted'] for r in rows),
        'original_files_unchanged':True,'read_only_root_with_single_new_writable_directory':str(RUN)})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['render','infer']);a=ap.parse_args()
    try:globals()[a.action]()
    except BaseException:
        import traceback
        write_json(a.action+'_failure.json',{'traceback':traceback.format_exc()});raise
