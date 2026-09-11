"""New isolated qualitative scene-selection outputs; pre-existing data stay read-only."""
from pathlib import Path
import argparse, hashlib, json, os, sys, traceback
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
ARCHIVES=ROOT/'runtime/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train'
SCENES=['6s7QHgap2fW','cvZr5TUy5C5','p53SfW6mjZe','wcojb4TFT35']
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def render(preview,scene=None):
    import numpy as np, habitat_sim, quaternion
    from PIL import Image,ImageDraw
    for sid in SCENES if scene is None else [scene]:
        archive=ARCHIVES/sid;meta=json.loads((archive/'provenance.json').read_text())
        names=sorted(set(meta['selected_frame_names']));source=np.load(archive/'zplusm_scene_input.npz')
        poses=source['poses_c2w'][[meta['selected_frame_names'].index(n) for n in names]]
        ranges={'cvZr5TUy5C5':(12,31),'p53SfW6mjZe':(72,110)}
        inds=np.unique(np.linspace(0,len(names)-1,min(12,len(names))).astype(int)) if preview else np.arange(*ranges[sid])
        mesh=next((ROOT/'runtime/habitat/data/scene_datasets/hm3d/val').glob(f'*-{sid}/{sid}.basis.glb'))
        out=RUN/('previews' if preview else 'candidates')/sid;out.mkdir(parents=True,exist_ok=False)
        obsdir=out/'observations';obsdir.mkdir()
        watched=[mesh,archive/'provenance.json',archive/'zplusm_scene_input.npz']
        before={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns,size=p.stat().st_size) for p in watched}
        cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False
        sensors=[]
        for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
            sensor=habitat_sim.CameraSensorSpec();sensor.uuid=uuid;sensor.sensor_type=kind;sensor.resolution=[360,640]
            sensor.position=[0.,0.,0.];sensor.hfov=42.;sensors.append(sensor)
        agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors
        sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));rows=[];selected_poses=[];excluded=[]
        sheet=Image.new('RGB',(1280,210*((len(inds)+3)//4)),'white');draw=ImageDraw.Draw(sheet)
        try:
            for j,i in enumerate(inds):
                pose=poses[i];state=habitat_sim.AgentState();state.position=pose[:3,3]
                state.rotation=quaternion.from_rotation_matrix(pose[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
                # Initialize render buffers and require a stable fixed-pose observation.
                sim.get_sensor_observations();obs=sim.get_sensor_observations()
                rgb=obs['rgb'][...,:3].copy();depth=obs['depth'].astype(np.float32).copy()
                again=sim.get_sensor_observations()
                assert np.array_equal(rgb,again['rgb'][...,:3]) and np.allclose(depth,again['depth']),('Unstable fixed-pose rendering',sid,int(i))
                valid=(depth>=.5)&(depth<5)
                black=float((rgb.max(2)<5).mean())
                if not preview and (valid.mean()<.60 or black>.10):
                    excluded.append(dict(archive_index=int(i),source_frame_name=names[i],valid_depth_fraction=float(valid.mean()),black_fraction=black));continue
                k=len(rows);selected_poses.append(pose)
                Image.fromarray(rgb).save(obsdir/f'rgb_{k:03d}.png')
                if not preview:np.savez_compressed(obsdir/f'depth_{k:03d}.npz',depth=depth)
                rows.append(dict(index=k,archive_index=int(i),source_frame_name=names[i],valid_depth_fraction=float(valid.mean()),black_fraction=black,
                    depth_median=float(np.median(depth[valid])) if valid.any() else None))
                x=(k%4)*320;y=(k//4)*210;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y))
                draw.text((x+8,y+184),f'{sid}  {i+1}/{len(names)}',fill='black')
        finally:sim.close()
        assert rows,'No valid input views'
        sheet.crop((0,0,1280,210*((len(rows)+3)//4))).save(out/'input_contact.png')
        np.savez_compressed(out/'camera_poses.npz',poses=np.stack(selected_poses))
        after={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns,size=p.stat().st_size) for p in watched};assert before==after
        save(out/'source_before.json',before);save(out/'source_after.json',after)
        save(out/'observations.json',dict(scene=sid,all_unique_views=len(names),rendered_views=len(rows),sensor_hfov_deg=42,
            resolution_wh=[640,360],input_poses_source=str(archive/'zplusm_scene_input.npz'),
            not_a_navigation_policy_rollout=True,not_a_benchmark=True,source_files_unchanged=True,
            selection='Qualitative contiguous room segment; retain input views with valid depth >= 0.60 and black RGB <= 0.10; no model output or navigation score used',
            archive_index_range_inclusive=[int(inds[0]),int(inds[-1])],excluded_input_views=excluded,
            fixed_pose_observation_repeat_verified=True,
            path_length_m=float(np.linalg.norm(np.diff(np.stack(selected_poses)[:,:3,3],axis=0),axis=1).sum()),rows=rows))
        print('RENDERED',sid,len(rows),'/',len(names),'input exclusions',len(excluded),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preview','render']);ap.add_argument('--scene',choices=SCENES);args=ap.parse_args()
    try:
        render(args.action=='preview',args.scene)
        save(RUN/(args.action+('_'+args.scene if args.scene else '')+'_complete.json'),dict(completed=True))
    except BaseException:
        save(RUN/(args.action+('_'+args.scene if args.scene else '')+'_failure.json'),dict(traceback=traceback.format_exc()));raise
