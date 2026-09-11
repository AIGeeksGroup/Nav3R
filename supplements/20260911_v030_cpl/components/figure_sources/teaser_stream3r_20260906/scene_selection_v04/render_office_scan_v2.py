"""Additional real simulator views at verified existing navigation-scene camera positions."""
from pathlib import Path
import json,hashlib
import numpy as np,habitat_sim,quaternion
from PIL import Image,ImageDraw
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
sid='cvZr5TUy5C5';source=RUN/'candidates'/sid;out=RUN/'candidates'/(sid+'_scan2')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2)
def main():
 poses=np.load(source/'camera_poses.npz')['poses'];srcmeta=json.loads((source/'observations.json').read_text())
 mesh=next((ROOT/'runtime/habitat/data/scene_datasets/hm3d/val').glob(f'*-{sid}/{sid}.basis.glb'))
 files=[mesh,source/'camera_poses.npz',source/'observations.json']
 before={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files}
 out.mkdir(exist_ok=False);obsdir=out/'observations';obsdir.mkdir()
 cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False
 sensors=[]
 for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
  s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind;s.resolution=[360,640];s.position=[0.,0.,0.];s.hfov=42.;sensors.append(s)
 agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors
 sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));rows=[];used=[];excluded=[]
 sheet=Image.new('RGB',(1280,210*14),'white');draw=ImageDraw.Draw(sheet)
 try:
  for i,base_pose in enumerate(poses):
   state=habitat_sim.AgentState();state.position=base_pose[:3,3].copy();state.rotation=quaternion.from_rotation_matrix(base_pose[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
   sim.get_sensor_observations();sim.get_sensor_observations();obs=sim.get_sensor_observations()
   expected=np.asarray(Image.open(source/'observations'/f'rgb_{i:03d}.png'))
   assert np.array_equal(expected,obs['rgb'][...,:3]),('Base camera replay mismatch',i)
  for center,original in enumerate(poses):
   for band,pitch in enumerate([0,18,-18]):
    for yaw in ([-24,0,24] if (center+band)%2==0 else [24,0,-24]):
     a,e=np.deg2rad([yaw,pitch]);Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
     Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
     pose=original.copy();pose[:3,:3]=original[:3,:3]@Ry@Rx
     state=habitat_sim.AgentState();state.position=pose[:3,3];state.rotation=quaternion.from_rotation_matrix(pose[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
     actual=sim.get_agent(0).get_state().sensor_states['rgb']
     assert np.allclose(actual.position,pose[:3,3],atol=1e-5) and np.allclose(quaternion.as_rotation_matrix(actual.rotation),pose[:3,:3],atol=1e-5)
     sim.get_sensor_observations();obs=sim.get_sensor_observations();rgb=obs['rgb'][...,:3].copy();depth=obs['depth'].copy()
     again=sim.get_sensor_observations();assert np.array_equal(rgb,again['rgb'][...,:3]) and np.allclose(depth,again['depth'])
     valid=float(((depth>=.5)&(depth<5)).mean());black=float((rgb.max(2)<5).mean())
     rec=dict(source_position_index=center,source_frame_name=srcmeta['rows'][center]['source_frame_name'],yaw_offset_deg=yaw,pitch_offset_deg=pitch,
       valid_depth_fraction=valid,black_fraction=black)
     print('VIEW',json.dumps(rec),flush=True)
     if yaw==0 and pitch==0:
      expected=np.asarray(Image.open(source/'observations'/f'rgb_{center:03d}.png'))
      assert np.array_equal(expected,rgb),('Zero-angle replay differs',center,valid,black)
     if valid<.60 or black>.10:excluded.append(rec);continue
     i=len(rows);rows.append(dict(index=i,**rec));used.append(pose)
     Image.fromarray(rgb).save(obsdir/f'rgb_{i:03d}.png');np.savez_compressed(obsdir/f'depth_{i:03d}.npz',depth=depth.astype(np.float32))
     x=(i%4)*320;y=(i//4)*210;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y))
     draw.text((x+5,y+184),f'{i+1}: position {center+1}, yaw {yaw}, pitch {pitch}',fill='black')
 finally:sim.close()
 save(out/'attempts.json',dict(kept=rows,excluded=excluded))
 assert len(rows)>=20,('Insufficient valid scan views',len(rows))
 np.savez_compressed(out/'camera_poses.npz',poses=np.stack(used));sheet.crop((0,0,1280,210*((len(rows)+3)//4))).save(out/'input_contact.png')
 after={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files};assert before==after
 save(out/'source_before.json',before);save(out/'source_after.json',after)
 save(out/'observations.json',dict(scene=sid,sequence=sid+'_scan2',rendered_views=len(rows),sensor_hfov_deg=42,resolution_wh=[640,360],
  not_a_navigation_policy_rollout=True,not_a_benchmark=True,source_files_unchanged=True,
  input_poses_source=str(source/'camera_poses.npz'),pose_provenance='Six verified existing camera positions; generated local yaw/pitch sweeps for qualitative scene coverage. No novel camera positions.',
  selection='Before inference: valid depth >= 0.60 and black RGB <= 0.10. All accepted model point predictions are retained without geometric downsampling.',
  fixed_pose_observation_repeat_verified=True,attempted_views=54,excluded_input_views=excluded,rows=rows))
 save(RUN/'scan2_complete.json',dict(completed=True,scene=sid,observations=len(rows),excluded=len(excluded)))
 print('SCAN_COMPLETE',len(rows),'excluded',len(excluded),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback
  save(RUN/'scan2_failure.json',dict(traceback=traceback.format_exc()));raise
