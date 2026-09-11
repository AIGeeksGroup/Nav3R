"""Genuine simulator RGB-D sweeps; original mesh/cameras remain unchanged."""
from pathlib import Path
import json,hashlib,traceback
import numpy as np,habitat_sim,quaternion
from PIL import Image,ImageDraw
RUN=Path(__file__).resolve().parent
SID='WhNyDTnd9g5'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2)
def main():
 source=RUN/'previews'/SID;meta=json.loads((source/'observations.json').read_text());poses=np.load(source/'camera_poses.npz')['poses'];mesh=Path(meta['mesh'])
 files=[mesh,source/'camera_poses.npz',source/'observations.json'];before={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files}
 out=RUN/'candidates'/(SID+'_scan');out.mkdir(parents=True,exist_ok=False);(out/'observations').mkdir()
 cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False;sensors=[]
 for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
  s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind;s.resolution=[360,640];s.position=[0.,0.,0.];s.hfov=42.;sensors.append(s)
 agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors;sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));rows=[];used=[];excluded=[];images=[]
 try:
  for base in [2,3,4]:
   for band,pitch in enumerate([0,-20,20]):
    for yaw in ([0,-24,-48,24,48] if band==0 else [48,24,0,-24,-48] if band==1 else [-48,-24,0,24,48]):
     pose=poses[base].copy();pose[1,3]+=.85;a,e=np.deg2rad([yaw,pitch]);Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]);Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]]);pose[:3,:3]=pose[:3,:3]@Ry@Rx
     state=habitat_sim.AgentState();state.position=pose[:3,3];state.rotation=quaternion.from_rotation_matrix(pose[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
     actual=sim.get_agent(0).get_state().sensor_states['rgb'];assert np.allclose(actual.position,pose[:3,3],atol=1e-5) and np.allclose(quaternion.as_rotation_matrix(actual.rotation),pose[:3,:3],atol=1e-5)
     sim.get_sensor_observations();obs=sim.get_sensor_observations();rgb=obs['rgb'][...,:3].copy();depth=obs['depth'].copy();again=sim.get_sensor_observations();assert np.array_equal(rgb,again['rgb'][...,:3]) and np.allclose(depth,again['depth'])
     valid=float(((depth>=.5)&(depth<5)).mean());black=float((rgb.max(2)<5).mean())
     rec=dict(base_index=base,height_offset_m=.85,yaw_offset_deg=yaw,pitch_offset_deg=pitch,valid_depth_fraction=valid,black_fraction=black)
     if valid<.60 or black>.10:excluded.append(rec);continue
     i=len(rows);rows.append(dict(index=i,**rec));used.append(pose);images.append(rgb)
     Image.fromarray(rgb).save(out/'observations'/f'rgb_{i:03d}.png');np.savez_compressed(out/'observations'/f'depth_{i:03d}.npz',depth=depth.astype(np.float32))
     print('INPUT',i,rec,flush=True)
 finally:sim.close()
 assert len(rows)>=20
 sheet=Image.new('RGB',(1280,210*((len(rows)+3)//4)),'white');draw=ImageDraw.Draw(sheet)
 for i,(rgb,r) in enumerate(zip(images,rows)):
  x=i%4*320;y=i//4*210;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y));draw.text((x+4,y+184),f'{i+1}: base {r["base_index"]} yaw {r["yaw_offset_deg"]} pitch {r["pitch_offset_deg"]}',fill='black')
 after={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files};assert before==after
 sheet.save(out/'input_contact.png');np.savez_compressed(out/'camera_poses.npz',poses=np.stack(used));save(out/'source_before.json',before);save(out/'source_after.json',after)
 save(out/'observations.json',dict(scene=SID,mesh=str(mesh),source=str(source),rows=rows,rendered_views=len(rows),sensor_hfov_deg=42,resolution_wh=[640,360],
  pose_provenance='Three archived navigation-scene horizontal positions with explicit +0.85 m camera-height offsets and local yaw/pitch sweeps. Genuine simulator observations, not archived navigation-policy views.',
  not_a_navigation_policy_rollout=True,not_a_benchmark=True,source_files_unchanged=True,fixed_pose_observation_repeat_verified=True,
  selection='Before model inference: valid depth fraction >=0.60, black RGB fraction <=0.10; no navigation score or output-quality pruning.',attempted_views=45,excluded_input_views=excluded))
 save(RUN/'room_scan_complete.json',dict(completed=True,observations=len(rows),excluded=len(excluded)))
if __name__=='__main__':
 try:main()
 except BaseException:
  save(RUN/'room_scan_failure.json',dict(traceback=traceback.format_exc()));raise
