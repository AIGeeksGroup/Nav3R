"""Qualitative camera-height/orientation scouting in unchanged HM3D scenes."""
from pathlib import Path
import json,hashlib,traceback
import numpy as np,habitat_sim,quaternion
from PIL import Image,ImageDraw
RUN=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2)
def main():
 for sid in ['WhNyDTnd9g5','w8GiikYuFRk','6HRFAUDqpTb','1xGrZPxG1Hz']:
  source=RUN/'previews'/sid;meta=json.loads((source/'observations.json').read_text());poses=np.load(source/'camera_poses.npz')['poses'];mesh=Path(meta['mesh'])
  files=[mesh,source/'camera_poses.npz',source/'observations.json'];before={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files}
  out=RUN/'room_previews'/sid;out.mkdir(parents=True,exist_ok=False);(out/'observations').mkdir()
  cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False;sensors=[]
  for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
   s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind;s.resolution=[360,640];s.position=[0.,0.,0.];s.hfov=42.;sensors.append(s)
  agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors;sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));rows=[];used=[]
  sheet=Image.new('RGB',(1280,630),'white');draw=ImageDraw.Draw(sheet)
  try:
   for base in [0,2]:
    for height in [.8,1.2]:
     for yaw in [-35,0,35]:
      pose=poses[base].copy();pose[1,3]+=height;a=np.deg2rad(yaw);Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]);pose[:3,:3]=pose[:3,:3]@Ry
      state=habitat_sim.AgentState();state.position=pose[:3,3];state.rotation=quaternion.from_rotation_matrix(pose[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
      sim.get_sensor_observations();obs=sim.get_sensor_observations();rgb=obs['rgb'][...,:3].copy();depth=obs['depth'].copy();again=sim.get_sensor_observations();assert np.array_equal(rgb,again['rgb'][...,:3]) and np.allclose(depth,again['depth'])
      valid=float(((depth>=.5)&(depth<5)).mean());black=float((rgb.max(2)<5).mean());i=len(rows)
      rows.append(dict(index=i,base_index=base,height_offset_m=height,yaw_offset_deg=yaw,valid_depth_fraction=valid,black_fraction=black));used.append(pose)
      Image.fromarray(rgb).save(out/'observations'/f'rgb_{i:03d}.png');np.savez_compressed(out/'observations'/f'depth_{i:03d}.npz',depth=depth)
      x=i%4*320;y=i//4*210;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y));draw.text((x+4,y+184),f'{i} base {base} h+{height} yaw {yaw} v{valid:.2f}',fill='black')
  finally:sim.close()
  after={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files};assert before==after
  sheet.save(out/'input_contact.png');np.savez_compressed(out/'camera_poses.npz',poses=np.stack(used));save(out/'source_before.json',before);save(out/'source_after.json',after)
  save(out/'observations.json',dict(scene=sid,mesh=str(mesh),source=str(source),rows=rows,pose_provenance='Explicit synthetic camera-height offsets and local rotations at archived navigation-scene horizontal positions; genuine simulator RGB-D, not an archived policy rollout.'))
  print('ROOM_SCOUTED',sid,flush=True)
 save(RUN/'room_preview_complete.json',dict(completed=True))
if __name__=='__main__':
 try:main()
 except BaseException:
  save(RUN/'room_preview_failure.json',dict(traceback=traceback.format_exc()));raise
