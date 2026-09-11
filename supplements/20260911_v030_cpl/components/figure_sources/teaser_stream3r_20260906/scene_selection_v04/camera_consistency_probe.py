"""Check exact replay of six saved valid cameras before using additional views."""
from pathlib import Path
import json
import numpy as np,habitat_sim,quaternion
from PIL import Image,ImageDraw
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
source=RUN/'candidates/cvZr5TUy5C5';poses=np.load(source/'camera_poses.npz')['poses']
mesh=ROOT/'runtime/habitat/data/scene_datasets/hm3d/val/00891-cvZr5TUy5C5/cvZr5TUy5C5.basis.glb'
cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False
sensors=[]
for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
 s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind;s.resolution=[360,640];s.position=[0.,0.,0.];s.hfov=42.;sensors.append(s)
agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors
sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));out=RUN/'camera_probe';out.mkdir(exist_ok=False)
sheet=Image.new('RGB',(1280,630),'white');draw=ImageDraw.Draw(sheet);rows=[]
try:
 for i,pose in enumerate(poses):
  for method in [0,1]:
   p=pose.copy()
   if method:p[:3,:3]=pose[:3,:3]@np.eye(3)@np.eye(3)
   state=habitat_sim.AgentState();state.position=p[:3,3];state.rotation=quaternion.from_rotation_matrix(p[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
   sim.get_sensor_observations();sim.get_sensor_observations();obs=sim.get_sensor_observations()
   rgb=obs['rgb'][...,:3].copy();dep=obs['depth'].copy();actual=sim.get_agent(0).get_state().sensor_states['rgb']
   original=np.asarray(Image.open(source/'observations'/f'rgb_{i:03d}.png'))
   rec=dict(i=i,method=method,valid=float(((dep>=.5)&(dep<5)).mean()),black=float((rgb.max(2)<5).mean()),
     rgb_difference=float(np.abs(rgb.astype(float)-original.astype(float)).mean()),requested_position=p[:3,3].tolist(),
     actual_sensor_position=actual.position.tolist(),actual_rotation=quaternion.as_rotation_matrix(actual.rotation).tolist(),
     expected_rotation=p[:3,:3].tolist())
   rows.append(rec);j=i*2+method;x=(j%4)*320;y=(j//4)*210;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y));draw.text((x+5,y+185),f'Camera {i+1}, method {method}, diff {rec["rgb_difference"]:.2f}',fill='black')
finally:sim.close()
sheet.save(out/'contact.png');(out/'report.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
