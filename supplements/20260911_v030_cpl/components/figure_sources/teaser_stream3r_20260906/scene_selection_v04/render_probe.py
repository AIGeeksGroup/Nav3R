"""Repeat fixed poses to distinguish invalid archive cameras from transient rendering."""
from pathlib import Path
import json,sys
import numpy as np,habitat_sim,quaternion
from PIL import Image,ImageDraw
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
sid='cvZr5TUy5C5';archive=ROOT/'runtime/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train'/sid
meta=json.loads((archive/'provenance.json').read_text());names=sorted(set(meta['selected_frame_names']))
with np.load(archive/'zplusm_scene_input.npz') as d:poses=d['poses_c2w'][[meta['selected_frame_names'].index(n) for n in names]]
mesh=next((ROOT/'runtime/habitat/data/scene_datasets/hm3d/val').glob(f'*-{sid}/{sid}.basis.glb'))
cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False
sensors=[]
for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
 s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind;s.resolution=[360,640];s.position=[0.,0.,0.];s.hfov=42.;sensors.append(s)
agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors
sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));out=RUN/'probe';out.mkdir(exist_ok=False)
sheet=Image.new('RGB',(1280,840),'white');draw=ImageDraw.Draw(sheet);rows=[]
try:
 for j,idx in enumerate([0,8,30,0]):
  pose=poses[idx];state=habitat_sim.AgentState();state.position=pose[:3,3];state.rotation=quaternion.from_rotation_matrix(pose[:3,:3])
  sim.get_agent(0).set_state(state,reset_sensors=True)
  for repeat in range(4):
   obs=sim.get_sensor_observations();rgb=obs['rgb'][...,:3].copy();depth=obs['depth'].copy()
   sheet.paste(Image.fromarray(rgb).resize((320,180)),(repeat*320,j*210))
   draw.text((repeat*320+5,j*210+183),f'archive {idx+1}; repeat {repeat+1}',fill='black')
   rows.append(dict(archive=idx+1,repeat=repeat+1,position=pose[:3,3].tolist(),
       valid=float(((depth>=.5)&(depth<5)).mean()),black=float((rgb.max(2)<5).mean())))
finally:sim.close()
sheet.save(out/'repeated_pose_contact.png')
(out/'report.json').write_text(json.dumps(dict(rows=rows,habitat_version=habitat_sim.__version__),indent=2))
print(json.dumps(rows),flush=True)
