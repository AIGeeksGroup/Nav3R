"""Read-only-source simulator scouting; no model-output selection and no benchmark."""
from pathlib import Path
import hashlib,json,traceback
import numpy as np,habitat_sim,quaternion
from PIL import Image,ImageDraw
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 summaries=[]
 for group in ['reconstructed_hm3d_multiwindow_131072_canonicalref_17train','reconstructed_hm3d_geometry_path_16unseen']:
  for archive in sorted((ROOT/'runtime/ptv3'/group/'scans_train').iterdir()):
   sid=archive.name;meshes=list((ROOT/'runtime/habitat/data/scene_datasets/hm3d').glob(f'*/*-{sid}/{sid}.basis.glb'))
   if not meshes:print('NO_MESH',sid,flush=True);continue
   out=RUN/'previews'/sid;out.mkdir(parents=True,exist_ok=False);(out/'observations').mkdir()
   mesh=meshes[0];meta=json.loads((archive/'provenance.json').read_text());src=np.load(archive/'zplusm_scene_input.npz')
   print('ARCHIVE',sid,src.files,list(meta)[:15],flush=True)
   poses=src['poses_c2w'];rawnames=meta.get('selected_frame_names',[f'{i:05d}' for i in range(len(poses))])
   names=sorted(set(rawnames));poses=poses[[rawnames.index(n) for n in names]]
   inds=np.unique(np.linspace(0,len(names)-1,min(12,len(names))).astype(int))
   watched=[mesh,archive/'provenance.json',archive/'zplusm_scene_input.npz']
   before={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in watched}
   cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=0;cfg.enable_physics=False
   sensors=[]
   for uuid,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
    s=habitat_sim.CameraSensorSpec();s.uuid=uuid;s.sensor_type=kind;s.resolution=[360,640];s.position=[0.,0.,0.];s.hfov=42.;sensors.append(s)
   agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=sensors
   sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent]));rows=[];used=[]
   sheet=Image.new('RGB',(1280,210*((len(inds)+3)//4)),'white');draw=ImageDraw.Draw(sheet)
   try:
    for j,i in enumerate(inds):
     pose=poses[i];state=habitat_sim.AgentState();state.position=pose[:3,3].copy();state.rotation=quaternion.from_rotation_matrix(pose[:3,:3]);sim.get_agent(0).set_state(state,reset_sensors=True)
     sim.get_sensor_observations();obs=sim.get_sensor_observations();rgb=obs['rgb'][...,:3].copy();depth=obs['depth'].copy()
     again=sim.get_sensor_observations();assert np.array_equal(rgb,again['rgb'][...,:3]) and np.allclose(depth,again['depth'])
     valid=float(((depth>=.5)&(depth<5)).mean());black=float((rgb.max(2)<5).mean())
     Image.fromarray(rgb).save(out/'observations'/f'rgb_{j:03d}.png');used.append(pose)
     rows.append(dict(index=j,archive_index=int(i),source_frame_name=names[i],valid_depth_fraction=valid,black_fraction=black))
     x=j%4*320;y=j//4*210;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y));draw.text((x+5,y+184),f'{sid} #{i+1} valid {valid:.2f}',fill='black')
   finally:sim.close()
   after={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in watched};assert before==after
   sheet.save(out/'input_contact.png');np.savez_compressed(out/'camera_poses.npz',poses=np.stack(used))
   save(out/'source_before.json',before);save(out/'source_after.json',after)
   save(out/'observations.json',dict(scene=sid,archive=str(archive),mesh=str(mesh),unique_frames=len(names),rows=rows,not_a_navigation_rollout=True))
   summaries.append(dict(scene=sid,views=len(rows),valid_views=sum(r['valid_depth_fraction']>=.6 and r['black_fraction']<=.1 for r in rows)))
   print('SCOUTED',summaries[-1],flush=True)
 save(RUN/'preview_complete.json',summaries)
if __name__=='__main__':
 try:main()
 except BaseException:
  save(RUN/'preview_failure.json',dict(traceback=traceback.format_exc()));raise
