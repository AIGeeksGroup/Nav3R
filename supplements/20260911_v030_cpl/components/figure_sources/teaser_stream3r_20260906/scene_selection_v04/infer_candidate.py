"""Same ZPlusM weights and gates; output-only capture before nav compression."""
from pathlib import Path
import argparse,ast,hashlib,importlib.util,json,math,os,sys,traceback
import numpy as np,cv2,torch
from PIL import Image,ImageDraw
from typing import Any
RUN=Path(__file__).resolve().parent
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
PREVIOUS=ROOT/'runtime/publication/teaser_stream3r_20260906_002';CODE=ROOT/'code'
WEIGHTS=ROOT/'runtime/zplusm/checkpoints/model.safetensors'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2)
def preview(points,colors,out):
 # All points are projected. The z-buffer resolves ordinary visibility only.
 sheet=Image.new('RGB',(1600,1000),'white');draw=ImageDraw.Draw(sheet);records=[]
 for j,a in enumerate(range(0,360,45)):
  angle,elev=np.deg2rad([a,20]);right=np.array([np.cos(angle),0,-np.sin(angle)])
  outward=np.array([np.sin(angle)*np.cos(elev),np.sin(elev),np.cos(angle)*np.cos(elev)])
  basis=np.stack([right,np.cross(right,outward),-outward]).astype(np.float32)
  q=points@basis.T;lo=q.min(0);hi=q.max(0);mid=(lo+hi)/2
  scale=min(780/(hi[0]-lo[0]),880/(hi[1]-lo[1]));xy=np.rint((q[:,:2]-mid[:2])*scale+[400,460]).astype(np.int32)
  w,h=800,920;f=xy[:,1]*w+xy[:,0];z=q[:,2]
  assert ((xy>=2)&(xy<np.array([w,h])-2)).all()
  depth=np.full(h*w,np.inf,np.float32);rgb=np.full((h*w,3),255,np.uint8)
  np.minimum.at(depth,f,z);visible=z<=depth[f];rgb[f[visible]]=colors[visible]
  dep=depth.reshape(h,w);col=rgb.reshape(h,w,3);od=np.full_like(dep,np.inf);oc=np.full_like(col,255)
  for dx,dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:
   sy=slice(max(0,-dy),min(h,h-dy));sx=slice(max(0,-dx),min(w,w-dx));ty=slice(max(0,dy),min(h,h+dy));tx=slice(max(0,dx),min(w,w+dx))
   take=dep[sy,sx]<od[ty,tx];od[ty,tx][take]=dep[sy,sx][take];oc[ty,tx][take]=col[sy,sx][take]
  im=Image.fromarray(oc).resize((400,460),Image.Resampling.LANCZOS)
  x=(j%4)*400;y=(j//4)*500;sheet.paste(im,(x,y));draw.text((x+10,y+470),f'yaw {a}; elevation 20',fill='black')
  records.append(dict(yaw=a,elevation=20,input_points=len(points),all_points_in_view=True))
 sheet.save(out/'reconstruction_angles.png');save(out/'preview_render_manifest.json',records)
def main(sid):
 out=RUN/'candidates'/sid;assert (out/'observations.json').exists()
 files=[WEIGHTS]+[PREVIOUS/n for n in ['worker_snapshot.py','zplusm_geometry_snapshot.py','stream_session_snapshot.py']]
 files += [out/'camera_poses.npz',out/'observations.json']+sorted((out/'observations').iterdir())
 before={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files}
 assert before[str(WEIGHTS)]['sha256']=='68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
 save(out/'inference_source_before.json',before)
 os.chdir(CODE);sys.path.insert(0,str(CODE))
 for name,filename in [('nav3r.stream_session','stream_session_snapshot.py'),('teaser_provider','zplusm_geometry_snapshot.py')]:
  spec=importlib.util.spec_from_file_location(name,PREVIOUS/filename);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 tree=ast.parse((PREVIOUS/'worker_snapshot.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CumulativeZPlusM')
 ns={'np':np,'cv2':cv2,'math':math,'Any':Any};exec(compile(ast.Module(body=[cls],type_ignores=[]),str(PREVIOUS/'worker_snapshot.py'),'exec'),ns)
 provider=sys.modules['teaser_provider'].ZPlusMGeometryProvider(weights_path=WEIGHTS,
  mvsplat_checkpoint=ROOT/'runtime/mvsplat/checkpoints/re10k.ckpt',mvsplat_encoder_config=CODE/'mvsplat/config/model/encoder/costvolume_re10k.yaml',
  device='cuda:0',stream_mode='window',sensor_hfov_deg=42.)
 assert not provider.load_message.missing_keys and not provider.load_message.unexpected_keys
 nav=ns['CumulativeZPlusM'](provider=provider,maximum_points=131072,voxel_m=.02,minimum_scale_matches=128,
  maximum_median_depth_error_m=.1,maximum_p90_depth_error_m=.2)
 original_merge=nav._merge;captured={}
 def observe(points,colors,confidence):
  captured.update(points=points.copy(),colors=colors.copy(),confidence=confidence.copy());return original_merge(points,colors,confidence)
 nav._merge=observe
 poses=np.load(out/'camera_poses.npz')['poses'];dense=out/'dense';dense.mkdir(exist_ok=False)
 torch.manual_seed(20260906);np.random.seed(20260906);rows=[];total=0;chunks=[];rgb_chunks=[]
 for i,pose in enumerate(poses):
  captured.clear();rgb=np.asarray(Image.open(out/'observations'/f'rgb_{i:03d}.png'))
  depth=np.load(out/'observations'/f'depth_{i:03d}.npz')['depth'];depth=np.where((depth>=.5)&(depth<5),depth,0).astype(np.float32)
  snapshot=provider.snapshot_stream_state()
  try:runtime=nav.update(rgb[None],depth,pose,poses[i:i+1],depth[None]);accepted=True;error=None
  except ValueError as exc:runtime=dict(nav.last_attempt_runtime);accepted=False;error=str(exc);provider.restore_stream_state(snapshot)
  if accepted:
   assert set(captured)=={'points','colors','confidence'} and len(captured['points'])==runtime['window_points']
  else:captured=dict(points=np.empty((0,3),np.float32),colors=np.empty((0,3),np.uint8),confidence=np.empty(0,np.float32))
  np.savez_compressed(dense/f'view_{i:03d}.npz',**captured);total+=len(captured['points'])
  chunks.append(captured['points']);rgb_chunks.append(captured['colors'])
  rows.append(dict(index=i,accepted=accepted,error=error,dense_new_points=len(captured['points']),dense_cumulative_points=total,
   navigation_points=len(nav.points),runtime=runtime,file=f'dense/view_{i:03d}.npz',sha256=sha(dense/f'view_{i:03d}.npz')))
  print('FRAME',sid,i+1,len(poses),'accepted',accepted,'dense',total,flush=True)
 p=np.concatenate(chunks);c=np.concatenate(rgb_chunks);assert len(p)>0
 preview(p,c,out)
 after={str(p):dict(sha256=sha(p),mtime_ns=p.stat().st_mtime_ns) for p in files};assert before==after
 save(out/'inference_source_after.json',after)
 source_meta=json.loads((out/'observations.json').read_text())
 save(out/'manifest.json',dict(model='ZPlusM / CC-STream3R',scene=source_meta['scene'],sequence=sid,weights_sha256=sha(WEIGHTS),observations=len(poses),
  display_source='Accepted metric-calibrated predictions before navigation voxelization and point cap',display_voxel_downsample=False,
  display_point_count_cap=None,nav_map_algorithm_unchanged=True,navigation_admission_unchanged=True,
  source_files_unchanged=True,no_ground_truth_cloud_substitution=True,mvsplat_used=False,
  camera_source=source_meta.get('pose_provenance','Selected existing simulator camera archive poses'),
  qualitative_selection_not_benchmark=True,rows=rows))
 save(out/'completion.json',dict(completed=True,observations=len(poses),accepted=sum(r['accepted'] for r in rows),dense_points=total))
 print('COMPLETE',sid,len(poses),total,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True,choices=['cvZr5TUy5C5','p53SfW6mjZe','cvZr5TUy5C5_scan','cvZr5TUy5C5_scan2']);args=ap.parse_args()
 try:main(args.scene)
 except BaseException:
  save(RUN/('infer_'+args.scene+'_failure.json'),dict(traceback=traceback.format_exc()));raise
