"""stream3r: teaser comparison run, derived from the paper-figure inference script (see prepare_remote.py)."""
from pathlib import Path
import ast,hashlib,importlib.util,json,math,os,sys,time,traceback
from typing import Any
import cv2,numpy as np,torch
from PIL import Image
ROOT=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
RUN=Path(__file__).resolve().parent
REF_DENSE=ROOT/'runtime/publication/reconstruction_native_intrinsics_20260916_002/dense'
DATA=ROOT/'runtime/publication/teaser_scene_reselect_20260907_009/candidates/WhNyDTnd9g5_scan'
PREV=ROOT/'runtime/publication/teaser_stream3r_20260906_002'
WEIGHTS=ROOT/'runtime/public_models/stream3r/model.safetensors'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2))
def main():
 os.chdir(ROOT/'code');sys.path.insert(0,str(ROOT/'code'))
 from nav3r.visualization.utils import get_stream3r_model,predictions_to_export_dict
 spec=importlib.util.spec_from_file_location('pinned_session',PREV/'stream_session_snapshot.py')
 sm=importlib.util.module_from_spec(spec);spec.loader.exec_module(sm)
 model,msg,prefix=get_stream3r_model(str(WEIGHTS),3,torch.device('cuda:0'),strict=True)
 assert not msg.missing_keys and not msg.unexpected_keys
 class Provider:
  def __init__(self):self.session=sm.StreamSession(model,mode='window')
  def reconstruct(self,images_rgb,**kwargs):
   im=cv2.resize(images_rgb[-1],(518,392),interpolation=cv2.INTER_LINEAR)
   x=torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float().to('cuda')/255
   with torch.inference_mode():
    self.session.forward_stream(x[None,None]);p=self.session.get_last_prediction();self.session.retain_last_prediction()
    ex=predictions_to_export_dict(predictions=p,image_hw=(392,518))
    cam=ex['world_points_from_depth'][-1]@ex['extrinsic'][-1,:,:3].T+ex['extrinsic'][-1,:,3]
   self.camera=np.asarray(cam,np.float32)
   return dict(current_points_camera=self.camera,current_confidence=np.asarray(ex['world_points_conf'][-1],np.float32),runtime=dict(model='STream3R',network_input='RGB only',stream_mode='window'))
 provider=Provider()
 tree=ast.parse((PREV/'worker_snapshot.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CumulativeZPlusM')
 ns=dict(np=np,cv2=cv2,math=math,Any=Any);exec(compile(ast.Module(body=[cls],type_ignores=[]),'original_worker_snapshot','exec'),ns)
 nav=ns['CumulativeZPlusM'](provider=provider,maximum_points=131072,voxel_m=.02,minimum_scale_matches=128,maximum_median_depth_error_m=.1,maximum_p90_depth_error_m=.2)
 # Capture all accepted samples before navigation compression. The RGB-only provider never reads accumulated geometry.
 capture={}
 def merge(points,colors,confidence):capture.update(points=points.copy(),colors=colors.copy(),confidence=confidence.copy())
 nav._merge=merge
 sources=[WEIGHTS,PREV/'worker_snapshot.py',PREV/'stream_session_snapshot.py',DATA/'camera_poses.npz',DATA/'manifest.json']+sorted((DATA/'observations').iterdir())
 before={str(p):sha(p) for p in sources};save(RUN/'source_before.json',before)
 poses=np.load(DATA/'camera_poses.npz')['poses'];(RUN/'dense').mkdir();rows=[];total=0
 torch.manual_seed(20260906);np.random.seed(20260906)
 W,H=518,392;f0=320/math.tan(math.radians(42)/2);fx=f0*W/640;fy=f0*H/360;cx=(W-1)/2;cy=(H-1)/2
 yy,xx=np.indices((H,W));rays=np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones((H,W))],axis=-1)
 for i,pose in enumerate(poses):
  started=time.time();capture.clear();snap=provider.session.snapshot_state()
  rgb=np.asarray(Image.open(DATA/'observations'/f'rgb_{i:03d}.png'))
  depth=np.load(DATA/'observations'/f'depth_{i:03d}.npz')['depth'];depth=np.where((depth>=.5)&(depth<5),depth,0).astype(np.float32)
  try:
   runtime=nav.update(rgb[None],depth,pose,poses[i:i+1],depth[None]);accepted=True;err=None
  except ValueError as e:
   runtime=nav.last_attempt_runtime.copy();accepted=False;err=str(e);provider.session.restore_state(snap)
  dz=0
  if not accepted:
   capture=dict(points=np.empty((0,3),np.float32),colors=np.empty((0,3),np.uint8),confidence=np.empty(0,np.float32))
  path=RUN/'dense'/f'view_{i:03d}.npz';np.savez_compressed(path,**capture);total+=len(capture['points'])
  rows.append(dict(index=i,accepted=accepted,error=err,runtime=runtime,file=str(path.relative_to(RUN)),dense_new_points=len(capture['points']),dense_cumulative_points=total,sha256=sha(path),maximum_reprojection_depth_change_m=dz))
  print('FRAME',i+1,'accepted',accepted,'points',total,'seconds',round(time.time()-started,2),err,flush=True)
  save(RUN/'progress.json',dict(completed_views=i+1,accepted=sum(r['accepted'] for r in rows),points=total))
 after={str(p):sha(p) for p in sources};assert before==after;save(RUN/'source_after.json',after)
 manifest=dict(model='STream3R original RGB baseline',weights=str(WEIGHTS),weights_sha256=before[str(WEIGHTS)],strict_checkpoint_load=True,network_input='RGB only',scene='WhNyDTnd9g5',observations=45,stream_mode='window',cache='anchor + 5 recent accepted views',calibration='Same original robust affine RGB-D metric calibration; no sensor-depth replacement',gate=dict(median_m=.1,p90_m=.2,rollback_on_rejection=True),export='Native predicted-intrinsics rays; RGB-D affine calibration and measured world poses; before navigation compression',known_intrinsics_reprojection=False,no_completion=True,no_point_decimation=True,rows=rows,accepted_updates=sum(r['accepted'] for r in rows),total_points=total)
 save(RUN/'manifest.json',manifest)

 ref=Path(REF_DENSE);eq=[]
 for r in rows:
  with np.load(RUN/r['file']) as a,np.load(ref/Path(r['file']).name) as b:
   eq.append(dict(index=r['index'],points_equal=bool(np.array_equal(a['points'],b['points'])),colors_equal=bool(np.array_equal(a['colors'],b['colors'])),new_points=int(len(a['points'])),reference_points=int(len(b['points']))))
 save(RUN/'paper_consistency.json',dict(reference=str(ref),rows=eq,all_points_equal=all(e['points_equal'] for e in eq),all_colors_equal=all(e['colors_equal'] for e in eq)))
 save(RUN/'completion.json',dict(completed=True,accepted=manifest['accepted_updates'],total_points=total))
if __name__=='__main__':
 try:main()
 except BaseException:
  save(RUN/'failure.json',dict(traceback=traceback.format_exc()));raise
