"""Perspective render of unchanged real point predictions; ordinary z-buffer only."""
from pathlib import Path
import argparse,json,math,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(os.environ.get('NAV3R_ACTIVE_ASSET_ROOT',str(Path(__file__).resolve().parent)))
SOURCE=Path(os.environ.get('NAV3R_TEASER_SOURCE_ROOT',str(ROOT.parent)))
SELECTION=json.loads((ROOT/'selection.json').read_text())
DATA=ROOT/SELECTION['data_relative']
CALIBRATED=ROOT/'calibrated_data'
M=json.loads((DATA/'manifest.json').read_text());POSES=np.load(DATA/'camera_poses.npz')['poses']
BASE=POSES.copy()
POINTS=COLORS=ENDS=None

def load():
 global POINTS,COLORS,ENDS
 if POINTS is not None:return
 pp=[];cc=[];ee=[];total=0
 for row in M['rows']:
  with np.load(CALIBRATED/row['file']) as d:pp.append(d['points']);cc.append(d['colors']);total+=len(d['points']);ee.append(total)
 POINTS=np.concatenate(pp);COLORS=np.concatenate(cc);ENDS=ee
 print('POINTS',total,flush=True)

def rotate(R,yaw=0,pitch=0):
 a,e=np.deg2rad([yaw,pitch]);Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
 Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
 return R@Ry@Rx

def perspective(index,size,eye,R,hfov=62,ss=2,radius=.004,bg=(255,255,255),section=None):
 load();p=POINTS[:ENDS[index]];c=COLORS[:ENDS[index]];W,H=size;w,h=W*ss,H*ss
 q=(p-np.asarray(eye,np.float32))@np.asarray(R,np.float32);z=-q[:,2]
 f=(w/2)/math.tan(math.radians(hfov)/2)
 good=z>.08
 if section is not None:good&=p[:,1]<section
 ids=np.flatnonzero(good);q=q[ids];z=z[ids]
 px=np.rint(f*q[:,0]/z+w/2).astype(np.int32);py=np.rint(-f*q[:,1]/z+h/2).astype(np.int32)
 ok=(px>=0)&(px<w)&(py>=0)&(py<h);ids=ids[ok];px=px[ok];py=py[ok];z=z[ok]
 flat=py*w+px;depth=np.full(w*h,np.inf,np.float32);base=np.full((w*h,3),bg,np.uint8)
 np.minimum.at(depth,flat,z);nearest=z<=depth[flat];base[flat[nearest]]=c[ids[nearest]]
 depth=depth.reshape(h,w);base=base.reshape(h,w,3)
 rad=np.minimum(4*ss,np.maximum(.7*ss,f*radius/np.maximum(depth,.08)))
 rad[~np.isfinite(depth)]=0;rr=int(np.ceil(rad.max()))
 if os.environ.get('NAV3R_RASTER_FAST')=='1':
  from fast_splats import raster
  out,coverage=raster(depth,base,rad,rr,np.asarray(bg,np.uint8))
 else:
  outdepth=np.full((h,w),np.inf,np.float32);out=np.full((h,w,3),bg,np.uint8)
  for dy in range(-rr,rr+1):
   for dx in range(-rr,rr+1):
    if dx*dx+dy*dy>(4*ss)**2:continue
    sy=slice(max(0,-dy),min(h,h-dy));sx=slice(max(0,-dx),min(w,w-dx));ty=slice(max(0,dy),min(h,h+dy));tx=slice(max(0,dx),min(w,w+dx))
    src=depth[sy,sx];dst=outdepth[ty,tx];take=(src<dst)&(dx*dx+dy*dy<=rad[sy,sx]**2)
    dst[take]=src[take];out[ty,tx][take]=base[sy,sx][take]
  coverage=float(np.isfinite(outdepth).mean())
 im=Image.fromarray(out)
 if ss>1:im=im.resize(size,Image.Resampling.LANCZOS)
 rec=dict(index=index,input_points=len(p),points_inside_display_frustum=len(ids),display_eye=np.asarray(eye).tolist(),display_R=np.asarray(R).tolist(),hfov=hfov,size=size,
   point_radius_m=radius,pixel_radius_floor=.7,pixel_radius_cap=4,source_geometry_modified=True,known_sensor_intrinsics_corrected=True,predicted_depth_preserved=True,source_decimated=False,source_colors_modified=False,
   section_y_m=section,projected_surface_coverage=float(coverage))
 return im,rec

def explore():
 root=ROOT/'interior_candidates';root.mkdir(parents=True,exist_ok=True);sheet=Image.new('RGB',(1800,4*365),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
 records=[]
 candidates=[(i,hfov,pitch) for i in [0,2,5] for hfov,pitch in [(52,0),(68,0),(68,-12),(82,-6)]]
 for j,(i,hfov,pitch) in enumerate(candidates):
  eye=BASE[i,:3,3];R=rotate(BASE[i,:3,:3],0,pitch)
  im,rec=perspective(45,(600,338),eye,R,hfov,ss=2);im.save(root/f'candidate_{j:02d}.png');records.append(dict(candidate=j,base_pose=i,pitch=pitch,**rec))
  x=j%3*600;y=j//3*365;sheet.paste(im,(x,y));draw.text((x+8,y+340),f'{j}: pose {i+1}, HFOV {hfov}, pitch {pitch}',fill='#253744',font=font)
  print('CANDIDATE',j,rec['projected_surface_coverage'],flush=True)
 sheet.save(root/'contact.png');(root/'manifest.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['explore']);a=ap.parse_args();explore()
