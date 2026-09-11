"""Camera-only refinement of v05; the data and renderer remain unchanged."""
from pathlib import Path
import argparse, hashlib, json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('NAV3R_TEASER_SOURCE_ROOT',str(ROOT.parent)))
sys.path.insert(0,str(SOURCE/'scene_view_v05'))
os.environ['NAV3R_RASTER_FAST']='1'
import build_v05 as b
v=b.v
b.ROOT=ROOT
ORIGINAL_EYE=v.BASE[0,:3,3].copy()
ORIGINAL_R=v.rotate(v.BASE[0,:3,:3],0,-7)
TARGET=ORIGINAL_EYE-ORIGINAL_R[:,2]*2.5

def look_at(eye,target=TARGET):
    forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,ORIGINAL_R[:,1]);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    return np.stack([right,up,-forward],axis=1)

def shifted(right=0,up=0,forward=0):
    return ORIGINAL_EYE+ORIGINAL_R[:,0]*right+ORIGINAL_R[:,1]*up-ORIGINAL_R[:,2]*forward

def configure(right=.10,up=.05,forward=.40,hfov=62):
    b.EYE=shifted(right,up,forward);b.R=look_at(b.EYE);b.HFOV=hfov
    b.camera_at=camera_at

def camera_at(t):
    # One-sided arc stays away from the old left foreground. Closed, zero end velocity.
    envelope=math.sin(math.pi*t)**2
    eye=b.EYE+b.R[:,0]*(.025*envelope)-b.R[:,2]*(.035*envelope)+b.R[:,1]*(.008*math.sin(2*math.pi*t)*envelope)
    return eye,look_at(eye)

def explore(refine=False):
    v.load();work=ROOT/('camera_refinement' if refine else 'camera_candidates');work.mkdir(exist_ok=True)
    configs=[(0,0,0,64),(.15,0,0,64),(.30,0,0,64),(.45,0,0,64),
             (.15,.12,.10,64),(.30,.12,.10,64),(.45,.12,.10,64),(.30,.25,.10,64),
             (.45,.25,.10,64),(.30,.12,.25,64),(.45,.12,.25,64),(.30,.25,.25,64)]
    if refine:
        configs=[(.15,0,0,58),(.15,.12,.10,58),(.22,.06,.08,60),(.22,.06,.08,58),
                 (.15,0,.20,60),(.15,.05,.35,60),(.22,0,.20,60),(.22,-.08,.10,60),
                 (.10,.05,.40,62),(.15,-.08,.20,60),(.20,-.12,0,60),(.20,0,0,60)]
    sheet=Image.new('RGB',(1920,4*394),'white');draw=ImageDraw.Draw(sheet);records=[]
    for j,(right,up,forward,hfov) in enumerate(configs):
        eye=shifted(right,up,forward);rr=look_at(eye)
        im,rec=v.perspective(45,(640,360),eye,rr,hfov,ss=2)
        im.save(work/f'candidate_{j:02d}.png')
        nearest=float(np.sqrt(np.min(np.sum((v.POINTS-eye)**2,axis=1))))
        records.append(dict(candidate=j,right_m=right,up_m=up,forward_m=forward,nearest_predicted_point_m=nearest,**rec))
        x=j%3*640;y=j//3*394;sheet.paste(im,(x,y))
        draw.text((x+8,y+365),f'{j}: R {right:.2f} U {up:.2f} F {forward:.2f} / {hfov}deg',font=b.font(18),fill=b.INK)
        print('CANDIDATE',j,'coverage',rec['projected_surface_coverage'],'clearance',nearest,flush=True)
    sheet.save(work/'contact.png');(work/'manifest.json').write_text(json.dumps(records,indent=2))

def snapshot():
    records={}
    for folder in ['deliverables','refined_v02/deliverables','dense_v03/deliverables','scene_selection_v04/office_teaser/deliverables','scene_view_v05/deliverables']:
        for p in (SOURCE/folder).glob('*'):
            if p.is_file():records[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    (ROOT/'previous_deliverables_before.json').write_text(json.dumps(records,indent=2))

def motion_check():
    v.load();work=ROOT/'motion_camera_check';work.mkdir(exist_ok=True)
    sheet=Image.new('RGB',(1920,4*390),'white');draw=ImageDraw.Draw(sheet);records=[]
    for j,t in enumerate(np.linspace(0,1,12)):
        eye,rr=camera_at(t);im,rec=v.perspective(45,(640,360),eye,rr,b.HFOV,ss=2)
        im.save(work/f'view_{j:02d}.png');records.append(dict(t=float(t),**rec))
        x=j%3*640;y=j//3*390;sheet.paste(im,(x,y));draw.text((x+10,y+365),f'Motion t = {t:.3f}',fill=b.INK,font=b.font(18))
    sheet.save(work/'contact.png');(work/'manifest.json').write_text(json.dumps(records,indent=2))

def static(n):
    if n==1:configure(.15,0,0,64)
    elif n==2:configure(.15,.12,.10,58)
    else:configure()
    b.static(n)

configure()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['explore','refine','snapshot','static','animate','poster','motion-check']);ap.add_argument('--round',type=int,default=1)
    a=ap.parse_args()
    if a.action=='explore':explore()
    elif a.action=='refine':explore(True)
    elif a.action=='snapshot':snapshot()
    elif a.action=='static':static(a.round)
    elif a.action=='motion-check':motion_check()
    elif a.action=='animate':b.animate()
    else:
        v.load();im,rec=b.compose(45);im.save(ROOT/'poster.png');(ROOT/'poster_camera.json').write_text(json.dumps(rec,indent=2))
