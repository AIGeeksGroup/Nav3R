"""Presentation-only candidates for a blur already present in simulator RGB."""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT.parent
sys.path.insert(0,str(SOURCE/'scene_alignment_v07'))
import build_v07 as b

def main():
    out=ROOT/'candidates';out.mkdir(exist_ok=True);b.v.load()
    configs=[(.1,.05,.4,62),(-.15,.05,.4,62),(-.3,.05,.4,62),(-.45,.05,.4,62),
             (-.3,.05,.6,62),(-.45,.05,.6,62),(-.6,.05,.6,62),(-.3,-.15,.4,62),
             (-.45,-.15,.4,62),(-.3,-.25,.6,62),(-.6,0,.8,62),(-.45,.1,.8,62)]
    contact=Image.new('RGB',(1920,1572),'white');draw=ImageDraw.Draw(contact);rows=[]
    for i,(right,up,forward,hfov) in enumerate(configs):
        eye=b.ORIGINAL_EYE+b.ORIGINAL_R[:,0]*right+b.ORIGINAL_R[:,1]*up-b.ORIGINAL_R[:,2]*forward
        rr=b.look_at(eye);clearance=float(np.linalg.norm(b.v.POINTS-eye,axis=1).min())
        im,rec=b.v.perspective(45,(640,360),eye,rr,hfov,ss=2);im.save(out/f'view_{i:02d}.png')
        x=i%3*640;y=i//3*393;contact.paste(im,(x,y));draw.text((x+8,y+365),f'{i}: R{right} U{up} F{forward} / near {clearance:.2f}m',font=b.font(17),fill=b.INK)
        rows.append(dict(candidate=i,right_m=right,up_m=up,forward_m=forward,nearest_predicted_point_m=clearance,**rec))
        print('CANDIDATE',i,'CLEARANCE',clearance,flush=True)
    contact.save(out/'contact.png');(out/'manifest.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
