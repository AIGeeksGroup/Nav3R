"""Inspect real multi-view depth residuals from alternative display cameras only."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import build_v09 as b
ROOT=Path(__file__).resolve().parent
def main():
 b.v.load();out=ROOT/'alignment_view_candidates';out.mkdir(exist_ok=False);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21);rows=[]
 configs=[(base,forward,hfov) for base,forward in [(0,.35),(0,.65),(15,0),(30,0)] for hfov in [68,78,88]]
 sheet=Image.new('RGB',(2400,4*480),'white');draw=ImageDraw.Draw(sheet)
 for j,(base,forward,hfov) in enumerate(configs):
  rr=b.v.rotate(b.v.POSES[base,:3,:3],8,-3);eye=b.v.POSES[base,:3,3]-rr[:,2]*forward
  im,rec=b.v.perspective(b.LAST,(800,450),eye,rr,hfov,ss=2);im.save(out/f'candidate_{j:02d}.png');rows.append(dict(candidate=j,base=base,forward=forward,**rec));x=j%3*800;y=j//3*480;sheet.paste(im,(x,y));draw.text((x+8,y+454),f'{j}: base {base} fwd {forward} hfov {hfov}',fill='#253744',font=font);print('VIEW',j,rec['projected_surface_coverage'],flush=True)
 sheet.save(out/'contact.png');(out/'manifest.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
