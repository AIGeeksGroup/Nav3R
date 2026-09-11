"""View-only quality scouting; all accepted calibrated model predictions retained."""
from pathlib import Path
import json,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import build_v09 as b
ROOT=Path(__file__).resolve().parent
def main():
 b.v.load();out=ROOT/'reconstruction_candidates';out.mkdir(exist_ok=True)
 font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
 sheet=Image.new('RGB',(1800,4*365),'white');draw=ImageDraw.Draw(sheet);rows=[]
 configs=[(yaw,pitch,up,forward,hfov) for yaw in [0,12,24] for pitch,up,forward,hfov in [(-5,0,0,68),(-5,.1,.1,68),(-5,.1,.1,60),(0,.1,-.1,68)]]
 for j,(yaw,pitch,up,forward,hfov) in enumerate(configs):
  R=b.v.rotate(b.v.POSES[0,:3,:3],yaw,pitch);eye=b.v.POSES[0,:3,3]+R[:,1]*up-R[:,2]*forward
  im,rec=b.v.perspective(b.LAST,(600,338),eye,R,hfov,ss=2);im.save(out/f'interior_{j:02d}.png');rows.append(dict(candidate=j,yaw=yaw,pitch=pitch,up=up,forward=forward,**rec))
  x=j%3*600;y=j//3*365;sheet.paste(im,(x,y));draw.text((x+5,y+340),f'{j}: yaw {yaw}, fov {hfov}, up {up}, fwd {forward}',font=font,fill='#253744')
  print('INTERIOR',j,rec['projected_surface_coverage'],flush=True)
 sheet.save(out/'interior_contact.png');(out/'interior_manifest.json').write_text(json.dumps(rows,indent=2))
 sheet=Image.new('RGB',(1800,2*465),'white');draw=ImageDraw.Draw(sheet);rows=[]
 for j,(yaw,elev) in enumerate([(0,15),(20,15),(40,15),(-20,15),(20,30),(0,0)]):
  im,rec=b.ortho(b.LAST,(600,430),yaw,elev);im.save(out/f'global_{j:02d}.png');rows.append(rec);x=j%3*600;y=j//3*465;sheet.paste(im,(x,y));draw.text((x+5,y+432),f'{j}: yaw {yaw}, elevation {elev}',font=font,fill='#253744');print('GLOBAL',j,flush=True)
 sheet.save(out/'global_contact.png');(out/'global_manifest.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
