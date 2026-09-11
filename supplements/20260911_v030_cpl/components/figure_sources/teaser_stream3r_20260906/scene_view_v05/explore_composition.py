"""Compare explicitly labelled section views and reference animation frames."""
from pathlib import Path
import importlib.util,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import render_views as v
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('dense',ROOT.parent/'dense_v03/build_dense.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)

def main():
 v.load();out=ROOT/'section_candidates';out.mkdir(exist_ok=True);records=[]
 sheet=Image.new('RGB',(1800,4*364),'white');draw=ImageDraw.Draw(sheet)
 for j,(ceiling,yaw,elev) in enumerate([(c,a,e) for c in [None,2.10] for a,e in [(0,10),(30,10),(45,20),(60,15),(45,35),(90,15)]]):
  keep=np.ones(len(v.POINTS),bool) if ceiling is None else v.POINTS[:,1]<=ceiling
  d.POINTS=v.POINTS[keep];d.RGB=v.COLORS[keep];d.ENDS=[int(keep.sum())]*46;d.HULLS={}
  im,rec=d.render(45,(600,336),yaw,elev,ss=2);im.save(out/f'candidate_{j:02d}.png')
  records.append(dict(candidate=j,section_y=ceiling,total_source_points=len(v.POINTS),visible_side_points=int(keep.sum()),**rec))
  x=j%3*600;y=j//3*364;sheet.paste(im,(x,y));draw.text((x+6,y+339),f'{j}: '+('Full cloud' if ceiling is None else 'Cutaway y <= 2.10 m')+f' / {yaw}, {elev}',fill='#253744',font=font)
  print('SECTION',j,flush=True)
 sheet.save(out/'contact.png');(out/'manifest.json').write_text(json.dumps(records,indent=2))
 ref=ROOT.parent/'reference_display';gif=Path('D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901/external/assets/teaser_dynamic.gif')
 with Image.open(gif) as g:
  indices=np.linspace(0,g.n_frames-1,8).astype(int);contact=Image.new('RGB',(1600,4*480),'white');draw=ImageDraw.Draw(contact)
  for k,i in enumerate(indices):
   g.seek(int(i));im=g.convert('RGB');x=k%2*800;y=k//2*480;contact.paste(im.resize((800,450)),(x,y));draw.text((x+8,y+453),f'Official reference / frame {i}',fill='#253744',font=font)
  contact.save(ROOT/'reference_motion_contact.png')
 print('DONE',flush=True)
if __name__=='__main__':main()
