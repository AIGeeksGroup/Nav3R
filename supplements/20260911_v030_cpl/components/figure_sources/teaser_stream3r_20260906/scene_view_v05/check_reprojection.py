"""Read-only source-array diagnostic: own-view geometry render versus input RGB."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import render_views as v
ROOT=Path(__file__).resolve().parent
def main():
 out=ROOT/'reprojection';out.mkdir(exist_ok=True);sheet=Image.new('RGB',(1280,3*392),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20);records=[]
 for j,i in enumerate([0,11,23]):
  with np.load(v.DATA/v.M['rows'][i]['file']) as z:v.POINTS=z['points'].copy();v.COLORS=z['colors'].copy()
  v.ENDS=[len(v.POINTS)]*46;pose=v.POSES[i]
  render,rec=v.perspective(i,(640,360),pose[:3,3],pose[:3,:3],42,ss=2)
  original=Image.open(v.DATA/'observations'/f'rgb_{i:03d}.png').convert('RGB');original.save(out/f'input_{i+1}.png');render.save(out/f'own_view_{i+1}.png')
  y=j*392;sheet.paste(original,(0,y));sheet.paste(render,(640,y));draw.text((8,y+365),f'View {i+1}: original simulator RGB',font=font,fill='#253744');draw.text((648,y+365),'Accepted update rendered at its source camera',font=font,fill='#253744')
  records.append(rec)
 sheet.save(out/'contact.png');(out/'manifest.json').write_text(json.dumps(records,indent=2))
 print('REPROJECTION_DONE')
if __name__=='__main__':main()
