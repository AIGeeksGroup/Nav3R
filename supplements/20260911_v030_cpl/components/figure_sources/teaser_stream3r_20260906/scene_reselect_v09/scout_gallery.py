from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
scenes=sorted((ROOT/'data/previews').iterdir())
for page in range((len(scenes)+5)//6):
 sheet=Image.new('RGB',(1920,1260),'white');d=ImageDraw.Draw(sheet)
 for k,p in enumerate(scenes[page*6:(page+1)*6]):
  if not (p/'observations.json').exists():continue
  meta=json.loads((p/'observations.json').read_text());rows=meta['rows']
  x=k%2*960;y=k//2*420;d.text((x+8,y+8),p.name,fill='#253744',font=font)
  chosen=sorted(rows,key=lambda r:r['valid_depth_fraction']-r['black_fraction'],reverse=True)[:6]
  chosen=sorted(chosen,key=lambda r:r['index'])
  for j,r in enumerate(chosen):
   f=p/'observations'/f"rgb_{r['index']:03d}.png"
   if not f.exists():continue
   im=Image.open(f).resize((320,180));xx=x+j%3*320;yy=y+38+j//3*190
   sheet.paste(im,(xx,yy));d.text((xx+4,yy+3),str(r['index'])+' / #'+str(r['archive_index']+1),fill='#ffffff',stroke_fill='#253744',stroke_width=1,font=font)
 sheet.save(ROOT/f'scout_gallery_{page:02d}.jpg',quality=95)
print('scenes',len(scenes))
