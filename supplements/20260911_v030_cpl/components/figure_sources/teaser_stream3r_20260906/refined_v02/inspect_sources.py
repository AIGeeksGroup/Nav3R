from pathlib import Path
import importlib.util, json
from PIL import Image, ImageDraw
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old',ROOT.parent/'build_teaser.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
src=Path('D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901/external/assets/teaser_dynamic.gif')
gif=Image.open(src)
ids=np.linspace(0,gif.n_frames-1,6).astype(int)
sheet=Image.new('RGB',(1440,960),'white')
for j,i in enumerate(ids):
    gif.seek(int(i));im=gif.convert('RGB');im.thumbnail((720,310))
    sheet.paste(im,((j%2)*720,(j//2)*320))
sheet.save(ROOT/'reference_motion_contact.png')
sheet=Image.new('RGB',(1800,1050),'white');d=ImageDraw.Draw(sheet)
for j,(a,e) in enumerate([(a,e) for e in [5,18,30] for a in [35,50,65,80,95]]):
    im,rec=m.render_cloud(39,(360,320),a,e,cameras=False)
    sheet.paste(im,((j%5)*360,(j//5)*350));d.text(((j%5)*360+8,(j//5)*350+322),f'{a} / {e}',fill=m.INK,font=m.font(22))
sheet.save(ROOT/'camera_candidates.png')
p,c=m.load_cloud(39)
print(json.dumps({'reference_frames':gif.n_frames,'reference_size':gif.size,'bounds': [p.min(0).tolist(),p.max(0).tolist()],'point_count':len(p)}))
