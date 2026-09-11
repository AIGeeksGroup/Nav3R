from pathlib import Path
import json
from PIL import Image,ImageDraw
import build_v07 as b

def main():
    root=Path(__file__).resolve().parent/'corrected_view_candidates';root.mkdir(exist_ok=True)
    configs=[(.10,.05,.40,62),(.10,.05,.20,62),(.10,.05,0,64),(.15,0,.20,64),(0,0,0,64),(.10,0,.10,62)]
    sheet=Image.new('RGB',(1920,786),'white');draw=ImageDraw.Draw(sheet);records=[]
    for i,(right,up,forward,hfov) in enumerate(configs):
        eye=b.ORIGINAL_EYE+b.ORIGINAL_R[:,0]*right+b.ORIGINAL_R[:,1]*up-b.ORIGINAL_R[:,2]*forward
        rr=b.look_at(eye);im,rec=b.v.perspective(45,(640,360),eye,rr,hfov,ss=2);im.save(root/f'view_{i}.png')
        x=i%3*640;y=i//3*393;sheet.paste(im,(x,y));draw.text((x+8,y+365),f'{i}: R={right} U={up} F={forward} HFOV={hfov}',font=b.font(17),fill=b.INK)
        records.append(dict(candidate=i,**rec))
    sheet.save(root/'contact.png');(root/'manifest.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':main()
