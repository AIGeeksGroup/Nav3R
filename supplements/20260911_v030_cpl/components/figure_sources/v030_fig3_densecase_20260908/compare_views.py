from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'view_selection';OUT.mkdir(exist_ok=True)
rows=json.loads((HERE/'shortlist.json').read_text());font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
for idx in [12,15,17]:
    row=next(x for x in rows if x['shortlist_index']==idx)
    d=np.load(HERE/'source'/row['case']/row['snapshot']);xyz=d['points'];rgb=d['colors'];center=np.asarray(row['candidate_world'])
    sel=np.linalg.norm(xyz-center,axis=1)<=3;xyz=xyz[sel];rgb=rgb[sel]
    sheet=Image.new('RGB',(1600,1280),'white');draw=ImageDraw.Draw(sheet)
    for j,(yaw,pitch) in enumerate((a,b) for b in [25,45] for a in [0,45,90,135,180,225,270,315]):
        a,b=np.deg2rad([yaw,pitch]);right=np.array([np.cos(a),0,-np.sin(a)]);up=np.array([np.sin(a)*np.sin(b),np.cos(b),np.cos(a)*np.sin(b)])
        basis=np.stack([right,up,np.cross(right,up)],axis=1);q=(xyz-center)@basis;order=np.argsort(q[:,2])
        fig=plt.figure(figsize=(4,3.2),dpi=160);ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();ax.set_xlim(-3.75,3.75);ax.set_ylim(-3,3)
        ax.scatter(q[order,0],q[order,1],c=rgb[order]/255,s=.9,linewidths=0)
        th=np.linspace(0,2*np.pi,181)
        for rad,col in [(3,'#7574AF'),(1.5,'#5B8241'),(.5,'#A3663D')]:
            qs=np.stack([rad*np.cos(th),np.zeros_like(th),rad*np.sin(th)],axis=1)@basis
            ax.plot(qs[:,0],qs[:,1],color=col,lw=.8)
        ax.scatter([0],[0],s=15,c='#276C94',edgecolors='white',linewidths=.7,zorder=6)
        f=OUT/f'cand{idx}_yaw{yaw}_pitch{pitch}.png';fig.savefig(f,dpi=160,facecolor='white');plt.close(fig)
        im=Image.open(f);im.thumbnail((400,320));x=(j%4)*400;y=(j//4)*320;sheet.paste(im,(x,y));draw.text((x+6,y+6),f'{idx}: yaw {yaw}, pitch {pitch}',font=font,fill='#253341')
    sheet.save(OUT/f'candidate_{idx}_views.png')
print('Three finalists x 16 view comparisons complete')
