from pathlib import Path
import json, math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'selection_previews';OUT.mkdir(exist_ok=True)
rows=json.loads((HERE/'shortlist.json').read_text())
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
def cloud_png(path,xyz,rgb,target=None,w=700,h=560,yaw=40,pitch=40):
    a,b=np.deg2rad([yaw,pitch]);r=np.array([np.cos(a),0,-np.sin(a)]);u=np.array([np.sin(a)*np.sin(b),np.cos(b),np.cos(a)*np.sin(b)])
    basis=np.stack([r,u,np.cross(r,u)],axis=1)
    center=(xyz.min(0)+xyz.max(0))/2 if target is None else target
    q=(xyz-center)@basis
    if target is None:
        lo=q[:,:2].min(0);hi=q[:,:2].max(0);mid=(lo+hi)/2;span=max((hi[0]-lo[0])*1.08,(hi[1]-lo[1])*w/h*1.08)
        lim=[mid[0]-span/2,mid[0]+span/2,mid[1]-span/2*h/w,mid[1]+span/2*h/w]
    else:lim=[-3.75,3.75,-3.,3.]
    order=np.argsort(q[:,2]);fig=plt.figure(figsize=(w/180,h/180),dpi=180,facecolor='white');ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();ax.set_xlim(lim[:2]);ax.set_ylim(lim[2:]);ax.scatter(q[order,0],q[order,1],c=rgb[order]/255,s=.8,linewidths=0)
    if target is not None:
        th=np.linspace(0,2*np.pi,181)
        for rr,col in [(3,'#7574AF'),(1.5,'#5B8241'),(.5,'#A3663D')]:
            qs=np.stack([rr*np.cos(th),np.zeros_like(th),rr*np.sin(th)],axis=1)@basis
            ax.plot(qs[:,0],qs[:,1],color=col,lw=.9)
        ax.scatter([0],[0],s=24,c='#276C94',edgecolors='white',linewidths=.8,zorder=4)
    fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)
for row in rows:
    root=HERE/'source'/row['case'];f=root/row['snapshot'];obs=root/f"observations/{row['step']:04d}.npz"
    if not f.exists() or not obs.exists():continue
    id=row['shortlist_index'];d=np.load(f);xyz=d['points'];rgb=d['colors'];target=np.asarray(row['candidate_world']);mask=np.linalg.norm(xyz-target,axis=1)<=3
    cloud_png(OUT/f'{id:02d}_local.png',xyz[mask],rgb[mask],target)
    cloud_png(OUT/f'{id:02d}_global.png',xyz,rgb,w=700,h=440)
    im=Image.new('RGB',(800,470),'white');draw=ImageDraw.Draw(im)
    draw.text((12,8),f"{id:02d}  {row['scene']}  step {row['step']} / candidate {row['candidate']}",font=font,fill='#253341')
    draw.text((12,36),f"0.5 / 1.5 / 3 m: {row['raw_cumulative_counts']}   selected={row['selected_action_candidate']}  A={int(row['point_branch_accepted'])}",font=small,fill='#69737C')
    img=Image.fromarray(np.load(obs)['rgb']);img.thumbnail((137,243));im.paste(img,(14,73))
    glob=Image.open(OUT/f'{id:02d}_global.png');glob.thumbnail((330,207));im.paste(glob,(12,260))
    loc=Image.open(OUT/f'{id:02d}_local.png');loc.thumbnail((485,388));im.paste(loc,(312,73))
    im.save(OUT/f'{id:02d}_card.png')
for page in range(math.ceil(len(rows)/6)):
    sheet=Image.new('RGB',(1600,1410),'#E9EDF0')
    for j in range(6):
        id=page*6+j+1;f=OUT/f'{id:02d}_card.png'
        if f.exists():sheet.paste(Image.open(f),((j%2)*800,(j//2)*470))
    sheet.save(OUT/f'board_{page+1}.png')
print('Rendered available shortlist cards')
