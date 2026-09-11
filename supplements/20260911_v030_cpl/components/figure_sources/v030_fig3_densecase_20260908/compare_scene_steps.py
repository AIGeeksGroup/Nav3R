from pathlib import Path
import json,importlib.util
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; OUT=HERE/'step_selection';OUT.mkdir(exist_ok=True)
case=next(c for c in json.loads((HERE/'showcase_manifest.json').read_text())['cases'] if c['folder']=='case_04_chair_mL8ThkuaVTM')
rows=sorted([r for r in json.loads((HERE/'ranked_candidates.json').read_text())['ranked'] if r['case']==case['folder'] and r['candidate']==24],key=lambda x:x['step'])
base=case['media']['source_replay_directory'];dest=HERE/'source'/case['folder']
spec=importlib.util.spec_from_file_location('remote',HERE.parent/'v025_reconstruction_full_outputs_003/remote_job.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
c=m.connect();s=c.open_sftp()
try:
    for name in sorted({r['snapshot'] for r in rows}|{f'observations/{step:04d}.npz' for step in [28,35,39,42]}):
        p=dest/name
        if not p.exists():s.get(base+'/'+name,str(p))
finally:s.close();c.close()
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
sheet=Image.new('RGB',(1600,len(rows)*290),'white');draw=ImageDraw.Draw(sheet)
for j,r in enumerate(rows):
    d=np.load(dest/r['snapshot']);xyz=d['points'];rgb=d['colors'];center=np.asarray(r['candidate_world'])
    mask=np.linalg.norm(xyz-center,axis=1)<=3
    for k,yaw in enumerate([0,45,90,315]):
        a,b=np.deg2rad([yaw,30]);right=np.array([np.cos(a),0,-np.sin(a)]);up=np.array([np.sin(a)*np.sin(b),np.cos(b),np.cos(a)*np.sin(b)])
        basis=np.stack([right,up,np.cross(right,up)],axis=1);q=(xyz[mask]-center)@basis;order=np.argsort(q[:,2])
        fig=plt.figure(figsize=(4,2.9),dpi=160);ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();ax.set_xlim(-3.4,3.4);ax.set_ylim(-2.46,2.46)
        ax.scatter(q[order,0],q[order,1],c=rgb[mask][order]/255,s=1.05,linewidths=0)
        theta=np.linspace(0,2*np.pi,181)
        for radius,col in [(3,'#7574AF'),(1.5,'#5B8241'),(.5,'#A3663D')]:
            qs=np.stack([radius*np.cos(theta),np.zeros_like(theta),radius*np.sin(theta)],axis=1)@basis
            ax.plot(qs[:,0],qs[:,1],color=col,lw=.8)
        ax.scatter([0],[0],s=15,c='#276C94',edgecolors='white',linewidths=.7,zorder=6)
        p=OUT/f'step{r["step"]}_cand24_yaw{yaw}.png';fig.savefig(p,dpi=160,facecolor='white');plt.close(fig)
        im=Image.open(p).resize((400,290));x=k*400;y=j*290;sheet.paste(im,(x,y))
        draw.text((x+5,y+5),f'Step {r["step"]}, yaw {yaw}; n0.5={r["raw_cumulative_counts"][0]}',font=font,fill='#253341')
sheet.save(OUT/'all_steps_candidate24.png')
sheet=Image.new('RGB',(4*288,552),'white');draw=ImageDraw.Draw(sheet)
for i,step in enumerate([28,35,39,42]):
    im=Image.fromarray(np.load(dest/f'observations/{step:04d}.npz')['rgb']);im=im.resize((288,512));sheet.paste(im,(i*288,36));draw.text((i*288+8,8),f'Observation {step}',font=font,fill='#253341')
sheet.save(OUT/'earlier_rgb.png')
print('Compared candidate 24 at',len(rows),'decision states; earlier RGB frames ready.')
