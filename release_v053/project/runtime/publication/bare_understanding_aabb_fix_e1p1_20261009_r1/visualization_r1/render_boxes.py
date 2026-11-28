"""Render measured boxes against saved observed GT-depth surfaces; CPU only.

Illustrative outcome-selected cases, never used to estimate aggregate effects.
No model inference, cloud mutation, GT alignment, or threshold selection.
"""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_understanding_aabb_fix_e1p1_20261009_r1')
P = ROOT/'paired_scoring_r2'
OUT = ROOT/'visualization_r1'
COL = {'GT': '#16744A', 'Baseline': '#2864C8', 'Point': '#D56A16'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def volume(b): return float(np.prod(b[3:]))
def iou(a,b):
    a=np.asarray(a); b=np.asarray(b)
    lo=np.maximum(a[:3]-a[3:]/2,b[:3]-b[3:]/2)
    hi=np.minimum(a[:3]+a[3:]/2,b[:3]+b[3:]/2)
    v=float(np.prod(np.maximum(hi-lo,0)))
    return v/(volume(a)+volume(b)-v) if v else 0.

def draw_box(ax,b,c,bev=False,style='-',lw=2):
    b=np.asarray(b); lo=b[:3]-b[3:]/2; hi=b[:3]+b[3:]/2
    if bev:
        xs=[lo[0],hi[0],hi[0],lo[0],lo[0]]
        zs=[lo[2],lo[2],hi[2],hi[2],lo[2]]
        ax.plot(xs,zs,color=c,lw=lw,ls=style)
    else:
        corners=np.array(list(itertools.product(*zip(lo,hi))))
        for a in range(8):
            for d in [1,2,4]:
                q=a^d
                if q>a:
                    v=corners[[a,q]];ax.plot(v[:,0],v[:,2],v[:,1],color=c,lw=lw,ls=style)

def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'box_comparison.png').exists(), 'Do not overwrite visualization'
    panel=json.loads((P/'panel.json').read_text()); pm={(x['identity'],x['decision']):x for x in panel}
    rr=rows(P/'replay_full_r1/deployment_shard00.jsonl'); rm={(x['identity'],x['decision']):x for x in rr}
    ss=rows(P/'scores_bbox_v2/state_metrics.jsonl')
    assert len(rm)==len(rr) and len(pm)==1010
    gt={s:json.loads((P/'gt_boxes_glb_v3'/f'{s}.json').read_text()) for s in {x['scene'] for x in panel}}
    cases=[]
    for x in ss:
        if not x['visible'] or not x['point_selected']: continue
        p=pm[(x['identity'],x['decision'])]; r=rm[(x['identity'],x['decision'])]
        targets=[gt[p['scene']]['objects'][str(i)]['center']+gt[p['scene']]['objects'][str(i)]['size'] for i in p['visible_target_ids']]
        pb=r['bbox_winner']['center_habitat']+r['bbox_winner']['size_habitat']
        ti=max(range(len(targets)),key=lambda i:iou(pb,targets[i]))
        candidates=[i for i,m in enumerate(r['native_real_obj_mask']) if m]
        ni=max(candidates,key=lambda i:r['native_ground_logits'][i])
        native=[r['native_query_locs_mtu3d'][ni][i] for i in [0,2,1,3,5,4]]
        assert abs(max(iou(pb,b) for b in targets)-x['correct'])<1e-10
        assert abs(max(iou(native,b) for b in targets)-x['baseline'])<1e-10
        cases.append(dict(state=x,panel=p,row=r,targets=targets,point=pb,native=native,matched=targets[ti],ratio=volume(pb)/volume(targets[ti])))
    selected=[]
    for category in ['chair','bed']:
        subset=[c for c in cases if c['state']['category']==category and c['state']['baseline']>=.5 and c['state']['correct']<.5 and c['ratio']>2]
        assert subset
        median=float(np.median([c['ratio'] for c in subset]))
        c=min(subset,key=lambda c:(abs(c['ratio']-median),c['state']['identity'],c['state']['decision']))
        selected.append((f'{category.title()}: harmful replacement',c,'Nearest median volume ratio among oversized harmful '+category+' replacements'))
    subset=[c for c in cases if c['state']['category']=='sofa' and c['state']['baseline']<.5 and c['state']['correct']>=.5]
    median=float(np.median([c['state']['correct'] for c in subset]))
    c=min(subset,key=lambda c:(abs(c['state']['correct']-median),c['state']['identity'],c['state']['decision']))
    selected.append(('Sofa: beneficial replacement',c,'Nearest median point IoU among sofa rescues'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titleweight':'bold','savefig.facecolor':'white'})
    fig=plt.figure(figsize=(14,14),facecolor='white')
    manifest=[]
    for row,(title,c,rule) in enumerate(selected):
        p=c['panel']; st=c['state']; r=c['row']
        d=np.load(p['gt_path']); xyz=d['xyz_rel_fp16'].astype(np.float32)+d['origin'].astype(np.float32)
        ids=d['instance']; assert xyz.shape==(len(ids),3)
        b=np.array([c['point'],c['native'],c['matched']]);lo=np.min(b[:,:3]-b[:,3:]/2,axis=0)-.5;hi=np.max(b[:,:3]+b[:,3:]/2,axis=0)+.5
        mask=np.all((xyz>=lo)&(xyz<=hi),axis=1)
        inside=np.flatnonzero(mask); target=np.flatnonzero(mask&np.isin(ids,p['visible_target_ids']))
        background=np.flatnonzero(mask&~np.isin(ids,p['visible_target_ids']))
        def sample(ix,n): return ix[np.linspace(0,len(ix)-1,min(n,len(ix)),dtype=int)] if len(ix) else ix
        background=sample(background,12000);target=sample(target,6000)
        cloud=[(xyz[background],'#A5ADB6',.15,1),(xyz[target],'#16744A',.45,2)]
        ax=fig.add_subplot(3,2,row*2+1,projection='3d');bev=fig.add_subplot(3,2,row*2+2)
        for pts,color,alpha,size in cloud:
            ax.scatter(pts[:,0],pts[:,2],pts[:,1],s=size,c=color,alpha=alpha,rasterized=True,depthshade=False)
            bev.scatter(pts[:,0],pts[:,2],s=size,c=color,alpha=alpha,rasterized=True)
        for t in c['targets']:
            draw_box(ax,t,COL['GT'],style='--',lw=1.6);draw_box(bev,t,COL['GT'],True,'--',1.6)
        for name,box in [('Baseline',c['native']),('Point',c['point'])]:
            draw_box(ax,box,COL[name]);draw_box(bev,box,COL[name],True)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_zlim(lo[1],hi[1]);ax.set_box_aspect((hi-lo)[[0,2,1]])
        ax.view_init(elev=24,azim=-60);ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_zlabel('Height Y (m)')
        bev.set_xlim(lo[0],hi[0]);bev.set_ylim(lo[2],hi[2]);bev.set_aspect('equal');bev.set_xlabel('X (m)');bev.set_ylabel('Z (m)');bev.grid(alpha=.12)
        ax.set_title(title+' | 3D observed surfaces',pad=10)
        bev.set_title(f'BEV | IoU baseline {st["baseline"]:.3f}, point {st["correct"]:.3f}\nPoint / matched GT volume: {c["ratio"]:.2f}x; q={r["winner"]["q"]:.3f}',pad=10)
        item=dict(title=title,selection_rule=rule,identity=p['identity'],decision=p['decision'],scene=p['scene'],category=p['category'],step=p['step'],baseline_iou=st['baseline'],point_iou=st['correct'],point_q=r['winner']['q'],point_gt_volume_ratio=c['ratio'],boxes=dict(native=c['native'],point=c['point'],visible_gt=c['targets']),gt_cloud_sha256=sha(Path(p['gt_path'])),gt_cloud_path=p['gt_path'],points_shown=dict(context=len(background),target=len(target)))
        manifest.append(item)
    handles=[Line2D([0],[0],color=COL['GT'],lw=2,ls='--',label='GT full instance AABB'),Line2D([0],[0],color=COL['Baseline'],lw=2,label='Baseline top-1 box'),Line2D([0],[0],color=COL['Point'],lw=2,label='Point deployment winner AABB')]
    fig.legend(handles=handles,loc='upper center',ncol=3,bbox_to_anchor=(.5,.975),frameon=False)
    fig.suptitle('Measured bounding boxes in saved states',y=.999,fontsize=19,fontweight='bold')
    fig.text(.5,.012,'Gray/green dots: saved observed GT-depth surfaces, NOT reconstructed cluster points.\nOutcome-selected illustrations, not aggregate evidence; no GT-fitted transform or resized boxes.',ha='center',fontsize=10,color='#4B5563')
    fig.subplots_adjust(top=.91,bottom=.07,hspace=.30,wspace=.10)
    fig.savefig(OUT/'box_comparison.png',dpi=150)
    fig.savefig(OUT/'box_comparison.pdf')
    source=dict(panel=sha(P/'panel.json'),sidecar=sha(P/'replay_full_r1/deployment_shard00.jsonl'),state_metrics=sha(P/'scores_bbox_v2/state_metrics.jsonl'),code=sha(Path(__file__)))
    (OUT/'cases_manifest.json').write_text(json.dumps(dict(source_sha256=source,coordinate='Habitat world XYZ, Y up; display X Z Y',background='Saved observed GT-depth surfaces, not reconstructed cluster points',cases=manifest),indent=2))
    print(json.dumps({'output':str(OUT),'cases':[{k:x[k] for k in ['title','identity','decision','baseline_iou','point_iou','point_gt_volume_ratio']} for x in manifest]},indent=2))

if __name__=='__main__':main()
