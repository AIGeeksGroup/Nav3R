"""Point-level diagnosis and measured visualizations; no deployment selection."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent;BASE=HERE.parent

def box(pts):
    lo=pts.min(0);hi=pts.max(0);return np.r_[(lo+hi)/2,np.maximum(hi-lo,.2)]
def vol(b):return float(np.prod(b[3:]))
def overlap(a,b):
    lo=np.maximum(a[:3]-a[3:]/2,b[:3]-b[3:]/2);hi=np.minimum(a[:3]+a[3:]/2,b[:3]+b[3:]/2);iv=float(np.prod(np.maximum(hi-lo,0)));return iv/(vol(a)+vol(b)-iv) if iv else 0
def draw(ax,b,c,ls='-',bev=False):
    lo=b[:3]-b[3:]/2;hi=b[:3]+b[3:]/2
    if bev:ax.plot([lo[0],hi[0],hi[0],lo[0],lo[0]],[lo[2],lo[2],hi[2],hi[2],lo[2]],c=c,lw=2,ls=ls);return
    corners=np.array(list(itertools.product(*zip(lo,hi))))
    for i in range(8):
        for k in [1,2,4]:
            if i^k>i:
                v=corners[[i,i^k]];ax.plot(v[:,0],v[:,2],v[:,1],color=c,lw=1.6,ls=ls)
def sample(x,n):return x[np.linspace(0,len(x)-1,min(len(x),n),dtype=int)] if len(x) else x
def main():
    assert json.loads((HERE/'status.json').read_text())['stage']=='cluster_replay_complete'
    OUT=HERE/'analysis';assert not OUT.exists();OUT.mkdir()
    manifest=json.loads((BASE/'visualization_r1/cases_manifest.json').read_text())
    audits=[json.loads(s) for s in (HERE/'cluster_audit.jsonl').read_text().splitlines()];aud={(r['identity'],r['decision']):r for r in audits}
    old=[json.loads(s) for s in (BASE/'replay_full_r1/deployment_shard00.jsonl').read_text().splitlines()];old={(r['identity'],r['decision']):r for r in old}
    panel=json.loads((BASE/'paired_scoring_r2/panel.json').read_text());panel={(r['identity'],r['decision']):r for r in panel}
    fig=plt.figure(figsize=(15,15));results=[];palette=['#14805A','#8E46B5','#3283B5','#BF7D1F']
    for row,case in enumerate(manifest['cases']):
        key=(case['identity'],case['decision']);r=aud[key];p=panel[key];o=old[key]
        assert r['same_input_equal'] and r['audit']['winner'] is not None
        z=np.load(r['file']);world=z['world'];prob=z['prob'];wi=int(z['winner_index']);idx=z[f'cluster_{wi}_indices'];pts=world[idx];pred=box(pts)
        assert len(idx)==r['winner']['n'];assert np.allclose(pred[3:],r['winner']['size_habitat'],atol=1e-6,rtol=0)
        gt=np.load(case['gt_cloud_path']);gxyz=gt['xyz_rel_fp16'].astype(np.float32)+gt['origin'];gids=gt['instance'].astype(np.int64)
        tree=cKDTree(gxyz);dist,j=tree.query(pts,distance_upper_bound=.10)
        ids=np.full(len(pts),-1,np.int64);ok=np.isfinite(dist);ids[ok]=gids[j[ok]]
        histogram={str(i):int(n) for i,n in zip(*np.unique(ids,return_counts=True))}
        targets=np.array(case['boxes']['visible_gt'],float)
        native=np.array(case['boxes']['native'],float);ious=[overlap(pred,b) for b in targets]
        percentiles={}
        for q in [.005,.01,.02,.05]:
            lo,hi=np.quantile(pts,[q,1-q],axis=0);b=np.r_[(lo+hi)/2,np.maximum(hi-lo,.2)];inside=np.all((pts>=lo)&(pts<=hi),axis=1)
            percentiles[str(q)]=dict(volume_ratio_to_original=vol(b)/vol(pred),fraction_points_retained=float(inside.mean()),box=b.tolist(),diagnostic_max_gt_iou=max(overlap(b,t) for t in targets))
        vox=np.floor(pts/.1).astype(np.int64);vox-=vox.min(0);shape=tuple(vox.max(0)+1);grid=np.zeros(shape,bool);grid[tuple(vox.T)]=True
        connectivity={}
        for name,structure in [('26',np.ones((3,3,3))),('6',ndimage.generate_binary_structure(3,1))]:
            labs,n=ndimage.label(grid,structure=structure);label=labs[tuple(vox.T)];counts=sorted(np.bincount(label)[1:].tolist(),reverse=True)
            connectivity[name]=dict(components=n,largest_point_counts=counts[:12],components_at_least_30_points=sum(c>=30 for c in counts))
        assert connectivity['26']['components']==1
        gt_support={str(t):dict(points=int((ids==t).sum()),fraction=float((ids==t).mean()),support_box=box(pts[ids==t]).tolist() if (ids==t).sum() else None) for t in p['visible_target_ids']}
        # GT is used ONLY for post-hoc diagnosis, never to split or choose proposals.
        result=dict(identity=case['identity'],decision=case['decision'],scene=case['scene'],category=case['category'],n_cluster=len(pts),n_encoded=len(world),q=r['winner']['q'],gt_nearest_radius_m=.10,
                    matched_fraction=float(ok.mean()),instance_histogram=histogram,target_instance_support=gt_support,quantile_sensitivity=percentiles,connectivity=connectivity,
                    point_box=pred.tolist(),baseline_box=native.tolist(),max_gt_iou=max(ious),original_visualized_iou=case['point_iou'],old_map_sha=o['map_sha256'],new_map_sha=r['map_sha'],map_sha_equal=o['map_sha256']==r['map_sha'],
                    package_sha_equal=o['package_sha256']==r['package_sha'],old_n=o['winner']['n'],new_n=r['winner']['n'],original_box_max_coordinate_difference=float(np.max(np.abs(pred-np.array(case['boxes']['point'])))),
                    data_sha=hashlib.sha256(Path(r['file']).read_bytes()).hexdigest(),GT_caveat='Observed depth nearest-neighbor attribution, not exact reconstructed-point semantic ID; unmatched is unknown, never background by default')
        results.append(result)
        b=np.vstack([pred,native,targets]);lo=np.min(b[:,:3]-b[:,3:]/2,axis=0)-.4;hi=np.max(b[:,:3]+b[:,3:]/2,axis=0)+.4
        crop=np.all((world>=lo)&(world<=hi),axis=1);back=sample(world[crop],12000);selected=sample(pts,8000)
        ax=fig.add_subplot(3,2,2*row+1,projection='3d');bev=fig.add_subplot(3,2,2*row+2)
        ax.scatter(back[:,0],back[:,2],back[:,1],s=1,c='#ADB5BD',alpha=.18,depthshade=False,rasterized=True)
        ax.scatter(selected[:,0],selected[:,2],selected[:,1],s=2,c='#D66A18',alpha=.62,depthshade=False,rasterized=True)
        for t in targets:draw(ax,t,'#18794E','--');draw(bev,t,'#18794E','--',True)
        for a,bx,col in [(ax,native,'#2764C8'),(ax,pred,'#D66A18')]:draw(a,bx,col)
        draw(bev,native,'#2764C8',bev=True);draw(bev,pred,'#D66A18',bev=True)
        other=sample(pts[(ids!=-1)&~np.isin(ids,p['visible_target_ids'])],6000);unmatched=sample(pts[ids==-1],6000)
        bev.scatter(other[:,0],other[:,2],c='#929BA5',s=3,alpha=.5,rasterized=True)
        bev.scatter(unmatched[:,0],unmatched[:,2],c='#DC6D29',s=3,alpha=.45,rasterized=True)
        for t,col in zip(p['visible_target_ids'],palette):
            pp=sample(pts[ids==t],6000);bev.scatter(pp[:,0],pp[:,2],c=col,s=5,alpha=.7,rasterized=True,label=f'GT NN instance {t}: {int((ids==t).sum())} pts')
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[2],hi[2]),zlim=(lo[1],hi[1]),xlabel='X (m)',ylabel='Z (m)',zlabel='Height Y (m)');ax.set_box_aspect((hi-lo)[[0,2,1]]);ax.view_init(24,-60)
        bev.set(xlim=(lo[0],hi[0]),ylim=(lo[2],hi[2]),xlabel='X (m)',ylabel='Z (m)');bev.set_aspect('equal');bev.grid(alpha=.1)
        ax.set_title(f'{case["category"].title()}: actual reconstruction + selected cluster\n{len(pts)} selected points; q={r["winner"]["q"]:.3f}',fontsize=12)
        bev.set_title(f'Cluster instance attribution (GT nearest <= 0.10m)\nIoU={max(ious):.3f}; unknown={float((ids==-1).mean()):.1%}',fontsize=12)
        bev.legend(loc='best',fontsize=8,framealpha=.85)
    fig.suptitle('Actual reconstructed points and selected cluster',fontsize=20,y=.995)
    fig.legend(handles=[Line2D([0],[0],c='#18794E',ls='--',label='GT full-instance box'),Line2D([0],[0],c='#2764C8',label='Baseline box'),Line2D([0],[0],c='#D66A18',label='Point cluster / box')],ncol=3,loc='upper center',bbox_to_anchor=(.5,.965),frameon=False)
    fig.text(.5,.012,'Left: gray actual PTv3-input reconstructed cloud, orange selected-cluster members.\nRight: SAME cluster, colored by nearest observed GT instance; orange unmatched points have unknown identity.\nIsolated re-encoding; cross-run differences are recorded, not silently substituted for old outputs.',ha='center',fontsize=10)
    fig.subplots_adjust(top=.91,bottom=.08,hspace=.28,wspace=.14)
    fig.savefig(OUT/'actual_clusters.png',dpi=160);fig.savefig(OUT/'actual_clusters.pdf')
    (OUT/'diagnosis.json').write_text(json.dumps(dict(cases=results,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Three outcome-selected illustrations, not population-level performance'),indent=2))
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
