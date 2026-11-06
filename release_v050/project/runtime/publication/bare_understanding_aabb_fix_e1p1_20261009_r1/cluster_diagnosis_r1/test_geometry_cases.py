"""Fixed GT-free prototype evaluated on all three illustrative cases.

These diagnostic cases were outcome-selected. Do NOT choose children by GT,
promote their oracle maximum IoU to deployment scores, or select parameters here.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from geometry_repair import repair_candidates,tests
from analyze_clusters import box,overlap,draw,sample
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
def main():
    test=tests();print(test)
    OUT=HERE/'repair_prototype';assert not OUT.exists();OUT.mkdir()
    manifest=json.loads((HERE.parent/'visualization_r1/cases_manifest.json').read_text())
    audit={(r['identity'],r['decision']):r for r in map(json.loads,(HERE/'cluster_audit.jsonl').read_text().splitlines())}
    fig=plt.figure(figsize=(15,6));results=[]
    colors=['#3673C9','#9951B2','#E4A226','#24847D','#A96265']
    for j,c in enumerate(manifest['cases']):
        r=audit[(c['identity'],c['decision'])];z=np.load(r['file']);idx=z[f'cluster_{int(z["winner_index"])}_indices'];pts=z['world'][idx]
        children=repair_candidates(pts,.1,30)
        gt=np.load(c['gt_cloud_path']);gx=gt['xyz_rel_fp16'].astype(np.float32)+gt['origin'];gi=gt['instance'];tree=cKDTree(gx)
        targets=np.array(c['boxes']['visible_gt']);old=box(pts)
        ax=fig.add_subplot(1,3,j+1);pp=sample(pts,8000);ax.scatter(pp[:,0],pp[:,2],s=2,c='#B9BFC6',alpha=.4,rasterized=True)
        draw(ax,old,'#D66A18',bev=True)
        for t in targets:draw(ax,t,'#167B50','--',True)
        outputs=[]
        for k,ch in enumerate(children):
            pp=pts[ch['indices']];d,jj=tree.query(pp,distance_upper_bound=.10);ids=np.full(len(pp),-1,np.int64);matched=np.isfinite(d);ids[matched]=gi[jj[matched]]
            hist={str(i):int(n) for i,n in zip(*np.unique(ids,return_counts=True))}
            fixed=np.r_[ch['center'],ch['size']];raw=np.r_[ch['raw_center'],ch['raw_size']]
            result=dict(n=len(pp),gt_NN_histogram=hist,raw_box=raw.tolist(),fixed_box=fixed.tolist(),retained_fraction=ch['retained_fraction'],raw_diagnostic_max_iou=max(overlap(raw,t) for t in targets),fixed_diagnostic_max_iou=max(overlap(fixed,t) for t in targets),requires_verifier_rescore=True)
            outputs.append(result)
            draw(ax,fixed,colors[k%len(colors)],bev=True)
            dots=sample(pp,6000);ax.scatter(dots[:,0],dots[:,2],c=colors[k%len(colors)],s=3,alpha=.5,rasterized=True,label=f'Child {k}: {len(pp)} pts')
        b=np.vstack([old,targets]);lo=np.min(b[:,:3]-b[:,3:]/2,axis=0)-.3;hi=np.max(b[:,:3]+b[:,3:]/2,axis=0)+.3
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[2],hi[2]),xlabel='X (m)',ylabel='Z (m)');ax.set_aspect('equal');ax.grid(alpha=.1);ax.legend(fontsize=8,loc='best')
        ax.set_title(f'{c["category"].title()}: {len(children)} proposed child clusters\nPrototype only; no GT-based child selection',fontsize=11)
        results.append(dict(category=c['category'],identity=c['identity'],decision=c['decision'],original_iou=max(overlap(old,t) for t in targets),children=outputs))
    fig.suptitle('GT-free geometry repair prototype: 6-connectivity + minpts-supported bounds',fontsize=15)
    fig.text(.5,.03,'Orange: original cluster box. Green dashed: GT. Colored: repaired children and their actual reconstructed points.\nAll children shown. IoU is diagnosis only; no deployment winner, score, persistence or calibration claimed.',ha='center',fontsize=10)
    fig.subplots_adjust(top=.82,bottom=.17,wspace=.27);fig.savefig(OUT/'prototype.png',dpi=160);fig.savefig(OUT/'prototype.pdf')
    (OUT/'results.json').write_text(json.dumps(dict(unit_tests=test,voxel=.1,minpts=30,code_sha=hashlib.sha256((HERE/'geometry_repair.py').read_bytes()).hexdigest(),scope='exploratory prototype diagnostics on outcome-selected illustrations; not validation gain',cases=results),indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
