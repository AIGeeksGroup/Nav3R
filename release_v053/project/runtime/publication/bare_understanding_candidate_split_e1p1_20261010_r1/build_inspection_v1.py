"""Read existing experiment evidence only. Write a new human inspection directory."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H=Path(__file__).resolve().parent
O=H/'human_inspection_v2'
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def box(w):return w['center_habitat']+w['size_habitat'] if w else None
def draw(ax,b,color,ls='-',side=False):
    if b is None:return
    b=np.asarray(b);lo=b[:3]-b[3:]/2;hi=b[:3]+b[3:]/2;j=1 if side else 2
    ax.plot([lo[0],hi[0],hi[0],lo[0],lo[0]],[lo[j],lo[j],hi[j],hi[j],lo[j]],color=color,ls=ls,lw=2)
def transition(a,b,t):
    return 'rescue' if a<t<=b else 'harm' if b<t<=a else 'both_success' if a>=t and b>=t else 'both_failure'
def main():
    assert not O.exists();O.mkdir()
    panel=json.loads((H/'panel.json').read_text());by={(r['identity'],r['decision']):r for r in rows(H/'replay_full_r1/deployment_shard00.jsonl')}
    vals={(r['identity'],r['decision']):r for r in rows(H/'verification_v1/state_recomputed.jsonl')}
    gt={s:json.loads((H/'gt_boxes_glb_v3'/f'{s}.json').read_text()) for s in {r['scene'] for r in panel}}
    brief=[];details=[]
    for p in panel:
        k=(p['identity'],p['decision']);r=by[k];v=vals[k];inds=[i for i,m in enumerate(r['native_real_obj_mask']) if m]
        best=max(inds,key=lambda i:r['native_ground_logits'][i]) if inds else None
        bb=[r['native_query_locs_mtu3d'][best][j] for j in [0,2,1,3,5,4]] if best is not None else None
        q=1/(1+math.exp(-(.3573775190704389*r['native_ground_logits'][best]-1.1643000513971726))) if best is not None else None
        old=box(r['legacy_bbox_winner']) if r['legacy_readout_point_selected'] else bb
        new=box(r['winner']) if r['readout_point_selected'] else bb
        rec=dict(identity=p['identity'],decision=p['decision'],scene=p['scene'],category=p['category'],step=p['step'],stage=p['stage'],visible=v['visible'],visible_target_ids=';'.join(map(str,p['visible_target_ids'])),baseline_iou=v['baseline'],old_point_iou=v['legacy'],split_point_iou=v['split'],old_selected=r['legacy_readout_point_selected'],split_selected=r['readout_point_selected'],baseline_platt_q=q,old_q=r['legacy_winner']['q'] if r['legacy_winner'] else None,split_q=r['winner']['q'] if r['winner'] else None,old_reason=r['legacy_audit']['reason'],split_reason=r['deployment_audit']['reason'],child_count=r['deployment_audit'].get('n_children',0),split_vs_baseline_25=transition(v['baseline'],v['split'],.25) if v['visible'] else 'no_visible_target',split_vs_baseline_50=transition(v['baseline'],v['split'],.5) if v['visible'] else 'no_visible_target',split_vs_old_50=transition(v['legacy'],v['split'],.5) if v['visible'] else 'no_visible_target')
        brief.append(rec)
        details.append(dict(**rec,baseline_box=bb,old_final_box=old,split_final_box=new,baseline_native_index=best,gt_boxes=[dict(id=i,box=gt[p['scene']]['objects'][str(i)]['center']+gt[p['scene']]['objects'][str(i)]['size']) for i in p['visible_target_ids']],native_candidate_count=len(inds),old_audit=r['legacy_audit'],split_audit=r['deployment_audit'],old_winner=r['legacy_winner'],split_winner=r['winner'],map_sha256=r['map_sha256'],package_sha256=r['package_sha256']))
    assert len(brief)==1010 and len({(r['identity'],r['decision']) for r in brief})==1010 and sum(r['visible'] for r in brief)==661
    with (O/'ALL_1010_STATES.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(brief[0]));w.writeheader();w.writerows(brief)
    (O/'ALL_1010_DETAILS.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in details))
    D=H.parent/'bare_understanding_aabb_fix_e1p1_20261009_r1/cluster_diagnosis_r1'
    audits={(r['identity'],r['decision']):r for r in rows(D/'cluster_audit.jsonl') if r.get('target')}
    dby={(d['identity'],d['decision']):d for d in details};cases=[]
    for path in sorted(D.glob('*_clusters.npz')):
        ident,decision,_=path.stem.rsplit('_',2);k=(ident,int(decision));d=dby[k];a=audits[k]
        z=np.load(path);world=z['world'];idx=z[f'cluster_{int(z["winner_index"])}_indices'];parent=world[idx]
        equal=a['map_sha']==d['map_sha256'] and a['package_sha']==d['package_sha256']
        child_points=None
        if equal and r is not None:
            from geometry_split import split_parent
            source=by[k];native=np.asarray(source['native_query_locs_mtu3d'])[source['native_real_obj_mask']][:,[0,2,1,3,5,4]]
            logits=np.asarray(source['native_ground_logits'])[source['native_real_obj_mask']]
            matches=[]
            for key in z.files:
                if key.startswith('cluster_') and key.endswith('_indices'):
                    for ch in split_parent(z[key],world,native,logits):
                        if d['split_winner'] and len(ch['indices'])==d['split_winner']['n'] and np.allclose(np.r_[ch['center'],ch['size']],d['split_final_box'],atol=1e-6,rtol=0):matches.append(ch)
            assert len(matches)==1,('Exact cloud child membership cannot be recovered',len(matches))
            child_points=world[matches[0]['indices']]
        # The cloud is never relabeled as current input when its hash differs.
        boxes=[d['baseline_box'],d['old_final_box'],d['split_final_box']];truth=[g['box'] for g in d['gt_boxes']]
        bs=np.asarray(boxes+truth);lo=(bs[:,:3]-bs[:,3:]/2).min(0)-.3;hi=(bs[:,:3]+bs[:,3:]/2).max(0)+.3
        crop=world[np.all((world>=lo)&(world<=hi),axis=1)];crop=crop[np.linspace(0,len(crop)-1,min(len(crop),10000),dtype=int)]
        parent=parent[np.linspace(0,len(parent)-1,min(len(parent),8000),dtype=int)]
        fig,axs=plt.subplots(2,3,figsize=(15,9));colors=['#2764C8','#D66A18','#8E46B5'];names=['Baseline','Old point AABB','Candidate split AABB'];ious=[d['baseline_iou'],d['old_point_iou'],d['split_point_iou']]
        for col in range(3):
            for row in range(2):
                ax=axs[row,col];j=1 if row else 2
                ax.scatter(crop[:,0],crop[:,j],s=1,c='#AEB5BF',alpha=.35,rasterized=True)
                ax.scatter(parent[:,0],parent[:,j],s=2,c='#D6A558',alpha=.35,rasterized=True)
                if col==2 and child_points is not None:ax.scatter(child_points[:,0],child_points[:,j],s=3,c='#8E46B5',alpha=.65,rasterized=True)
                for t in truth:draw(ax,t,'#18794E','--',bool(row))
                draw(ax,boxes[col],colors[col],side=bool(row))
                ax.set(xlim=(lo[0],hi[0]),ylim=(lo[j],hi[j]),xlabel='X (m)',ylabel='Height Y (m)' if row else 'Z (m)');ax.set_aspect('equal');ax.grid(alpha=.12)
                if row==0:ax.set_title(f'{names[col]}\n3D IoU = {ious[col]:.4f}')
        fig.suptitle(f'{d["category"].title()} | {d["scene"]} | decision {d["decision"]} | step {d["step"]}\nCloud/current input SHA match: {equal}',fontsize=15)
        fig.legend(handles=[Line2D([0],[0],color='#18794E',ls='--',label='Full GT instance AABB'),Line2D([0],[0],color='#AEB5BF',marker='.',ls='',label='Actual reconstructed points'),Line2D([0],[0],color='#D6A558',marker='.',ls='',label='Old parent-cluster points (NOT new child membership)')],loc='lower center',ncol=3)
        fig.tight_layout(rect=(0,.055,1,.92));filename=f'{d["category"]}_{ident[:12]}_comparison.png';fig.savefig(O/filename,dpi=150);plt.close(fig)
        cases.append(dict(identity=ident,decision=d['decision'],scene=d['scene'],category=d['category'],image=filename,cloud_input_sha_matches_current=equal,exact_child_membership_recovered=child_points is not None,child_points=len(child_points) if child_points is not None else None,cloud_map_sha=a['map_sha'],current_map_sha=d['map_sha256'],cloud_package_sha=a['package_sha'],current_package_sha=d['package_sha256'],cloud_file_sha=hashlib.sha256(path.read_bytes()).hexdigest(),baseline_iou=d['baseline_iou'],old_iou=d['old_point_iou'],split_iou=d['split_point_iou'],old_q=d['old_q'],split_q=d['split_q'],old_reason=d['old_reason'],split_reason=d['split_reason']))
    (O/'CASE_PROVENANCE.json').write_text(json.dumps(cases,indent=2))
    (O/'SOURCE_SHA256.json').write_text(json.dumps({str(p.relative_to(H)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'panel.json',H/'replay_full_r1/deployment_shard00.jsonl',H/'verification_v1/state_recomputed.jsonl',Path(__file__)]},indent=2))
    print(json.dumps(cases,indent=2))
if __name__=='__main__':main()
