"""Frozen reference-point overlap; read-only original deployment data, CPU only."""
import csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
P=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
A=P/'bare_understanding_aabb_fix_e1p1_20261009_r1'
S=A/'paired_scoring_r2';H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadrows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def uniform(x,ids):
    cell=np.floor(x/.05).astype(np.int64);d=((x-(cell+.5)*.05)**2).sum(1)
    order=np.lexsort((np.arange(len(x)),d,cell[:,2],cell[:,1],cell[:,0]))
    c=cell[order];keep=np.r_[True,np.any(c[1:]!=c[:-1],axis=1)] if len(c) else np.zeros(0,bool)
    ii=order[keep];return x[ii],ids[ii]
def cloud(p):
    z=np.load(p);x=z['xyz_rel_fp16'].astype(np.float32)+z['origin'].astype(np.float32);ids=z['instance'].astype(np.int64)
    assert x.shape==(len(ids),3) and np.isfinite(x).all();return uniform(x,ids)
def inside(x,b):
    if b is None:return np.zeros(len(x),bool)
    b=np.array(b);assert b.shape==(6,) and np.isfinite(b).all() and (b[3:]>=0).all()
    return np.all(np.abs(x-b[:3])<=b[3:]/2,axis=1)
def scores(pred,truth):
    n=int(pred.sum());t=int(truth.sum());hit=int((pred&truth).sum());u=n+t-hit
    return dict(selected=n,target=t,correct=hit,overlap=hit/u if u else 0.,precision=hit/n if n else 0.,recall=hit/t if t else 0.)
def evaluate(pred,ids,targets):
    cat=scores(pred,np.isin(ids,targets));instances=[(i,scores(pred,ids==i)) for i in targets if (ids==i).any()]
    best=max(instances,key=lambda a:(a[1]['overlap'],-a[0])) if instances else (None,scores(pred,np.zeros(len(ids),bool)))
    return dict(category=cat,instance=best[1],matched_instance=best[0])
def tests():
    assert scores(np.array([1,1,0],bool),np.array([0,1,1],bool))['overlap']==1/3
    assert scores(np.zeros(2,bool),np.ones(2,bool))['recall']==0
    assert inside(np.array([[0,0,0],[2,0,0]]),[0,0,0,1,1,1]).tolist()==[True,False]
    x,ids=uniform(np.array([[.01,0,0],[.025,.025,.025]]),np.array([1,2]));assert len(x)==1 and ids[0]==2
    assert evaluate(np.array([1,1],bool),np.array([1,2]),[1,2])['instance']['overlap']==.5
def main():
    tests();out=H/'scores_r1';assert not out.exists();out.mkdir()
    freeze=dict(code_sha256=sha(Path(__file__)),plan_sha256=sha(H/'PLAN_ZH.md'),panel_sha256=sha(S/'panel.json'),source_sha256=sha(S/'replay_full_r1/deployment_shard00.jsonl'),reference_grid_m=.05,cluster_projection_radius_m=.10,seed=42,bootstrap=10000)
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2))
    panel=json.loads((S/'panel.json').read_text());rr=loadrows(S/'replay_full_r1/deployment_shard00.jsonl');side={(r['identity'],r['decision']):r for r in rr};assert len(side)==len(rr)
    assert len(panel)==1010 and len({p['scene'] for p in panel})==36
    result=[];start=time.time()
    for k,p in enumerate(panel):
        fp=Path(p['gt_path']);assert sha(fp)==p['gt_sha256'];x,ids=cloud(fp)
        # IDs absent from the official observed-ID list are unlabelled/unknown, not background.
        valid=np.isin(ids,[i for i in p['seen_ids'] if i>=0]);ignored=int((~valid).sum());x=x[valid];ids=ids[valid]
        r=side[p['identity'],p['decision']];inds=[i for i,m in enumerate(r['native_real_obj_mask']) if m]
        j=max(inds,key=lambda i:r['native_ground_logits'][i]) if inds else None
        b=[r['native_query_locs_mtu3d'][j][i] for i in [0,2,1,3,5,4]] if j is not None else None
        selected=r['readout_point_selected'];assert selected==(r['winner'] is not None and p['decision']>=4)
        c=r['bbox_winner']['center_habitat']+r['bbox_winner']['size_habitat'] if selected else b
        targets=p['visible_target_ids'];assert all((ids==i).any() for i in targets),(p['identity'],p['decision'],'target lost by grid or labels')
        a=evaluate(inside(x,b),ids,targets);v=evaluate(inside(x,c),ids,targets)
        if not selected:assert a==v
        result.append(dict(identity=p['identity'],decision=p['decision'],scene=p['scene'],category=p['category'],step=p['step'],visible=bool(targets),point_selected=selected,reference_points=len(ids),ignored_unlabelled=ignored,gt_sha256=p['gt_sha256'],baseline=a,point=v))
        (H/'status.json').write_text(json.dumps(dict(stage='scoring',completed=k+1,total=1010,elapsed_s=time.time()-start)))
    assert sum(r['visible'] for r in result)==661
    (out/'state_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
    visible=[r for r in result if r['visible']];scenes=sorted({r['scene'] for r in result});si={s:i for i,s in enumerate(scenes)}
    metrics=[('mean_overlap',lambda d:d['overlap']),('success25',lambda d:float(d['overlap']>.25)),('success50',lambda d:float(d['overlap']>.5)),('precision',lambda d:d['precision']),('recall',lambda d:d['recall'])]
    summary=dict(states=1010,visible=661,scenes=36,episodes=len({r['identity'] for r in result}),point_selected=sum(r['point_selected'] for r in result),tests_passed=5,metrics={},no_target_selected_points={g:sum(r[g]['category']['selected'] for r in result if not r['visible']) for g in ['baseline','point']})
    rng=np.random.default_rng(42);counts=np.array([(sum(r['scene']==s for r in visible)) for s in scenes]);weights=np.bincount(rng.integers(0,36,size=360000),minlength=36) if False else rng.multinomial(36,np.ones(36)/36,size=10000)
    # Multinomial counts represent a scene draw with replacement; the same draw is used for both arms.
    for scope in ['instance','category']:
        summary['metrics'][scope]={}
        for name,func in metrics:
            totals=np.zeros((36,2))
            for r in visible:
                for j,g in enumerate(['baseline','point']):totals[si[r['scene']],j]+=func(r[g][scope])
            value=totals.sum(0)/counts.sum();rep=(weights@totals)/(weights@counts)[:,None];delta=rep[:,1]-rep[:,0]
            macro=np.mean(totals[counts>0]/counts[counts>0,None],axis=0)
            summary['metrics'][scope][name]=dict(baseline=float(value[0]),point=float(value[1]),difference=float(value[1]-value[0]),difference_ci95=np.quantile(delta,[.025,.975]).tolist(),scene_equal_weight=macro.tolist())
    summary['per_category']={cat:{g:float(np.mean([r[g]['instance']['overlap'] for r in visible if r['category']==cat])) for g in ['baseline','point']} for cat in sorted({r['category'] for r in result})}
    manifest=json.loads((A/'visualization_r1/cases_manifest.json').read_text());aud={(r['identity'],r['decision']):r for r in loadrows(A/'cluster_diagnosis_r1/cluster_audit.jsonl') if r.get('target')};diag=[]
    for case in manifest['cases']:
        p=next(p for p in panel if p['identity']==case['identity'] and p['decision']==case['decision']);a=aud[p['identity'],p['decision']];z=np.load(a['file']);x,ids=cloud(Path(p['gt_path']));valid=np.isin(ids,[i for i in p['seen_ids'] if i>=0]);x=x[valid];ids=ids[valid]
        points=z['world'][z[f'cluster_{int(z["winner_index"])}_indices']];d,_=cKDTree(points).query(x,distance_upper_bound=.10)
        inds=np.flatnonzero(z['native_real_obj_mask']);j=inds[np.argmax(z['native_ground_logits'][inds])];b=z['native_query_locs_mtu3d'][j][[0,2,1,3,5,4]]
        diag.append(dict(identity=p['identity'],decision=p['decision'],category=p['category'],cluster_n=len(points),baseline=evaluate(inside(x,b),ids,p['visible_target_ids']),actual_cluster=evaluate(np.isfinite(d),ids,p['visible_target_ids']),scope='Outcome-selected three-case diagnosis, unequal representation, not aggregate evidence'))
    (out/'three_case_diagnosis.json').write_text(json.dumps(diag,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2))
    (H/'status.json').write_text(json.dumps(dict(stage='complete',elapsed_s=time.time()-start,summary=summary),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
