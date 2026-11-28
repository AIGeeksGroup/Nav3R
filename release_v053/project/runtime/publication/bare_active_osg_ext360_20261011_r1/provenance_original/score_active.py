"""Independent, post-prediction semantic surface evaluation. Never imported by policy."""
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent; UND=H.parent/'bare_redo_und_route_20261007_r1'
sys.dont_write_bytecode=True
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(t,p)
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def voxel(x, labels=None):
    if not len(x): return x if labels is None else (x,labels)
    _,idx=np.unique(np.floor(x/.05).astype(np.int64),axis=0,return_index=True);idx=np.sort(idx)
    return x[idx] if labels is None else (x[idx],labels[idx])
def unproject(depth,semantic,pose):
    h,w=depth.shape;v,u=np.mgrid[0:h:4,0:w:4];v=v.ravel();u=u.ravel();z=depth[v,u]
    f=(w/2)/np.tan(np.radians(42)/2);ok=np.isfinite(z)&(z>.03)&(z<12.)
    xyz=np.stack(((u[ok]+.5-w/2)*z[ok]/f,-(v[ok]+.5-h/2)*z[ok]/f,-z[ok]),axis=1).astype(np.float32)
    return xyz@pose[:3,:3].T+pose[:3,3],semantic[v[ok],u[ok]].astype(np.int32)
def measures(pred,x,labels,targets,observed,radius):
    target=np.isin(labels,list(targets));n=len(pred)
    if n and len(x):
        d,j=cKDTree(x).query(pred);assigned=np.where(d<=radius,labels[j],-1)
    else: assigned=np.full(n,-1,dtype=np.int32)
    counts={int(i):int(c) for i,c in zip(*np.unique(assigned,return_counts=True))}
    dominant=max((counts.get(t,0) for t in targets),default=0)
    success=bool(observed and n>=50 and dominant>n*.5)
    p=voxel(pred);g=x[target]
    if len(p) and len(g):
        precision=float(np.mean(cKDTree(g).query(p)[0]<=radius))
        recall=float(np.mean(cKDTree(p).query(g)[0]<=radius))
    else: precision=recall=0.
    return dict(success=success,single_instance_purity=dominant/max(n,1),
        category_purity=sum(counts.get(t,0) for t in targets)/max(n,1),
        unmatched_fraction=counts.get(-1,0)/max(n,1),prediction_n=n,
        precision=precision,recall=recall,f1=2*precision*recall/max(precision+recall,1e-12),counts=counts)
def tests():
    x=np.array([[0.,0.,0.],[2.,0.,0.]],np.float32);lab=np.array([7,0])
    p=np.zeros((50,3),np.float32)
    a=measures(p,x,lab,{7},True,.1);assert a['success'] and a['f1']==1
    p[25:]=[2,0,0];b=measures(p,x,lab,{7},True,.1);assert not b['success'] and b['single_instance_purity']==.5
    assert not measures(np.zeros((49,3)),x,lab,{7},True,.1)['success']
    assert not measures(np.zeros((50,3)),x,lab,{7},False,.1)['success']
    assert measures(np.empty((0,3)),x,lab,{7},True,.1)['f1']==0
    assert measures(np.ones((50,3))*10,x,lab,{7},True,.1)['unmatched_fraction']==1
    d=np.ones((360,640),np.float32);s=np.ones_like(d,np.int32)
    xyz,ids=unproject(d,s,np.eye(4,dtype=np.float32));assert len(xyz)==14400 and np.all(xyz[:,2]==-1)
    return dict(passed=True,checks=7)
def records(run):
    out={}
    for f in (run/'rollout').glob('records_*.jsonl'):
        for line in f.open():
            r=json.loads(line)
            if r.get('status')=='complete':
                assert r['identity_sha256'] not in out;out[r['identity_sha256']]=r
    return out
def evaluate_run(run,gpu):
    assert gpu in (4,6,7) and os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    out=run/'semantic_scores_r1';out.mkdir(exist_ok=False)
    frozen=json.loads((H/'freeze.json').read_text());assert sha(UND/'label_v3_2.py')==frozen['source_sha256'][str(UND/'label_v3_2.py')]
    L=load('_active_labeler',UND/'label_v3_2.py');V,_,_=L.v2_modules();cfg=L.semantic_config();scenes=Path(L.cfg()['und']['semantic_scene_root'])
    recs=records(run);rows=[json.loads(l) for l in (run/'understanding/active_decisions.jsonl').read_text().splitlines()]
    assert len({(r['identity'],r['decision']) for r in rows})==len(rows)
    results=[];audits=[]
    for ident,rec in recs.items():
        rr=sorted((r for r in rows if r['identity']==ident),key=lambda r:r['decision'])
        assert [r['decision'] for r in rr]==list(range(len(rec['decision_trace'])))
        selected={rr[-1]['decision']};seen_slots=set()
        for r in rr:
            step=int(rec['decision_trace'][r['decision']]['step']);slot=step//50
            if slot not in seen_slots: selected.add(r['decision']);seen_slots.add(slot)
        manifest=[json.loads(l) for l in Path(rr[0]['observed_frame_manifest']).read_text().splitlines()]
        assert [m['seq'] for m in manifest]==list(range(len(manifest)))
        targets,names=V.target_ids(rec['scene_id'],rec['object_category'])
        assets=list(scenes.glob(f"*-{rec['scene_id']}/{rec['scene_id']}.basis.glb"));assert len(assets)==1
        sim,planes=L.make_v3(assets[0],cfg,rec)
        objects={o.semantic_id:o for o in sim.semantic_scene.objects if o is not None}
        assert all(t in objects and objects[t].id==names[t] for t in targets)
        cloud=np.empty((0,3),np.float32);labels=np.empty(0,np.int32);seen=set();rendered=0
        try:
            for r in rr:
                if r['decision'] not in selected: continue
                for m in manifest[rendered:r['observed_frame_count']]:
                    path=Path(r['observed_frame_manifest']).parent.parent/'observed_frames'/ident/m['file']
                    assert sha(path)==m['file_sha256']
                    with np.load(path) as z:
                        pose=z['sensor_pose_c2w'];depth=z['depth'];rgb=z['rgb'];pos=z['agent_position']
                    assert hashlib.sha256(pose.tobytes()+depth.tobytes()).hexdigest()==m['key']
                    gt=V.render_pose(sim,pose,pos);delta=np.abs(gt['depth']-depth)
                    frac=float(np.mean((delta<=L.depth_tolerance(depth,.01))&(delta<=.02)))
                    assert frac>=.999,('semantic replay depth mismatch',ident,m['seq'],frac)
                    # A view of an unannotated wall may legitimately contain only background.
                    # Official ID mapping is checked at scene creation, never discard such views.
                    audits.append(dict(identity=ident,seq=m['seq'],depth_matching_fraction=frac,
                        semantic_nonzero_fraction=float(np.mean(gt['semantic']!=0)),frame_sha256=m['file_sha256']))
                    for t in targets:
                        if np.count_nonzero(gt['semantic']==t)>=231:seen.add(t)
                    xx,ll=unproject(gt['depth'],gt['semantic'],pose)
                    cloud,labels=voxel(np.concatenate([cloud,xx]),np.concatenate([labels,ll]))
                rendered=r['observed_frame_count']
                assert sha(r['points_path'])==r['points_sha256']
                with np.load(r['points_path']) as z: a=z['native_world'];b=z['selected_world']
                mm={str(d):{arm:measures(p,cloud,labels,targets,bool(seen),d) for arm,p in [('native',a),('deployed',b)]} for d in (.05,.1,.15)}
                if not r['point_selected']:assert mm['0.1']['native']==mm['0.1']['deployed']
                row=dict(identity=ident,scene=rec['scene_id'],category=rec['object_category'],decision=r['decision'],
                    step=int(rec['decision_trace'][r['decision']]['step']),last_natural_decision=r['decision']==rr[-1]['decision'],
                    observed=bool(seen),observed_instances=sorted(seen),point_selected=r['point_selected'],metrics=mm,
                    source_points_sha256=r['points_sha256'],reference_n=len(cloud),stop_called=rec['stop_called'],
                    final_dtg_m=rec.get('final_dtg_m'))
                results.append(row)
        finally:sim.close()
    with (out/'state_scores.jsonl').open('x') as f:
        for r in results:f.write(json.dumps(r,allow_nan=False)+'\n')
    save(out/'alignment_audit.json',dict(passed=True,frames=len(audits),min_depth_match=min(a['depth_matching_fraction'] for a in audits),rows=audits))
    save(out/'complete.json',dict(episodes=len(recs),states=len(results),primary_states=sum(r['last_natural_decision'] for r in results)))
def aggregate():
    out=H/'summary_r1';out.mkdir(exist_ok=False);rows=[]
    for arm in ('E1','e1p1'):
        for p in (H/arm/'runs').glob('*/semantic_scores_r1/state_scores.jsonl'):
            for line in p.open():r=json.loads(line);r['arm']=arm;rows.append(r)
    ends={(r['arm'],r['identity']):r for r in rows if r['last_natural_decision']}
    sel=json.loads((H/'selection36.json').read_text())['episodes'];assert len(ends)==72
    ids=[e['identity_sha256'] for e in sel];assert all((a,i) in ends for a in ('E1','e1p1') for i in ids)
    rng=np.random.default_rng(42);boot=rng.integers(0,36,(10000,36));summary=dict(episodes=72,scenes=36,primary='last_natural_decision_unconditional_success',radii={})
    for radius in ('0.05','0.1','0.15'):
        summary['radii'][radius]={}
        for key in ('success','single_instance_purity','category_purity','precision','recall','f1'):
            vals=np.array([[float(ends[a,i]['metrics'][radius]['deployed'][key]) for a in ('E1','e1p1')] for i in ids])
            diff=vals[:,1]-vals[:,0]
            summary['radii'][radius][key]=dict(baseline=float(vals[:,0].mean()),point=float(vals[:,1].mean()),difference=float(diff.mean()),ci95=np.quantile(diff[boot].mean(1),[.025,.975]).tolist())
    summary['observed_rate']={a:float(np.mean([ends[a,i]['observed'] for i in ids])) for a in ('E1','e1p1')}
    summary['observed_conditional_success']={a:dict(n=sum(ends[a,i]['observed'] for i in ids),
        successes=sum(ends[a,i]['metrics']['0.1']['deployed']['success'] for i in ids),
        rate=sum(ends[a,i]['metrics']['0.1']['deployed']['success'] for i in ids)/max(sum(ends[a,i]['observed'] for i in ids),1)) for a in ('E1','e1p1')}
    save(out/'summary.json',summary)
    with (out/'all_state_scores.jsonl').open('x') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['tests','run','aggregate']);ap.add_argument('--run',type=Path);ap.add_argument('--gpu',type=int);args=ap.parse_args()
    if args.mode=='tests': print(json.dumps(tests()))
    elif args.mode=='run':evaluate_run(args.run,args.gpu)
    else:aggregate()
