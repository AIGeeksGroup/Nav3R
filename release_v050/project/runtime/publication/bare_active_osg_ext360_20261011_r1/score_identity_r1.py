"""Read-only instance association using a common robust location, never target-guided."""
from pathlib import Path
import hashlib,json,importlib.util
import numpy as np
H=Path(__file__).resolve().parent
O=H/'identity_match_r1'
import sys;sys.path.insert(0,str(H));import ext360_common as CB
D=H;SEL=H/'selection360.json';S=H/'summary_r1';EXPECT=360;PLAN=H/'PREREG_ACTIVE_EXT360_ZH.md';ARMDIR={'E1':'E1','e1p1':'e1p1'}
G=H.parent/'bare_understanding_iou_e1p1_20261009_r1/gt_boxes_glb_v3'
U=H.parent/'bare_redo_und_route_20261007_r1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def associate(point,objects):
    if point is None:return dict(id=None,reason='empty',distance=None)
    ids=[];centers=[];sizes=[]
    for k,v in objects.items():
        c=np.asarray(v['center'],float);s=np.asarray(v['size'],float)
        if c.shape!=(3,) or s.shape!=(3,) or not np.isfinite(c).all() or not np.isfinite(s).all() or np.any(s<0):continue
        ids.append(int(k));centers.append(c);sizes.append(s)
    if not ids:return dict(id=None,reason='no_valid_geometry',distance=None)
    c=np.asarray(centers);s=np.asarray(sizes)
    d=np.linalg.norm(np.maximum(np.abs(point-c)-s/2,0),axis=1)
    best=np.flatnonzero(d<=d.min()+1e-6)
    norm=np.linalg.norm((point-c)/np.maximum(s/2,.05),axis=1)
    tie=best[norm[best]<=norm[best].min()+1e-6]
    if len(tie)!=1:return dict(id=None,reason='ambiguous',distance=float(d.min()),tied_ids=[ids[j] for j in tie])
    j=int(tie[0]);return dict(id=ids[j],category=objects[str(ids[j])]['category'],reason='assigned',distance=float(d[j]),normalized_center_distance=float(norm[j]),box_center=c[j].tolist(),box_size=s[j].tolist())
def tests():
    a={'1':dict(center=[0,0,0],size=[2,2,2],category='chair')}
    assert associate(np.zeros(3),a)['id']==1
    assert associate(np.array([1.5,0,0]),a)['distance']==.5
    b=dict(a);b['2']=dict(center=[.5,0,0],size=[2,2,2],category='table')
    assert associate(np.zeros(3),b)['id']==1
    b['2']=a['1'];assert associate(np.zeros(3),b)['reason']=='ambiguous'
    assert associate(None,a)['reason']=='empty'
    assert associate(np.zeros(3),{})['reason']=='no_valid_geometry'
    return dict(passed=True,checks=6)
def comparison(a,b,scenes):
    a=np.asarray(a,float);b=np.asarray(b,float);d=b-a
    return dict(n=len(d),baseline=float(a.mean()),point=float(b.mean()),difference=float(d.mean()),ci95=CB.ci95(d,scenes),rescue=int(((a==0)&(b==1)).sum()),harm=int(((a==1)&(b==0)).sum()))
def main():
    assert not O.exists();O.mkdir(parents=True)
    freeze=json.loads((H/'freeze.json').read_text())
    assert sha(U/'label_v3_2.py')==freeze['source_sha256'][str(U/'label_v3_2.py')]
    save(O/'freeze.json',dict(code_sha256=sha(__file__),plan_sha256=sha(PLAN),plan_file=str(PLAN),data_root=str(D),selection_sha256=sha(SEL),bootstrap=CB.DESCRIPTION,tests=tests(),results_not_read_for_rule=True))
    spec=importlib.util.spec_from_file_location('_fixed_labeler',U/'label_v3_2.py');l=importlib.util.module_from_spec(spec);spec.loader.exec_module(l);v,_,_=l.v2_modules()
    source=[json.loads(x) for x in (S/'all_state_scores.jsonl').read_text().splitlines()]
    ends={(r['arm'],r['identity']):r for r in source if r['last_natural_decision']};assert len(ends)==2*EXPECT
    selected={}
    for arm in ('E1','e1p1'):
        for p in (D/ARMDIR[arm]/'runs').glob('*/understanding/active_decisions.jsonl'):
            done=CB.validated_complete_ids(p.parent.parent)
            for line in p.open():
                if not line.endswith('\n'):continue
                r=json.loads(line)
                if r['identity'] not in done:continue
                assert (arm,r['identity'],r['decision']) not in selected;selected[arm,r['identity'],r['decision']]=r
    rows=[];gt_sha={}
    for key,r in sorted(ends.items()):
        path=G/(r['scene']+'.json');objects=json.loads(path.read_text())['objects'];gt_sha[str(path)]=sha(path)
        targets,names=v.target_ids(r['scene'],r['category']);assert set(map(str,targets))<=set(objects)
        p=selected[key[0],key[1],r['decision']];assert sha(p['points_path'])==p['points_sha256']
        z=np.load(p['points_path']);out=dict(arm=key[0],identity=key[1],scene=r['scene'],decision=r['decision'],target_ids=sorted(targets),observed_ids=r['observed_instances'],point_selected=r['point_selected'],points_sha256=p['points_sha256'],sources={})
        for name,points in [('native',z['native_world']),('deployed',z['selected_world'])]:
            anchor=np.median(points,axis=0) if len(points) else None
            a=associate(anchor,objects);scores={}
            for radius in (.25,.5,.75):
                scores[str(radius)]=bool(a['id'] is not None and a['distance']<=radius and a['id'] in targets and a['id'] in r['observed_instances'])
            out['sources'][name]=dict(location=anchor.tolist() if anchor is not None else None,association=a,success=scores,n=len(points),geometry=r['metrics']['0.1'][name])
        if not r['point_selected']:assert out['sources']['native']==out['sources']['deployed']
        rows.append(out)
    by={(r['arm'],r['identity']):r for r in rows};sel=json.loads(SEL.read_text())['episodes'];ids=[e['identity_sha256'] for e in sel];assert len(ids)==EXPECT;sc=[e['scene_id'] for e in sel]
    report=dict(episodes=2*EXPECT,episodes_per_arm=EXPECT,scenes=len(set(sc)),bootstrap=CB.DESCRIPTION,main_radius=.5,radii={},same_state={},gt_sha256=gt_sha,notes='Independent identity-location proxy; not geometry-free semantic accuracy.')
    for rad in ('0.25','0.5','0.75'):
        report['radii'][rad]=comparison([by['E1',i]['sources']['deployed']['success'][rad] for i in ids],[by['e1p1',i]['sources']['deployed']['success'][rad] for i in ids],sc)
        report['same_state'][rad]=comparison([by['e1p1',i]['sources']['native']['success'][rad] for i in ids],[by['e1p1',i]['sources']['deployed']['success'][rad] for i in ids],sc)
    save(O/'per_episode.json',rows);save(O/'summary.json',report)
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    import argparse;ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,default=H);ap.add_argument('--selection',type=Path,default=H/'selection360.json')
    ap.add_argument('--summary',type=Path,default=H/'summary_r1');ap.add_argument('--out',type=Path,default=H)
    ap.add_argument('--expect',type=int,default=360);ap.add_argument('--arm-prefix',default='');a=ap.parse_args()
    D,SEL,S,EXPECT=a.data_root.resolve(),a.selection.resolve(),a.summary.resolve(),a.expect;O=a.out.resolve()/'identity_match_r1'
    ARMDIR={k:a.arm_prefix+k for k in ('E1','e1p1')};assert H in O.parents,('outputs only inside this package',O)
    main()
