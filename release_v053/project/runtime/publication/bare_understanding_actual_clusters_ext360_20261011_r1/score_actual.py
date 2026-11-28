"""EXT360 copy (2026-10-11) of the original 2026-10-11 actual-clusters package file score_actual.py; string patches listed in build/build_manifest_clusters.json.
Route / selection / panel via ext_common (--route/--panel); old-sidecar checks replaced by natives == head cache; counts from the data;
--skip-point-sets for validation.  Metric definitions and bootstrap unchanged.
Compare actual native support masks vs actual original selected clusters."""
import argparse,glob,importlib.util,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent;P=H.parent
SRC=P/'bare_redo_und_readout_20261007_r1';sys.path.insert(0,str(SRC))
import und_readout_common_v1_1 as U
sys.path.insert(0,str(H));import ext_common as EXT
spec=importlib.util.spec_from_file_location('point_metrics',P/'bare_understanding_point_overlap_20261011_r1/score_points.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',required=True);ap.add_argument('--out',required=True);ap.add_argument('--route',required=True,choices=sorted(EXT.ROUTES));ap.add_argument('--panel',required=True);ap.add_argument('--expect-scenes',type=int,default=EXT.N_SCENES);ap.add_argument('--skip-point-sets',action='store_true');a=ap.parse_args()
    replay=Path(a.replay);out=Path(a.out).resolve();assert H in out.parents,'outputs only inside this package';assert not out.exists();out.mkdir();(out/'point_sets').mkdir()
    M.tests();route=EXT.use_route(a.route);panel=json.loads(Path(a.panel).read_text());sel,_=U.load_selection();idx=U.route_index(sorted(glob.glob(route['runs'])),sel)
    side={(r['identity'],r['decision']):r for r in M.loadrows(replay/'deployment.jsonl')};assert len(side)==len(M.loadrows(replay/'deployment.jsonl')),'duplicate deployment rows'
    result=[];f=(out/'state_scores.jsonl').open('x')
    for p in panel:
        k=(p['identity'],p['decision']);e=idx[k[0]];sup=e['pairs'][k[1]]['support'];support=Path(sup['support_path']);assert M.sha(support)==sup['support_sha256']
        z=np.load(support);pts=z['points_mtu_xzy'][:,[0,2,1]].astype(np.float32);shape=z['mask_shape'];mask=np.unpackbits(z['mask_packed'],axis=0)[:int(shape[0])].astype(bool)
        assert mask.shape==tuple(shape) and len(pts)==mask.shape[0] and np.isfinite(pts).all()
        r=side.get(k)
        hc=EXT.head_natives(e['pairs'][k[1]]['pair'],k[1])
        if r is None:
            r=dict(native_query_locs_mtu3d=hc['query_locs_mtu3d'].tolist(),native_real_obj_mask=hc['real_obj_mask'].tolist(),native_ground_logits=hc['baseline_ground_logits'].tolist(),point_selected=False,winner=None,map_sha=None,package_sha=None,native_source='head_cache_no_deployment_row')
        else:
            assert EXT.natives_equal(r,hc),('deployed native candidate arrays != head cache of the same decision',k)
        inds=[i for i,m in enumerate(r['native_real_obj_mask']) if m];j=max(inds,key=lambda i:r['native_ground_logits'][i]) if inds else None
        assert j is None or j<mask.shape[1]
        base=pts[mask[:,j]] if j is not None else np.empty((0,3),np.float32)
        if j is not None:assert np.allclose(z['boxes_mtu_xzy'][j],r['native_query_locs_mtu3d'][j],atol=1e-5,rtol=0),'candidate mask index not aligned'
        point=base
        if r['point_selected']:
            cp=Path(r['cluster_path']);assert M.sha(cp)==r['cluster_sha256'];point=np.load(cp)['selected_world'];assert len(point)==r['winner']['n']
        gt=Path(p['gt_path']);assert M.sha(gt)==p['gt_sha256'];x,ids=M.cloud(gt);valid=np.isin(ids,[i for i in p['seen_ids'] if i>=0]);x=x[valid];ids=ids[valid];targets=[t for t in p['visible_target_ids'] if (ids==t).any()];vanished=[t for t in p['visible_target_ids'] if t not in targets]  # ADDENDUM_2: unevaluable (no reference point after thinning)
        ds={arm:cKDTree(pred).query(x,k=1)[0] if len(pred) else np.full(len(x),np.inf) for arm,pred in [('baseline',base),('point',point)]}
        measures={str(radius):{arm:M.evaluate(ds[arm]<=radius,ids,targets) for arm in ds} for radius in [.05,.10,.15]}
        if not r['point_selected']:assert measures['0.1']['baseline']==measures['0.1']['point']
        dest=None if a.skip_point_sets else out/'point_sets'/f'{k[0]}_{k[1]:04d}.npz'
        if dest is not None:np.savez_compressed(dest,baseline_actual_points=base,point_actual_points=point,reference_points=x,reference_instance=ids,baseline_reference_mask=ds['baseline']<=.10,point_reference_mask=ds['point']<=.10,target_ids=np.array(targets))
        rec=dict(identity=k[0],decision=k[1],scene=p['scene'],category=p['category'],step=p['step'],visible=bool(targets),vanished_visible_targets=vanished,point_selected=r['point_selected'],baseline_point_n=len(base),point_point_n=len(point),native_candidate_index=j,support_sha256=sup['support_sha256'],gt_sha256=p['gt_sha256'],point_sets_path=None if dest is None else str(dest),point_sets_sha256=None if dest is None else M.sha(dest),native_source=r.get('native_source','deployment_replay'),map_sha=r['map_sha'],package_sha=r['package_sha'],metrics=measures)
        result.append(rec);f.write(json.dumps(rec)+'\n');f.flush()
    f.close();assert len(result)==len(panel) and len({(r['identity'],r['decision']) for r in result})==len(panel)
    vis=[r for r in result if r['visible']]
    scenes=sorted({r['scene'] for r in result});assert len(scenes)==a.expect_scenes,(len(scenes),a.expect_scenes);counts=np.array([sum(r['scene']==s for r in vis) for s in scenes]);weights=np.random.default_rng(42).multinomial(len(scenes),np.ones(len(scenes))/len(scenes),size=10000)
    summary=dict(states=len(result),visible=len(vis),scenes=len(scenes),episodes=len({r['identity'] for r in result}),point_selected=sum(r['point_selected'] for r in result),native_from_head_cache=sum(r['native_source']!='deployment_replay' for r in result),route=route,panel=str(Path(a.panel).resolve()),panel_sha256=M.sha(Path(a.panel)),radii={})
    funcs={'overlap':lambda d:d['overlap'],'success25':lambda d:float(d['overlap']>.25),'success50':lambda d:float(d['overlap']>.5),'precision':lambda d:d['precision'],'recall':lambda d:d['recall']}
    for radius in ['0.05','0.1','0.15']:
        summary['radii'][radius]={}
        for scope in ['instance','category']:
            summary['radii'][radius][scope]={}
            for name,func in funcs.items():
                totals=np.array([[sum(func(r['metrics'][radius][arm][scope]) for r in vis if r['scene']==s) for arm in ['baseline','point']] for s in scenes]);v=totals.sum(0)/counts.sum();rep=(weights@totals)/(weights@counts)[:,None]
                summary['radii'][radius][scope][name]=dict(baseline=float(v[0]),point=float(v[1]),difference=float(v[1]-v[0]),ci95=np.quantile(rep[:,1]-rep[:,0],[.025,.975]).tolist(),scene_equal_weight=np.mean(totals[counts>0]/counts[counts>0,None],axis=0).tolist())
    summary['per_category']={cat:{arm:float(np.mean([r['metrics']['0.1'][arm]['instance']['overlap'] for r in vis if r['category']==cat])) for arm in ['baseline','point']} for cat in sorted({r['category'] for r in result})}
    summary['no_visible_target']={arm:dict(states=len(result)-len(vis),reference_points_selected=sum(r['metrics']['0.1'][arm]['category']['selected'] for r in result if not r['visible'])) for arm in ['baseline','point']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
