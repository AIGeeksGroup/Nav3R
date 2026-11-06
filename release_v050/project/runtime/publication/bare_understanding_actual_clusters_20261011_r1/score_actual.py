"""Compare actual native support masks vs actual original selected clusters."""
import argparse,glob,importlib.util,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent;P=H.parent
SRC=P/'bare_redo_und_readout_20261007_r1';sys.path.insert(0,str(SRC))
import und_readout_common_v1_1 as U
spec=importlib.util.spec_from_file_location('point_metrics',P/'bare_understanding_point_overlap_20261011_r1/score_points.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    replay=Path(a.replay);out=Path(a.out);assert not out.exists();out.mkdir();(out/'point_sets').mkdir()
    M.tests();panel=json.loads((H/'panel.json').read_text());sel,_=U.load_selection();idx=U.route_index(sorted(glob.glob(str(U.ROUTE/'runs/*_chunk*'))),sel)
    side={(r['identity'],r['decision']):r for r in M.loadrows(replay/'deployment.jsonl')};old={(r['identity'],r['decision']):r for r in M.loadrows(H/'old_deployment.jsonl')}
    result=[];f=(out/'state_scores.jsonl').open('x')
    for p in panel:
        k=(p['identity'],p['decision']);e=idx[k[0]];sup=e['pairs'][k[1]]['support'];support=Path(sup['support_path']);assert M.sha(support)==sup['support_sha256']
        z=np.load(support);pts=z['points_mtu_xzy'][:,[0,2,1]].astype(np.float32);shape=z['mask_shape'];mask=np.unpackbits(z['mask_packed'],axis=0)[:int(shape[0])].astype(bool)
        assert mask.shape==tuple(shape) and len(pts)==mask.shape[0] and np.isfinite(pts).all()
        r=side.get(k)
        if r is None:
            assert not old[k]['readout_point_selected'],'missing selected-cluster state'
            r=dict(native_query_locs_mtu3d=old[k]['native_query_locs_mtu3d'],native_real_obj_mask=old[k]['native_real_obj_mask'],native_ground_logits=old[k]['native_ground_logits'],point_selected=False,winner=None,map_sha=None,package_sha=None)
        inds=[i for i,m in enumerate(r['native_real_obj_mask']) if m];j=max(inds,key=lambda i:r['native_ground_logits'][i]) if inds else None
        assert j is None or j<mask.shape[1]
        base=pts[mask[:,j]] if j is not None else np.empty((0,3),np.float32)
        if j is not None:assert np.allclose(z['boxes_mtu_xzy'][j],r['native_query_locs_mtu3d'][j],atol=1e-5,rtol=0),'candidate mask index not aligned'
        point=base
        if r['point_selected']:
            cp=Path(r['cluster_path']);assert M.sha(cp)==r['cluster_sha256'];point=np.load(cp)['selected_world'];assert len(point)==r['winner']['n']
        gt=Path(p['gt_path']);assert M.sha(gt)==p['gt_sha256'];x,ids=M.cloud(gt);valid=np.isin(ids,[i for i in p['seen_ids'] if i>=0]);x=x[valid];ids=ids[valid];targets=p['visible_target_ids'];assert all((ids==t).any() for t in targets)
        ds={arm:cKDTree(pred).query(x,k=1)[0] if len(pred) else np.full(len(x),np.inf) for arm,pred in [('baseline',base),('point',point)]}
        measures={str(radius):{arm:M.evaluate(ds[arm]<=radius,ids,targets) for arm in ds} for radius in [.05,.10,.15]}
        if not r['point_selected']:assert measures['0.1']['baseline']==measures['0.1']['point']
        dest=out/'point_sets'/f'{k[0]}_{k[1]:04d}.npz';np.savez_compressed(dest,baseline_actual_points=base,point_actual_points=point,reference_points=x,reference_instance=ids,baseline_reference_mask=ds['baseline']<=.10,point_reference_mask=ds['point']<=.10,target_ids=np.array(targets))
        rec=dict(identity=k[0],decision=k[1],scene=p['scene'],category=p['category'],step=p['step'],visible=bool(targets),point_selected=r['point_selected'],baseline_point_n=len(base),point_point_n=len(point),native_candidate_index=j,support_sha256=sup['support_sha256'],gt_sha256=p['gt_sha256'],point_sets_path=str(dest),point_sets_sha256=M.sha(dest),old_selection_equal=r['point_selected']==old[k]['readout_point_selected'],old_map_equal=r['map_sha']==old[k]['map_sha256'],old_package_equal=r['package_sha']==old[k]['package_sha256'],metrics=measures)
        result.append(rec);f.write(json.dumps(rec)+'\n');f.flush()
    f.close();assert len(result)==1010 and len({(r['identity'],r['decision']) for r in result})==1010
    vis=[r for r in result if r['visible']];assert len(vis)==661
    scenes=sorted({r['scene'] for r in result});counts=np.array([sum(r['scene']==s for r in vis) for s in scenes]);weights=np.random.default_rng(42).multinomial(len(scenes),np.ones(len(scenes))/len(scenes),size=10000)
    summary=dict(states=1010,visible=661,scenes=36,episodes=180,point_selected=sum(r['point_selected'] for r in result),old_selection_differences=sum(not r['old_selection_equal'] for r in result),old_map_differences=sum(not r['old_map_equal'] for r in result),old_package_differences=sum(not r['old_package_equal'] for r in result),radii={})
    funcs={'overlap':lambda d:d['overlap'],'success25':lambda d:float(d['overlap']>.25),'success50':lambda d:float(d['overlap']>.5),'precision':lambda d:d['precision'],'recall':lambda d:d['recall']}
    for radius in ['0.05','0.1','0.15']:
        summary['radii'][radius]={}
        for scope in ['instance','category']:
            summary['radii'][radius][scope]={}
            for name,func in funcs.items():
                totals=np.array([[sum(func(r['metrics'][radius][arm][scope]) for r in vis if r['scene']==s) for arm in ['baseline','point']] for s in scenes]);v=totals.sum(0)/counts.sum();rep=(weights@totals)/(weights@counts)[:,None]
                summary['radii'][radius][scope][name]=dict(baseline=float(v[0]),point=float(v[1]),difference=float(v[1]-v[0]),ci95=np.quantile(rep[:,1]-rep[:,0],[.025,.975]).tolist(),scene_equal_weight=np.mean(totals[counts>0]/counts[counts>0,None],axis=0).tolist())
    summary['per_category']={cat:{arm:float(np.mean([r['metrics']['0.1'][arm]['instance']['overlap'] for r in vis if r['category']==cat])) for arm in ['baseline','point']} for cat in sorted({r['category'] for r in result})}
    summary['no_visible_target']={arm:dict(states=349,reference_points_selected=sum(r['metrics']['0.1'][arm]['category']['selected'] for r in result if not r['visible'])) for arm in ['baseline','point']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
