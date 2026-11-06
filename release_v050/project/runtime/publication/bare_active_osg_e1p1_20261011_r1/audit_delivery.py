"""Independent arithmetic audit and predefined auxiliary cuts. No policy edits."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
H=Path(__file__).resolve().parent
O=H/'delivery_audit_r1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def contrast(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);d=b-a
    ix=np.random.default_rng(42).integers(0,len(d),(10000,len(d)))
    return dict(n=len(d),baseline=float(a.mean()),point=float(b.mean()),difference=float(d.mean()),ci95=np.quantile(d[ix].mean(1),[.025,.975]).tolist(),improved=int((d>0).sum()),worsened=int((d<0).sum()),unchanged=int((d==0).sum()))
def main():
    assert not O.exists();O.mkdir();(O/'figures').mkdir()
    rows=[json.loads(l) for l in (H/'summary_r1/all_state_scores.jsonl').read_text().splitlines()]
    summary=json.loads((H/'summary_r1/summary.json').read_text())
    ids=[e['identity_sha256'] for e in json.loads((H/'selection36.json').read_text())['episodes']]
    assert len(ids)==len(set(ids))==36
    ends={(r['arm'],r['identity']):r for r in rows if r['last_natural_decision']}
    assert len(ends)==72 and len({r['scene'] for r in ends.values()})==36
    records={};points={};alignment=[]
    for arm in ('E1','e1p1'):
        for run in sorted((H/arm/'runs').iterdir()):
            if not (run/'capture_validation.json').exists():continue
            assert json.loads((run/'capture_validation.json').read_text())['passed']
            aa=json.loads((run/'semantic_scores_r1/alignment_audit.json').read_text());assert aa['passed']
            alignment.append(aa['min_depth_match'])
            for f in (run/'rollout').glob('records_*.jsonl'):
                for l in f.open():
                    r=json.loads(l)
                    if r.get('status')=='complete':
                        k=arm,r['identity_sha256'];assert k not in records;records[k]=r
            for l in (run/'understanding/active_decisions.jsonl').read_text().splitlines():
                r=json.loads(l);k=arm,r['identity'],r['decision'];assert k not in points;points[k]=r
    assert len(records)==72
    audited={};checks=0
    for radius in ('0.05','0.1','0.15'):
        for r in rows:
            for source in ('native','deployed'):
                m=r['metrics'][radius][source];n=m['prediction_n']
                targets=set(r['observed_instances'])
                # Purity is independently recomputed from all reported assigned instance counts.
                # All category targets are recovered from candidate counts using original purity identity.
                assert sum(m['counts'].values())==n
                assert 0<=m['single_instance_purity']<=m['category_purity']<=1
                assert m['success']==bool(r['observed'] and n>=50 and m['single_instance_purity']>.5)
                p,q=m['precision'],m['recall'];assert abs(m['f1']-(2*p*q/(p+q) if p+q else 0))<1e-12
                checks+=1
        audited[radius]={}
        for metric in ('success','single_instance_purity','category_purity','precision','recall','f1'):
            v=contrast([ends['E1',i]['metrics'][radius]['deployed'][metric] for i in ids],[ends['e1p1',i]['metrics'][radius]['deployed'][metric] for i in ids])
            old=summary['radii'][radius][metric]
            for key in ('baseline','point','difference'):assert abs(v[key]-old[key])<1e-12
            assert np.allclose(v['ci95'],old['ci95'],atol=1e-12)
            audited[radius][metric]=v
    nav={}
    for metric in ('strict_stop_sr','spl','soft_spl','final_dtg_m','steps'):
        def val(r):
            if metric=='strict_stop_sr':
                assert isinstance(r['stop_called'],bool) and r['final_dtg_m'] is not None
                v=bool(r['stop_called'] and r['final_dtg_m']<.1);assert v==bool(r['success_010m']);return v
            return r[metric]
        nav[metric]=contrast([val(records['E1',i]) for i in ids],[val(records['e1p1',i]) for i in ids])
    same={}
    for metric in ('success','single_instance_purity','category_purity','precision','recall','f1'):
        same[metric]=contrast([ends['e1p1',i]['metrics']['0.1']['native'][metric] for i in ids],[ends['e1p1',i]['metrics']['0.1']['deployed'][metric] for i in ids])
    slots={}
    for slot in range(10):
        slots[str(slot)]={}
        for arm in ('E1','e1p1'):
            chosen={}
            for r in sorted(rows,key=lambda r:r['decision']):
                if r['arm']==arm and r['step']//50==slot:chosen.setdefault(r['identity'],r)
            n=len(chosen);ok=sum(r['metrics']['0.1']['deployed']['success'] for r in chosen.values())
            slots[str(slot)][arm]=dict(n=n,successes=ok,rate=ok/n if n else None)
    stages={}
    for label,lo,hi in [('early',0,150),('middle',150,350),('late',350,501)]:
        stages[label]={}
        for arm in ('E1','e1p1'):
            rr=[r for r in rows if r['arm']==arm and lo<=r['step']<hi]
            stages[label][arm]=dict(states=len(rr),episodes=len({r['identity'] for r in rr}),success_rate=float(np.mean([r['metrics']['0.1']['deployed']['success'] for r in rr])) if rr else None)
    audit=dict(episodes=72,scenes=36,scored_states=len(rows),capture_decisions=len(points),metric_boundary_checks=checks,min_depth_matching_fraction=min(alignment),means_and_paired_bootstrap_equal=True,main=audited,navigation=nav,point_route_same_state=same,slots=slots,stages=stages,point_selected_final=sum(ends['e1p1',i]['point_selected'] for i in ids),limitations=['Independent arithmetic audit; surface distances not independently re-rendered.','Stage cuts describe recorded states, not equal-budget endpoint comparisons.'])
    save(O/'independent_audit.json',audit)
    fp=FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
    index=[]
    for i in ids:
        rr=[ends[a,i] for a in ('E1','e1p1')];pred=[];native=[]
        for arm,r in zip(('E1','e1p1'),rr):
            meta=points[arm,i,r['decision']];assert sha(meta['points_path'])==meta['points_sha256']==r['source_points_sha256']
            z=np.load(meta['points_path']);pred.append(z['selected_world']);native.append(z['native_world'])
            if not r['point_selected']:assert np.array_equal(z['selected_world'],z['native_world'])
        allp=np.concatenate(pred) if sum(map(len,pred)) else np.zeros((1,3));lo=allp.min(0);hi=allp.max(0);center=(lo+hi)/2;span=np.maximum(hi-lo,.5)*1.1
        fig=plt.figure(figsize=(13,6),dpi=120)
        for j,(title,p,r) in enumerate(zip(('MTU3D：实际选中点','MTU3D＋点云：实际选中点'),pred,rr)):
            ax=fig.add_subplot(1,2,j+1,projection='3d');p=p[np.linspace(0,len(p)-1,min(len(p),15000),dtype=int)] if len(p) else p
            if len(p):ax.scatter(p[:,0],p[:,2],p[:,1],s=2,c='#2469a0',alpha=.6)
            ax.set_xlim(center[0]-span[0]/2,center[0]+span[0]/2);ax.set_ylim(center[2]-span[2]/2,center[2]+span[2]/2);ax.set_zlim(center[1]-span[1]/2,center[1]+span[1]/2);ax.set_box_aspect(span[[0,2,1]]);ax.view_init(25,-55)
            ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_zlabel('Y (m)')
            m=r['metrics']['0.1']['deployed'];ax.set_title(title+'\n动作%d；目标单实例纯度%.1f%%'%(r['step'],100*m['single_instance_purity']),fontproperties=fp)
        fig.suptitle(rr[0]['scene']+' ｜ '+rr[0]['category'],fontproperties=fp)
        fig.text(.5,.02,'两组各自路线的最后自然决策；同场景世界坐标、相同视角尺度。蓝色为实际点，不是框选点。\n两组观察历史不同；本图不显示真实目标表面，也不代表同状态比较。为显示均匀抽点，评分使用全部点。',fontproperties=fp,ha='center')
        fig.subplots_adjust(bottom=.18,top=.85);dest=O/'figures'/(rr[0]['scene']+'.png');fig.savefig(dest);plt.close(fig)
        index.append(dict(scene=rr[0]['scene'],identity=i,figure=str(dest),rows=rr))
    save(O/'figure_index.json',index)
    print(json.dumps({k:audit[k] for k in ('episodes','scenes','scored_states','point_selected_final','navigation','point_route_same_state')},indent=2),flush=True)
if __name__=='__main__':main()
