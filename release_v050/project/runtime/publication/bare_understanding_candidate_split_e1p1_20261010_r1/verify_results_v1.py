"""Independent scalar AABB arithmetic and diagnostic decomposition; no parameter choice."""
import hashlib,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;S=H/'scoring_r3'
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def overlap(a,b):
    # Deliberately independent scalar implementation, not imported scorer helper.
    inter=1.;va=1.;vb=1.
    for j in range(3):
        inter*=max(0.,min(a[j]+a[j+3]/2,b[j]+b[j+3]/2)-max(a[j]-a[j+3]/2,b[j]-b[j+3]/2))
        va*=a[j+3];vb*=b[j+3]
    return inter/(va+vb-inter) if va+vb>inter else 0.
def box(w):return w['center_habitat']+w['size_habitat']
def metrics(rs,arm):
    v=np.array([r[arm] for r in rs]);return [float((v>=.25).mean()),float((v>=.5).mean()),float(v.mean())]
def paired(rs,a,b):
    av=np.array([r[a] for r in rs]);bv=np.array([r[b] for r in rs])
    return {str(t):dict(rescue=int(((av<t)&(bv>=t)).sum()),harm=int(((av>=t)&(bv<t)).sum()),net=int((bv>=t).sum()-(av>=t).sum())) for t in [.25,.5]}
def ap_independent(pred,truth,threshold):
    matched={k:set() for k in truth};tp=[]
    for score,stable,frame,b in sorted(pred,key=lambda p:(-p[0],p[1])):
        ov=[overlap(b,t) for t in truth[frame]];k=max(range(len(ov)),key=lambda i:ov[i]) if ov else None
        hit=k is not None and ov[k]>=threshold and k not in matched[frame]
        tp.append(int(hit))
        if hit:matched[frame].add(k)
    total=sum(map(len,truth.values()));cum=np.cumsum(tp);pr=cum/np.arange(1,len(tp)+1)
    env=np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    return dict(ap=float(np.dot(tp,env)/total),recall=float(sum(tp)/total),tp=int(sum(tp)),fp=int(len(tp)-sum(tp)),gt=total,predictions=len(tp))
def main():
    out=H/'verification_v1';assert not out.exists();out.mkdir()
    panel=json.loads((H/'panel.json').read_text());side=rows(H/'replay_full_r1/deployment_shard00.jsonl');by={(r['identity'],r['decision']):r for r in side}
    state_by={a:{(r['identity'],r['decision']):r for r in rows(S/n/'state_metrics.jsonl')} for a,n in [('legacy','scores_mean_v2'),('split','scores_bbox_v2')]}
    summary={a:json.loads((S/n/'summary.json').read_text()) for a,n in [('legacy','scores_mean_v2'),('split','scores_bbox_v2')]}
    scenes=sorted({r['scene'] for r in panel});gt={s:json.loads((H/'gt_boxes_glb_v3'/f'{s}.json').read_text()) for s in scenes}
    values=[];diag=[];allp=[];cats=sorted({p['category'] for p in panel})
    detections={a:{c:[] for c in cats} for a in ['baseline','legacy','split']};truth={c:{} for c in cats}
    for p in panel:
        k=(p['identity'],p['decision']);r=by[k]
        tb=[gt[p['scene']]['objects'][str(i)]['center']+gt[p['scene']]['objects'][str(i)]['size'] for i in p['visible_target_ids']]
        inds=[i for i,m in enumerate(r['native_real_obj_mask']) if m]
        best=max(inds,key=lambda i:r['native_ground_logits'][i]) if inds else None
        bb=[r['native_query_locs_mtu3d'][best][j] for j in [0,2,1,3,5,4]] if best is not None else None
        boxes=dict(baseline=bb,legacy=box(r['legacy_bbox_winner']) if r['legacy_readout_point_selected'] else bb,
                   split=box(r['winner']) if r['readout_point_selected'] else bb)
        frame=f"{p['identity']}:{p['decision']:04d}";truth[p['category']][frame]=tb
        native=[]
        for i in inds:
            b=[r['native_query_locs_mtu3d'][i][j] for j in [0,2,1,3,5,4]]
            q=1/(1+math.exp(-(.3573775190704389*r['native_ground_logits'][i]-1.1643000513971726)))
            native.append((q,f'{frame}:n{i:04d}',frame,b))
        for a in ['baseline','legacy','split']:
            pred=list(native)
            chosen=r['legacy_readout_point_selected'] if a=='legacy' else r['readout_point_selected'] if a=='split' else False
            if chosen:
                q=r['legacy_winner']['q'] if a=='legacy' else r['winner']['q'];pred.append((q,f'{frame}:point',frame,boxes[a]))
            detections[a][p['category']].extend(sorted(pred,key=lambda p:(-p[0],p[1]))[:100])
        v={a:max((overlap(b,t) for t in tb),default=0.) if b is not None else 0. for a,b in boxes.items()}
        rec=dict(identity=p['identity'],decision=p['decision'],scene=p['scene'],category=p['category'],visible=bool(tb),**v)
        for a in ['legacy','split']:
            stored=state_by[a][k];assert stored['visible']==bool(tb)
            assert abs(stored['baseline']-v['baseline'])<1e-12 and abs(stored['correct']-v[a])<1e-12,k
        values.append(rec)
        cps=r['deployment_audit']['proposals'];oracle=max((max((overlap(box(c),t) for t in tb),default=0.) for c in cps),default=0.)
        d=dict(rec,legacy_selected=r['legacy_readout_point_selected'],split_selected=r['readout_point_selected'],child_oracle=oracle,
               audit=r['deployment_audit'])
        if tb and r['readout_point_selected']:
            w=r['winner'];wb=box(w);t=max(tb,key=lambda t:overlap(wb,t));vol=float(np.prod(wb[3:]));tv=float(np.prod(t[3:]))
            d.update(q=w['q'],volume_ratio=vol/tv,seed_native_index=w['seed_native_index'],child_n=w['n'],parent_rank=w['parent_rank'])
        diag.append(d)
        for c in cps:
            assert c['retained_fraction']>=.95 and c['n']>=30 and c['confidence_recomputed']
            allp.append(dict(q=c['q'],n=c['n'],untrimmed_n=c['untrimmed_n'],retained=c['retained_fraction'],trim_k=c['trim_k'],seeded=c['seed_native_index'] is not None))
    visible=[r for r in values if r['visible']];assert len(values)==1010 and len(visible)==661 and len(scenes)==36
    mainmetrics={a:metrics(visible,a) for a in ['baseline','legacy','split']}
    for a in ['legacy','split']:
        assert np.allclose(mainmetrics['baseline'],summary[a]['localization']['micro'][0],atol=1e-12)
        assert np.allclose(mainmetrics[a],summary[a]['localization']['micro'][1],atol=1e-12)
        for t in ['0.25','0.5']:
            assert summary[a]['detection'][t]['category_macro'][0]==summary['legacy']['detection'][t]['category_macro'][0]
    detcheck={}
    for t in [.25,.5]:
        detcheck[str(t)]={}
        for c in cats:
            detcheck[str(t)][c]={}
            for a in ['baseline','legacy','split']:
                d=ap_independent(detections[a][c],truth[c],t);detcheck[str(t)][c][a]=d
                orig=summary['split' if a=='split' else 'legacy']['detection'][str(t)]['per_category'][c]['baseline' if a=='baseline' else 'correct']
                assert all(abs(d[k]-orig[k])<1e-10 for k in d),(a,c,t,d,orig)
    sums=np.zeros((36,3,3));counts=np.zeros(36)
    for r in visible:
        i=scenes.index(r['scene']);counts[i]+=1
        for j,a in enumerate(['baseline','legacy','split']):sums[i,j]+=[r[a]>=.25,r[a]>=.5,r[a]]
    rng=np.random.default_rng(42);w=rng.multinomial(36,np.ones(36)/36,size=10000)
    boots=np.einsum('bs,sak->bak',w,sums)/(w@counts)[:,None,None]
    cis={label:np.percentile(boots[:,b]-boots[:,a],[2.5,97.5],axis=0).tolist() for label,a,b in [('legacy-baseline',0,1),('split-baseline',0,2),('split-legacy',1,2)]}
    cats=sorted({r['category'] for r in values})
    percat={c:dict(n=sum(r['category']==c for r in visible),metrics={a:metrics([r for r in visible if r['category']==c],a) for a in ['baseline','legacy','split']},
                 baseline_split=paired([r for r in visible if r['category']==c],'baseline','split'),legacy_split=paired([r for r in visible if r['category']==c],'legacy','split')) for c in cats}
    audits=[r['deployment_audit'] for r in side]
    fields=['parent_point_count','connected_child_point_count','small_fragment_points','trimmed_points','cap_dropped_children','cap_dropped_points','n_children_before_cap','n_children']
    totals={n:sum(a.get(n,0) for a in audits) for n in fields}
    selected=[r for r in diag if r['visible'] and r['split_selected']];bad=[r for r in selected if r['split']<.5];good=[r for r in selected if r['split']>=.5]
    harms=[r for r in selected if r['baseline']>=.5 and r['split']<.5]
    lost=[r for r in diag if r['visible'] and r['legacy']>=.5 and r['split']<.5]
    diagnostics=dict(selected_visible=len(selected),selected_good50=len(good),selected_bad50=len(bad),
          bad50_with_any_retained_child_good50=sum(r['child_oracle']>=.5 for r in bad),
          lost_vs_legacy_with_any_child_good50=sum(r['child_oracle']>=.5 for r in lost),
          lost_vs_legacy=len(lost),harm_vs_baseline_undersized_half_gt=sum(r['volume_ratio']<.5 for r in harms),
          harm_vs_baseline_oversized_twice_gt=sum(r['volume_ratio']>2 for r in harms),
          median_q_good50=float(np.median([r['q'] for r in good])) if good else None,
          median_q_bad50=float(np.median([r['q'] for r in bad])) if bad else None,
          oracle_child_union_with_baseline_good50=sum(max(r['baseline'],r['child_oracle'])>=.5 for r in diag if r['visible']),
          oracle_note='GT-assisted diagnostic upper bound within retained candidates; NOT deployable score or selection')
    aggregate=dict(passed=True,population=dict(states=1010,episodes=len({p['identity'] for p in panel}),scenes=36,visible=661),
       independent_scalar_iou_matches_all_states=True,independent_detection_matches=True,baseline_summaries_identical=True,localization=mainmetrics,ci95=cis,
       pairs=dict(baseline_legacy=paired(visible,'baseline','legacy'),baseline_split=paired(visible,'baseline','split'),legacy_split=paired(visible,'legacy','split')),
       per_category=percat,audit_point_membership_totals_not_unique_points=totals,
       child_count=len(allp),seeded_children=sum(p['seeded'] for p in allp),min_child_retention=min(p['retained'] for p in allp),
       diagnostics=diagnostics,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       inputs_sha256={str(p.relative_to(H)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'panel.json',H/'replay_full_r1/deployment_shard00.jsonl',S/'scores_mean_v2/summary.json',S/'scores_bbox_v2/summary.json']})
    (out/'verification.json').write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    (out/'state_recomputed.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in values))
    print(json.dumps(aggregate,indent=2))
if __name__=='__main__':main()
