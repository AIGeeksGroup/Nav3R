"""Independent vectorized corner IoU audit and paired readout diagnostics."""
import hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent

def overlap(box, targets):
    a=np.asarray(box,dtype=float);b=np.asarray(targets,dtype=float)
    if not len(b):return np.zeros(0)
    lo=np.maximum(a[:3]-a[3:]/2,b[:,:3]-b[:,3:]/2)
    hi=np.minimum(a[:3]+a[3:]/2,b[:,:3]+b[:,3:]/2)
    v=np.prod(np.maximum(hi-lo,0),axis=1)
    return v/(np.prod(a[3:])+np.prod(b[:,3:],axis=1)-v)

def main():
    panel=json.loads((P/'panel.json').read_text())
    side={(r['identity'],r['decision']):r for r in (json.loads(x) for x in (P/'replay_full_r1/deployment_shard00.jsonl').read_text().splitlines())}
    scores={(r['identity'],r['decision']):r for r in (json.loads(x) for x in (P/'scores_full_v2/state_metrics.jsonl').read_text().splitlines())}
    gt={s:json.loads((P/'gt_boxes_glb_v3'/f'{s}.json').read_text()) for s in {p['scene'] for p in panel}}
    error=0; visible=[]; selected=[]; absent=[]
    for p in panel:
        key=(p['identity'],p['decision']);r=side[key];saved=scores[key]
        boxes=[gt[p['scene']]['objects'][str(k)]['center']+gt[p['scene']]['objects'][str(k)]['size'] for k in p['visible_target_ids']]
        ix=[i for i,v in enumerate(r['native_real_obj_mask']) if v]
        i=max(ix,key=lambda j:r['native_ground_logits'][j]) if ix else None
        nb=[r['native_query_locs_mtu3d'][i][j] for j in [0,2,1,3,5,4]] if i is not None else None
        cb=r['winner']['center_habitat']+r['winner']['size_habitat'] if r['readout_point_selected'] else nb
        bmax=float(overlap(nb,boxes).max(initial=0)) if nb is not None else 0
        cmax=float(overlap(cb,boxes).max(initial=0)) if cb is not None else 0
        error=max(error,abs(saved['baseline']-bmax),abs(saved['correct']-cmax))
        assert abs(saved['baseline']-bmax)<1e-12 and abs(saved['correct']-cmax)<1e-12
        row=dict(identity=p['identity'],decision=p['decision'],scene=p['scene'],baseline=bmax,correct=cmax,selected=r['readout_point_selected'])
        if boxes:
            visible.append(row)
            if r['readout_point_selected']:
                b=np.asarray(boxes);center=np.asarray(cb[:3])
                row.update(q=r['winner']['q'],point_center_in_any_gt=bool(np.any(np.all(np.abs(b[:,:3]-center)<=b[:,3:]/2,axis=1))),
                           point_nearest_gt_center_m=float(np.linalg.norm(b[:,:3]-center,axis=1).min()),
                           native_nearest_gt_center_m=float(np.linalg.norm(b[:,:3]-np.asarray(nb[:3]),axis=1).min()) if nb else None,
                           point_to_best_overlap_gt_volume_ratio=float(np.prod(cb[3:])/np.prod(b[np.argmax(overlap(cb,boxes)),3:])))
                selected.append(row)
        elif r['readout_point_selected']:absent.append(row)
    paired={}
    for t in [.25,.5]:
        rescue=sum(r['baseline']<t<=r['correct'] for r in visible)
        harm=sum(r['correct']<t<=r['baseline'] for r in visible)
        b=sum(r['baseline']>=t for r in visible);c=sum(r['correct']>=t for r in visible)
        assert c-b==rescue-harm
        paired[str(t)]=dict(n_visible=len(visible),baseline_hits=b,correct_hits=c,rescue=rescue,harm=harm,net=c-b)
    result=dict(independent_all_states=len(panel),max_iou_error=error,paired=paired,
                selected_visible=len(selected),selected_no_visible=len(absent),
                point_center_inside_gt=sum(r['point_center_in_any_gt'] for r in selected),
                median_point_gt_center_m=float(np.median([r['point_nearest_gt_center_m'] for r in selected])),
                median_native_gt_center_m=float(np.median([r['native_nearest_gt_center_m'] for r in selected if r['native_nearest_gt_center_m'] is not None])),
                median_volume_ratio=float(np.median([r['point_to_best_overlap_gt_volume_ratio'] for r in selected])),
                median_q=float(np.median([r['q'] for r in selected])),
                note='Readout pairing/box geometry diagnostic, not a causal explanation or navigation test',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest=P/'scores_verification_v1';assert not dest.exists();dest.mkdir()
    (dest/'verification.json').write_text(json.dumps(result,indent=2))
    (dest/'selected_state_diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
