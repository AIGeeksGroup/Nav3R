"""Frozen category-conditioned full-box metrics; CPU-only, no model changes.

Bootstrap replicates scenes with integer multiplicities. For detection each
replica has independent frame GT. Copies of each stable prediction are ranked
adjacently, so weighted TP/FP is exactly equivalent to explicit replication.
"""
import argparse
import hashlib
import json
import math
import time
import traceback
from pathlib import Path
import numpy as np
from metrics_v1 import iou, detection, tests

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'bare_understanding_iou_e1p1_20261009_r1'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def readrows(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def limit_detections(pred):
    return sorted(pred, key=lambda p: (-p['score'], p['stable_id']))[:100]


def ranked_matches(pred, truth, threshold, scenes):
    ranked = sorted(pred, key=lambda p: (-p['score'], p['stable_id']))
    used = {f: set() for f in truth}
    flags = []
    for p in ranked:
        overlaps = [iou(p['box'], b) for b in truth[p['frame']]]
        k = max(range(len(overlaps)), key=lambda j: overlaps[j]) if overlaps else None
        hit = k is not None and overlaps[k] >= threshold and k not in used[p['frame']]
        flags.append(hit)
        if hit: used[p['frame']].add(k)
    return np.asarray(flags, float), np.asarray([scenes[p['scene']] for p in ranked], int)


def weighted_detection(tp, ids, gt_counts, weights):
    w = weights[ids]
    n = float(weights @ gt_counts)
    if not n: return np.array([np.nan, np.nan])
    ct = np.cumsum(w * tp)
    cp = np.cumsum(w)
    precision = np.divide(ct, cp, out=np.zeros_like(ct), where=cp > 0)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return np.array([np.sum(w * tp * envelope) / n, (ct[-1] if len(ct) else 0) / n])


def selftest():
    result = tests()
    a = [0, 0, 0, 2, 2, 2]; far = [10, 0, 0, 2, 2, 2]
    pred = [dict(frame='s0', scene='s0', stable_id='a', box=far, score=.9),
            dict(frame='s1', scene='s1', stable_id='b', box=a, score=.8),
            dict(frame='s0', scene='s0', stable_id='c', box=a, score=.7),
            dict(frame='s0', scene='s0', stable_id='d', box=a, score=.6)]
    truth = {'s0': [a], 's1': [a]}
    tp, ids = ranked_matches(pred, truth, .25, {'s0': 0, 's1': 1})
    for w in ([1, 1], [2, 1], [0, 3], [3, 0]):
        p2 = []; g2 = {}
        for j, scene in enumerate(['s0', 's1']):
            for k in range(w[j]):
                frame = f'{scene}:{k}'; g2[frame] = truth[scene]
                for p in pred:
                    if p['scene'] == scene:
                        p2.append(dict(p, frame=frame, stable_id=p['stable_id']+f':{k}'))
        explicit = detection(p2, g2, .25)
        fast = weighted_detection(tp, ids, np.array([1, 1]), np.array(w))
        assert np.allclose(fast, [explicit['ap'], explicit['recall']], atol=1e-12)
    large = [dict(pred[0], stable_id=str(i), score=i/200) for i in range(150)]
    kept = limit_detections(large)
    assert len(kept)==100 and kept[0]['score']==149/200 and kept[-1]['score']==50/200
    return dict(result, weighted_replication_tests=4, max_detections_tests=1)


def interval(samples): return np.nanpercentile(samples, [2.5, 97.5], axis=0).tolist()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--geometry', choices=['mean','bbox'], required=True); args=ap.parse_args()
    status = dict(stage='validating_scoring', geometry=args.geometry, started=time.time())
    status_path = HERE/f'scoring_status_{args.geometry}_v2.json'
    def save(): status_path.write_text(json.dumps(status, indent=2))
    save()
    try:
        checks = selftest()
        assert json.loads((HERE/'same_run_validation.json').read_text())['passed']
        freeze = json.loads((HERE/'same_run_freeze.json').read_text())
        for name, expected in freeze['code_sha256'].items(): assert sha(HERE/name) == expected, name
        assert sha(HERE/'panel.json') == freeze['panel_sha256']
        panel = json.loads((HERE/'panel.json').read_text())
        side = readrows(HERE/'replay_full_r1/deployment_shard00.jsonl')
        by = {(r['identity'], r['decision']): r for r in side}
        assert len(by) == len(side)

        scenes = sorted({p['scene'] for p in panel}); si = {s: i for i, s in enumerate(scenes)}
        cats = sorted({p['category'] for p in panel})
        assert len(panel) == 1010 and len(scenes) == 36 and len(cats) == 6
        gt = {s: json.loads((HERE/'gt_boxes_glb_v3'/f'{s}.json').read_text()) for s in scenes}
        state = []; pred = {arm: {c: [] for c in cats} for arm in ['baseline', 'correct']}
        truth = {c: {} for c in cats}; gtcounts = {c: np.zeros(36) for c in cats}
        maxdet = 0; selected = 0; capped_states = 0; dropped = {'baseline':0, 'correct':0}
        for p in panel:
            r = by[(p['identity'], p['decision'])]
            assert r['scene'] == p['scene'] and r['category'] == p['category']
            assert r['readout_point_selected'] == (r['winner'] is not None and p['decision'] >= 4)
            frame = f"{p['identity']}:{p['decision']:04d}"; cat = p['category']
            boxes = []
            for k in p['visible_target_ids']:
                obj = gt[p['scene']]['objects'][str(k)]
                boxes.append(obj['center'] + obj['size']); iou(boxes[-1], boxes[-1])
            truth[cat][frame] = boxes; gtcounts[cat][si[p['scene']]] += len(boxes)
            native = []
            ql = r['native_query_locs_mtu3d']; mask = r['native_real_obj_mask']; logits = r['native_ground_logits']
            assert len(ql) == len(mask) == len(logits)
            for k in range(len(mask)):
                if not mask[k]: continue
                b = [ql[k][j] for j in [0, 2, 1, 3, 5, 4]]; iou(b, b)
                logit = logits[k]; assert math.isfinite(logit)
                score = 1/(1+math.exp(-(.3573775190704389*logit-1.1643000513971726)))
                native.append(dict(frame=frame, scene=p['scene'], stable_id=f'{frame}:n{k:04d}', box=b, score=score, logit=logit))
            correct_predictions = list(native)
            best = max(native, key=lambda x: x['logit'])['box'] if native else None
            cbest = best
            if r['readout_point_selected']:
                # BOTH arms use the exact same selected cluster and q in this one saved replay.
                w = r['winner']; geometry = w if args.geometry=='mean' else r['bbox_winner']
                cbest = geometry['center_habitat'] + geometry['size_habitat']; iou(cbest, cbest)
                assert 0 <= w['q'] <= 1 and w['q'] > max((x['score'] for x in native), default=0)
                correct_predictions.append(dict(frame=frame, scene=p['scene'], stable_id=f'{frame}:point', box=cbest, score=w['q']))
                selected += 1
            maxdet = max(maxdet, len(correct_predictions))
            capped_states += int(len(correct_predictions)>100)
            for arm, candidates in [('baseline',native),('correct',correct_predictions)]:
                retained = limit_detections(candidates)
                dropped[arm] += len(candidates)-len(retained)
                pred[arm][cat].extend(retained)
            values = {arm: max((iou(b, t) for t in boxes), default=0) if b is not None else 0
                      for arm, b in [('baseline', best), ('correct', cbest)]}
            state.append(dict(identity=p['identity'], decision=p['decision'], scene=p['scene'], category=cat, stage=p['stage'],
                              visible=bool(boxes), n_gt=len(boxes), point_selected=r['readout_point_selected'], **values))
        assert all(gtcounts[c].sum() > 0 for c in cats)
        out = HERE/f'scores_{args.geometry}_v2'; assert not out.exists(), 'do not overwrite scores'
        out.mkdir()
        (out/'scorer_freeze.json').write_text(json.dumps(dict(code_sha256=sha(Path(__file__)), tests=checks,
              protocol_sha256=sha(HERE/'PREREG_METRICS_ZH.md'), panel_sha256=sha(HERE/'panel.json'),
              input_sha256=sha(HERE/'replay_full_r1/deployment_shard00.jsonl'), gt_sha256={s:sha(HERE/'gt_boxes_glb_v3'/f'{s}.json') for s in scenes},
              same_run_confidence_sha256=sha(HERE/'replay_full_r1/deployment_shard00.jsonl'), geometry=args.geometry,
              bootstrap=10000, seed=42, note='metric definitions unchanged; scorer implemented after replay completion'), indent=2))
        status.update(stage='scoring_bootstrap_running', states=len(state), point_selected=selected); save()
        rng = np.random.default_rng(42)
        weights = rng.multinomial(36, np.ones(36)/36, size=10000).astype(float)
        loc = {}; loc_scene = {}; stages = {}
        for label, subset in [('all', state)]+[(s, [r for r in state if r['stage']==s]) for s in ['early', 'middle', 'late']]:
            sums = np.zeros((36, 2, 3)); counts = np.zeros(36)
            for r in subset:
                if not r['visible']: continue
                idx = si[r['scene']]; counts[idx] += 1
                for a, arm in enumerate(['baseline', 'correct']):
                    v=r[arm]; sums[idx,a] += [v>=.25, v>=.5, v]
            means = sums.sum(0)/counts.sum()
            boot = np.einsum('bs,sak->bak', weights, sums)/((weights@counts)[:,None,None])
            macro = sums/counts[:,None,None] if np.all(counts>0) else np.divide(sums, counts[:,None,None], out=np.zeros_like(sums), where=counts[:,None,None]>0)
            eligible = counts>0
            macroboot = np.einsum('bs,sak->bak',weights,macro)/((weights@eligible)[:,None,None])
            obj=dict(visible_states=int(counts.sum()), eligible_scenes=int(eligible.sum()), micro=means.tolist(),
                     micro_difference=(means[1]-means[0]).tolist(), micro_difference_ci95=interval(boot[:,1]-boot[:,0]),
                     scene_macro=macro[eligible].mean(0).tolist(),scene_macro_difference_ci95=interval(macroboot[:,1]-macroboot[:,0]))
            stages[label]=obj
            if label=='all':
                loc=obj; loc_scene={s:dict(n_visible=int(counts[i]),baseline=macro[i,0].tolist(),correct=macro[i,1].tolist()) for s,i in si.items()}
        det = {}; detboot = {}; scenedet = {}
        for threshold in [.25,.5]:
            label=str(threshold); per={}; arrays=np.zeros((10000,2,6,2))
            for cidx,c in enumerate(cats):
                per[c]={}
                for a,arm in enumerate(['baseline','correct']):
                    direct=detection(pred[arm][c],truth[c],threshold)
                    tp, ids=ranked_matches(pred[arm][c],truth[c],threshold,si)
                    fast=weighted_detection(tp,ids,gtcounts[c],np.ones(36))
                    assert np.allclose(fast,[direct['ap'],direct['recall']],atol=1e-12)
                    per[c][arm]=direct
                    for b,w in enumerate(weights): arrays[b,a,cidx]=weighted_detection(tp,ids,gtcounts[c],w)
            means=np.array([[np.mean([per[c][arm][m] for c in cats]) for m in ['ap','recall']] for arm in ['baseline','correct']])
            macroboot=np.nanmean(arrays,axis=2)
            det[label]=dict(per_category=per, category_macro=means.tolist(), difference=(means[1]-means[0]).tolist(),
                            difference_ci95=interval(macroboot[:,1]-macroboot[:,0]),
                            bootstrap_empty_category_samples=int(np.isnan(arrays).any(axis=(1,2,3)).sum()))
            scenedet[label]={}
            for s in scenes:
                result={}
                for arm in ['baseline','correct']:
                    values=[]
                    for c in cats:
                        frames={f:bs for f,bs in truth[c].items() if f.split(':')[0] in {r['identity'] for r in state if r['scene']==s}}
                        d=detection([p for p in pred[arm][c] if p['scene']==s],frames,threshold)
                        if d['gt']:values.append([d['ap'],d['recall']])
                    result[arm]=np.mean(values,axis=0).tolist() if values else None
                scenedet[label][s]=result
        episodes={}
        for r in state:
            if r['visible']:episodes.setdefault(r['identity'],[]).append(r)
        paired={k:dict(scene=rs[0]['scene'], n_visible=len(rs), baseline=np.mean([[r['baseline']>=.25,r['baseline']>=.5,r['baseline']] for r in rs],axis=0).tolist(),
                      correct=np.mean([[r['correct']>=.25,r['correct']>=.5,r['correct']] for r in rs],axis=0).tolist()) for k,rs in episodes.items()}
        summary=dict(geometry=args.geometry, scale=dict(states=1010,episodes=180,scenes=36,visible=sum(r['visible'] for r in state),point_selected=selected,max_raw_detections=maxdet,
                               detection_cap=100,capped_states=capped_states,dropped_detection_predictions=dropped),
                     category_order=cats,arm_order=['baseline','correct'],localization_columns=['AccIoU25','AccIoU50','mean_max_IoU'],
                     detection_columns=['AP','Recall'],localization=loc,stages=stages,detection=det,
                     bootstrap=dict(seed=42,n=10000,unit='scene',interval='percentile95',weighting='localization state-micro or scene-macro as labelled; detection pooled within category, then category-macro'),
                     scope='exploratory existing state panel, category-conditioned AABB tasks, not full official ScanRefer/EmbodiedScan benchmark',tests=checks)
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        (out/'paired_episode.json').write_text(json.dumps(paired,indent=2,allow_nan=False))
        (out/'per_scene.json').write_text(json.dumps(dict(localization=loc_scene,detection=scenedet),indent=2,allow_nan=False))
        (out/'state_metrics.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in state))
        status.update(stage='scoring_complete',output=str(out),finished=time.time());save()
    except Exception:
        status.update(stage='blocked_scoring',error=traceback.format_exc(),finished=time.time());save();raise


if __name__=='__main__':main()
