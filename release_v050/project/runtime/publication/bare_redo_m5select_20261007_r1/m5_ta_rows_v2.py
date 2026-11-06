"""build-m5 step 1 (PREREG_M5SELECT_DRAFT_ZH.md): TA identity-head rows from the SAME capture as the inflow.
Successor of bare_und_improve_20261001_r1/ta_build_v1.py.  For every decision of every complete TA episode (head cache
head_<identity>_<k>.npz written at EVERY decision by redo_capture_worker_entry_v1.py):
  fused logits of the components' identity head (f3_head_infer.Head, qfeat+logit, the deployed F3Head.apply arithmetic:
  delta on REAL candidates, geometry NaN / PTv3 zero placeholders which a qfeat+logit head never reads; qfeat fp16 -> fp32
  exactly as the trainer read it), rule D flag (best real fused logit >= components theta_D; off if rule_d_disabled),
  P_raw = components Platt(best raw logit), and the alignment of the head cache with the inflow file of the same decision
  (mh_eval_v1 rule: same real-candidate count and raw logits within 1e-3; exactness also reported).
Writes one json (rows + per-episode outcome + provenance).  CPU, mtu3d env (torch).
Usage: m5_ta_rows_v2.py --components components.json --out FILE.json [--allow-code-test-components] [--allow-non-ta]
       [--run-glob G] [--episodes a,b]
"""
import argparse, collections, json, math, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--components', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--allow-code-test-components', action='store_true'); ap.add_argument('--allow-non-ta', action='store_true')
    ap.add_argument('--run-glob', default=''); ap.add_argument('--episodes', default='')
    a = ap.parse_args()
    comp = M.load_components(a.components, allow_code_test=a.allow_code_test_components); M.require_test_out(comp, a.out)
    if comp['use'] == 'selection' and (a.allow_non_ta or a.run_glob or a.episodes):
        raise SystemExit('test-only flags are refused with selection components')
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    import torch
    torch.set_num_threads(8)
    F3 = M.load_pinned('f3_head_infer')
    payload = torch.load(comp['head']['checkpoint'], map_location='cpu', weights_only=False)
    assert payload['args']['inputs'] == comp['head']['inputs'] and int(payload['args']['hidden']) == int(comp['head']['hidden']), payload['args']
    head = F3.Head(comp['head']['inputs'].split('+'), hidden=int(comp['head']['hidden'])); head.load_state_dict(payload['state']); head.eval()
    cal = json.load(open(comp['p1']['calibration_json']))['mtu3d_platt']; pa, pb = float(cal['a']), float(cal['b'])
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(pa * float(lg) + pb)))
    theta_d = None if comp['theta_D'].get('rule_d_disabled') else float(comp['theta_D']['value'])
    run_glob = a.run_glob or comp['capture']['run_glob']
    recs = M.load_complete_records(run_glob); ta = M.ta_identities(comp); part = M.partition_map(comp)
    idents = sorted(i for i in recs if (i in ta or a.allow_non_ta))
    if a.episodes:
        idents = [i for i in idents if any(i.startswith(w) for w in a.episodes.split(',') if w)]
    rows = {}; episodes = {}; problems = collections.Counter(); exact = collections.Counter()
    for ident in idents:
        rec, run_dir = recs[ident]; trace = rec['decision_trace']; scene = M.scene_of(rec)
        if scene not in part:
            raise RuntimeError(f'scene {scene} not in the S2 split')
        heads = M.decision_files(run_dir, ident, 'head'); inflow = M.decision_files(run_dir, ident, 'inflow')
        cat = str(rec['object_category']).strip().lower()
        episodes[ident] = dict(partition=part[scene], scene=scene, category=cat, n_decisions=len(trace), n_head=len(heads), n_inflow=len(inflow), run_dir=run_dir,
                               success_010m=rec.get('success_010m'), success_025m=rec.get('success_025m'), stop_called=rec.get('stop_called'), final_dtg_m=rec.get('final_dtg_m'))
        if set(heads) - set(range(len(trace))) or set(inflow) - set(range(len(trace))):
            raise RuntimeError(f'{ident[:12]}: cache files beyond the recorded decisions')
        for k in range(len(trace)):
            key = f'{ident}:{k}'
            if k not in heads:
                problems['no_head_cache'] += 1; continue
            z = np.load(heads[k])
            if str(z['identity']) != ident or int(z['decision_index']) != k or str(z['goal_category']).strip().lower() != cat:
                raise RuntimeError(f'head cache metadata mismatch {key[:20]}')
            real = z['real_obj_mask'].astype(bool); idx = np.nonzero(real)[0]; n = int(real.size)
            logit = torch.from_numpy(z['baseline_ground_logits'].astype(np.float32)); qfeat = torch.from_numpy(z['qfeat']).float()
            if cat not in F3.CATS:
                problems['category_not_supported'] += 1; continue
            with torch.no_grad():
                delta = head(torch.full((n, F3.GEOM_DIM), float('nan')), torch.zeros((n, 1088)), torch.zeros(n, dtype=torch.bool), qfeat, logit,
                             torch.tensor(F3.CATS.index(cat))) * torch.from_numpy(real).float()
            fused = (logit + delta).numpy().astype(np.float32)
            raw_r = z['baseline_ground_logits'].astype(np.float32)[idx]; fused_r = fused[idx]
            best_fused = float(fused_r.max()) if len(idx) else None; best_raw = float(raw_r.max()) if len(idx) else None
            row = dict(identity=ident, decision=k, step=int(trace[k]['step']), scene=scene, partition=part[scene], category=cat, n_query=n,
                       real_idx=[int(i) for i in idx], raw=[float(x) for x in raw_r], fused=[float(x) for x in fused_r], best_fused=best_fused,
                       rule_d=bool(theta_d is not None and best_fused is not None and best_fused >= theta_d), best_raw=best_raw,
                       p_raw=(platt(best_raw) if best_raw is not None else 0.0), inflow_present=k in inflow, aligned=None)
            if k in inflow:
                zi = np.load(inflow[k]); ri = zi['real_obj_mask'].astype(bool); li = zi['baseline_ground_logits'].astype(np.float32)[ri]
                row['aligned'] = bool(len(li) == len(raw_r) and (len(li) == 0 or float(np.abs(li - raw_r).max()) <= 1e-3))   # mh_eval_v1 rule
                ex = bool(np.array_equal(ri, real) and np.array_equal(zi['baseline_ground_logits'], z['baseline_ground_logits'])
                          and np.array_equal(zi['query_locs_mtu3d'], z['query_locs_mtu3d']) and str(zi['goal_category']) == str(z['goal_category']))
                row['exact_head_inflow'] = ex; exact['exact' if ex else 'not_exact'] += 1
            rows[key] = row
    ta_complete = sorted(set(ta) & set(recs)); ta_missing = sorted(set(ta) - set(recs))
    prov = dict(components=comp['_path'], components_sha256=comp['_sha256'], components_label=comp['label'], use=comp['use'], run_glob=run_glob,
                head_checkpoint=comp['head']['checkpoint'], head_checkpoint_sha256=M.sha256_file(comp['head']['checkpoint']), theta_D=theta_d,
                platt=dict(a=pa, b=pb), f3_head_infer_sha256=M.CODE_PINS['f3_head_infer'][1], script_sha256=M.sha256_file(Path(__file__).resolve()),
                common_sha256=M.sha256_file(M.PKG / 'm5_common_v2.py'), created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    res = dict(provenance=prov, n_ta=len(ta), n_ta_complete=len(ta_complete), ta_missing=ta_missing, n_rows=len(rows), problems=dict(problems),
               head_inflow_exact=dict(exact), aligned_rule=sum(1 for r in rows.values() if r['aligned']), episodes=episodes, rows=rows)
    json.dump(res, open(out, 'w'), allow_nan=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'episodes', 'ta_missing')}, indent=1))
    print('TA complete %d / %d; partitions %s' % (len(ta_complete), len(ta), dict(collections.Counter(e['partition'] for i, e in episodes.items() if i in ta))))


if __name__ == '__main__':
    main()
