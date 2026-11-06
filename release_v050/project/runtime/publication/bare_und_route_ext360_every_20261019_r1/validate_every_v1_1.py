"""EVERY re-capture validation v1.1 (2026-10-19, lead decision after und_every_chunk0004_g7): = validate_every_v1.py (sha 3aa5351a...)
with the MTU3D natives demoted from gate to recorded diagnostic.  The read-out feeds the ORIGINAL capture's natives to P1 and to the
rows, so native agreement is diagnostic only for EVERY.  GATES (unchanged from v1 except the natives): actions, decision steps,
decision count, stop flag + step count, frame keys identical; schedule every_observation with requests_without_commit == 0;
inflow complete (a same-state row for every decision, an inflow file wherever the original capture had one, tx sidecars
consistent).  DIAGNOSTICS (recorded per episode + counted, never an error): native max |diff| per array (decisions with equal
shapes), within the v1 tolerance or not, candidate sets identical, baseline answer identical, the decisions where either differs,
inflow files at decisions where the original had none.
--- v1 docstring ---
EVERY re-capture validation against the original EXT360 capture (2026-10-19).  CPU only, read-only on the original capture.
Per episode of a run:
  * route identical: the full action sequence (step, phase, action) and the decision steps / count / stop flag equal the
    original complete record;
  * frames identical: the observed-frame manifest keys sha256(pose+depth) equal the original manifest seq by seq;
  * schedule applied: every navigation point update that requested an update also requested a map commit (every_observation);
  * MTU3D natives: per decision the head cache (query locs, real-object mask, ground / decision logits) vs the original head
    cache: shapes and mask exact, max |diff| <= NATIVE_TOL per array (query locs 1e-4 m, logits 1e-3; documented tolerance
    replacing exact equality - smoke re-captures differ by <= 4.3e-6 m / 3.7e-4 logit, GPU float nondeterminism) and the baseline
    answer (argmax ground logit over real objects) identical; the read-out feeds the ORIGINAL natives to P1 and the rows; max
    diffs reported;
  * inflow / tx sidecars consistent (und_support.check_tx_against_inflow); merges counted vs the original.
Returns dict(validated, per_episode, max_native_abs_diff, ...); the scheduler writes it to <run>/every_validation.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
PUB = H.parent
ORIG = PUB / 'bare_und_route_ext360_20261011_r1'
VERSION = 'every_v1_1'
NATIVE_TOL = {'query_locs_mtu3d': 1e-4, 'baseline_ground_logits': 1e-3, 'baseline_decision_logits': 1e-3}  # m / logit units; real-object mask exact
KEYS = ('query_locs_mtu3d', 'real_obj_mask', 'baseline_ground_logits', 'baseline_decision_logits')


def jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.open() if l.endswith('\n') and l.strip()] if p.exists() else []


def complete(run):
    out = {}
    for f in sorted((Path(run) / 'rollout').glob('records_*.jsonl')):
        for r in jsonl(f):
            if r.get('status') == 'complete':
                assert r['identity_sha256'] not in out
                out[r['identity_sha256']] = r
    return out


def original(ids):
    out = {}
    for d in sorted(ORIG.glob('runs/*_chunk*')):
        recs = {k: v for k, v in complete(d).items() if k in ids}
        if not recs:
            continue
        pairs = {}
        for row in jsonl(d / 'rollout/paired_evaluation.jsonl'):
            pairs[(row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))] = row['pair']
        for k, r in recs.items():
            assert k not in out
            out[k] = dict(run=d, record=r, pairs={dec: p for (i, dec), p in pairs.items() if i == k})
    return out


def acts(r):
    return [(int(a['step']), a.get('phase'), a.get('action')) for a in r['action_trace']]


def validate_every(run, ids, kind='formal'):
    run = Path(run); ids = list(ids)
    sys.path.insert(0, str(H)); import und_support  # noqa: E402  (byte copy)
    new = complete(run); orig = original(set(ids))
    rows = {}
    for row in jsonl(run / 'rollout/paired_evaluation.jsonl'):
        rows[(row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))] = row['pair']
    per = {}; ok_all = True; maxdiff = {}
    for k in ids:
        e = dict(identity=k)
        try:
            r = new[k]; o = orig[k]['record']
            e['actions_identical'] = acts(r) == acts(o)
            e['decision_steps_identical'] = [int(d['step']) for d in r['decision_trace']] == [int(d['step']) for d in o['decision_trace']]
            e['decisions'] = int(r['decision_count']); e['decision_count_identical'] = int(r['decision_count']) == int(o['decision_count'])
            e['stop_identical'] = bool(r['stop_called']) == bool(o['stop_called']) and int(r['steps']) == int(o['steps'])
            e['schedule'] = r['zplusm_navigation_update_schedule']
            nonc = 0; reqs = 0
            for a in r['action_trace']:
                sch = a.get('navigation_point_update_schedule') or {}
                if sch.get('request_update'):
                    reqs += 1; nonc += int(not sch.get('commit_point_map'))
            e['update_requests'] = reqs; e['requests_without_commit'] = nonc
            m_new = und_support.read_manifest(run / 'observed_frames_manifest' / f'{k}.jsonl')
            m_old = und_support.read_manifest(orig[k]['run'] / 'observed_frames_manifest' / f'{k}.jsonl')
            e['frames'] = len(m_new); e['frame_keys_identical'] = [m['key'] for m in m_new] == [m['key'] for m in m_old]
            d_max = {kk: 0.0 for kk in NATIVE_TOL}; mask_ok = True; merges_new = merges_old = 0; argmax_ok = True
            inflow_ok = True; dec_mask = []; dec_argmax = []; extra_inflow = []
            for dec in range(int(r['decision_count'])):
                pn, po = rows[(k, dec)], orig[k]['pairs'][dec]
                mask_d = arg_d = True  # per-decision diagnostics
                with np.load(pn['cache_path']) as a_, np.load(po['cache_path']) as b_:
                    for kk in KEYS:
                        x, y = np.asarray(a_[kk]), np.asarray(b_[kk])
                        if x.shape != y.shape or (kk == 'real_obj_mask' and not np.array_equal(x, y)):
                            mask_ok = False; mask_d = False; continue
                        if kk != 'real_obj_mask' and x.size:
                            d_max[kk] = max(d_max[kk], float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))))
                    ra, rb = np.asarray(a_['real_obj_mask'], bool), np.asarray(b_['real_obj_mask'], bool)
                    if ra.shape == rb.shape and ra.any():
                        ga, gb = np.asarray(a_['baseline_ground_logits'], np.float64), np.asarray(b_['baseline_ground_logits'], np.float64)
                        arg_d = int(np.argmax(np.where(ra, ga, -np.inf))) == int(np.argmax(np.where(rb, gb, -np.inf)))
                        argmax_ok = argmax_ok and arg_d
                if not mask_d:
                    dec_mask.append(dec)
                if not arg_d:
                    dec_argmax.append(dec)
                if po['inflow_path'] is not None and pn['inflow_path'] is None:
                    inflow_ok = False  # GATE: an inflow file wherever the original capture had one
                if po['inflow_path'] is None and pn['inflow_path'] is not None:
                    extra_inflow.append(dec)  # diagnostic only
                if pn['inflow_path'] is not None:
                    t = und_support.check_tx_against_inflow(pn['inflow_path'], pn['inflow_tx_path']); merges_new += t['committed']
                    with np.load(po['inflow_path']) as z:
                        merges_old += int(len(z['update_steps']))
            native_ok = bool(mask_ok and argmax_ok and all(d_max[kk] <= NATIVE_TOL[kk] for kk in NATIVE_TOL))
            e.update(native_max_abs_diff=d_max, candidate_sets_identical=mask_ok, baseline_answer_identical=argmax_ok, inflow_merges=merges_new, original_inflow_merges=merges_old,
                     inflow_complete=inflow_ok, natives_within_v1_tolerance=native_ok, decisions_candidate_set_differs=dec_mask, decisions_baseline_answer_differs=dec_argmax,
                     extra_inflow_decisions=extra_inflow, natives_role='diagnostic (v1.1)')
            maxdiff = {kk: max(maxdiff.get(kk, 0.0), v) for kk, v in d_max.items()}
            e['validated'] = bool(e['actions_identical'] and e['decision_steps_identical'] and e['decision_count_identical'] and e['stop_identical']
                                  and e['schedule'] == 'every_observation' and nonc == 0 and e['frame_keys_identical'] and inflow_ok)
            e['validated_v1_rule'] = bool(e['validated'] and native_ok)  # what v1 would have said (diagnostic)
        except Exception as err:  # noqa: BLE001
            e.update(validated=False, error=f'{type(err).__name__}: {err}'[:500])
        ok_all = ok_all and e['validated']; per[k] = e
    return dict(validated=bool(ok_all and len(per) == len(ids)), validator=VERSION, episodes=len(per), max_native_abs_diff=maxdiff, native_tol=NATIVE_TOL,
                native_tol_role='diagnostic only (v1.1)', native_diagnostics=dict(
                    episodes_natives_outside_v1_tolerance=sum(not e.get('natives_within_v1_tolerance', True) for e in per.values()),
                    episodes_candidate_sets_differ=sum(not e.get('candidate_sets_identical', True) for e in per.values()),
                    episodes_baseline_answer_differs=sum(not e.get('baseline_answer_identical', True) for e in per.values()),
                    decisions_candidate_set_differs=sum(len(e.get('decisions_candidate_set_differs', [])) for e in per.values()),
                    decisions_baseline_answer_differs=sum(len(e.get('decisions_baseline_answer_differs', [])) for e in per.values()),
                    episodes_with_extra_inflow=sum(bool(e.get('extra_inflow_decisions')) for e in per.values())),
                inflow_merges=int(sum(e.get('inflow_merges', 0) for e in per.values())), original_inflow_merges=int(sum(e.get('original_inflow_merges', 0) for e in per.values())),
                per_episode=per)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--ids', required=True); a = ap.parse_args()
    print(json.dumps(validate_every(a.run, a.ids.split(',')), indent=1, default=str))
