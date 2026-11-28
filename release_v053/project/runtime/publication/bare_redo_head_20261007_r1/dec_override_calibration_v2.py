"""REDO identity head v2 (2026-10-07), step 4: theta_D calibration of rule D (decision override) for the median-seed
s_q_mlp head, on the S2 selection decisions of the protocol-fixed train600 capture.

Computation identical to dec_override_calibration_v1.py (per selection / confirmation decision: fused = logit + head
delta on real candidates, max over real candidates, argmax strict-positive?, has strict positive?, frozen Decision ==
object?; grid = np.percentile(max values of the partition, (50, 60, 70, 75, 80, 85, 90, 95)); table: override rate,
precision_strict_pos, coverage_of_strict_rows, false_object_rate_no_goal, override_and_frontier_baseline), with the
Head class imported from the DEPLOYED f3_head_infer.py (byte-identical copy in this package, sha asserted).
Rule (PREREG_DEC_OVERRIDE_ZH.md, fixed in advance): among the SELECTION grid thresholds with precision >= 90% and
false-object rate (rows without a strict positive) <= 3%, take the one with the largest coverage of strict rows.
Applied EXACTLY (audit B10: the deployed -54.21 had precision 0.8997, rounded to 90%): integer arithmetic
10*n_override_pos >= 9*n_override and 100*n_false <= 3*n_no_goal; undefined precision (no override) or undefined
false rate (no goal-less rows) fails the constraint (v1 float semantics: None / NaN comparisons are False); ties in
coverage -> first in grid order (= lowest theta; Python max(), as audit_20261006_training/rule_d_recalib_v1.py).
The chosen theta is reported as the full float (no rounding).  Confirmation partition: read-out only.
Changes vs v1: inputs are the v2 trainer inputs / strict labels / median-seed head (paths are arguments), the rule is
applied in-script (v1 printed the table and the threshold was read off by hand), integer counts are reported.
Usage: python dec_override_calibration_v2.py <out.json> [--ti DIR] [--strict F] [--median-detail F | --head ckpt]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

PKG = Path(__file__).resolve().parent
INFER_SHA256 = '352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411'  # bare_depthspin_rerun_20261006_r1 / bare_navfix_rerun_20261005_r1 f3_head_infer.py
GRID_Q = (50, 60, 70, 75, 80, 85, 90, 95)


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


assert sha256_file(PKG / 'f3_head_infer.py') == INFER_SHA256
sys.path.insert(0, str(PKG))
from f3_head_infer import Head, CATS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out')
    ap.add_argument('--ti', default=str(PKG / 'trainer_inputs')); ap.add_argument('--strict', default=str(PKG / 'strict_labels/strict_positives.json'))
    ap.add_argument('--median-detail', default=str(PKG / 'strict_median_runs_v2_detail.json')); ap.add_argument('--head', default=None, help='explicit checkpoint (overrides --median-detail)')
    ap.add_argument('--allow-smoke', action='store_true')
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ti = Path(a.ti)
    if a.head:
        ckpt = Path(a.head); med = None
    else:
        med = json.load(open(a.median_detail)); ckpt = Path(med['checkpoint'])
        assert sha256_file(ckpt) == med['checkpoint_sha256'], 'median checkpoint changed since median_seed_v2'
    payload = torch.load(ckpt, map_location='cpu', weights_only=False)
    assert payload['args']['inputs'] == 'qfeat+logit' and int(payload['args']['hidden']) == 256, payload['args']
    h = Head(['qfeat', 'logit'], hidden=256); h.load_state_dict(payload['state']); h.eval().to(device)
    rows = []
    for f in sorted((ti / 'packed').glob('pack_*.pt')): rows += torch.load(f, weights_only=False)
    feats = torch.load(ti / 'frozen_features.pt', weights_only=False); g0 = feats.pop('_g0', None)
    if g0 and g0.get('smoke') and not a.allow_smoke:
        raise SystemExit('smoke trainer inputs: pass --allow-smoke (test only)')
    strict = json.load(open(a.strict))
    per = collections.defaultdict(list)
    with torch.no_grad():
        for r in rows:
            if r['partition'] not in ('selection', 'confirmation'): continue
            f = feats[r['decision_row']]; real = r['batch']['real_obj_pad_masks'][0].to(device); logit = f['logit'].to(device); qfeat = f['qfeat'].to(device)
            key = f"{r['episode']}:{r['decision_index']}"
            assert key in strict, key  # v2: every row must be labelled (v1 used strict.get(key, []))
            pos = set(int(i) for i in strict[key])
            dec_obj = int(torch.argmax(f['decision'])) == 1
            base_arg = int(torch.argmax(torch.where(real, logit, torch.full_like(logit, -1e9))))
            d = h(r['geom'].to(device), r['ptv3'].to(device), r['ptv3_valid'].to(device), qfeat, logit, torch.tensor(CATS.index(r['category']), device=device)) * real.float()
            fused = torch.where(real, logit + d, torch.full_like(logit, -1e9)); j = int(torch.argmax(fused))
            per[r['partition']].append(dict(partition=r['partition'], scene=r['scene'], has_pos=bool(pos), dec_obj=dec_obj, base_arg_pos=base_arg in pos,
                                            max=float(fused[j]), arg_pos=j in pos))
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None
    res = {}
    for part in ('selection', 'confirmation'):
        recs = per.get(part, [])
        s = dict(n=len(recs), n_strict_rows=sum(r['has_pos'] for r in recs), scenes=len({r['scene'] for r in recs}),
                 baseline_decision_object_rate_when_goal_candidate=mean([r['dec_obj'] for r in recs if r['has_pos']]),
                 baseline_decision_object_rate_when_no_goal=mean([r['dec_obj'] for r in recs if not r['has_pos']]),
                 baseline_argmax_pos_rate_when_goal=mean([r['base_arg_pos'] for r in recs if r['has_pos']]),
                 argmax_pos_rate_when_goal=mean([r['arg_pos'] for r in recs if r['has_pos']]), table=[])
        if recs:
            vals = np.array([r['max'] for r in recs]); grid = [float(np.percentile(vals, q)) for q in GRID_Q]
            n_goal = sum(r['has_pos'] for r in recs); n_nogoal = len(recs) - n_goal
            for q, th in zip(GRID_Q, grid):
                ov = [r for r in recs if r['max'] >= th]
                n_ov_pos = sum(r['arg_pos'] for r in ov); n_cov = sum(1 for r in recs if r['has_pos'] and r['max'] >= th); n_false = sum(1 for r in recs if (not r['has_pos']) and r['max'] >= th)
                s['table'].append(dict(percentile=q, theta=th, override_rate=len(ov) / len(recs), precision_strict_pos=(n_ov_pos / len(ov)) if ov else None,
                                       coverage_of_strict_rows=(n_cov / n_goal) if n_goal else None, false_object_rate_no_goal=(n_false / n_nogoal) if n_nogoal else None,
                                       override_and_frontier_baseline=sum(1 for r in ov if not r['dec_obj']),
                                       n_override=len(ov), n_override_pos=n_ov_pos, n_goal_rows=n_goal, n_goal_rows_covered=n_cov, n_no_goal_rows=n_nogoal, n_false_object=n_false))
        res[part] = s
    # preregistered rule on SELECTION, exact
    ok = []
    for t in res['selection']['table']:
        prec_ok = t['n_override'] > 0 and 10 * t['n_override_pos'] >= 9 * t['n_override']
        false_ok = t['n_no_goal_rows'] > 0 and 100 * t['n_false_object'] <= 3 * t['n_no_goal_rows']
        t['rule_precision_ok'] = bool(prec_ok); t['rule_false_ok'] = bool(false_ok)
        if prec_ok and false_ok and t['n_goal_rows'] > 0:
            ok.append(t)
    choice = max(ok, key=lambda t: t['n_goal_rows_covered']) if ok else None
    ties = [t['theta'] for t in ok if choice is not None and t['n_goal_rows_covered'] == choice['n_goal_rows_covered']]
    res['rule_choice'] = dict(theta=None if choice is None else choice['theta'], theta_repr=None if choice is None else repr(choice['theta']),
                              percentile=None if choice is None else choice['percentile'], row=choice, eligible_thetas=[t['theta'] for t in ok], tied_thetas=ties,
                              rule='selection grid: precision >= 0.90 and false-object(no goal) <= 0.03 (exact integer test), max coverage of strict rows, ties -> first (lowest theta); no rounding',
                              note=None if choice is not None else 'no grid threshold satisfies the rule on selection -> rule D cannot be calibrated (report; do not relax)')
    res['inputs'] = dict(head_checkpoint=str(ckpt), head_checkpoint_sha256=sha256_file(ckpt), head_epoch=payload.get('epoch'), median_detail=None if med is None else str(Path(a.median_detail).resolve()),
                         trainer_inputs=str(ti.resolve()), feature_cache_sha256=sha256_file(ti / 'frozen_features.pt'), pack_sha256=sha256_file(ti / 'packed/pack_00.pt'),
                         strict=str(Path(a.strict).resolve()), strict_sha256=sha256_file(a.strict), g0=g0, f3_head_infer_sha256=INFER_SHA256,
                         script_sha256=sha256_file(Path(__file__).resolve()), created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(res, open(out, 'w'), indent=1, allow_nan=False)
    for part in ('selection', 'confirmation'):
        s = res[part]; fmt = lambda v: 'nan' if v is None else f'{v * 100:5.1f}%'
        print(f"== {part}: n={s['n']} scenes={s['scenes']} strict rows={s['n_strict_rows']} baseline Decision=object when goal is a candidate: {fmt(s['baseline_decision_object_rate_when_goal_candidate'])} (no goal: {fmt(s['baseline_decision_object_rate_when_no_goal'])})")
        for t in s['table']:
            print(f"   p{t['percentile']} theta={t['theta']!r:>22} override={fmt(t['override_rate'])} precision={fmt(t['precision_strict_pos'])} ({t['n_override_pos']}/{t['n_override']}) coverage={fmt(t['coverage_of_strict_rows'])} false-object={fmt(t['false_object_rate_no_goal'])} ({t['n_false_object']}/{t['n_no_goal_rows']})")
    print('RULE CHOICE', json.dumps({k: v for k, v in res['rule_choice'].items() if k != 'row'}))


if __name__ == '__main__':
    main()
