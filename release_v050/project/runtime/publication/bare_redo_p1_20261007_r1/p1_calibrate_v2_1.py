"""build-p1 step 4c v2_1 (= p1_calibrate_v2.py + review-redo RISK-2 (rows only via p1v2_1_rows.load_rows) + MINOR-3:
every alignment problem is fatal - a positive that is not a real candidate, a cloud decision of the training partition
without a label-v2 row, or a label step that differs from the record's decision step).
P_raw Platt (TRAINING partition only): P(true goal candidate | frozen MTU3D baseline ground logit) = sigmoid(a * logit + b),
logistic_fit of a BYTE-IDENTICAL r1_calibrate_proposals_v1.py copy, on every real candidate of the training-partition
decisions that have a point cloud; positives = label v2 (v1 labels_*.jsonl format).  Output calibration.json {mtu3d_platt}.
Usage: --rows DIR --labels DIR --out FILE
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
import p1v2_1_rows as RW  # noqa: E402
from p1_train_verifier_v2_1 import check_copies  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--out', required=True); ap.add_argument('--partition', default='training')
    a = ap.parse_args(); check_copies()
    from r1_calibrate_proposals_v1 import logistic_fit, auroc, reliability  # noqa: E402  (byte-identical copy)
    dec, eps, _, _ = RW.load_rows(a.rows)
    recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
    labels = {}
    for f in sorted(glob.glob(a.labels + '/*/labels_*.jsonl')):
        for l in open(f):
            if l.strip():
                r = json.loads(l); k = f"{r['identity']}:{r['decision_index']}"
                if k in labels: raise RuntimeError(f'duplicate label row {k[:20]}')
                labels[k] = r
    L = []; Y = []; n_dec = 0; bad = dict(step_mismatch=[], positive_not_real=[], no_label=[])
    for k, d in sorted(dec.items()):
        if d['identity'] not in eps or d['partition'] != a.partition or not d.get('has_cloud') or 'real_logits' not in d: continue
        lab = labels.get(k)
        if lab is None: bad['no_label'].append(k[:20]); continue
        tr = recs[d['identity']]['decision_trace'][d['decision']]
        if 'step' not in lab or int(lab['step']) != int(tr['step']): bad['step_mismatch'].append(k[:20]); continue
        pos = set(int(i) for i in lab['positives']); real_idx = d['real_idx']
        if pos - set(real_idx): bad['positive_not_real'].append(k[:20]); continue
        for i, lg in zip(real_idx, d['real_logits']): L.append(float(lg)); Y.append(int(i in pos))
        n_dec += 1
    counts = {kk: len(v) for kk, v in bad.items()}
    if any(counts.values()):
        raise RuntimeError(f'label alignment errors (all must be 0): {counts}; examples {[(kk, v[:3]) for kk, v in bad.items() if v]}')
    L = np.asarray(L); Y = np.asarray(Y); platt = logistic_fit(L[:, None], Y)
    a_ = platt['w'][0] / platt['sd'][0]; b_ = platt['b'] - platt['w'][0] * platt['mu'][0] / platt['sd'][0]
    p_m = 1 / (1 + np.exp(-(a_ * L + b_)))
    mtu = dict(a=float(a_), b=float(b_), n_candidates=int(len(L)), n_positive=int(Y.sum()), n_decisions=n_dec, auroc=auroc(L, Y), reliability=reliability(p_m, Y),
               logit_quantiles={q: float(np.quantile(L, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}, partition=a.partition, alignment_checks=counts, rows=str(Path(a.rows).resolve()), labels=a.labels,
               rows_run_ids=sorted({e['run_id'] for e in eps.values()}), label_stub=sorted({bool(e.get('label_stub')) for e in eps.values()}), script_sha256=C.sha256_file(Path(__file__).resolve()))
    json.dump(dict(mtu3d_platt=mtu, note='v2_1: training-partition decisions with a point cloud (M5t09 replay rows) + label v2 positives; alignment errors are fatal'), open(a.out, 'w'), indent=1)
    print(json.dumps(dict(a=mtu['a'], b=mtu['b'], n=mtu['n_candidates'], pos=mtu['n_positive'], decisions=n_dec, auroc=mtu['auroc'], checks=counts)))


if __name__ == '__main__':
    main()
