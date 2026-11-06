"""build-p1 step 4c: P_raw Platt calibration v2 (TRAINING partition only), = r1_calibrate_proposals_v1 part (a):
P(true goal candidate | frozen MTU3D baseline ground logit) = sigmoid(a * logit + b), fitted with logistic_fit of a
BYTE-IDENTICAL copy of r1_calibrate_proposals_v1.py on every real-object candidate of the training-partition decisions that
have a point cloud (decision rows of p1_stream_rows_v2, = the decisions where P1 can act; v1: decisions with an encoded
cloud) and a label-v2 row (positives = true-instance candidates of the semantic labeller, v1 file format).
Label rows are aligned to the capture record by (identity, decision_index) and their 'step' must equal the record's
decision step.  Output calibration.json {mtu3d_platt: {a, b, ...}} (the deployed PointProposer reads mtu3d_platt.a/.b).
Usage: --rows DIR --labels DIR --out FILE
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
from p1_train_verifier_v2 import check_copies, load_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--out', required=True); ap.add_argument('--partition', default='training')
    a = ap.parse_args(); check_copies()
    from r1_calibrate_proposals_v1 import logistic_fit, auroc, reliability  # noqa: E402  (byte-identical copy)
    dec, eps, _, _ = load_rows(a.rows)
    recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            if l.strip():
                r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r
    L = []; Y = []; n_dec = 0; bad = dict(step_mismatch=0, positive_not_real=0, no_label=0)
    for k, d in dec.items():
        if d['identity'] not in eps or d['partition'] != a.partition or not d.get('has_cloud') or 'real_logits' not in d: continue
        lab = labels.get(k)
        if lab is None: bad['no_label'] += 1; continue
        tr = recs[d['identity']]['decision_trace'][d['decision']]
        if int(lab.get('step', tr['step'])) != int(tr['step']): bad['step_mismatch'] += 1; continue
        pos = set(int(i) for i in lab['positives']); real_idx = d['real_idx']
        bad['positive_not_real'] += len(pos - set(real_idx))
        for i, lg in zip(real_idx, d['real_logits']): L.append(float(lg)); Y.append(int(i in pos))
        n_dec += 1
    assert bad['step_mismatch'] == 0, bad
    L = np.asarray(L); Y = np.asarray(Y); platt = logistic_fit(L[:, None], Y)
    a_ = platt['w'][0] / platt['sd'][0]; b_ = platt['b'] - platt['w'][0] * platt['mu'][0] / platt['sd'][0]
    p_m = 1 / (1 + np.exp(-(a_ * L + b_)))
    mtu = dict(a=float(a_), b=float(b_), n_candidates=int(len(L)), n_positive=int(Y.sum()), n_decisions=n_dec, auroc=auroc(L, Y), reliability=reliability(p_m, Y),
               logit_quantiles={q: float(np.quantile(L, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}, partition=a.partition, alignment_checks=bad, rows=a.rows, labels=a.labels)
    json.dump(dict(mtu3d_platt=mtu, note='v2: training-partition decisions with a point cloud (M5t09 replay rows) + label v2 positives'), open(a.out, 'w'), indent=1)
    print(json.dumps(dict(a=mtu['a'], b=mtu['b'], n=mtu['n_candidates'], pos=mtu['n_positive'], decisions=n_dec, auroc=mtu['auroc'], checks=bad)))


if __name__ == '__main__':
    main()
