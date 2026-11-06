"""Understanding read-out on the official E7 val-36 states with the P1 decision rule (verifier proposals):
state counted correct if the chosen target is the goal: bare = MTU3D argmax real candidate in the E7 positive set;
P1 = the winning proposal (q >= theta_q and q > Platt(best raw logit)) if any, judged by GT goal-instance purity >= 0.5 of
its points, else the bare choice.  Reported over observed-target states (OSG-Acc) and all states, scene-cluster bootstrap
CI of the paired difference.  Inputs: r1_proposal_analysis run on encoded_val36_fixed (--dump-cluster-feats, --e7-states),
the verifier, calibration.json.  mtu3d env.
Usage: python r1_e7_union_v1.py --analysis DIR --encoded DIR --verifier PT --calibration JSON --theta 0.6 --out FILE
"""
import argparse, json, collections, math
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
E7 = R / 'publication/bare_e7_understanding36_20260918_r3'


def boot(pairs, n=10000, seed=20260919):
    rng = np.random.default_rng(seed); by = collections.defaultdict(list)
    for s, v in pairs: by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]
    if not keys: return None
    est = float(np.concatenate(arrs).mean()); out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys)); out[i] = np.concatenate([arrs[j] for j in pick]).mean()
    return dict(est=est, ci95=[float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--analysis', required=True); ap.add_argument('--encoded', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--calibration', required=True)
    ap.add_argument('--theta', type=float, default=0.6); ap.add_argument('--tau', type=float, default=0.5); ap.add_argument('--out', required=True)
    a = ap.parse_args(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows_all = [json.loads(l) for l in open(Path(a.analysis) / 'proposal_rows.jsonl')]; feats_all = np.load(Path(a.analysis) / 'cluster_feats.npz')['feat']
    dec = {r['key']: r for r in json.load(open(Path(a.analysis) / 'r1_proposals.json'))['decision_rows']}
    sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - a.tau) < 1e-9]; rows = [rows_all[i] for i in sel]; feats = feats_all[sel].astype(np.float32)
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); m = MLP(len(v['hand']), bool(v['use_pt'])).to(device); m.load_state_dict(v['state']); m.eval()
    Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
    with torch.no_grad(): q = torch.sigmoid(m(torch.tensor(Xh, device=device), torch.tensor(feats, device=device) if v['use_pt'] else None)).cpu().numpy()
    cal = json.load(open(a.calibration))['mtu3d_platt']; pa_, pb_ = float(cal['a']), float(cal['b'])
    best_prop = {}
    for i, r in enumerate(rows):
        k = r['key']
        if k not in best_prop or q[i] > best_prop[k][0]: best_prop[k] = (float(q[i]), bool(r['purity_target'] >= 0.5))
    states = json.load(open(E7 / 'replay_bare_r1/state_metrics.json')); out_rows = []; skipped = collections.Counter()
    for st in states:
        key = f"{st['identity']}:{int(st['decision'])}"; f = Path(a.encoded) / f"encoded_{st['identity']}_{int(st['decision']):04d}.npz"
        if not f.exists(): skipped['no_encoded'] += 1; continue
        z = np.load(f); lg = z['baseline_ground_logits']; real = z['real_obj_mask'].astype(bool)
        orig = torch.load(st['cache_path'], map_location='cpu', weights_only=False)['baseline_ground_logits'][0].float().numpy()
        if len(orig) != len(lg) or np.abs(orig - lg).max() > 1e-3: skipped['state_mismatch'] += 1; continue
        positives = set(int(i) for i in json.load(open(st['source_label']))['positive_candidates'])
        ids = np.nonzero(real)[0]; best_c = int(ids[np.argmax(lg[ids])]) if len(ids) else None
        bare_ok = best_c in positives if best_c is not None else False
        best_raw = float(lg[ids].max()) if len(ids) else None; p_raw = 1 / (1 + math.exp(-(pa_ * best_raw + pb_))) if best_raw is not None else 0.0
        bp = best_prop.get(key); take = bp is not None and bp[0] >= a.theta and bp[0] > p_raw
        p1_ok = bp[1] if take else bare_ok
        out_rows.append(dict(identity=st['identity'], scene=st['scene'], category=st['category'], observed=bool(st['observed']), positive=bool(st['positive']), bare=bare_ok, p1=p1_ok, took_proposal=take, q=(bp[0] if bp else None), p_raw=p_raw))
    obs = [r for r in out_rows if r['observed']]
    res = dict(args=vars(a), n_states=len(out_rows), skipped=dict(skipped), n_observed=len(obs),
               osg_bare=float(np.mean([r['bare'] for r in obs])), osg_p1=float(np.mean([r['p1'] for r in obs])), delta_osg=boot([(r['scene'], float(r['p1']) - float(r['bare'])) for r in obs]),
               uncond_bare=float(np.mean([r['bare'] for r in out_rows])), uncond_p1=float(np.mean([r['p1'] for r in out_rows])), delta_uncond=boot([(r['scene'], float(r['p1']) - float(r['bare'])) for r in out_rows]),
               took_proposal_states=sum(r['took_proposal'] for r in out_rows), took_and_correct=sum(r['took_proposal'] and r['p1'] for r in out_rows),
               rescued=sum(1 for r in obs if r['p1'] and not r['bare']), broken=sum(1 for r in obs if r['bare'] and not r['p1']),
               by_category={c: dict(n=sum(1 for r in obs if r['category'] == c), bare=float(np.mean([r['bare'] for r in obs if r['category'] == c])), p1=float(np.mean([r['p1'] for r in obs if r['category'] == c]))) for c in sorted({r['category'] for r in obs})})
    json.dump(dict(summary=res, rows=out_rows), open(a.out, 'w'), indent=1, default=float); print(json.dumps(res, default=float))


if __name__ == '__main__':
    main()
