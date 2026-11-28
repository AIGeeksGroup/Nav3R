"""build-p1 v2_1 (review-redo RISK-3): per-decision RULE-D flags of the redo identity head, for the theta_q counterfactual.
Deployment suppresses P1 when rule D fires (p1_proposals.propose: reason 'rule_d_fired'), so theta_q must see the flags.
Computation = m5_ta_rows_v2.py (build-m5) = the deployed F3Head.apply arithmetic for a qfeat+logit head: Head class from the
DEPLOYED f3_head_infer.py (sha-pinned), delta on REAL candidates only, geometry NaN / PTv3 zero placeholders (never read by a
qfeat+logit head), qfeat = the capture's fp16 head cache -> float32 (F4: exactly what the trainer read), fused = logit + delta,
rule_d_fired = (best fused logit over real candidates >= theta_D).  theta_D = build-head dec_override_calibration_v2.json
rule_choice.theta, which must have been calibrated for THIS head checkpoint (sha checked); rule_choice.theta == null means
rule D cannot be calibrated -> every flag False and rule_d_disabled=true in the header (explicit, never silent).
Every decision of every complete episode (cap_train_chunk*, all partitions) gets a row; a missing / misaligned head cache is
fatal.  Output jsonl: first line {provenance}, then {identity, decision, step, partition, rule_d_fired, best_fused, n_real}.
CPU, mtu3d env.  Usage: --head-checkpoint PT --theta-d-source JSON --out FILE.jsonl
       tests only: --test-theta-d VALUE (no source; output must be under tests/)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402

F3_PATH = C.P / 'bare_depthspin_rerun_20261006_r1/f3_head_infer.py'; F3_SHA = '352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--head-checkpoint', required=True); ap.add_argument('--theta-d-source', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--test-theta-d', type=float, default=None); ap.add_argument('--run-glob', default=str(C.CAP / 'runs/cap_train_chunk*')); ap.add_argument('--episodes', default='')
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f'refusing to overwrite {out}')
    head_sha = C.sha256_file(a.head_checkpoint)
    if a.test_theta_d is not None:
        assert '/tests/' in str(out.resolve()), '--test-theta-d only for outputs under tests/'
        theta_d = float(a.test_theta_d); src_sha = None; disabled = False
    else:
        src = json.load(open(a.theta_d_source)); src_sha = C.sha256_file(a.theta_d_source)
        if src['inputs']['head_checkpoint_sha256'] != head_sha:
            raise RuntimeError('theta_D was calibrated for a different head checkpoint')
        theta_d = src['rule_choice']['theta']; disabled = theta_d is None
        theta_d = None if disabled else float(theta_d)
    assert C.sha256_file(F3_PATH) == F3_SHA, 'deployed f3_head_infer.py changed'
    import torch
    torch.set_num_threads(8)
    sys.path.insert(0, str(F3_PATH.parent)); import f3_head_infer as F3  # noqa: E402
    payload = torch.load(a.head_checkpoint, map_location='cpu', weights_only=False)
    assert payload['args']['inputs'] == 'qfeat+logit' and int(payload['args']['hidden']) == 256, payload['args']
    head = F3.Head(['qfeat', 'logit'], hidden=256); head.load_state_dict(payload['state']); head.eval()
    files, recs = C.inflow_index(a.run_glob, set(a.episodes.split(',')) if a.episodes else None); part = C.partition_map()
    rows = []; t0 = time.time()
    for ident in sorted(files):
        rec = recs[ident]; scene = C.scene_of(rec); trace = rec['decision_trace']; cat = str(rec['object_category']).strip().lower(); run_dir = Path(files[ident]['run_dir'])
        if scene not in part: raise RuntimeError(f'scene {scene} not in the S2 split')
        if cat not in F3.CATS: raise RuntimeError(f'category {cat} not supported by the identity head')
        for k in range(len(trace)):
            hp = run_dir / 'clouds' / f'head_{ident}_{k:04d}.npz'
            if not hp.exists(): raise RuntimeError(f'missing head cache {hp.name[:30]}')
            z = np.load(hp)
            if str(z['identity']) != ident or int(z['decision_index']) != k or str(z['goal_category']).strip().lower() != cat:
                raise RuntimeError(f'head cache metadata mismatch {ident[:12]}:{k}')
            real = z['real_obj_mask'].astype(bool); idx = np.nonzero(real)[0]; n = int(real.size)
            logit = torch.from_numpy(z['baseline_ground_logits'].astype(np.float32)); qfeat = torch.from_numpy(z['qfeat']).float()
            assert z['qfeat'].dtype == np.float16
            with torch.no_grad():
                delta = head(torch.full((n, F3.GEOM_DIM), float('nan')), torch.zeros((n, 1088)), torch.zeros(n, dtype=torch.bool), qfeat, logit, torch.tensor(F3.CATS.index(cat))) * torch.from_numpy(real).float()
            fused = (logit + delta).numpy().astype(np.float32)
            best = float(fused[idx].max()) if len(idx) else None
            rows.append(dict(identity=ident, decision=k, step=int(trace[k]['step']), partition=part[scene], n_real=int(len(idx)), best_fused=best,
                             rule_d_fired=bool(theta_d is not None and best is not None and best >= theta_d)))
    prov = dict(schema='nav3r-p1v2_1-rule-d-flags/v1', head_checkpoint=str(a.head_checkpoint), head_checkpoint_sha256=head_sha, theta_d=theta_d, rule_d_disabled=disabled,
                theta_d_source=a.theta_d_source or None, theta_d_source_sha256=src_sha, test_theta_d=a.test_theta_d is not None, f3_head_infer_sha256=F3_SHA,
                run_glob=a.run_glob, n_episodes=len(files), n_rows=len(rows), n_fired=sum(r['rule_d_fired'] for r in rows), script_sha256=C.sha256_file(Path(__file__).resolve()),
                created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    tmp = out.with_name(out.name + '.tmp')
    with open(tmp, 'w') as f:
        f.write(json.dumps(dict(provenance=prov), allow_nan=False) + '\n')
        for r in rows: f.write(json.dumps(r, allow_nan=False) + '\n')
    tmp.rename(out)
    print(json.dumps(dict(prov, seconds=round(time.time() - t0, 1))))


if __name__ == '__main__':
    main()
