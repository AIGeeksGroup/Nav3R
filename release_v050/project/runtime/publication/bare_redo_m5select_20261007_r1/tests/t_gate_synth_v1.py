"""build-m5 TEST (synthetic, CPU): exercise the accept / nav-proxy / ranking / confirmation-gate / adoption branches of
mh_eval_v2, which the stub-label replay never reaches (no proposal passes theta_q there).  Copies tests/replay_ta_stub and
gives policy M5t09 one perfect proposal (q 0.99, purity 1.0) at every decision from index 1 on; M0 / M4 unchanged.
Expected with --labels-stub: M5t09 rescues every observed odd decision (identity wrong by construction), passes selection
eligibility (nav proxy >= M0), is ranked first and passes the confirmation gate -> adopted, adopted spec == the deployed
p3mh_M5t09 memory_policy.  Usage: t_gate_synth_v1.py SRC_DIR OUT_DIR"""
import json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=False)
for f in sorted(src.glob('shard_*.jsonl')):
    with open(dst / f.name, 'w') as fo:
        for l in open(f):
            x = json.loads(l)
            if x.get('policy') == 'M5t09' and x['decision'] >= 1 and 'error' not in x:
                x['props'] = [dict(q=0.99, n=500, mean_p=0.95, purity=1.0, ctr=[0.0, 0.0, 0.0])] + (x.get('props') or [])
                x['SYNTHETIC'] = True
            fo.write(json.dumps(x) + '\n')
print('written', dst)
