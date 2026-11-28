"""build-m5 TEST (synthetic, CPU) for mh_eval_v2_1: the F1 nav-proxy gate ignores insertions at decision index < 4.  Copies
tests/replay_ta_stub and gives policy M5t09 one confident WRONG proposal (q 0.99, purity 0.0) at decisions 1..3 only.
Expected: nav_gated_v1 counts these first triggers (broken on successful episodes when not vetoed), nav_gated (F1) does not
(= M0).  Usage: t_f1_synth_v1.py SRC_DIR OUT_DIR"""
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=False)
for f in sorted(src.glob('shard_*.jsonl')):
    with open(dst / f.name, 'w') as fo:
        for l in open(f):
            x = json.loads(l)
            if x.get('policy') == 'M5t09' and 1 <= x['decision'] <= 3 and 'error' not in x:
                x['props'] = [dict(q=0.99, n=500, mean_p=0.95, purity=0.0, ctr=[0.0, 0.0, 0.0])] + (x.get('props') or []); x['SYNTHETIC'] = True
            fo.write(json.dumps(x) + '\n')
print('written', dst)
