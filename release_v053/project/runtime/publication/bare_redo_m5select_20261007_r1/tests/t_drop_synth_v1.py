"""build-m5 TEST (synthetic, CPU): the mh_eval_v2 exclusion rules fire.  Copies tests/replay_ta_stub with (a) episode 0a6ed8ab:
its M0 row at decision 3 marked sha-mismatched (as the replay would write it) -> whole episode excluded; (b) episode 10e5f8e5:
the M4 row of decision 2 turned into a prepare error -> that decision leaves the common set and the episode leaves the nav
proxy.  Usage: t_drop_synth_v1.py SRC_DIR OUT_DIR"""
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=False)
for f in sorted(src.glob('shard_*.jsonl')):
    with open(dst / f.name, 'w') as fo:
        for l in open(f):
            x = json.loads(l)
            if x.get('policy') == 'M0' and x['identity'].startswith('0a6ed8ab') and x['decision'] == 3:
                x['m0_sha_match'] = False; x['SYNTHETIC'] = True
            if x.get('policy') == 'M4' and x['identity'].startswith('10e5f8e5') and x['decision'] == 2:
                x = {k: v for k, v in x.items() if k not in ('props', 'n_ptv3')}; x['error'] = 'SYNTHETIC prepare error'
            fo.write(json.dumps(x) + '\n')
print('written', dst)
