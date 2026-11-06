"""CPU test of replay_abl_v1_2.every_pairs (2026-10-19).  Writes only under OUT_DIR (new): two fake run dirs that reproduce the
OOM case (run A: paired rows of an episode that is NOT in A's validation record; run B: the real smoke re-capture of the same
episode, validated).  v1.1 every_pairs must stop on 'duplicate every pair'; v1.2 must take the rows of B only.  Also runs v1.2
every_pairs on the production runs glob (rows only from validated episodes).  Usage: python test_every_pairs_v1_2.py OUT_DIR"""
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
E = H.parent / 'bare_und_route_ext360_every_20261019_r1'
sys.path.insert(0, str(H))


def main():
    out = Path(sys.argv[1]).resolve(); assert H in out.parents and not out.exists(); out.mkdir(parents=True)
    import replay_abl_v1_1 as R11
    import replay_abl_v1_2 as R12
    src = E / 'smoke_runs/smoke_every_i90b_g4'; ident = '4a669b0bca784e3ea28ef8defda5c2d0f20eccaed8b490265c47092c68ae28d4'
    a = out / 'fake_runs' / 'runA_chunk'; b = out / 'fake_runs' / 'runB_chunk'
    for d in (a, b):
        (d / 'rollout').mkdir(parents=True)
        shutil.copyfile(src / 'rollout/paired_evaluation.jsonl', d / 'rollout/paired_evaluation.jsonl')
    vb = json.loads(sorted(src.glob('every_validation_*.json'))[-1].read_text())
    (b / 'every_validation_1.json').write_text(json.dumps(vb))
    va = dict(validated=True, every=dict(validator='every_v1_1', per_episode={}))  # run A validated, but its episode set does not include ident
    (a / 'every_validation_1.json').write_text(json.dumps(va))
    res = {}
    try:
        R11.every_pairs(str(out / 'fake_runs' / '*_chunk')); res['v1_1'] = 'no error (unexpected)'
    except AssertionError as e:
        res['v1_1'] = f'AssertionError {e}'[:200]
    p, runs = R12.every_pairs(str(out / 'fake_runs' / '*_chunk'))
    res['v1_2'] = dict(pairs=len(p), runs={k[:10]: Path(v).name for k, v in runs.items()}, validators=R12.VALIDATORS)
    ok = res['v1_1'].startswith('AssertionError') and len(p) > 0 and all(Path(v).name == 'runB_chunk' for v in runs.values())
    pp, rr = R12.every_pairs(str(E / 'runs/*_chunk*'))
    res['production_glob'] = dict(pairs=len(pp), episodes=len(rr), validators={Path(k).name: v for k, v in R12.VALIDATORS.items()})
    res['passed'] = bool(ok)
    (out / 'result.json').write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(res, indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
