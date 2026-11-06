"""EXT360 validation of the patched (sharded) replay + internal checks + scorer on ORIGINAL route data (read-only; 2026-10-11).

For the 4 original identities of selection_smoke_old.json (= original und_route_chunk0084_g6): sub-panel of the frozen original
panel -> replay_actual.py --route orig180 in 2 shards on GPU5 (one --out per shard) -> ext_common.merge_replay ->
ext_common.validate_replay -> score_actual.py --route orig180 (sub-panel, --expect-scenes 1) -> comparison with the original
deployment rows and state scores of the same states.  Outputs: validation_orig180/replay_subset_r1/ (inside this package).
GPU5 only (pure PTv3 / torch, no habitat)."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402

ORIG = EXT.PUB / 'bare_understanding_actual_clusters_20261011_r1'
SRC = EXT.READOUT
BASE = H / 'validation_orig180/replay_subset_r1'
NSH = 2


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def main():
    BASE.mkdir()
    ids = sorted(e['identity_sha256'] for e in json.loads((EXT.NEW_ROUTE / 'selection_smoke_old.json').read_text())['episodes'])
    panel = [p for p in json.loads((ORIG / 'panel.json').read_text()) if p['identity'] in set(ids)]
    sub = BASE / 'panel_subset.json'; sub.write_text(json.dumps(panel, indent=1))
    free = int(subprocess.check_output(['nvidia-smi', '--id=5', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
    assert free >= 4200 * NSH, free
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='5', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    rep = BASE / 'replay'; rep.mkdir(); kids = []
    for k in range(NSH):
        cmd = [sys.executable, '-B', str(H / 'replay_actual.py'), '--route', 'orig180', '--panel', str(sub), '--components', str(SRC / 'components.json'),
               '--out', str(rep / f'shard{k:02d}'), '--episodes', ','.join(ids), '--shard', str(k), '--nshards', str(NSH)]
        f = (rep / f'shard{k:02d}.log').open('x'); kids.append((subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT), f))
    rcs = [c.wait() for c, _ in kids]
    for _, f in kids:
        f.close()
    assert all(rc == 0 for rc in rcs), rcs
    merge = EXT.merge_replay(rep, NSH)
    val = EXT.validate_replay(rep / 'merged', panel, ids, 'orig180')
    with (BASE / 'score.log').open('x') as f:
        subprocess.run([sys.executable, '-B', str(H / 'score_actual.py'), '--route', 'orig180', '--panel', str(sub), '--replay', str(rep / 'merged'),
                        '--out', str(BASE / 'scores'), '--expect-scenes', '1'], stdout=f, stderr=subprocess.STDOUT, check=True, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    new = {(r['identity'], r['decision']): r for r in rows(rep / 'merged/deployment.jsonl')}
    old = {(r['identity'], r['decision']): r for r in rows(ORIG / 'replay_full_r1/deployment.jsonl') if r['identity'] in set(ids)}
    cnt = {}
    for k in set(new) & set(old):
        for f in ('native_query_locs_mtu3d', 'native_real_obj_mask', 'native_ground_logits', 'native_decision_logits', 'point_selected', 'winner', 'map_sha', 'package_sha', 'n_selected'):
            cnt.setdefault(f, [0, 0]); cnt[f][int(new[k].get(f) == old[k].get(f))] += 1
    ns = {(r['identity'], r['decision']): r for r in rows(BASE / 'scores/state_scores.jsonl')}
    os_ = {(r['identity'], r['decision']): r for r in rows(ORIG / 'scores_actual_r1/state_scores.jsonl') if r['identity'] in set(ids)}
    same = sum(ns[k]['metrics'] == os_[k]['metrics'] for k in ns if k in os_)
    res = dict(identities=[i[:12] for i in ids], shards=NSH, merge=merge, validation=val, deployment_rows=dict(new=len(new), original=len(old), common=len(set(new) & set(old))),
               deployment_field_equal_counts_differ_equal=cnt, state_scores=dict(new=len(ns), original=len(os_), metrics_identical=same))
    (BASE / 'comparison.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
