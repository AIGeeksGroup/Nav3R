"""EXT360 shared helpers (new file, not a copy): scene-cluster paired bootstrap and robust shard I/O.

Bootstrap (PREREG_ACTIVE_EXT360_ZH.md section 4): the scenes are resampled with replacement, 10000 draws,
numpy default_rng(42).integers(0, S, (10000, S)) with the scenes in order of first appearance in the selection; the
statistic of a draw is the paired difference of the scene-pooled means (sum of paired differences of the drawn scenes
divided by their episode count).  With equal episodes per scene this equals the mean of the drawn scene means, and
with one episode per scene the scene means are the rows themselves, i.e. exactly the original row bootstrap
(same RNG call, same shape, same order, same float operations)."""
import json
from pathlib import Path
import numpy as np

DESCRIPTION = ('scene-cluster paired bootstrap: scenes resampled with replacement, 10000 draws, numpy default_rng(42); '
               'statistic = paired difference of scene-pooled means; 1 episode/scene == original row bootstrap')


def scene_table(values, scenes):
    values = np.asarray(values, float); scenes = list(scenes)
    assert values.ndim == 1 and len(values) == len(scenes) and len(values) > 0
    order = list(dict.fromkeys(scenes)); pos = {s: k for k, s in enumerate(order)}
    sums = np.zeros(len(order)); counts = np.zeros(len(order))
    for v, s in zip(values, scenes):
        sums[pos[s]] += v; counts[pos[s]] += 1
    return order, sums, counts


def draws(n_scenes, seed=42, n=10000):
    return np.random.default_rng(seed).integers(0, n_scenes, (n, n_scenes))


def replicates(diff, scenes, seed=42, n=10000):
    order, sums, counts = scene_table(diff, scenes); ix = draws(len(order), seed, n)
    if np.all(counts == counts[0]):
        return (sums / counts)[ix].mean(1)
    return sums[ix].sum(1) / counts[ix].sum(1)


def ci95(diff, scenes, seed=42, n=10000):
    return np.quantile(replicates(diff, scenes, seed, n), [.025, .975]).tolist()


def per_scene_counts(scenes):
    _, _, counts = scene_table(np.zeros(len(list(scenes))), scenes)
    return sorted({int(c) for c in counts})


def complete_ids(run):
    """identities with a complete record in a shard; an unterminated final line (killed shard) is ignored"""
    out = set()
    for f in sorted((Path(run) / 'rollout').glob('records_*.jsonl')):
        with f.open() as fh:
            for line in fh:
                if not line.endswith('\n') or not line.strip():
                    continue
                r = json.loads(line)
                if r.get('status') == 'complete':
                    assert r['identity_sha256'] not in out, ('identity complete twice in one shard', str(run))
                    out.add(r['identity_sha256'])
    return out


def validated_complete_ids(run):
    """complete identities of a shard whose recorder output passed the controller's capture validation; else empty"""
    v = Path(run) / 'capture_validation.json'
    if not v.exists() or not json.loads(v.read_text()).get('passed'):
        return set()
    return complete_ids(run)


def tests():
    rng = np.random.default_rng(0); d = rng.integers(-1, 2, 36).astype(float); sc = ['s%02d' % i for i in range(36)]
    old = np.quantile(d[np.random.default_rng(42).integers(0, 36, (10000, 36))].mean(1), [.025, .975]).tolist()
    assert ci95(d, sc) == old, 'k=1 must equal the original row bootstrap exactly'
    d10 = rng.integers(-1, 2, 360).astype(float); sc10 = [sc[i % 36] for i in range(360)]
    r = replicates(d10, sc10); _, s, c = scene_table(d10, sc10); ix = draws(36)
    pooled = np.array([s[row].sum() / c[row].sum() for row in ix])
    assert np.allclose(r, pooled, rtol=0, atol=1e-12) and per_scene_counts(sc10) == [10]
    assert abs(d10.mean() - (s / c).mean()) < 1e-12
    du = d10[:-1]; scu = sc10[:-1]; ru = replicates(du, scu); _, su, cu = scene_table(du, scu)
    assert np.allclose(ru, np.array([su[row].sum() / cu[row].sum() for row in ix]), rtol=0, atol=1e-12)
    return dict(passed=True, checks=4)


if __name__ == '__main__':
    print(json.dumps(tests()))
