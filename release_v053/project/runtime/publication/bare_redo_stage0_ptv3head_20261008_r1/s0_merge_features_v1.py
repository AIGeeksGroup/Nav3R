"""Stage 0 step 2b: merge the extraction shards into one compact file per encoder and apply the feature gates G1-G3
(PREREG_STAGE0_PTV3HEAD_ZH.md section 3).  G1/G2 are hard errors inside the extractor (a finished shard implies they held
at every decision); here: every shard complete, every q-row present exactly once, n_real per row == q-row real mask,
G3 (encoded point count == recorded highres_point_count) >= 95% of q-row decisions with an inflow file.
Output: features/ptv3_pool_<enc>.pt = {schema, encoder, offsets [6341] over REAL candidates in decision_row order,
feats fp16 [n_real_total,1088], valid bool [n_real_total], qrows_sha256, ...} and features/feature_gates.json.
Refuses to overwrite.  Usage: python s0_merge_features_v1.py [--nshards 6]
"""
import sys
sys.dont_write_bytecode = True
import argparse, collections, hashlib, json, time
from pathlib import Path
import numpy as np
import torch

PKG = Path(__file__).resolve().parent
QROWS = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_head_20261007_r1/qrows/qrows_v2_1.pt')
QROWS_SHA = '4f0affb274706e6daacc04a94f059275e20733c30bba179b00cb40678b66282e'
ENCS = ('sonata', 's1')


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--nshards', type=int, default=6); ap.add_argument('--shards', default=str(PKG / 'features/shards'))
    a = ap.parse_args(); out = PKG / 'features'; gates_path = out / 'feature_gates.json'
    for p in [gates_path] + [out / f'ptv3_pool_{e}.pt' for e in ENCS]:
        if p.exists(): raise SystemExit(f'refusing to overwrite {p}')
    assert sha256_file(QROWS) == QROWS_SHA
    Q = torch.load(QROWS, map_location='cpu', weights_only=False); off = Q['offsets']; nrows = len(Q['meta'])
    feats = {}; stats = []; logs = []
    for k in range(a.nshards):
        st = json.loads((Path(a.shards) / f'shard_{k:02d}.json').read_text())
        assert st['complete'] and st['nshards'] == a.nshards and st['shard'] == k, (k, st.get('complete'))
        stats.append(st)
        sh = torch.load(Path(a.shards) / f'shard_{k:02d}.pt', weights_only=False)['features']
        dup = set(sh) & set(feats)
        assert not dup, f'duplicate rows {sorted(dup)[:5]}'
        feats.update(sh)
        logs += [json.loads(l) for l in open(Path(a.shards) / f'shard_{k:02d}.jsonl') if l.strip()]
    assert sorted(feats) == list(range(nrows)), (len(feats), nrows)
    S = collections.Counter()
    for st in stats:
        for key in ('n_inflow_decisions', 'm0_sha_ok', 'rollbacks', 'qrow_decisions', 'qrow_missing_inflow', 'empty_map', 'hrc_equal', 'hrc_compared'):
            S[key] += st[key]
    det = [d for st in stats for d in st['det']]
    g1 = S['m0_sha_ok'] == S['n_inflow_decisions']; g2 = S['qrow_decisions'] + S['qrow_missing_inflow'] == nrows
    g3_rate = S['hrc_equal'] / max(S['hrc_compared'], 1); g3 = g3_rate >= 0.95
    # one log line per row (resumed shards may have repeated lines for an episode re-run: keep the last)
    last = {}
    for r in logs: last[r['row']] = r
    assert sorted(last) == list(range(nrows))
    part = [m['partition'] for m in Q['meta']]
    desc = {}
    for enc in ENCS:
        offs = [0]; F = []; V = []
        for k in range(nrows):
            n_real = int(Q['real'][int(off[k]):int(off[k + 1])].sum()); f = feats[k]
            assert f['n_real'] == n_real and f[enc].shape == (n_real, 1088) and f[enc].dtype == torch.float16 and f[f'{enc}_valid'].shape == (n_real,), k
            F.append(f[enc]); V.append(f[f'{enc}_valid']); offs.append(offs[-1] + n_real)
        Ft = torch.cat(F); Vt = torch.cat(V); offs_t = torch.tensor(offs, dtype=torch.int64)
        assert bool(torch.isfinite(Ft.float()).all()) and bool((Ft[~Vt] == 0).all())
        by_part = {}
        for p_ in ('training', 'selection', 'confirmation'):
            idx = [k for k in range(nrows) if part[k] == p_]
            v = torch.cat([Vt[offs[k]:offs[k + 1]] for k in idx]); by_part[p_] = dict(rows=len(idx), real_cands=int(v.numel()), valid_rate=float(v.float().mean()))
        pool_pts = [r.get(f'{enc}_mean_pool_pts') for r in last.values() if r.get(f'{enc}_mean_pool_pts') is not None]
        desc[enc] = dict(real_cands=int(Vt.numel()), valid_rate=float(Vt.float().mean()), by_partition=by_part, mean_pooled_points_per_real_cand=float(np.mean(pool_pts)))
        obj = dict(schema='nav3r-stage0-ptv3pool/v1', encoder=enc, offsets=offs_t, feats=Ft, valid=Vt, qrows=str(QROWS), qrows_sha256=QROWS_SHA,
                   definition='mean of candidate-local PTv3 high-res backbone features with mask & distance<=1.5 m (deployed bind_highres_ptv3_to_candidates default shells + f3_head_infer.ptv3_pool), M0 replay, deployed prep; real candidates only, decision_row order',
                   extractor_sha256=stats[0]['script_sha256'], created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        p = out / f'ptv3_pool_{enc}.pt'; tmp = p.with_name('tmp_' + p.name); torch.save(obj, tmp); tmp.rename(p)
        desc[enc]['file'] = str(p); desc[enc]['sha256'] = sha256_file(p)
    pe = sum(1 for r in last.values() if r.get('points_equal_encoders') is False)
    gates = dict(schema='nav3r-stage0-feature-gates/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), totals=dict(S), rows=nrows,
                 G1_m0_sha_all_equal=g1, G2_candidates_equal_all_qrows=g2, G3_points_equal_hrc_rate=g3_rate, G3_pass=g3,
                 encoders_point_count_mismatch=pe, determinism_checks=det, all_pass=bool(g1 and g2 and g3), descriptive=desc,
                 extractor_sha256=sorted({st['script_sha256'] for st in stats}), merge_script_sha256=sha256_file(Path(__file__).resolve()))
    gates_path.write_text(json.dumps(gates, indent=1)); print(json.dumps(gates, indent=1))
    if not gates['all_pass']:
        raise SystemExit('FEATURE GATES FAILED (do not train)')


if __name__ == '__main__':
    main()
