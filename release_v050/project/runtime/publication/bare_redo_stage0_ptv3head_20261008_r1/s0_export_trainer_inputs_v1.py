"""Stage 0 step 2c: trainer inputs WITH real candidate-local PTv3 features for the UNCHANGED trainer
f3_head_fusion_train_v1c.py (sha 41be8421...).  Identical to bare_redo_head_20261007_r1/export_trainer_inputs_v2.py
except that ptv3 = float16 (N,1088) (pooled feature on REAL candidates, 0 elsewhere) and ptv3_valid = bool (N,) (False on
non-real candidates), exactly the v1 F3 layout (f3_pack_decisions_v1).

  --encoder sonata|s1        features/ptv3_pool_<enc>.pt (s0_merge_features_v1.py)
  --shuffle-seed S           SH control (prereg section 5): within each partition, one random permutation of all REAL
                             candidates' (pooled feature, valid) pairs across rows (np.random.default_rng(S), partitions in
                             the order training, selection, confirmation)
  out: <ti>/packed_<variant>/pack_00.pt ; <ti>/frozen_features.pt is written once (shared by all variants; same content
       as export v2) ; <ti>/export_<variant>.json
G4 (hard): every non-ptv3 field of every row == the deployed head's trainer_inputs/packed/pack_00.pt (exact; geom both
all-NaN) and the feature cache == its frozen_features.pt (exact per key).  Refuses to overwrite.
Usage: python s0_export_trainer_inputs_v1.py --encoder sonata [--shuffle-seed 20261008] [--ti DIR]
"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch

PKG = Path(__file__).resolve().parent
HEAD = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_head_20261007_r1')
QROWS = HEAD / 'qrows/qrows_v2_1.pt'
QROWS_SHA = '4f0affb274706e6daacc04a94f059275e20733c30bba179b00cb40678b66282e'
REF_PACK_SHA = 'a777f00916c10a0669558bd506548aa23a55d70d67bc0258f13fa8e0b78a93d8'
REF_FEAT_SHA = '85cd62e6225a3a8bf863f4caa0eee685c7b14fa36acb6e9e76dfd86fad76c0cd'
CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
GEOM_DIM = 22


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def same(x, y):
    if torch.is_tensor(x):
        if not (torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape): return False
        if x.is_floating_point():
            nx, ny = torch.isnan(x), torch.isnan(y)
            return bool(torch.equal(nx, ny) and torch.equal(x[~nx], y[~ny]))
        return bool(torch.equal(x, y))
    if isinstance(x, dict):
        return isinstance(y, dict) and set(x) == set(y) and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return isinstance(y, (list, tuple)) and len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
    return x == y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--encoder', required=True, choices=['sonata', 's1']); ap.add_argument('--shuffle-seed', type=int, default=None)
    ap.add_argument('--ti', default=str(PKG / 'trainer_inputs'))
    a = ap.parse_args(); t0 = time.time(); ti = Path(a.ti)
    variant = a.encoder + ('' if a.shuffle_seed is None else '_shuf')
    pack_dir = ti / f'packed_{variant}'; pack_path = pack_dir / 'pack_00.pt'; feat_path = ti / 'frozen_features.pt'; rep_path = ti / f'export_{variant}.json'
    for p in (pack_path, rep_path):
        if p.exists(): raise SystemExit(f'refusing to overwrite {p}')
    pack_dir.mkdir(parents=True, exist_ok=True)
    assert not list(pack_dir.glob('pack_*.pt'))
    assert sha256_file(QROWS) == QROWS_SHA
    Q = torch.load(QROWS, map_location='cpu', weights_only=False)
    assert Q['schema'] == 'nav3r-redo-qrows/v2' and not Q.get('smoke')
    PF = torch.load(PKG / f'features/ptv3_pool_{a.encoder}.pt', weights_only=False)
    assert PF['encoder'] == a.encoder and PF['qrows_sha256'] == QROWS_SHA
    pf_sha = sha256_file(PKG / f'features/ptv3_pool_{a.encoder}.pt')
    poff = PF['offsets']; PFE = PF['feats']; PVA = PF['valid']
    off = Q['offsets']; nrows = len(Q['meta'])
    if a.shuffle_seed is not None:
        rng = np.random.default_rng(a.shuffle_seed); PFE = PFE.clone(); PVA = PVA.clone(); perm_info = {}
        for p_ in ('training', 'selection', 'confirmation'):
            idx = torch.cat([torch.arange(int(poff[k]), int(poff[k + 1])) for k in range(nrows) if Q['meta'][k]['partition'] == p_])
            perm = torch.from_numpy(rng.permutation(len(idx)))
            PFE[idx] = PF['feats'][idx[perm]]; PVA[idx] = PF['valid'][idx[perm]]
            perm_info[p_] = dict(real_cands=int(len(idx)), fixed_points=int((perm == torch.arange(len(idx))).sum()))
    else:
        perm_info = None
    rows = []; feats = {}
    for k, m in enumerate(Q['meta']):
        assert m['decision_row'] == k and m['category'] in CATS and m['partition'] in ('training', 'selection', 'confirmation')
        s, e = int(off[k]), int(off[k + 1]); n = e - s
        real = Q['real'][s:e].clone(); ql = Q['query_locs'][s:e].clone(); gl = Q['ground_logits'][s:e].clone(); dl = Q['decision_logits'][k].clone()
        qf = Q['qfeat'][s:e].clone()
        assert real.dtype == torch.bool and ql.dtype == torch.float32 and gl.dtype == torch.float32 and dl.dtype == torch.float32 and qf.dtype == torch.float16
        assert qf.shape == (n, 768) and ql.shape == (n, 6) and dl.shape == (2,)
        ps, pe = int(poff[k]), int(poff[k + 1]); assert pe - ps == int(real.sum())
        ptv3 = torch.zeros((n, 1088), dtype=torch.float16); pval = torch.zeros(n, dtype=torch.bool)
        ptv3[real] = PFE[ps:pe]; pval[real] = PVA[ps:pe]
        pos = [int(i) for i in m['teacher_object_positives']]
        rows.append(dict(decision_row=k, episode=m['episode'], decision_index=int(m['decision_index']), scene=m['scene'], category=m['category'],
                         partition=m['partition'], object_row=bool(pos), positives=pos,
                         batch={'real_obj_pad_masks': real.unsqueeze(0), 'query_locs': ql.unsqueeze(0)},
                         geom=torch.full((n, GEOM_DIM), float('nan'), dtype=torch.float32), ptv3=ptv3,
                         ptv3_valid=pval, baseline_ground_logits=gl.clone().unsqueeze(0), baseline_decision_logits=dl.clone().unsqueeze(0),
                         v2_meta=dict(partition_s2=m['partition_s2'], step=m['step'], run_dir=m['run_dir'], teacher_null=m['teacher_null'], smoke=m['smoke'])))
        feats[k] = dict(logit=gl, qfeat=qf, decision=dl)
    g0 = dict(source="v2: cached live-forward qfeat/logits of the redo capture; no frozen forward (slim cache has no batch)",
              g0prime_max_abs_real=max((m['g0p_max_abs_real'] for m in Q['meta']), default=None),
              g0prime_max_abs_all=max((m['g0p_max_abs_all'] for m in Q['meta']), default=None),
              g0prime_tol=Q['provenance']['g0_tol'], rows=len(rows), qrows_sha256=QROWS_SHA, smoke=bool(Q.get('smoke')))
    # G4: identity with the deployed head's trainer inputs (all fields except ptv3 / ptv3_valid)
    ref_pack = HEAD / 'trainer_inputs/packed/pack_00.pt'; ref_feat = HEAD / 'trainer_inputs/frozen_features.pt'
    assert sha256_file(ref_pack) == REF_PACK_SHA
    ref = torch.load(ref_pack, weights_only=False); assert len(ref) == len(rows)
    bad = [k for k, (r, x) in enumerate(zip(rows, ref)) if not (set(r) == set(x) and all(same(r[f], x[f]) for f in r if f not in ('ptv3', 'ptv3_valid')))]
    assert not bad, f'G4 FAILED (pack rows differ from the deployed head inputs): {bad[:5]}'
    del ref
    if feat_path.exists():
        g4_feat = 'existing cache reused'
        cached_sha = sha256_file(feat_path)
    else:
        assert sha256_file(ref_feat) == REF_FEAT_SHA
        rf = torch.load(ref_feat, weights_only=False); rg0 = rf.pop('_g0')
        badf = [k for k in range(nrows) if not same(feats[k], rf[k])]
        assert not badf and set(rf) == set(feats), f'G4 FAILED (feature cache differs): {badf[:5]}'
        del rf
        feats['_g0'] = g0
        tmp = feat_path.with_name('tmp_feat.ptx'); torch.save(feats, tmp); os.replace(tmp, feat_path)
        cached_sha = sha256_file(feat_path); g4_feat = f'written; equal per key to the deployed cache (sha equal: {cached_sha == REF_FEAT_SHA})'
    tmp = pack_path.with_name('tmp_pack.ptx'); torch.save(rows, tmp); os.replace(tmp, pack_path)
    real_valid = [bool(v) for r in rows for v in r['ptv3_valid'][r['batch']['real_obj_pad_masks'][0]].tolist()]
    rep = dict(schema='nav3r-stage0-trainer-inputs-report/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script_sha256=sha256_file(Path(__file__).resolve()),
               variant=variant, encoder=a.encoder, shuffle_seed=a.shuffle_seed, shuffle_info=perm_info, ptv3_pool_file_sha256=pf_sha,
               rows=len(rows), rows_by_partition={p: sum(r['partition'] == p for r in rows) for p in ('training', 'selection', 'confirmation')},
               real_valid_rate=float(np.mean(real_valid)), G4_pack_rows_equal_deployed=True, G4_feature_cache=g4_feat,
               pack=str(pack_path), pack_sha256=sha256_file(pack_path), feature_cache=str(feat_path), feature_cache_sha256=cached_sha, g0=g0, seconds=time.time() - t0)
    rep_path.write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
