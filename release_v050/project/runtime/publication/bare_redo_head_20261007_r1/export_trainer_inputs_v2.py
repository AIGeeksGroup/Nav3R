"""REDO identity head v2 (2026-10-07), step 3a: turn the v2 q-row file into the two inputs the UNCHANGED trainer
f3_head_fusion_train_v1c.py (sha256 41be8421...) consumes:

  --packed DIR        -> DIR/pack_00.pt : list of row dicts (the trainer globs pack_*.pt, torch.load, concatenates)
  --feature-cache F   -> F (frozen_features.pt): {decision_row: {logit, qfeat, decision}, '_g0': {...}}; when it exists the
                         trainer does NOT build the frozen MTU3D model (no forward pass is needed or possible: the slim
                         capture has no stage-2 batch).

Exact dtype / layout of the v1 inputs (checked against bare_f3_input_fusion_20260919_r1/packed/pack_00.pt and
runs_head/frozen_features.pt):
  row: decision_row int, episode str (identity sha), decision_index int, scene str, category str, partition str,
       object_row bool, positives list[int] (teacher object positives; replaced by --positives-json strict labels in the
       trainer for every key), batch {'real_obj_pad_masks': bool (1,N), 'query_locs': float32 (1,N,6)},
       geom float32 (N,22), ptv3 float16, ptv3_valid bool (N,), baseline_ground_logits float32 (1,N),
       baseline_decision_logits float32 (1,2)
  feature: logit float32 (N,), qfeat float16 (N,768), decision float32 (2,); int keys == decision_row
Differences (documented, inert for --inputs qfeat+logit):
  * batch holds only real_obj_pad_masks + query_locs (the only batch fields the trainer reads are real_obj_pad_masks,
    and 'batch' itself only in the frozen-forward branch that the feature cache disables);
  * geom = all-NaN float32 (N,22): the 22 F1 geometry descriptors need the candidate-local memory, which the slim
    capture does not store.  The trainer computes geom_mu/geom_sd buffers from it (-> NaN buffers in best_head.pt,
    never used by a qfeat+logit head); any run with 'geom' in --inputs would produce NaN loss (fails loudly);
  * ptv3 = float16 (N,0) and ptv3_valid = False: PTv3 pooled features are likewise unavailable; 'ptv3' in --inputs
    fails on the Linear(1088,64) shape check;
  * logit = the capture's baseline_ground_logits (the live frozen stage-2 output; v1 recomputed it offline from the
    cached batch and found G0 = 0 vs the same cached logits), qfeat = the capture's fp16 query features (v1: frozen
    forward .half()), decision = baseline_decision_logits;
  * '_g0' carries the G0' summary of the q-row file instead of v1's frozen-vs-cached diff;
  * single shard pack_00.pt in decision_row order (v1: 6 interleaved shards; only changes the shuffle order).
Refuses smoke q-rows unless --allow-smoke.  Usage: python export_trainer_inputs_v2.py <qrows.pt> <out_dir> [--allow-smoke]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
GEOM_DIM = 22


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('qrows'); ap.add_argument('out'); ap.add_argument('--allow-smoke', action='store_true')
    a = ap.parse_args(); t0 = time.time()
    qpath = Path(a.qrows).resolve(); out = Path(a.out); (out / 'packed').mkdir(parents=True, exist_ok=True)
    pack_path = out / 'packed/pack_00.pt'; feat_path = out / 'frozen_features.pt'; rep_path = out / 'export_report.json'
    for p in (pack_path, feat_path, rep_path):
        if p.exists():
            raise SystemExit(f'refusing to overwrite {p}')
    assert not list((out / 'packed').glob('pack_*.pt')), 'packed dir must be empty (the trainer globs pack_*.pt)'
    Q = torch.load(qpath, map_location='cpu', weights_only=False)
    assert Q['schema'] == 'nav3r-redo-qrows/v2'
    if Q.get('smoke') and not a.allow_smoke:
        raise SystemExit('smoke q-rows: pass --allow-smoke (test only)')
    off = Q['offsets']; rows = []; feats = {}
    for k, m in enumerate(Q['meta']):
        assert m['decision_row'] == k and m['category'] in CATS and m['partition'] in ('training', 'selection', 'confirmation')
        s, e = int(off[k]), int(off[k + 1]); n = e - s
        real = Q['real'][s:e].clone(); ql = Q['query_locs'][s:e].clone(); gl = Q['ground_logits'][s:e].clone(); dl = Q['decision_logits'][k].clone()
        qf = Q['qfeat'][s:e].clone()
        assert real.dtype == torch.bool and ql.dtype == torch.float32 and gl.dtype == torch.float32 and dl.dtype == torch.float32 and qf.dtype == torch.float16
        assert qf.shape == (n, 768) and ql.shape == (n, 6) and dl.shape == (2,)
        pos = [int(i) for i in m['teacher_object_positives']]
        rows.append(dict(decision_row=k, episode=m['episode'], decision_index=int(m['decision_index']), scene=m['scene'], category=m['category'],
                         partition=m['partition'], object_row=bool(pos), positives=pos,
                         batch={'real_obj_pad_masks': real.unsqueeze(0), 'query_locs': ql.unsqueeze(0)},
                         geom=torch.full((n, GEOM_DIM), float('nan'), dtype=torch.float32), ptv3=torch.zeros((n, 0), dtype=torch.float16),
                         ptv3_valid=torch.zeros(n, dtype=torch.bool), baseline_ground_logits=gl.clone().unsqueeze(0), baseline_decision_logits=dl.clone().unsqueeze(0),
                         v2_meta=dict(partition_s2=m['partition_s2'], step=m['step'], run_dir=m['run_dir'], teacher_null=m['teacher_null'], smoke=m['smoke'])))
        feats[k] = dict(logit=gl, qfeat=qf, decision=dl)
    g0 = dict(source="v2: cached live-forward qfeat/logits of the redo capture; no frozen forward (slim cache has no batch)",
              g0prime_max_abs_real=max((m['g0p_max_abs_real'] for m in Q['meta']), default=None),
              g0prime_max_abs_all=max((m['g0p_max_abs_all'] for m in Q['meta']), default=None),
              g0prime_tol=Q['provenance']['g0_tol'], rows=len(rows), qrows_sha256=sha256_file(qpath), smoke=bool(Q.get('smoke')))
    feats['_g0'] = g0
    tmp = pack_path.with_name('tmp_pack.ptx'); torch.save(rows, tmp); os.replace(tmp, pack_path)
    tmp = feat_path.with_name('tmp_feat.ptx'); torch.save(feats, tmp); os.replace(tmp, feat_path)
    rep = dict(schema='nav3r-redo-trainer-inputs-report/v2', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script_sha256=sha256_file(Path(__file__).resolve()),
               qrows=str(qpath), qrows_sha256=g0['qrows_sha256'], smoke=bool(Q.get('smoke')), rows=len(rows),
               rows_by_partition={p: sum(r['partition'] == p for r in rows) for p in ('training', 'selection', 'confirmation')},
               teacher_object_rows=sum(r['object_row'] for r in rows), pack=str(pack_path), pack_sha256=sha256_file(pack_path),
               feature_cache=str(feat_path), feature_cache_sha256=sha256_file(feat_path), g0=g0, seconds=time.time() - t0)
    rep_path.write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
