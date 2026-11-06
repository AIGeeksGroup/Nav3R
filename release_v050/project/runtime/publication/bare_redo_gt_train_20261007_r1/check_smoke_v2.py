"""Smoke checks of the GT replay v2 outputs through the CONSUMERS' loading code (CPU; physbench-objectnav-main env).
  1. index / labels / GT npz read exactly as the consumers read them: r2_train_pointsem_v2.load_index (imported, read-only,
     no bytecode written), the labels globs of r1_proposal_analysis_v1 / mh_eval_v1 and the npz reads of s1_prepare_clouds_v1 /
     mh_replay_v3 (verbatim lines);
  2. format: npz key set / dtypes identical to v1 files, step == record decision step, one file per decision, cumulative
     point count non-decreasing; label rows carry every v1 key, candidates align with the head cache;
  3. GT coverage of the reconstruction: fraction of ZPlusM merge points (inflow, all merges up to decision k) within 0.05 /
     0.10 m of the decision-k GT cloud, for the v2 range and (if present) the v1 range (0.52, 4.98);
  4. replay audits (DTG / displacement / pose errors).
Writes smoke/check_smoke_v2.json."""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
PKG = Path(__file__).resolve().parent
CAPRUN = R / 'publication/bare_redo_train_capture_20261007_r1/runs/smoke_cap_g4'
V1 = R / 'publication/bare_train_semantic_labels_20260920_r1'
GT = PKG / 'smoke/gt_clouds/train'
GT1 = PKG / 'smoke/gt_clouds_v1range/train'
LAB = PKG / 'smoke/out'
rng = np.random.default_rng(0)


def main():
    out = {}
    # ---- 1. consumer loaders
    sys.path.insert(0, str(R / 'publication/bare_r2_pointwise_semantics_20260920_r1'))
    try:
        from r2_train_pointsem_v2 import load_index           # used by r1_proposal_analysis_v1 / r2_* (--gt-index)
        ident_scene = load_index(str(GT))
        out['load_index_source'] = 'imported r2_train_pointsem_v2.load_index'
    except Exception as e:                                     # verbatim fallback (same 4 lines as s1_prepare_clouds_v1._init)
        out['load_index_source'] = f'verbatim (import failed: {type(e).__name__})'
        ident_scene = {}
        for f in glob.glob(str(GT) + '/index_*.jsonl'):
            for l in open(f):
                r = json.loads(l)
                ident_scene[r['identity']] = r['scene']
    labels = {}
    for f in glob.glob(str(LAB) + '/*/labels_*.jsonl'):        # r1_proposal_analysis_v1 / r1_calibrate / r2_train (--labels DIR)
        for l in open(f):
            r = json.loads(l)
            labels[f"{r['identity']}:{r['decision_index']}"] = r
    labels_mh = {}
    for f in LAB.glob('*/labels_*.jsonl'):                     # mh_eval_v1 (L / 'out')
        for l in open(f):
            x = json.loads(l)
            labels_mh['%s:%d' % (x['identity'], int(x['decision_index']))] = x
    out['n_index'] = len(ident_scene)
    out['n_label_rows'] = len(labels)
    assert labels.keys() == labels_mh.keys()
    # ---- 2. formats
    recs = {}
    for f in glob.glob(str(CAPRUN / 'rollout/records_*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r.get('status') == 'complete':
                recs[r['identity_sha256']] = r
    v1_npz = sorted(glob.glob(str(V1 / 'gt_clouds/train/*_0000.npz')))[0]
    z1 = np.load(v1_npz)
    v1_sig = {k: str(z1[k].dtype) for k in z1.files}
    v1_row = json.loads(open(sorted(glob.glob(str(V1 / 'out/*/labels_*.jsonl')))[0]).readline())
    fmt = collections.Counter()
    for ident, r in recs.items():
        assert ident_scene[ident] == r['scene_id']
        steps = [int(d['step']) for d in r['decision_trace']]
        files = sorted(glob.glob(str(GT / f'{ident}_*.npz')))
        assert len(files) == len(steps), (ident, len(files), len(steps))
        prev = 0
        for k, s in enumerate(steps):
            gtp = GT / f'{ident}_{k:04d}.npz'
            g = np.load(gtp)
            assert {k_: str(g[k_].dtype) for k_ in g.files} == v1_sig, ({k_: str(g[k_].dtype) for k_ in g.files}, v1_sig)
            assert int(g['step']) == s
            gxyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']    # s1_prepare_clouds_v1 / mh_replay_v3 verbatim
            ginst = g['instance']
            targets = set(int(t) for t in g['targets'])
            assert len(gxyz) >= prev and len(ginst) == len(gxyz) and np.isfinite(gxyz).all()
            prev = len(gxyz)
            lab = labels[f'{ident}:{k}']
            assert set(v1_row) <= set(lab), set(v1_row) - set(lab)
            assert lab['step'] == s and sorted(targets) == lab['target_ids']
            h = np.load(CAPRUN / 'clouds' / f'head_{ident}_{k:04d}.npz')
            real = np.nonzero(h['real_obj_mask'])[0].tolist()
            assert [c[0] for c in lab['candidates']] == real and set(lab['positives']) <= set(real)
            fmt['decisions'] += 1
            fmt['positive_rows'] += bool(lab['positives'])
            fmt['observed_rows'] += bool(lab['observed_so_far'])
            fmt['positives'] += len(lab['positives'])
            fmt['positives_voxdedup'] += len(lab['positives_voxdedup'])
            fmt['pos_both'] += len(set(lab['positives']) & set(lab['positives_voxdedup']))
            fmt['teacher_object_rows'] += bool(lab['teacher_positives'])
    out['format'] = dict(fmt, npz_signature=v1_sig, v1_label_keys_present=True)
    # ---- 3. coverage of the ZPlusM reconstruction by the GT clouds
    cov = {}
    for name, root in (('v2_range_0.03_12', GT), ('v1_range_0.52_4.98', GT1)):
        if not root.exists():
            continue
        tot = collections.Counter()
        per_ep = {}
        for ident, r in recs.items():
            acc = []
            e = collections.Counter()
            for k in range(len(r['decision_trace'])):
                inf = CAPRUN / 'clouds' / f'inflow_{ident}_{k:04d}.npz'
                if inf.exists():
                    acc.append(np.load(inf)['points'])
                if not acc:
                    continue
                pts = np.concatenate(acc)
                sub = pts[rng.choice(len(pts), size=min(len(pts), 100_000), replace=False)]
                g = np.load(root / f'{ident}_{k:04d}.npz')
                gxyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']
                d, j = cKDTree(gxyz).query(sub, k=1, distance_upper_bound=0.10)
                inst = np.where(np.isfinite(d), g['instance'][np.minimum(j, len(gxyz) - 1)], -1)
                for c in (e, tot):
                    c['n'] += len(sub)
                    c['le010'] += int((d <= 0.10).sum())
                    c['le005'] += int((d <= 0.05).sum())
                    c['labelled_nonzero'] += int((inst > 0).sum())
                    c['target'] += int(np.isin(inst, list(set(int(t) for t in g['targets']))).sum())
            per_ep[ident[:10]] = {k_: round(v / e['n'], 4) for k_, v in e.items() if k_ != 'n'}
        cov[name] = dict(cov_at_0p10=round(tot['le010'] / tot['n'], 4), cov_at_0p05=round(tot['le005'] / tot['n'], 4),
                         nonzero_instance=round(tot['labelled_nonzero'] / tot['n'], 4), target=round(tot['target'] / tot['n'], 5), per_episode=per_ep)
    out['coverage_of_inflow_points'] = cov
    # ---- 4. audits
    aud = [json.loads(l) for f in (GT / 'replay_audit_smoke.jsonl', LAB / 'shard_smoke/replay_audit_smoke.jsonl') for l in open(f)]
    out['audit'] = dict(rows=len(aud), dtg_checked=sum(x['dtg_checked'] for x in aud), dtg_max_err=max(x['dtg_max_err'] for x in aud),
                        disp_checked=sum(x['disp_checked'] for x in aud), disp_max_err=max(x['disp_max_err'] for x in aud),
                        coll_checked=sum(x['coll_checked'] for x in aud), upd_pose_checked=sum(x['upd_pose_checked'] for x in aud),
                        upd_pose_max_err=max(x['upd_pose_max_err'] for x in aud), ref_pose_checked=sum(x['ref_pose_checked'] for x in aud),
                        ref_pose_current=sum(x['ref_pose_current'] for x in aud), ref_pose_max_err=max(x['ref_pose_max_err'] for x in aud),
                        final_dtg_err=max(x['final_dtg_err'] for x in aud), sem_nonzero_frac=[x['sem_nonzero_frac'] for x in aud])
    out['audit']['seconds'] = {kind: [x['seconds'] for x in aud if x['kind'] == kind] for kind in sorted({x['kind'] for x in aud})}
    sizes = [Path(f).stat().st_size for f in glob.glob(str(GT / '*_[0-9][0-9][0-9][0-9].npz'))]
    out['storage'] = dict(npz_files=len(sizes), mbytes=round(sum(sizes) / 1e6, 2), mean_mb_per_decision=round(np.mean(sizes) / 1e6, 3))
    json.dump(out, open(PKG / 'smoke/check_smoke_v2.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
