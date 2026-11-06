"""(v2_1 = v2 + review-redo MINOR-3: EVERY error is fatal (replay, M0 sha, prepared-count, missing GT, GT step, prepare
ValueError) - the run stops instead of silently dropping clouds; a scene outside the S2 split is fatal; each cloud is written
to <name>.npz.tmp and published by os.replace (a killed run never leaves a truncated .npz that a resume would skip);
stale *.npz.tmp files are removed at start.  Content, preprocessing and labels are unchanged from v2.)
build-p1 S1 step 0 v2: Sonata inputs + per-point labels for the S1 fine-tune, from the REDO train capture with the DEPLOYED
preprocessing.  Changes vs s1_prepare_clouds_v1.py (audit m2):
  * cloud = M0 replay (deployed LRU 131072 eviction, p1v2_common.MapState incl. transactional rollback) of the recorded map
    inflow, sha256-verified against the capture at every decision (v1: confidence-evicted capture cloud);
  * preprocessing = the deployed worker's: memory_fix code root, PTV3PreprocessConfig(grid 0.02, max_points 131072,
    min_points 128, min_conf 1e-5, percentile 5 (v1: 25), 12 m), NAV3R_PTV3_OVERCAP=uniform (v1: confidence), normals 16,
    reference pose = the pose the worker encoded with (inflow reference_pose_c2w_opengl); asserted: prepared voxel count ==
    the in-loop PTv3 point count recorded by the capture (highres_point_count);
  * labels from GT replay v2 (v1 file format, nearest GT point <= 0.10 m, official goals_by_category table, 'other' = 6,
    -1 = unlabelled); GT decision key checked against the record's decision step;
  * COMPACT storage (regenerable intermediate, delete after the fine-tune): only the arrays read by the UNCHANGED
    s1_finetune_pointsem_v1.py (coord, grid_coord, feat, batch, offset, confidence, confidence_feature, agent_coord, label,
    goal_category, scene) in np.savez_compressed; grid_coord int16 and batch int8 (cast back exactly by numpy_ptv3_to_torch),
    raw confidence fp16 (NOT read by the model: numpy_ptv3_to_torch uses confidence_feature), everything the model reads
    stays fp32.  Dropped v1 fields: world_xyz, source_indices, is_target, query_locs, real_obj_mask, logits, pose.
CPU only (mtu3d env).  One episode per task (the replay is sequential).
Usage: --gt-root DIR --out DIR [--run-glob GLOB] [--procs 24] [--episodes a,b] [--limit-episodes N] [--label-stub]
--label-stub (TESTS ONLY): synthetic GT from the replayed map (random instances) -> exercises the label code path; the
output is tagged label_source=SYNTHETIC_STUB and must never be trained on.
"""
import argparse, glob, json, os, sys, time, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402

_G = {}


def _init(gt_root, stub):
    try:
        os.sched_setaffinity(0, range(os.cpu_count()))   # H100-1: Pool workers inherit a 2-CPU affinity otherwise
    except Exception:
        pass
    C.set_deployed_env()
    sys.path[:0] = [str(C.R / 'ptv3/sonata'), str(C.CODE)]
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    import nav3r.integration.ptv3_bridge as pb
    assert str(C.CODE) in pb.__file__, pb.__file__
    _G['prepare'] = prepare_sonata_from_sim3_aligned_navr1_package
    _G['cfg'] = PTV3PreprocessConfig(**C.DEPLOYED_PREP)
    _G['gt_root'] = gt_root; _G['stub'] = stub; _G['tables'] = {}


def _table(scene):
    if scene not in _G['tables']:
        _G['tables'][scene] = C.goal_table(scene, 'train')
    return _G['tables'][scene]


def _stub_gt(world, table, rng):
    """synthetic GT for code-path tests: half of the cloud points (+1 cm noise) with random instance ids."""
    keys = np.array(sorted(table) + [10 ** 6], np.int64)
    sel = rng.random(len(world)) < 0.5
    xyz = world[sel] + rng.normal(0, 0.01, (int(sel.sum()), 3)).astype(np.float32)
    return dict(xyz=xyz, inst=rng.choice(keys, int(sel.sum())).astype(np.int32), targets={int(keys[0])}, step=None)


def one_episode(job):
    ident, inflow, rec, out = job
    scene = C.scene_of(rec); table = _table(scene); res = dict(identity=ident, scene=scene, ok=0, exists=0, no_gt=0, errors=[], label_hist=[0] * 8, n_points=0, rollbacks=0)
    st = {'M0': C.MapState(C.POLICIES['M0'])}; rng = np.random.default_rng(int(ident[:8], 16))
    for dec in sorted(inflow):
        z = np.load(inflow[dec])
        C.apply_inflow(st, z)   # v2_1: replay errors propagate (fatal)
        m0 = st['M0']
        if m0.sha() != str(z['map_sha256']):
            raise RuntimeError(f'{ident[:12]} dec {dec}: M0 sha mismatch')
        dst = Path(out) / f'{ident}_{dec:04d}.npz'
        if dst.exists():
            res['exists'] += 1; continue
        if True:   # v2_1: no exception swallowing
            pkg = m0.package()
            prepared = _G['prepare'](pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=z['reference_pose_c2w_opengl'], config=_G['cfg'], normal_neighbors=C.NORMAL_NEIGHBORS)
            n = int(len(prepared['coord'])); rec_n = int(z['highres_point_count'])
            if rec_n >= 0 and n != rec_n:
                raise RuntimeError(f'{ident[:12]} dec {dec}: prepared {n} != in-loop PTv3 count {rec_n}')
            src = np.asarray(prepared['source_indices'], np.int64); world = pkg['point_cloud_world'][src].astype(np.float32)
            if _G['stub']:
                gt = _stub_gt(world, table, rng)
            else:
                gt = C.gt_load(_G['gt_root'], ident, dec)
                if gt is None:
                    raise RuntimeError(f'{ident[:12]} dec {dec}: GT v2 cloud missing')
                tr = rec['decision_trace'][dec] if dec < len(rec['decision_trace']) else None
                if gt['step'] is None or tr is None or int(tr['step']) != gt['step']:
                    raise RuntimeError(f'{ident[:12]} dec {dec}: GT step {gt["step"]} != record decision step {None if tr is None else tr["step"]}')
            inst, _ = C.nn_instance(gt, world, 0.10)
            label = np.array([table.get(int(i), 6) if i >= 0 else -1 for i in inst], np.int8)
            gc = np.asarray(prepared['grid_coord']); assert gc.min() >= 0 and gc.max() < 32767
            tmp = dst.with_name(dst.name + '.tmp')
            with open(tmp, 'wb') as fh:
                np.savez_compressed(fh, coord=prepared['coord'].astype(np.float32), grid_coord=gc.astype(np.int16), feat=prepared['feat'].astype(np.float32),
                                    batch=np.asarray(prepared['batch']).astype(np.int8), offset=np.asarray(prepared['offset'], np.int64),
                                    confidence=prepared['confidence'].astype(np.float16), confidence_feature=prepared['confidence_feature'].astype(np.float32),
                                    agent_coord=prepared['agent_coord'].astype(np.float32), label=label, goal_category=z['goal_category'], scene=np.array(scene),
                                    decision=np.array(int(dec)), map_sha256=z['map_sha256'], label_source=np.array('SYNTHETIC_STUB' if _G['stub'] else 'gt_v2_nn0.10'))
            os.replace(tmp, dst)
            assert int(np.asarray(prepared['batch']).max()) == 0 and len(prepared['offset']) == 1
            res['ok'] += 1; res['n_points'] += n
            h = np.bincount(label.astype(np.int64) + 1, minlength=8); res['label_hist'] = [a + int(b) for a, b in zip(res['label_hist'], h)]
    res['rollbacks'] = st['M0'].n_rollbacks
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gt-root', default=''); ap.add_argument('--out', required=True); ap.add_argument('--run-glob', default=str(C.CAP / 'runs/cap_train_chunk*'))
    ap.add_argument('--procs', type=int, default=24); ap.add_argument('--episodes', default=''); ap.add_argument('--limit-episodes', type=int, default=0); ap.add_argument('--label-stub', action='store_true')
    ap.add_argument('--max-decisions', type=int, default=0, help='tests: only the first N inflow decisions per episode')
    a = ap.parse_args(); assert a.label_stub or a.gt_root, '--gt-root required (GT replay v2, v1 file format)'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files, recs = C.inflow_index(a.run_glob, set(a.episodes.split(',')) if a.episodes else None)
    part = C.partition_map(); idents = sorted(files)
    unknown = sorted({C.scene_of(recs[i]) for i in idents} - set(part))
    if unknown: raise RuntimeError(f'scenes outside the S2 split: {unknown}')
    for t in out.glob('*.npz.tmp'): t.unlink()   # stale partial writes of a killed run (own outputs)
    if a.limit_episodes: idents = idents[:a.limit_episodes]
    # identity -> scene index in the v1 gt index format (index_*.jsonl) for s1_finetune_pointsem_v1.py --gt-index
    idx_dir = out.parent / (out.name + '_ident_index'); idx_dir.mkdir(exist_ok=True)
    with open(idx_dir / 'index_p1v2.jsonl', 'w') as fh:
        for i in idents:
            fh.write(json.dumps(dict(identity=i, scene=C.scene_of(recs[i]), category=recs[i]['object_category'], decisions=len(recs[i]['decision_trace']))) + '\n')
    jobs = []
    for i in idents:
        inf = files[i]['inflow']
        if a.max_decisions: inf = {d: inf[d] for d in sorted(inf)[:a.max_decisions]}
        jobs.append((i, inf, recs[i], str(out)))
    t0 = time.time(); allres = []; tot = collections.Counter(); hist = np.zeros(8, np.int64)
    with Pool(a.procs, initializer=_init, initargs=(a.gt_root, a.label_stub)) as pool:
        for k, r in enumerate(pool.imap_unordered(one_episode, jobs)):
            if r['errors']: raise RuntimeError(f'errors in {r["identity"][:12]}: {r["errors"][:3]}')
            allres.append(r); tot.update(dict(ok=r['ok'], exists=r['exists'], no_gt=r['no_gt'], errors=len(r['errors']), rollbacks=r['rollbacks'], points=r['n_points'])); hist += np.asarray(r['label_hist'])
            if (k + 1) % 20 == 0: print(json.dumps(dict(episodes=k + 1, of=len(jobs), tot=dict(tot), t=round(time.time() - t0))), flush=True)
    by_part = collections.Counter(part.get(r['scene'], 'none') for r in allres for _ in range(r['ok'] + r['exists']))
    size = sum(os.path.getsize(f) for f in glob.glob(str(out / '*.npz')))
    summ = dict(episodes=len(jobs), totals=dict(tot), clouds_by_partition=dict(by_part), label_hist_unlab_then_7cls=hist.tolist(), bytes_out=size, mb_per_cloud=round(size / max(tot['ok'] + tot['exists'], 1) / 2 ** 20, 2),
                seconds=round(time.time() - t0), label_source='SYNTHETIC_STUB' if a.label_stub else a.gt_root, deployed_prep=C.DEPLOYED_PREP, deployed_env=C.DEPLOYED_ENV, code_root=str(C.CODE),
                errors=[(r['identity'][:12], r['errors'][:3]) for r in allres if r['errors']][:30])
    json.dump(dict(summary=summ, episodes=allres), open(out.parent / (out.name + '_prepare_summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
