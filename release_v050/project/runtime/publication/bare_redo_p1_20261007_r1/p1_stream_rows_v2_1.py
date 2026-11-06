"""(v2_1 = v2 + review-redo RISK-2 / MINOR-3: crash-safe per-episode storage via p1v2_1_rows.EpisodeWriter (tmp dir +
atomic rename, run_id on every row, stale .tmp_ dirs of this shard removed at start, resume = skip published episodes);
a scene outside the S2 split, a replay / M0-sha / prepare error are hard errors; --test-crash-after N (tests only) raises after N decisions in this run.
Row content and computation are unchanged from v2.)
build-p1 step 4a: STREAMING verifier / calibration / theta_q data under DEPLOYED semantics (audit m2 / F5).

Per complete capture episode, decisions in order:
  inflow merges -> MapState M5t09 (deployed P3mh memory policy, mh_policy_patch 'protect', cap 131072, tau_keep 0.9, budget
  16384; incl. transactional rollback) [+ M0 in lock-step: its sha must equal the capture's recorded map sha, else the
  episode is dropped] -> deployed preprocessing (p1v2_common.DEPLOYED_PREP, max_points = cap) -> encode_frozen_backbone of
  the deployed PTV3TokenEncoder construction with the NEW S1 backbone (fp32 compute, fp16 high-res cache, Morton order,
  exactly the worker's ensure_decision_point_cache) -> NEW S1 pointsem head (p1_proposals code path: softmax of
  head(feats.float()) in 131072-chunks) -> clusters (tau 0.5, minpts 30, 0.10 m 26-conn; FIXED) sorted by mean p, TOP-16
  kept (deployed max_proposals) -> per cluster: the deployed 22-d hand feature vector (p1_proposals.hand_features with the
  same arguments) + the cluster-mean PTv3 feature computed exactly as deployed (feats[idx].float().mean(0) on the GPU, fp32)
  -> GT purity labels (GT replay v2 file, nearest GT point <= 0.10 m; purity_target = fraction of cluster points on a goal
  instance of the episode) -> M5t09 protected-set update with the NEW head probabilities (in-loop hook semantics: after P1,
  only for the 6 goal categories; kd-tree map of the Morton-ordered cache onto the prepare source indices, asserted EXACT).
Writes only small rows: episodes/<identity>/{decisions.jsonl, clusters.jsonl, cfeat.npy (fp32 [n_clusters, 1088]), done.json}.
No prepared / encoded clouds are written.  mtu3d env, one GPU.
Usage: --backbone-state PT --pointsem PT --gt-root DIR --out DIR [--shard k --nshards n] [--episodes a,b] [--max-decisions N]
       [--check-proposer N] [--label-stub]
"""
import argparse, glob, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
import p1v2_1_rows as RW  # noqa: E402

DEPLOYED_P1 = C.P / 'bare_depthspin_rerun_20261006_r1'   # p1_proposals.py of the deployed package (sha pinned in its package_config)


def clusters_deployed(prob, world, tau, minpts, vox):
    """p1_proposals.PointProposer.propose clustering (verbatim logic): returns (all clusters sorted by -mean p, reason)."""
    m = np.nonzero(prob > tau)[0]
    if len(prob) < minpts: return [], 'too_few_points', int(len(m))
    if len(m) < minpts: return [], 'no_points_above_tau', int(len(m))
    v = np.floor(world[m] / vox).astype(np.int64); v -= v.min(0); shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000: return [], 'grid_too_large', int(len(m))
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1; lab, nl = ndimage.label(grid, structure=np.ones((3, 3, 3))); pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    clusters = [m[pl == c] for c in range(1, nl + 1) if (pl == c).sum() >= minpts]
    if not clusters: return [], 'no_cluster', int(len(m))
    return sorted(clusters, key=lambda idx: -float(prob[idx].mean())), None, int(len(m))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--backbone-state', required=True); ap.add_argument('--pointsem', required=True); ap.add_argument('--gt-root', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--run-glob', default=str(C.CAP / 'runs/cap_train_chunk*')); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--episodes', default=''); ap.add_argument('--max-decisions', type=int, default=0); ap.add_argument('--label-stub', action='store_true')
    ap.add_argument('--check-proposer', type=int, default=3, help='first N decisions with clusters: compare clusters with the deployed PointProposer.propose')
    ap.add_argument('--test-crash-after', type=int, default=0, help='TESTS ONLY: raise after N decisions in this run')
    a = ap.parse_args(); assert a.label_stub or a.gt_root
    if a.test_crash_after: assert '/tests/' in str(Path(a.out).resolve()) + '/', '--test-crash-after only for outputs under tests/'
    C.set_deployed_env(); torch.set_num_threads(8)
    sys.path[:0] = [str(C.R / 'ptv3/sonata'), str(C.CODE), str(DEPLOYED_P1)]
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package as prepare
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    import p1_proposals as PP
    dep_cfg = json.load(open(DEPLOYED_P1 / 'package_config.json'))
    assert C.sha256_file(DEPLOYED_P1 / 'p1_proposals.py') == dep_cfg['code_sha256']['p1_proposals.py']
    device = torch.device('cuda')
    enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=str(C.SONATA), download_root=str(C.SONATA.parent), **C.ENCODER_KW).to(device).eval()
    enc.backbone.load_state_dict(torch.load(a.backbone_state, map_location='cpu', weights_only=False)['state']); enc.eval()
    head = PP.PointHead().to(device); head.load_state_dict(torch.load(a.pointsem, map_location='cpu', weights_only=False)['state']); head.eval()
    for p_ in list(head.parameters()) + list(enc.parameters()): p_.requires_grad_(False)
    checker = None
    if a.check_proposer:
        spec = dict(json.load(open(DEPLOYED_P1 / 'arms_depthspin.json'))['p3mh_M5t09']['p1']); spec['pointsem_checkpoint'] = a.pointsem
        checker = PP.PointProposer(spec, device)   # deployed verifier/calibration only make propose() run; clusters are compared
    cfg = PTV3PreprocessConfig(**dict(C.DEPLOYED_PREP, max_points=int(C.POLICIES['M5t09']['cap'])))
    tau, minpts, kmax, vox = C.P1_FIXED['tau'], C.P1_FIXED['minpts'], C.P1_FIXED['max_proposals'], C.P1_FIXED['vox']
    assert vox == PP.VOX
    files, recs = C.inflow_index(a.run_glob, set(a.episodes.split(',')) if a.episodes else None)
    part = C.partition_map(); idents = [e for k, e in enumerate(sorted(files)) if k % a.nshards == a.shard]
    out = Path(a.out); (out / 'episodes').mkdir(parents=True, exist_ok=True)
    unknown = sorted({C.scene_of(recs[i]) for i in idents} - set(part))
    if unknown: raise RuntimeError(f'scenes outside the S2 split: {unknown}')
    run_id = RW.new_run_id(); n_stale = RW.clean_stale_tmp(out, idents); done = RW.published(out)
    print(json.dumps(dict(run_id=run_id, shard=a.shard, episodes=len(idents), already_published=len(done & set(idents)), stale_tmp_removed=n_stale)), flush=True)
    n_dec_total = 0
    n_checked = 0; t_all = time.time(); tables = {}
    for ident in idents:
        if ident in done: continue
        rec = recs[ident]; scene = C.scene_of(rec); p = part[scene]; inflow = files[ident]['inflow']
        if scene not in tables: tables[scene] = C.goal_table(scene, 'train')
        decs = sorted(inflow)[:a.max_decisions] if a.max_decisions else sorted(inflow)
        st = {'M5t09': C.MapState(C.POLICIES['M5t09']), 'M0': C.MapState(C.POLICIES['M0'])}; W = RW.EpisodeWriter(out, ident, run_id); n_cl = 0; t_ep = time.time(); ep_ok = True
        outcome = dict(success_010m=rec.get('success_010m'), success_025m=rec.get('success_025m'), stop_called=rec.get('stop_called'), final_dtg_m=rec.get('final_dtg_m'))
        rng = np.random.default_rng(int(ident[:8], 16))
        for dec in decs:
            if a.test_crash_after and n_dec_total >= a.test_crash_after: raise RuntimeError(f'TEST CRASH after {n_dec_total} decisions')
            n_dec_total += 1
            z = np.load(inflow[dec]); row = dict(key=f'{ident}:{dec}', identity=ident, decision=int(dec), scene=scene, partition=p, goal=str(z['goal_category']).strip().lower(), has_cloud=True)
            C.apply_inflow(st, z)   # v2_1: any replay error is fatal (the full M0 check runs first and must be clean)
            row['m0_sha_ok'] = st['M0'].sha() == str(z['map_sha256'])
            if not row['m0_sha_ok']:
                raise RuntimeError(f'M0 sha mismatch {ident[:12]} dec {dec} (inflow not replayable)')   # v2_1: fatal
            m5 = st['M5t09']; ql = z['query_locs_mtu3d'].astype(np.float32); real = z['real_obj_mask'].astype(bool); raw = z['baseline_ground_logits'].astype(np.float32)
            row.update(n_real=int(real.sum()), real_idx=np.nonzero(real)[0].tolist(), real_logits=[round(float(x), 5) for x in raw[real]], best_raw_logit=(float(raw[real].max()) if real.any() else None),
                       m5_sha=m5.sha()[:16], n_map=int(len(m5.points)), n_protected_before=len(m5.protected), rollbacks=m5.n_rollbacks)
            pose = z['reference_pose_c2w_opengl'].astype(np.float32)
            t0 = time.perf_counter(); pkg = m5.package()   # v2_1: a prepare / encode error is fatal (the deployed worker would raise too)
            prepared = prepare(pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=pose, config=cfg, normal_neighbors=C.NORMAL_NEIGHBORS)
            t1 = time.perf_counter()
            with torch.inference_mode():
                cache = enc.encode_frozen_backbone(numpy_ptv3_to_torch(prepared, device=device)); torch.cuda.synchronize()
            t2 = time.perf_counter()
            feats = cache['highres_backbone_features']; locs_t = cache['highres_point_locs']; locs = locs_t.detach().float().cpu().numpy()
            assert feats.dtype == torch.float16, feats.dtype
            n = int(feats.shape[0]); row.update(n_points=n, feat_dtype=str(feats.dtype))
            if row['goal'] not in C.GOAL_CATS:
                row['reason'] = 'category_not_supported'; W.decision(row); del cache, feats; continue
            gi = C.GOAL_CATS.index(row['goal'])
            with torch.no_grad():
                prob = torch.cat([torch.softmax(head(feats[i:i + 131072].float()), -1)[:, gi] for i in range(0, n, 131072)]).float().cpu().numpy()
            world = PP.agent_to_world(locs, pose); cam = pose[:3, 3]; floor_y = float(cam[1]) - 1.31
            allc, reason, n_tau = clusters_deployed(prob, world, tau, minpts, vox); kept = allc[:kmax]
            row.update(reason=reason, n_above_tau=n_tau, n_clusters_all=len(allc), n_clusters_kept=len(kept), p_max=float(prob.max()) if n else None)
            # GT labels of the encoded points
            if a.label_stub:
                gt = dict(xyz=world[rng.random(n) < 0.5], inst=None, targets={1}, step=None); gt['inst'] = rng.integers(0, 3, len(gt['xyz'])).astype(np.int32)
            else:
                gt = C.gt_load(a.gt_root, ident, dec)
                tr = rec['decision_trace'][dec] if dec < len(rec['decision_trace']) else None
                if gt is not None and gt['step'] is not None and tr is not None and int(tr['step']) != gt['step']:
                    raise RuntimeError(f'GT decision key misaligned {ident[:12]} dec {dec}: GT step {gt["step"]} != record {tr["step"]}')
            if gt is not None:
                inst, _ = C.nn_instance(gt, world, 0.10); tgt = np.isin(inst, list(gt['targets'])); table = tables[scene]
                cat = np.array([table.get(int(i), 6) if i >= 0 else -1 for i in inst], np.int16)
                row['target_pts'] = int(tgt.sum()); row['gt_available'] = True
                tcs = []
                if tgt.sum() >= 50:
                    for iid in np.unique(inst[tgt]):
                        mm = tgt & (inst == iid)
                        if mm.sum() >= 50: tcs.append(world[mm].mean(0))
                tc = np.stack(tcs) if tcs else None
            else:
                row['gt_available'] = False; tc = None
            if checker is not None and n_checked < a.check_proposer and kept:
                w_, aud = checker.propose({'highres_backbone_features': feats, 'highres_point_locs': locs_t}, pose, row['goal'], dict(query_locs=torch.tensor(ql)[None], real_obj_pad_masks=torch.tensor(real)[None]), raw.tolist(), False)
                mine = [(len(idx), round(float(prob[idx].mean()), 6)) for idx in kept]; theirs = [(m_['n'], round(m_['mean_p'], 6)) for m_ in aud['proposals']]
                row['check_clusters_equal_deployed'] = mine == theirs; n_checked += 1
                if not row['check_clusters_equal_deployed']: raise RuntimeError(f'cluster mismatch vs deployed propose: {mine[:3]} vs {theirs[:3]}')
            cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
            cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
            for rank, idx in enumerate(kept):
                pts = world[idx]; ctr = pts.mean(0); ext = (pts.max(0) - pts.min(0)).tolist(); q = np.quantile(prob[idx], [0.1, 0.5, 0.9])
                inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool); dmin = float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else -1.0
                hand = PP.hand_features(float(prob[idx].mean()), float(prob[idx].max()), float(q[0]), float(q[1]), float(q[2]), int(len(idx)), int((prob[idx] > 0.9).sum()), ext,
                                        float(pts[:, 1].min() - floor_y), float(pts[:, 1].max() - floor_y), float(ctr[1] - floor_y), float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])), bool(inside.any()), dmin, row['goal'])
                with torch.no_grad():
                    pf = feats[torch.as_tensor(idx, device=feats.device)].float().mean(0).cpu().numpy().astype(np.float32)
                crow = dict(key=row['key'], identity=ident, decision=int(dec), partition=p, rank=rank, n=int(len(idx)), mean_p=float(prob[idx].mean()),
                            hand=[float(x) for x in np.asarray(hand, np.float32)], center=[float(x) for x in ctr], overlaps_candidate=bool(inside.any()))
                if gt is not None:
                    crow.update(purity_target=float(tgt[idx].mean()), purity_goalcat=float((cat[idx] == gi).mean()), unlabelled=float((cat[idx] < 0).mean()),
                                dist_target=(float(np.linalg.norm(tc - ctr, axis=1).min()) if tc is not None else None), target_seen=tc is not None)
                W.cluster(crow, pf); n_cl += 1
            t3 = time.perf_counter()
            # M5t09 protected-set update (in-loop hook: after P1, goal categories only; exact Morton -> prepare-index map)
            A_ = np.asarray(prepared['agent_coord'], np.float32); dm, perm = cKDTree(A_).query(locs, k=1)
            if not (float(dm.max()) == 0.0 and len(np.unique(perm)) == len(perm)):
                raise RuntimeError(f'Morton realignment not exact: dmax {float(dm.max())}, unique {len(np.unique(perm))}/{len(perm)}')
            m5.update_protection(np.asarray(prepared['source_indices'], np.int64)[perm], prob)
            row.update(n_protected_after=len(m5.protected), t_prepare=round(t1 - t0, 3), t_encode=round(t2 - t1, 3), t_p1=round(t3 - t2, 3), t_protect=round(time.perf_counter() - t3, 3))
            W.decision(row); del cache, feats
            torch.cuda.empty_cache()
        # decisions of the record without an inflow file (no point cache -> P1 cannot fire); needed for episode coverage
        if ep_ok:
            for dec in range(len(rec['decision_trace'])):
                if dec not in inflow and (not a.max_decisions or dec <= max(decs, default=-1)):
                    W.decision(dict(key=f'{ident}:{dec}', identity=ident, decision=dec, scene=scene, partition=p, has_cloud=False, reason='no_point_cache'))
        W.publish(dict(ok=ep_ok, partition=p, scene=scene, n_decisions_record=len(rec['decision_trace']), n_inflow=len(inflow), record_outcome_C0=outcome,
                       rollbacks=st['M5t09'].n_rollbacks, seconds=round(time.time() - t_ep, 1), max_decisions=a.max_decisions, backbone_state=a.backbone_state, pointsem=a.pointsem,
                       backbone_sha256=C.sha256_file(a.backbone_state), pointsem_sha256=C.sha256_file(a.pointsem), gt_root=a.gt_root, label_stub=a.label_stub,
                       script_sha256=C.sha256_file(Path(__file__).resolve())))
        print(json.dumps(dict(identity=ident[:12], decisions=len(decs), clusters=n_cl, seconds=round(time.time() - t_ep, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))), flush=True)
    print(json.dumps(dict(done=len(idents), seconds=round(time.time() - t_all, 1))))


if __name__ == '__main__':
    main()
