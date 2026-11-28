"""build-m5 step 2 (PREREG_M5SELECT_DRAFT_ZH.md): exact offline replay of the UNCHANGED 12-policy memory grid on the TA
episodes of the protocol-fixed train600 capture, streaming per decision exactly what mh_eval_v2 needs.

v2 of bare_memhorizon_20261001_r1/mh_replay_v3.py.  Per complete TA episode (complete record of a cap_train_chunk* dir;
inflow_<identity>_<decision>.npz of that dir), all policies in lock-step:
  inflow merges -> GridMapState (p1v2_common.MapState: transactional ROLLBACK of merges the worker rejected afterwards, which
  this capture's recorder does not drop; + mh_replay_v3 merge code for the other kinds) -> at every recorded decision:
  M0 CHECK: the M0 replay must equal the recorded deployed map (sha256, step, count) and its PTv3 input size must equal the
  online highres_point_count; else the episode stops here and is excluded (counted).
  per policy: deployed preprocessing (p1v2_common.DEPLOYED_PREP, max_points = policy capacity) -> frozen PTv3 encoding with
  the components' S1 backbone (deployed encoder construction) -> components' pointsem head (deployed code path) -> clusters
  (p1_stream_rows_v2.clusters_deployed: tau 0.5 / minpts 30 / 0.10 m 26-conn, sorted by mean p, top-16) -> deployed hand
  features + cluster-mean PTv3 feature -> components' verifier q (checked == deployed PointProposer.propose on the first
  decisions) -> GT v2 goal-instance purity per proposal and n_tgt (nearest GT point <= 0.10 m; GT step == record step) ->
  M5 protected-set update with this decision's probabilities (in-loop hook semantics; exact Morton realignment asserted).
  Identical (map, prepared input) pairs of different policies at one decision share ONE encoding (--no-dedup disables).
Rows (one per decision x policy, mh_replay_v3 fields + provenance) go to <out>/shard_KK.jsonl; nothing else is written.
mtu3d env, one GPU (GPU 5: pure PTv3/torch).  Usage:
  m5_replay_v2.py --components components.json --out DIR [--shard k --nshards n] [--policies M0,..] [--episodes a,b]
                  [--label-stub] [--allow-code-test-components] [--allow-non-ta] [--run-glob G] [--max-decisions N]
"""
import argparse, hashlib, json, os, sys, time, uuid
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402


def array_digest(*dicts):
    h = hashlib.sha256()
    for d in dicts:
        for k in sorted(d):
            v = d[k]
            if isinstance(v, np.ndarray):
                h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--components', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--policies', default=','.join(M.SIMPLICITY)); ap.add_argument('--episodes', default='')
    ap.add_argument('--run-glob', default='', help='override components.capture.run_glob (tests only; recorded)')
    ap.add_argument('--label-stub', action='store_true', help='TESTS: synthetic GT instances instead of GT v2 (rows marked)')
    ap.add_argument('--allow-code-test-components', action='store_true'); ap.add_argument('--allow-non-ta', action='store_true')
    ap.add_argument('--check-proposer', type=int, default=5); ap.add_argument('--no-dedup', action='store_true'); ap.add_argument('--max-decisions', type=int, default=0)
    a = ap.parse_args()
    comp = M.load_components(a.components, allow_code_test=a.allow_code_test_components)
    M.require_test_out(comp, a.out)
    if comp['use'] == 'selection' and (a.label_stub or a.allow_non_ta or a.run_glob or a.max_decisions or a.no_dedup):
        raise SystemExit('test-only flags are refused with selection components')
    import torch
    from scipy.spatial import cKDTree
    import m5_mapstate_v2 as MS
    C = MS.C; C.set_deployed_env(); torch.set_num_threads(8)
    PP = M.load_pinned('p1_proposals'); SR = M.load_pinned('p1_stream_rows_v2')
    sys.path[:0] = [str(M.R / 'ptv3/sonata'), str(C.CODE)]   # deployed code root + sonata (as the worker / p1v2); stays (lazy imports)
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package as prepare
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    assert not any('bare_p3_memfix' in s for s in sys.path), 'old P3 package must not be importable'
    grid = M.policy_grid()
    pols = [p for p in M.SIMPLICITY if p in set(a.policies.split(','))]
    if 'M0' not in pols:
        raise SystemExit('M0 (deployed LRU) must be replayed: it carries the per-decision map-sha check')
    unknown = set(a.policies.split(',')) - set(grid)
    if unknown:
        raise SystemExit(f'unknown policies {unknown}')
    device = torch.device('cuda')
    p1 = comp['p1']; spec = M.proposer_spec(comp)
    enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=str(C.SONATA), download_root=str(C.SONATA.parent), **C.ENCODER_KW).to(device).eval()
    enc.backbone.load_state_dict(torch.load(p1['backbone_state'], map_location='cpu', weights_only=False)['state']); enc.eval()
    proposer = PP.PointProposer(spec, device)
    for p_ in enc.parameters():
        p_.requires_grad_(False)
    assert PP.VOX == C.P1_FIXED['vox'] and (proposer.tau, proposer.minpts, proposer.max_proposals) == (C.P1_FIXED['tau'], C.P1_FIXED['minpts'], C.P1_FIXED['max_proposals'])
    cfgs = {p: PTV3PreprocessConfig(**dict(C.DEPLOYED_PREP, max_points=MS.GridMapState(grid[p]).ptv3_max_points())) for p in pols}
    run_glob = a.run_glob or comp['capture']['run_glob']
    recs = M.load_complete_records(run_glob); ta = M.ta_identities(comp); part = M.partition_map(comp)
    idents = sorted(i for i in recs if (i in ta or a.allow_non_ta))
    if a.episodes:
        want = [e for e in a.episodes.split(',') if e]
        idents = [i for i in idents if any(i.startswith(w) for w in want)]
    idents = [e for k, e in enumerate(idents) if k % a.nshards == a.shard]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob('shard_*.jsonl'):
        for l in open(f):
            if l.endswith('\n'):
                x = json.loads(l)
                if x.get('episode_done'):
                    done.add(x['identity'])
    run_id = uuid.uuid4().hex[:12]
    prov = dict(run_id=run_id, components=comp['_path'], components_sha256=comp['_sha256'], components_label=comp['label'], use=comp['use'],
                script_sha256=M.sha256_file(Path(__file__).resolve()), common_sha256=M.sha256_file(M.PKG / 'm5_common_v2.py'),
                mapstate_sha256=M.sha256_file(M.PKG / 'm5_mapstate_v2.py'), code_pins={k: v[1] for k, v in M.CODE_PINS.items()},
                run_glob=run_glob, policies=pols, label_stub=a.label_stub, dedup=not a.no_dedup, max_decisions=a.max_decisions,
                started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    fo = open(out / f'shard_{a.shard:02d}.jsonl', 'a'); fo.write(json.dumps(dict(provenance=prov)) + '\n'); fo.flush()
    n_checked = 0; t_all = time.time()
    for ident in idents:
        if ident in done:
            continue
        rec, run_dir = recs[ident]; scene = M.scene_of(rec); inflow = M.decision_files(run_dir, ident, 'inflow'); heads = M.decision_files(run_dir, ident, 'head')
        trace = rec['decision_trace']; decs = sorted(inflow)[:a.max_decisions] if a.max_decisions else sorted(inflow)
        states = {p: MS.GridMapState(grid[p]) for p in pols}; t_ep = time.time(); ep_err = None
        for dec in decs:
            z = np.load(inflow[dec])
            if int(z['decision_index']) != dec or str(z['goal_category']).strip().lower() != str(rec['object_category']).strip().lower():
                ep_err = f'inflow file metadata mismatch at decision {dec}'; break
            try:
                C.apply_inflow(states, z)
            except Exception as e:   # unexplained step / rollback at the cap: inflow not replayable -> episode excluded
                ep_err = f'replay {type(e).__name__}: {e}'[:300]; break
            m0 = states['M0']
            row0 = dict(identity=ident, decision=int(dec), run_id=run_id, map_step_recorded=int(z['map_step']), map_count_recorded=int(z['map_count']),
                        highres_recorded=int(z['highres_point_count']), m0_sha_match=m0.sha() == str(z['map_sha256']), m0_step_match=m0.step == int(z['map_step']),
                        m0_count_match=len(m0.points) == int(z['map_count']), label_stub=bool(a.label_stub))
            if not (row0['m0_sha_match'] and row0['m0_step_match'] and row0['m0_count_match']):
                fo.write(json.dumps(dict(row0, policy='M0', error='M0 replay != recorded deployed map')) + '\n'); ep_err = f'M0 map check failed at decision {dec}'; break
            pose = z['reference_pose_c2w_opengl'].astype(np.float32); ql = z['query_locs_mtu3d'].astype(np.float32); real = z['real_obj_mask'].astype(bool)
            raw = z['baseline_ground_logits'].astype(np.float32); goal = str(z['goal_category']).strip().lower()
            # GT v2 (or synthetic stub) for this decision
            gt = gtree = None
            if not a.label_stub:
                gt = C.gt_load(comp['gt']['gt_root'], ident, dec)
                if gt is None:
                    ep_err = f'GT v2 file missing for decision {dec}'; break
                if gt['step'] is None or dec >= len(trace) or int(trace[dec]['step']) != gt['step']:
                    ep_err = f'GT decision key misaligned at decision {dec}'; break
                row0['gt_step'] = gt['step']; gtree = cKDTree(gt['xyz'])   # one tree per decision (C.nn_instance rule)
            cache = {}
            for p in pols:
                st = states[p]; pkg, n_coarse = st.package_with_coarse()
                row = dict(row0, policy=p, n_map=int(len(st.points)), merge_s=round(st.merge_seconds / max(st.n_merges, 1), 5), n_coarse=int(n_coarse), rollbacks=int(st.n_rollbacks))
                if goal not in PP.GOAL_CATS:
                    row['error'] = 'category_not_supported'; fo.write(json.dumps(row) + '\n'); continue
                t0 = time.perf_counter()
                try:
                    prepared = prepare(pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=pose, config=cfgs[p], normal_neighbors=C.NORMAL_NEIGHBORS)
                except ValueError as e:
                    row['error'] = str(e)[:160]; fo.write(json.dumps(row) + '\n'); continue
                t1 = time.perf_counter(); row['t_prepare'] = round(t1 - t0, 3)
                key = None if a.no_dedup else array_digest(pkg, prepared)
                if key is not None and key in cache:
                    res = cache[key]; row['encode_reused_from'] = res['policy']
                else:
                    with torch.inference_mode():
                        pc = enc.encode_frozen_backbone(numpy_ptv3_to_torch(prepared, device=device)); torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    feats = pc['highres_backbone_features']; locs_t = pc['highres_point_locs']; locs = locs_t.detach().float().cpu().numpy(); n = int(feats.shape[0])
                    gi = PP.GOAL_CATS.index(goal)
                    with torch.no_grad():
                        prob = torch.cat([torch.softmax(proposer.head(feats[i:i + 131072].to(device).float()), -1)[:, gi] for i in range(0, n, 131072)]).float().cpu().numpy()
                    world = PP.agent_to_world(locs, pose); cam = pose[:3, 3]; floor_y = float(cam[1]) - 1.31
                    allc, reason, n_tau = SR.clusters_deployed(prob, world, proposer.tau, proposer.minpts, PP.VOX); kept = allc[:proposer.max_proposals]
                    q = np.zeros(0, np.float32)
                    if kept:
                        cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
                        cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
                        hand = []; pfeat = []
                        for idx in kept:   # deployed p1_proposals.PointProposer.propose lines (hand features + cluster-mean feature)
                            pts = world[idx]; ctr = pts.mean(0); ext = (pts.max(0) - pts.min(0)).tolist(); qq = np.quantile(prob[idx], [0.1, 0.5, 0.9])
                            inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool); dmin = float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else -1.0
                            hand.append(PP.hand_features(float(prob[idx].mean()), float(prob[idx].max()), float(qq[0]), float(qq[1]), float(qq[2]), int(len(idx)), int((prob[idx] > 0.9).sum()), ext,
                                                         float(pts[:, 1].min() - floor_y), float(pts[:, 1].max() - floor_y), float(ctr[1] - floor_y), float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])), bool(inside.any()), dmin, goal))
                            pfeat.append(feats[torch.as_tensor(idx, device=feats.device)].to(device).float().mean(0))
                        with torch.no_grad():
                            xh = torch.tensor((np.asarray(hand, np.float32) - proposer.mu) / proposer.sd, dtype=torch.float32, device=device); xp = torch.stack(pfeat) if proposer.use_pt else None
                            q = torch.sigmoid(proposer.verifier(xh, xp)).cpu().numpy()
                    t3 = time.perf_counter()
                    check = None
                    if n_checked < a.check_proposer and kept:   # the deployed propose() must give the same proposals and q
                        _, aud = proposer.propose({'highres_backbone_features': feats, 'highres_point_locs': locs_t}, pose, goal,
                                                  dict(query_locs=torch.tensor(ql)[None], real_obj_pad_masks=torch.tensor(real)[None]), raw.tolist(), False)
                        theirs = [(m_['n'], round(m_['mean_p'], 6)) for m_ in aud['proposals']]; mine = [(len(idx), round(float(prob[idx].mean()), 6)) for idx in kept]
                        check = bool(mine == theirs and np.allclose([m_['q'] for m_ in aud['proposals']], q, atol=1e-6)); n_checked += 1
                        if not check:
                            raise RuntimeError(f'proposals differ from the deployed PointProposer.propose: {mine[:3]} vs {theirs[:3]}')
                    # GT goal-instance labels of the encoded points
                    if a.label_stub:   # TEST ONLY: synthetic instances (half of the encoded points, ids 0..2, target id 1)
                        rng = np.random.default_rng(int(ident[:8], 16) + 7919 * int(dec))
                        g = dict(xyz=world[rng.random(n) < 0.5].astype(np.float32)); g['inst'] = rng.integers(0, 3, len(g['xyz'])).astype(np.int32); g['targets'] = {1}
                        inst, _ = C.nn_instance(g, world, 0.10)
                    else:              # == p1v2_common.nn_instance(gt, world, 0.10) with the decision's tree reused
                        g = gt; d_, j_ = gtree.query(world, k=1, distance_upper_bound=0.10)
                        inst = np.where(np.isfinite(d_), g['inst'][np.minimum(j_, len(g['inst']) - 1)], -1).astype(np.int32)
                    tgt = np.isin(inst, list(g['targets']))
                    # M5: exact Morton -> prepare-index realignment (the in-loop hook uses the prepare source indices)
                    A_ = np.asarray(prepared['agent_coord'], np.float32); dm, perm = cKDTree(A_).query(locs, k=1)
                    if not (float(dm.max()) == 0.0 and len(np.unique(perm)) == len(perm)):
                        raise RuntimeError(f'Morton realignment not exact: dmax {float(dm.max())}')
                    res = dict(policy=p, prob=prob, world=world, kept=kept, q=q, reason=reason, n_tau=n_tau, n_all=len(allc), n=n, tgt=tgt,
                               map_idx=np.asarray(prepared['source_indices'], np.int64)[perm], t_encode=round(t2 - t1, 3), t_p1=round(t3 - t2, 3), check=check)
                    del pc, feats, locs_t
                    torch.cuda.empty_cache()
                    if key is not None:
                        cache[key] = res
                    row.update(t_encode=res['t_encode'], t_p1=res['t_p1'])
                    if check is not None:
                        row['check_q_equal'] = check
                row.update(n_ptv3=int(res['n']), p1_reason=res['reason'], n_above_tau=res['n_tau'], n_clusters_all=res['n_all'], n_tgt=int(res['tgt'].sum()))
                row['props'] = [dict(q=round(float(res['q'][c]), 6), n=int(len(idx)), mean_p=round(float(res['prob'][idx].mean()), 5),
                                     purity=round(float(res['tgt'][idx].mean()), 5), ctr=[round(float(x), 3) for x in res['world'][idx].mean(0)]) for c, idx in enumerate(res['kept'])]
                if p == 'M0':
                    row['m0_highres_match'] = (row0['highres_recorded'] < 0) or (res['n'] == row0['highres_recorded'])
                if st.kind == 'protect':
                    st.update_protection(res['map_idx'], res['prob']); row['n_protected'] = len(st.protected)
                if st.kind == 'range':
                    row['m6_tiny_accepted'] = int(st.m6_tiny_accepted)
                fo.write(json.dumps(row) + '\n')
                if p == 'M0' and not row['m0_highres_match']:
                    ep_err = f'M0 PTv3 input size {res["n"]} != online highres_point_count {row0["highres_recorded"]} at decision {dec}'; break
            fo.flush()
            if ep_err:
                break
        rb = {p: int(st.n_rollbacks) for p, st in states.items()}
        if not ep_err and len(set(rb.values())) > 1:
            ep_err = f'policy-dependent rollback counts {rb}'
        fo.write(json.dumps(dict(identity=ident, episode_done=True, run_id=run_id, ok=ep_err is None, error=ep_err, partition=part.get(scene), scene=scene,
                                 n_decisions_record=len(trace), n_inflow=len(inflow), n_head=len(heads), n_replayed=len(decs), rollbacks=rb,
                                 m6_tiny_accepted=(int(states['M6'].m6_tiny_accepted) if 'M6' in states else None),
                                 outcome=dict(success_010m=rec.get('success_010m'), success_025m=rec.get('success_025m'), stop_called=rec.get('stop_called'), final_dtg_m=rec.get('final_dtg_m')),
                                 seconds=round(time.time() - t_ep, 1), merge_s={p: round(st.merge_seconds, 2) for p, st in states.items()}, label_stub=bool(a.label_stub))) + '\n'); fo.flush()
        print(json.dumps(dict(identity=ident[:12], ok=ep_err is None, error=ep_err, decisions=len(decs), seconds=round(time.time() - t_ep, 1),
                              peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))), flush=True)
    fo.close(); print(json.dumps(dict(done=len(idents), seconds=round(time.time() - t_all, 1))))


if __name__ == '__main__':
    main()
