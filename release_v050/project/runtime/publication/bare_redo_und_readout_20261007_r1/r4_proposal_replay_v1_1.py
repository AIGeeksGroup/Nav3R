"""v1.1 (build-readout 2026-10-07, lead request after the route v1.2 repair): = r4_proposal_replay_v1.py with ONE change - label / GT dirs of
every run come from the run's newest validated completion file (und_readout_common_v1_1.route_index; completion_post_v1_2_*
if present and validated, else completion.json if validated, else hard error; label schemas v3.1 / v3.2), and the
completion file used per run is recorded.  The --gt-subdir / --label-subdir options of v1 are removed.

R4 (build-readout, redo 2026-10-07): proposal replay on the understanding route.  Pure PTv3 / torch, ONE GPU (5), no habitat.

Per complete route episode (bare_redo_und_route_20261007_r1, inflow = COMMITTED merges + inflowtx sidecar), decisions in
order, streaming (nothing big is written):
  1. sha256 of inflow_<id>_<dec>.npz / inflowtx_<id>_<dec>.npz == the same-state pair row; tx sidecar consistent with the
     inflow (und_support.check_tx_against_inflow rules).
  2. commit_inflow (und_readout_common): every committed merge applied to M0 (reference = the deployed route memory, LRU
     131072) and to the ADOPTED memory policy (components.json memory.adopted, any kind of the 12-policy grid), strict step
     checks, no rollback heuristic; rolled-back merges skipped for M0 (exact) and for the adopted policy only when its
     package equals M0's (else: policy-dependent -> adopted policy invalid for the rest of the episode, counted).
  3. M0 control at EVERY decision with an inflow file: replay map sha256 / step / count == recorded (else the episode is a
     replay failure: rows stop, counted against the 100 % gate).
  4. PTv3 input = deployed preprocessing (components.preprocess; PTv3 max_points = policy cap + coarse cap, mh_policy_patch
     rule) of the policy package with the recorded reference pose, encode_frozen_backbone with the components' S1 backbone
     (worker construction, fp16 high-res cache, Morton order).  M0 control at slot states: encoded point count ==
     highres_point_count recorded online (the deployed point cache).  If the adopted package equals M0's, the M0 encoding
     is reused (identical input; avoids PTv3-nondeterminism noise in adopted - M0).
  5. P1 at SLOT states (label v3 rows): the DEPLOYED p1_proposals.PointProposer.propose (components' pointsem head,
     verifier, Platt, theta_q; top-16 = max_proposals) is called on the encoded cache with rule_d_fired=False (rule D is
     applied in R5 with the new identity head); cluster membership is recomputed with the verbatim deployed clustering and
     asserted equal (n, mean p) to the deployed proposals; per proposal the FULL GT instance histogram of its points
     (nearest GT v2 point <= 0.10 m, unmatched = -1) is stored, so any purity rule can be recomputed after the GT clouds
     are deleted.
  6. adopted policy of kind 'protect' (M5t*): protected-set update after P1 at every decision with a point cache up to the
     last slot state (deployed in-loop hook semantics: goal categories only, exact Morton -> prepare-index map), as
     p1_stream_rows_v2 / mh_replay_v3.  Merges (and the M0 sha control) continue to the end of the episode.
  7. GT cloud checks per slot state: degenerate cloud (< 2 instance ids) -> treated as missing; GT v2 vs label v3 dominant
     instance of every candidate's MTU3D support points (gt_check, aggregated as an R6 gate).  The GT directory is
     auto-detected per run (gt_clouds*, versioned exporter; its sha is recorded, never pinned).
Rows: <out>/rows_shardKK.jsonl  (kind decision | slot, one block per episode with an attempt id; the episode marker is
written last, R5 keeps only blocks whose marker exists).  Usage:
  CUDA_VISIBLE_DEVICES=5 python r4_proposal_replay_v1_1.py --components components.json --out DIR [--runs GLOB] [--shard k --nshards n]
"""
import argparse, glob, json, os, sys, time, uuid
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import und_readout_common_v1_1 as U  # noqa: E402

SCHEMA = 'nav3r-und-readout-r4/v1.1'


def clusters_deployed(prob, world, tau, minpts, vox):
    """VERBATIM bare_redo_p1_20261007_r1/p1_stream_rows_v2.clusters_deployed (= p1_proposals.PointProposer.propose clustering)."""
    m = np.nonzero(prob > tau)[0]
    if len(prob) < minpts: return [], 'too_few_points', int(len(m))
    if len(m) < minpts: return [], 'no_points_above_tau', int(len(m))
    v = np.floor(world[m] / vox).astype(np.int64); v -= v.min(0); shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000: return [], 'grid_too_large', int(len(m))
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1; lab, nl = ndimage.label(grid, structure=np.ones((3, 3, 3))); pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    clusters = [m[pl == c] for c in range(1, nl + 1) if (pl == c).sum() >= minpts]
    if not clusters: return [], 'no_cluster', int(len(m))
    return sorted(clusters, key=lambda idx: -float(prob[idx].mean())), None, int(len(m))


def inflow_logits_sha(z):
    """identity of the decision's MTU3D candidate set + frozen logits (R5 recomputes it from the head cache)."""
    return U.sha256_arrays(np.asarray(z['query_locs_mtu3d'], np.float32), np.asarray(z['real_obj_mask'], bool),
                           np.asarray(z['baseline_ground_logits'], np.float32), np.asarray(z['baseline_decision_logits'], np.float32))


class Runtime:
    def __init__(self, comp, device):
        self.c = comp; self.device = device
        pre = comp['preprocess']
        for k, v in pre['env'].items():
            if k in os.environ and os.environ[k] != v:
                raise RuntimeError(f'{k}={os.environ[k]} conflicts with the deployed value {v}')
            os.environ[k] = v
        code_root = comp['code']['code_root']; sonata_root = comp['code']['sonata_root']
        for p in (sonata_root, code_root):
            if p not in sys.path:
                sys.path.insert(0, p)
        from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package as prepare
        from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
        from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
        for mod, key in ((sys.modules['nav3r.integration.sonata_bridge'], 'sonata_bridge'), (sys.modules['nav3r.integration.ptv3_bridge'], 'ptv3_bridge'),
                         (sys.modules['nav3r.integration.ptv3_token_encoder'], 'ptv3_token_encoder')):
            pin = comp['code']['pins'][key]
            assert Path(mod.__file__).resolve() == Path(pin['path']).resolve(), (mod.__file__, pin['path'])  # sha checked by load_components
        self.prepare = prepare; self.to_torch = numpy_ptv3_to_torch; self.Cfg = PTV3PreprocessConfig
        self.PP = U.load_pinned_module('p1_proposals', comp['p1']['proposer_code']['path'], comp['p1']['proposer_code']['sha256'])
        enc = comp['encoder']
        self.enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=enc['sonata_checkpoint']['path'], download_root=str(Path(enc['sonata_checkpoint']['path']).parent),
                                                           **enc['kwargs']).to(device).eval()
        self.enc.backbone.load_state_dict(torch.load(comp['p1']['backbone_state']['path'], map_location='cpu', weights_only=False)['state']); self.enc.eval()
        p1 = comp['p1']
        spec = dict(pointsem_checkpoint=p1['pointsem_checkpoint']['path'], verifier_checkpoint=p1['verifier_checkpoint']['path'],
                    calibration_json=p1['calibration_json']['path'], tau=p1['tau'], minpts=p1['minpts'], theta_q=p1['theta_q'],
                    max_proposals=p1['max_proposals'], persist=1)
        self.proposer = self.PP.PointProposer(spec, device)
        assert self.proposer.persist == 1 and self.proposer.max_proposals == int(p1['max_proposals'])
        assert self.proposer.platt_a == float(p1['platt']['a']) and self.proposer.platt_b == float(p1['platt']['b'])
        assert float(p1['vox']) == self.PP.VOX
        for p_ in list(self.enc.parameters()) + list(self.proposer.head.parameters()) + list(self.proposer.verifier.parameters()):
            p_.requires_grad_(False)

    def cfg(self, spec):
        pre = self.c['preprocess']
        return self.Cfg(grid_size_m=pre['grid_size_m'], max_points=U.prep_max_points(spec), min_points=pre['min_points'], min_confidence=pre['min_confidence'],
                        confidence_percentile=pre['confidence_percentile'], max_range_m=pre['max_range_m'])

    def encode(self, pkg, pose, cfg):
        t0 = time.perf_counter()
        try:
            prepared = self.prepare(pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=pose, config=cfg,
                                    normal_neighbors=int(self.c['preprocess']['normal_neighbors']))
        except ValueError as e:
            return dict(ok=False, reason='prepare_error', error=str(e)[:160])
        t1 = time.perf_counter()
        with torch.inference_mode():
            cache = self.enc.encode_frozen_backbone(self.to_torch(prepared, device=self.device)); torch.cuda.synchronize()
        feats = cache['highres_backbone_features']; locs_t = cache['highres_point_locs']
        assert feats.dtype == torch.float16, feats.dtype
        return dict(ok=True, prepared=prepared, feats=feats, locs_t=locs_t, locs=locs_t.detach().float().cpu().numpy(), t_prepare=round(t1 - t0, 3),
                    t_encode=round(time.perf_counter() - t1, 3), n_prepared=int(len(prepared['agent_coord'])))

    def prob(self, feats, gi):
        head = self.proposer.head
        with torch.no_grad():
            return torch.cat([torch.softmax(head(feats[i:i + 131072].to(self.proposer.device).float()), -1)[:, gi] for i in range(0, int(feats.shape[0]), 131072)]).float().cpu().numpy()


def protect_update(st, encd, prob):
    A_ = np.asarray(encd['prepared']['agent_coord'], np.float32); dm, perm = cKDTree(A_).query(encd['locs'], k=1)
    if not (float(dm.max()) == 0.0 and len(np.unique(perm)) == len(perm)):
        raise RuntimeError(f'Morton realignment not exact: dmax {float(dm.max())}, unique {len(np.unique(perm))}/{len(perm)}')
    st.update_protection(np.asarray(encd['prepared']['source_indices'], np.int64)[perm], prob)


def gt_for(e, ident, dec, rec):
    """GT v2 cloud of a slot state, sha-checked against the GT index, step-checked against the record."""
    if e['gt'] is None:
        return None, 'no_gt_index'
    w = [x for x in e['gt']['written'] if int(x['decision_index']) == dec]
    if len(w) != 1:
        return None, 'gt_state_missing'
    p = Path(e['gt_dir']) / f'{ident}_{dec:04d}.npz'
    if not p.exists():
        return None, 'gt_file_missing'
    if U.sha256_file(p) != w[0]['sha256']:
        raise RuntimeError(f'GT cloud changed after export: {p}')
    g = np.load(p)
    assert int(g['decision_index']) == dec and int(g['step']) == int(rec['decision_trace'][dec]['step']), (ident[:12], dec)
    xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']
    inst = g['instance'].astype(np.int64)
    gt = dict(tree=cKDTree(xyz), inst=inst, targets=sorted(int(t) for t in g['targets']), sha256=w[0]['sha256'], step=int(g['step']),
              n_instances=int(len(np.unique(inst))), n_points=int(len(inst)))
    # a GT cloud without semantic content (a single instance id, e.g. all 0 = semantic sensor not rendering) cannot label
    # anything: excluded like a missing GT cloud (found on the R1 smoke run 2026-10-07: every GT v2 point had id 0)
    return gt, ('gt_degenerate' if gt['n_instances'] < 2 else None)


def gt_label_check(e, dec, gt):
    """independent check of the GT v2 cloud against label v3 on the SAME state: the MTU3D support points of every candidate
    (>= 50 support points) get the GT v2 nearest-instance (<= 0.10 m); the dominant GT v2 instance must equal the label v3
    dominant instance (depth/ray join of the semantic frames, unmatched -1 ignored on both sides).  Also the GT v2 target
    share of the label's positive candidates.  Reported per state; aggregated as an R6 gate."""
    prow = e['pairs'][dec]; sup = prow['support']; lab = e['labels'][dec]; p = Path(sup['support_path'])
    if not p.exists():
        return dict(available=False, reason='support_pruned_or_missing')
    if U.sha256_file(p) != sup['support_sha256']:
        raise RuntimeError(f'support file changed after capture: {p}')
    s = np.load(p); pts = s['points_mtu_xzy'][:, [0, 2, 1]].astype(np.float32); shape = s['mask_shape']
    mask = np.unpackbits(s['mask_packed'], axis=0)[:int(shape[0])].astype(bool)
    d, j = gt['tree'].query(pts, k=1, distance_upper_bound=U.GT_NN_RADIUS_M)
    inst = np.where(np.isfinite(d), gt['inst'][np.minimum(j, len(gt['inst']) - 1)], -1)
    n = agree = 0
    for c in lab['candidates']:
        if int(c['total_support']) < U.MIN_SUPPORT:
            continue
        cnt = {int(k): int(v) for k, v in c['instance_counts'].items() if int(k) >= 0}
        g_ = inst[mask[:, int(c['index'])]]; g_ = g_[g_ >= 0]
        if not cnt or not len(g_):
            continue
        u, cc = np.unique(g_, return_counts=True)
        n += 1; agree += int(int(u[np.argmax(cc)]) == max(cnt, key=cnt.get))
    pos = [float(np.isin(inst[mask[:, int(pi)]], gt['targets']).mean()) for pi in lab['positive_candidates']]
    return dict(available=True, support_matched_frac=round(float(np.isfinite(d).mean()), 5), n_candidates=n, dominant_agree=agree,
                positive_target_share=[round(x, 4) for x in pos], gt_n_instances=gt['n_instances'])


def slot_proposals(rt, encd, prob, pose, goal, z, gt):
    """deployed propose (rule D off; applied in R5) + verbatim clusters for membership + GT histograms."""
    PP = rt.PP; p1 = rt.c['p1']
    ql = np.asarray(z['query_locs_mtu3d'], np.float32); real = np.asarray(z['real_obj_mask'], bool); raw = np.asarray(z['baseline_ground_logits'], np.float32)
    w_, aud = rt.proposer.propose({'highres_backbone_features': encd['feats'], 'highres_point_locs': encd['locs_t']}, pose, goal,
                                  dict(query_locs=torch.tensor(ql)[None], real_obj_pad_masks=torch.tensor(real)[None]), raw.tolist(), False)
    world = PP.agent_to_world(encd['locs'], pose)
    allc, reason, n_tau = clusters_deployed(prob, world, float(p1['tau']), int(p1['minpts']), float(p1['vox'])); kept = allc[:int(p1['max_proposals'])]
    mine = [(int(len(idx)), round(float(prob[idx].mean()), 6)) for idx in kept]; theirs = [(int(m['n']), round(float(m['mean_p']), 6)) for m in aud['proposals']]
    if mine != theirs or (not kept and aud['reason'] != reason):
        raise RuntimeError(f'cluster mismatch vs deployed propose: {mine[:3]} / {reason} vs {theirs[:3]} / {aud["reason"]}')
    inst = None; out = dict(reason=aud['reason'], cluster_reason=reason, n_above_tau=n_tau, n_clusters_all=len(allc), n_kept=len(kept), n_points=int(len(world)),
                            p_max=aud.get('p_max'), best_q=aud.get('best_q'), best_raw_logit=aud.get('best_raw_logit'), p_raw_best=aud.get('p_raw_best'))
    if gt is not None:
        d, j = gt['tree'].query(world, k=1, distance_upper_bound=U.GT_NN_RADIUS_M)
        inst = np.where(np.isfinite(d), gt['inst'][np.minimum(j, len(gt['inst']) - 1)], -1)
        out['n_target_points'] = int(np.isin(inst, gt['targets']).sum())
    props = []
    for rank, (idx, m) in enumerate(zip(kept, aud['proposals'])):
        pr = dict(rank=rank, q=float(m['q']), n=int(m['n']), mean_p=float(m['mean_p']), max_p=float(m['max_p']), center=[round(float(x), 4) for x in m['center_habitat']],
                  overlaps_candidate=bool(m['overlaps_candidate']), dist_nearest_candidate=float(m['dist_nearest_candidate']))
        if inst is not None:
            ids, cnt = np.unique(inst[idx], return_counts=True)
            pr['gt'] = dict(ids=[int(x) for x in ids], counts=[int(x) for x in cnt])
        props.append(pr)
    out['proposals'] = props
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--components', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=str(U.ROUTE / 'runs/*_chunk*'), help='glob of route run dirs (formal) or one smoke run dir')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--episodes', default='')
    a = ap.parse_args()
    U.check_gpu_env(); torch.set_num_threads(8)
    comp = U.load_components(a.components)
    device = torch.device('cuda')
    rt = Runtime(comp, device)
    ref_spec = U.policy_spec(comp, 'reference'); ad_spec = U.policy_spec(comp, 'adopted'); ad_name = ad_spec['name']
    specs = {'M0': ref_spec}
    if ad_name != 'M0':
        specs[ad_name] = ad_spec
    cfgs = {k: rt.cfg(s) for k, s in specs.items()}
    selection, _ = U.load_selection()
    idx = U.route_index(sorted(glob.glob(a.runs)), selection)
    idents = sorted(idx) if not a.episodes else [e for e in sorted(idx) if e in set(a.episodes.split(','))]
    idents = [e for k, e in enumerate(idents) if k % a.nshards == a.shard]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fpath = out / f'rows_shard{a.shard:02d}.jsonl'
    done = {x['identity'] for x in U.jsonl(fpath) if x.get('kind') == 'episode'}
    meta = dict(schema=SCHEMA, components=comp['_path'], components_sha256=comp['_sha256'], components_status=comp['status'], adopted=ad_name, runs=a.runs,
                shard=a.shard, nshards=a.nshards, episodes=len(idents), started=time.time(), script_sha256=U.sha256_file(__file__),
                common_sha256=U.sha256_file(U.PKG / 'und_readout_common.py'), common_v1_1_sha256=U.sha256_file(U.PKG / 'und_readout_common_v1_1.py'),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), run_resolution=dict(U.RESOLUTION))
    (out / f'meta_shard{a.shard:02d}.json').write_text(json.dumps(meta, indent=1))
    fo = open(fpath, 'a', encoding='utf-8')
    for ident in idents:
        if ident in done:
            continue
        e = idx[ident]; rec = e['record']; attempt = uuid.uuid4().hex[:12]; t_ep = time.time()
        slots = set(U.slot_decisions(e)); goal = str(rec.get('object_category', e['category'])).strip().lower()
        assert goal == e['category'] and goal in U.GOAL_CATS, (goal, e['category'])
        gi = U.GOAL_CATS.index(goal); last_slot = max(slots) if slots else -1
        states = {k: U.MapState(s) for k, s in specs.items()}; invalid = {}
        rows = []; ep = dict(kind='episode', schema=SCHEMA, attempt=attempt, identity=ident, run_dir=e['run_dir'], subset=e['subset'], scene=e['scene'], category=goal,
                             n_decisions=e['n_decisions'], slots=sorted(slots), n_inflow=0, m0_ok=True, m0_fail=None, highres_mismatch=[], rolled_back_merges=0,
                             policy_dependent=[], invalid={}, n_encode=0, n_shared=0, error=None, components_sha256=comp['_sha256'], adopted=ad_name,
                             gt_problems=[], gt_dir=e['gt_dir'], gt_exporter_sha256=e['gt_exporter_sha256'], label_dir=e['label_dir'], labeler_sha256=e['labeler_sha256'],
                             completion=e['completion'])
        gt_cache = {}
        try:
            for dec in range(e['n_decisions']):
                prow = e['pairs'].get(dec)
                if prow is None:
                    raise U.ReplayError(f'missing same-state pair row for decision {dec}')
                pair = prow['pair']
                base = dict(schema=SCHEMA, attempt=attempt, identity=ident, decision=dec, slot=dec in slots, inflow=pair['inflow_path'] is not None)
                z = None
                if pair['inflow_path'] is not None:
                    if U.sha256_file(pair['inflow_path']) != pair['inflow_sha256'] or U.sha256_file(pair['inflow_tx_path']) != pair['inflow_tx_sha256']:
                        raise RuntimeError(f'inflow / tx file changed after capture: {pair["inflow_path"]}')
                    z = np.load(pair['inflow_path']); t = np.load(pair['inflow_tx_path'])
                    assert int(z['decision_index']) == dec and str(z['goal_category']).strip().lower() == goal, (ident[:12], dec)
                    ep['n_inflow'] += 1
                    res = U.commit_inflow(states, 'M0', z, t, invalid)
                    ep['rolled_back_merges'] += res['rolled_back_merges']; ep['policy_dependent'] += res['policy_dependent']
                    base.update(m0_sha_ok=res['ref_sha_ok'], m0_step_ok=res['ref_step_ok'], m0_count_ok=res['ref_count_ok'], map_step=int(z['map_step']),
                                n_map={k: int(len(s.points)) for k, s in states.items()}, invalid=dict(invalid), inflow_sha256=pair['inflow_sha256'])
                    if not (res['ref_sha_ok'] and res['ref_count_ok']):
                        ep['m0_ok'] = False; ep['m0_fail'] = dec; rows.append(dict(base, kind='decision', error='M0 sha/step/count mismatch')); break
                if z is None:
                    if dec in slots:
                        for name in specs:
                            rows.append(dict(base, kind='slot', policy=name, has_cloud=False, reason='no_point_cache', proposals=[]))
                    else:
                        rows.append(dict(base, kind='decision'))
                    continue
                pose = np.asarray(z['reference_pose_c2w_opengl'], np.float32)
                need = []
                if dec in slots:
                    need = list(specs)
                elif ad_name in specs and ad_name not in invalid and specs[ad_name]['kind'] == 'protect' and dec < last_slot:
                    need = [ad_name]   # protected-set updates after the last slot state cannot affect any read-out state
                enc_by = {}; m0_pkg_sha = None
                for name in need:
                    if name in invalid:
                        continue
                    pkg, n_coarse = states[name].package(); psha = U.package_sha(pkg)
                    shared = False
                    if name != 'M0' and 'M0' in enc_by and psha == m0_pkg_sha and U.prep_max_points(specs[name]) == U.prep_max_points(specs['M0']):
                        enc_by[name] = enc_by['M0']; shared = True; ep['n_shared'] += 1
                    else:
                        enc_by[name] = rt.encode(pkg, pose, cfgs[name]); ep['n_encode'] += 1
                    if name == 'M0':
                        m0_pkg_sha = psha
                    enc_by[name] = dict(enc_by[name], shared=shared, package_sha=psha, n_coarse=n_coarse)
                if 'M0' in enc_by:
                    em = enc_by['M0']; hrec = int(z['highres_point_count'])
                    em['highres_ok'] = bool(em['ok'] and hrec == len(em['locs']) == em['n_prepared'])
                    if not em['highres_ok']:
                        ep['highres_mismatch'].append(dec)
                probs = {name: rt.prob(enc['feats'], gi) for name, enc in enc_by.items() if enc['ok'] and not enc.get('shared')}
                for name, enc in enc_by.items():
                    if enc.get('shared') and enc['ok']:
                        probs[name] = probs['M0']
                if dec in slots:
                    if dec not in gt_cache:
                        gt_cache = {dec: gt_for(e, ident, dec, rec)}
                    gt_raw, gt_reason = gt_cache[dec]
                    gt_chk = gt_label_check(e, dec, gt_raw) if gt_raw is not None else dict(available=False, reason=gt_reason)
                    gt = gt_raw if gt_reason is None else None
                    if gt_reason is not None:
                        ep['gt_problems'].append([dec, gt_reason])
                    for name in specs:
                        row = dict(base, kind='slot', policy=name, inflow_logits_sha256=inflow_logits_sha(z), gt_reason=gt_reason, gt_check=gt_chk if name == 'M0' else None,
                                   gt=None if gt is None else dict(sha256=gt['sha256'], targets=gt['targets'], step=gt['step'], n_instances=gt['n_instances']))
                        if name in invalid:
                            row.update(has_cloud=False, reason='policy_invalid', proposals=[]); rows.append(row); continue
                        enc = enc_by[name]
                        row.update(shared_encoding=enc['shared'], package_sha256=enc['package_sha'], n_coarse=enc['n_coarse'], map_sha256=states[name].sha(),
                                   n_protected=len(states[name].protected))
                        if name == 'M0':
                            row.update(highres_recorded=int(z['highres_point_count']), highres_ok=enc['highres_ok'])
                        if not enc['ok']:
                            row.update(has_cloud=False, reason=enc['reason'], error=enc['error'], proposals=[]); rows.append(row); continue
                        t0 = time.perf_counter()
                        p1 = slot_proposals(rt, enc, probs[name], pose, goal, z, gt)
                        row.update(has_cloud=True, n_prepared=enc['n_prepared'], t_prepare=enc['t_prepare'], t_encode=enc['t_encode'], t_p1=round(time.perf_counter() - t0, 3), **p1)
                        rows.append(row)
                else:
                    rows.append(dict(base, kind='decision', encoded=sorted(enc_by), n_protected={k: len(s.protected) for k, s in states.items() if s.kind == 'protect'}))
                # protected-set update AFTER P1 (deployed in-loop hook order); point cache present = inflow file present
                for name, st in states.items():
                    if st.kind == 'protect' and name not in invalid and name in enc_by and enc_by[name]['ok']:
                        protect_update(st, enc_by[name], probs[name])
                del enc_by, probs
                torch.cuda.empty_cache()
        except U.ReplayError as err:
            ep['m0_ok'] = False; ep['error'] = f'ReplayError: {err}'[:300]
        ep['invalid'] = dict(invalid); ep['seconds'] = round(time.time() - t_ep, 1); ep['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        fo.write(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows + [ep])); fo.flush()
        print(json.dumps(dict(identity=ident[:12], decisions=e['n_decisions'], slots=len(slots), m0_ok=ep['m0_ok'], invalid=ep['invalid'], encodes=ep['n_encode'],
                              shared=ep['n_shared'], seconds=ep['seconds'], peak_gib=ep['peak_gib'])), flush=True)
    fo.close()
    print(json.dumps(dict(done=len(idents), seconds=round(time.time() - meta['started'], 1))))


if __name__ == '__main__':
    main()
