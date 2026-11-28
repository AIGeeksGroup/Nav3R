"""(v4 = v3 + per-policy map sha256 / step / coarse size / protected count in every row, for the in-loop validation.)
(v3: an episode's inflow files are taken only from the chunk directory whose rollout record marks it complete -- a
chunk that failed mid-episode leaves partial files elsewhere; GPU cache freed after every encode.)
(v2 of mh_replay_v1.py: replays only episodes whose rollout record is complete; default inflow glob = the scheduled chunks, no smoke dirs)
PREREG_MEMHORIZON_ZH.md: exact offline replay of memory policies on the recorded map-merge inflow.

Per episode (inflow_<identity>_<decision>.npz files of bare_memhorizon_inflow_20261001_r1), all policies are replayed in
lock-step.  The merge is the deployed CumulativeZPlusM._merge re-implemented with 1-D lexicographic voxel keys (bit-
identical grouping and ordering); only the over-cap eviction (and, for M6, the inflow filter / M4 the coarse tier) differ.
At every recorded decision and for every policy: deployed preprocessing (memory_fix code, PTV3PreprocessConfig grid 0.02,
min_points 128, min_conf 1e-5, confidence percentile 5, 12 m, uniform over-cap; PTv3 max_points = the policy's total map
capacity so no extra thinning), frozen PTv3 encoding with the S1 ft_e2 backbone (worker settings), then the in-loop P1
(copy of p1_proposals.PointProposer.propose that also returns cluster membership; q values asserted equal to the original
on the first decisions), GT goal-instance labels of the encoded points (GT replay cloud, nn <= 0.10 m).
Control check: the M0 replay must reproduce the deployed map sha256 recorded at every decision (else the episode is flagged).
Writes runs/replay_v1/shard_<k>.jsonl (one row per decision x policy).  mtu3d env, one GPU per process.
Usage: --shard k --nshards n [--policies M0,M1a,...] [--episodes ident,...] [--gt-root DIR]
"""
import argparse, glob, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
CODE = R / 'staging/memory_fix_20260921/code'
P3 = P / 'bare_p3_memfix_closedloop_half0_20260921_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
L = P / 'bare_train_semantic_labels_20260920_r1'
K = P / 'bare_memhorizon_inflow_20261001_r1'
A = P / 'bare_memhorizon_20261001_r1'
os.environ['NAV3R_PTV3_OVERCAP'] = 'uniform'
sys.path[:0] = [str(R / 'ptv3/sonata'), str(CODE), str(P3)]

VOXEL = 0.03; OFF = 1 << 20
POLICIES = {
    'M0': dict(kind='lru', cap=131072), 'M1a': dict(kind='lru', cap=262144), 'M1b': dict(kind='lru', cap=524288),
    'M2a': dict(kind='nearest', cap=131072), 'M2b': dict(kind='nearest', cap=262144),
    'M3k2': dict(kind='hybrid', cap=131072, kappa=2.0), 'M3k5': dict(kind='hybrid', cap=131072, kappa=5.0), 'M3k10': dict(kind='hybrid', cap=131072, kappa=10.0),
    'M4': dict(kind='twotier', cap=131072, coarse_cap=131072, coarse_voxel=0.06),
    'M5t07': dict(kind='protect', cap=131072, tau_keep=0.7, budget=16384), 'M5t09': dict(kind='protect', cap=131072, tau_keep=0.9, budget=16384),
    'M6': dict(kind='range', cap=131072, r_int=3.5),
}


def vkeys(points, voxel):
    g = np.floor(np.asarray(points, np.float32) / np.float32(voxel)).astype(np.int64) + OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


class MapState:
    def __init__(self, spec):
        self.spec = spec; self.kind = spec['kind']; self.cap = int(spec['cap'])
        self.points = np.empty((0, 3), np.float32); self.colors = np.empty((0, 3), np.uint8); self.conf = np.empty((0,), np.float32)
        self.obs = np.empty((0,), np.float32); self.last = np.empty((0,), np.int64); self.step = 0
        self.protected = {}  # M5: voxel key -> step of last confirmation
        self.coarse = dict(points=np.empty((0, 3), np.float32), colors=np.empty((0, 3), np.uint8), conf=np.empty((0,), np.float32), obs=np.empty((0,), np.float32), last=np.empty((0,), np.int64))
        self.merge_seconds = 0.0; self.n_merges = 0

    def age(self, last=None):
        last = self.last if last is None else last
        return (self.step - 1 - last).clip(min=0).astype(np.float32) if len(last) else np.empty((0,), np.float32)

    def sha(self):
        h = hashlib.sha256()
        for a, dt in ((self.points, np.float32), (self.colors, np.uint8), (self.conf, np.float32), (self.obs, np.float32), (self.last, np.int64)):
            h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
        return h.hexdigest()

    def merge(self, points, colors, conf, pose):
        t0 = time.perf_counter()
        if self.kind == 'range' and len(points):
            m = np.linalg.norm(points - pose[:3, 3], axis=1) <= self.spec['r_int']; points, colors, conf = points[m], colors[m], conf[m]
        n_new = len(points)
        all_points = np.concatenate((self.points, points), axis=0); all_colors = np.concatenate((self.colors, colors), axis=0); all_conf = np.concatenate((self.conf, conf), axis=0)
        all_count = np.concatenate((self.obs, np.ones(n_new, np.float32)), axis=0); all_last = np.concatenate((self.last, np.full(n_new, self.step, np.int64)), axis=0)
        if not len(all_points):
            self.step += 1; self.merge_seconds += time.perf_counter() - t0; self.n_merges += 1; return
        keys = vkeys(all_points, VOXEL)
        ukeys, inverse = np.unique(keys, return_inverse=True); inverse = inverse.reshape(-1)
        obs_sum = np.zeros(len(ukeys), np.float32); last_obs = np.full(len(ukeys), -1, np.int64)
        np.add.at(obs_sum, inverse, all_count); np.maximum.at(last_obs, inverse, all_last)
        qorder = np.argsort(-all_conf, kind='stable'); _, first = np.unique(inverse[qorder], return_index=True)
        selected = qorder[first]; sv = inverse[selected]
        if len(selected) > self.cap:
            c = all_conf[selected]; last = last_obs[sv]
            if self.kind in ('lru', 'range', 'twotier'):
                order = np.lexsort((-c, -last))
            elif self.kind == 'nearest':
                p = all_points[selected].astype(np.float64); d = np.hypot(p[:, 0] - float(pose[0, 3]), p[:, 2] - float(pose[2, 3]))
                order = np.lexsort((-c, -last, d))
            elif self.kind == 'hybrid':
                p = all_points[selected].astype(np.float64); d = np.hypot(p[:, 0] - float(pose[0, 3]), p[:, 2] - float(pose[2, 3]))
                order = np.lexsort((-c, (self.step - last) + self.spec['kappa'] * d))
            elif self.kind == 'protect':
                prot = np.isin(ukeys[sv], np.fromiter(self.protected.keys(), np.int64, len(self.protected))) if self.protected else np.zeros(len(sv), bool)
                order = np.lexsort((-c, -last, ~prot))
            else:
                raise ValueError(self.kind)
            keep = order[:self.cap]
            if self.kind == 'twotier':
                ev = order[self.cap:]; es = selected[ev]
                self._coarse_merge(all_points[es], all_colors[es], all_conf[es], obs_sum[sv[ev]], last_obs[sv[ev]])
            selected = selected[keep]; sv = sv[keep]
        o = np.argsort(ukeys[sv], kind='stable'); selected = selected[o]; sv = sv[o]
        self.points = all_points[selected]; self.colors = all_colors[selected]; self.conf = all_conf[selected]; self.obs = obs_sum[sv]; self.last = last_obs[sv]
        self.step += 1; self.merge_seconds += time.perf_counter() - t0; self.n_merges += 1

    def _coarse_merge(self, pts, cols, conf, obs, last):
        cs = self.coarse; cv = self.spec['coarse_voxel']
        ap = np.concatenate((cs['points'], pts)); ac = np.concatenate((cs['colors'], cols)); af = np.concatenate((cs['conf'], conf)); ao = np.concatenate((cs['obs'], obs)); al = np.concatenate((cs['last'], last))
        if not len(ap):
            return
        uk, inv = np.unique(vkeys(ap, cv), return_inverse=True); inv = inv.reshape(-1)
        osum = np.zeros(len(uk), np.float32); lmax = np.full(len(uk), -1, np.int64); np.add.at(osum, inv, ao); np.maximum.at(lmax, inv, al)
        q = np.argsort(-af, kind='stable'); _, first = np.unique(inv[q], return_index=True); sel = q[first]; sv = inv[sel]
        if len(sel) > self.spec['coarse_cap']:
            k = np.lexsort((-af[sel], -lmax[sv]))[:self.spec['coarse_cap']]; sel = sel[k]; sv = sv[k]
        o = np.argsort(uk[sv], kind='stable'); sel = sel[o]; sv = sv[o]
        self.coarse = dict(points=ap[sel], colors=ac[sel], conf=af[sel], obs=osum[sv], last=lmax[sv])

    def package(self):
        pts, cols, conf, obs, age = self.points, self.colors, self.conf, self.obs, self.age()
        n_coarse = 0
        if self.kind == 'twotier' and len(self.coarse['points']):
            fine_c = np.unique(vkeys(self.points, self.spec['coarse_voxel'])) if len(self.points) else np.empty(0, np.int64)
            m = ~np.isin(vkeys(self.coarse['points'], self.spec['coarse_voxel']), fine_c); n_coarse = int(m.sum())
            pts = np.concatenate((pts, self.coarse['points'][m])); cols = np.concatenate((cols, self.coarse['colors'][m])); conf = np.concatenate((conf, self.coarse['conf'][m]))
            obs = np.concatenate((obs, self.coarse['obs'][m])); age = np.concatenate((age, self.age(self.coarse['last'][m])))
        return dict(point_cloud_world=pts, point_colors_uint8=cols, point_confidence=conf, point_observation_count=obs, point_age=age), n_coarse

    def update_protection(self, map_idx, prob):
        """M5: after a decision, protect map voxels whose re-encoded p_goal > tau_keep, release re-encoded ones with p < 0.5."""
        valid = map_idx < len(self.points)
        k = vkeys(self.points[map_idx[valid]], VOXEL); p = prob[valid]
        for key in k[p > self.spec['tau_keep']].tolist():
            self.protected[key] = self.step
        for key in k[p < 0.5].tolist():
            self.protected.pop(key, None)
        if len(self.protected) > self.spec['budget']:
            for key, _ in sorted(self.protected.items(), key=lambda t: t[1])[:len(self.protected) - self.spec['budget']]:
                del self.protected[key]


def propose_with_clusters(proposer, feats, locs_np, pose, cat, ql, real):
    """p1_proposals.PointProposer.propose (P3 package) up to the verifier, also returning cluster membership + probabilities."""
    from p1_proposals import agent_to_world, hand_features, GOAL_CATS, VOX
    n = int(feats.shape[0]); gi = GOAL_CATS.index(cat)
    prob = torch.cat([torch.softmax(proposer.head(feats[i:i + 131072].float()), -1)[:, gi] for i in range(0, n, 131072)]).float().cpu().numpy()
    world = agent_to_world(locs_np, pose); cam = pose[:3, 3]; floor_y = float(cam[1]) - 1.31
    out = dict(prob=prob, world=world, clusters=[], q=np.zeros(0), reason=None)
    m = np.nonzero(prob > proposer.tau)[0]
    if n < proposer.minpts:
        out['reason'] = 'too_few_points'; return out
    if len(m) < proposer.minpts:
        out['reason'] = 'no_points_above_tau'; return out
    v = np.floor(world[m] / VOX).astype(np.int64); v -= v.min(0); shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000:
        out['reason'] = 'grid_too_large'; return out
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1; lab, nl = ndimage.label(grid, structure=np.ones((3, 3, 3))); pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    clusters = [m[pl == c] for c in range(1, nl + 1) if (pl == c).sum() >= proposer.minpts]
    if not clusters:
        out['reason'] = 'no_cluster'; return out
    clusters = sorted(clusters, key=lambda idx: -float(prob[idx].mean()))[:proposer.max_proposals]
    cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
    cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
    hand = []; pfeat = []
    for idx in clusters:
        pts = world[idx]; ctr = pts.mean(0); ext = (pts.max(0) - pts.min(0)).tolist(); q = np.quantile(prob[idx], [0.1, 0.5, 0.9])
        inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool); dmin = float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else -1.0
        hand.append(hand_features(float(prob[idx].mean()), float(prob[idx].max()), float(q[0]), float(q[1]), float(q[2]), int(len(idx)), int((prob[idx] > 0.9).sum()), ext,
                                  float(pts[:, 1].min() - floor_y), float(pts[:, 1].max() - floor_y), float(ctr[1] - floor_y), float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])), bool(inside.any()), dmin, cat))
        pfeat.append(feats[torch.as_tensor(idx, device=feats.device)].float().mean(0))
    xh = torch.tensor((np.asarray(hand, np.float32) - proposer.mu) / proposer.sd, dtype=torch.float32, device=proposer.device); xp = torch.stack(pfeat) if proposer.use_pt else None
    out['q'] = torch.sigmoid(proposer.verifier(xh, xp)).cpu().numpy(); out['clusters'] = clusters
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--policies', default=','.join(POLICIES)); ap.add_argument('--episodes', default=''); ap.add_argument('--gt-root', default=str(L / 'gt_clouds/train'))
    ap.add_argument('--inflow-glob', default=str(K / 'runs/inflow_train_chunk*/clouds')); ap.add_argument('--out', default=str(A / 'runs/replay_v1')); ap.add_argument('--check-original', type=int, default=3)
    a = ap.parse_args(); torch.set_num_threads(8)
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package as prepare
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from p1_proposals import PointProposer
    device = torch.device('cuda')
    enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=str(R / 'ptv3/checkpoints/sonata.pth'), download_root=str(R / 'ptv3/checkpoints'), hidden_size=768, num_tokens=64, freeze_backbone=True,
                                                  enable_flash=False, patch_size=128, shuffle_orders=False, deterministic_inference_seed=20260805, initial_fusion_scale=0.01,
                                                  retain_high_resolution_cache=True).to(device).eval()
    p1spec = json.load(open(P3 / 'arms_p3.json'))['p3_q_dec']['p1']
    enc.backbone.load_state_dict(torch.load(p1spec['backbone_state'], map_location='cpu', weights_only=False)['state']); enc.eval()
    proposer = PointProposer(p1spec, device)
    pols = [p for p in a.policies.split(',') if p]
    cfgs = {p: PTV3PreprocessConfig(grid_size_m=0.02, max_points=int(POLICIES[p]['cap'] + (POLICIES[p].get('coarse_cap', 0))), min_points=128, min_confidence=1.0e-5,
                                    confidence_percentile=5.0, max_range_m=12.0) for p in pols}
    files = {}
    for d in sorted(glob.glob(a.inflow_glob)):
        complete_here = set()
        for rf in glob.glob(str(Path(d).parent / 'rollout/records_*.jsonl')):
            for l in open(rf):
                if l.strip() and l.endswith(chr(10)):
                    x = json.loads(l)
                    if x.get('status') == 'complete':
                        complete_here.add(x['identity_sha256'])
        for f in glob.glob(d + '/inflow_*.npz'):
            ident, dec = os.path.basename(f)[len('inflow_'):-4].rsplit('_', 1)
            if ident in complete_here and ident not in files.get('_src', {}):
                files.setdefault(ident, {})[int(dec)] = f
        for ident in complete_here:
            if ident in files:
                files.setdefault('_src', {})[ident] = d
    files.pop('_src', None)
    idents = sorted(files) if not a.episodes else [e for e in a.episodes.split(',') if e in files]
    idents = [e for k, e in enumerate(idents) if k % a.nshards == a.shard]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fo = open(out / f'shard_{a.shard:02d}.jsonl', 'a')
    done = set()
    for f in out.glob('shard_*.jsonl'):
        for l in open(f):
            if l.endswith('\n'):
                x = json.loads(l)
                if x.get('episode_done'): done.add(x['identity'])
    checked = 0
    for ident in idents:
        if ident in done:
            continue
        states = {p: MapState(POLICIES[p]) for p in pols}; t_ep = time.time()
        for dec in sorted(files[ident]):
            z = np.load(files[ident][dec]); steps = z['update_steps']; counts = z['update_counts']; poses = z['update_poses']
            pts_all, cols_all, conf_all = z['points'], z['colors'], z['confidence']; off = np.concatenate([[0], np.cumsum(counts)])
            for u in range(len(steps)):
                sl = slice(int(off[u]), int(off[u + 1]))
                for st in states.values():
                    st.merge(pts_all[sl], cols_all[sl], conf_all[sl], poses[u])
            meta = dict(ref_pose=z['reference_pose_c2w_opengl'].astype(np.float32), ql=z['query_locs_mtu3d'].astype(np.float32), real=z['real_obj_mask'].astype(bool),
                        raw=z['baseline_ground_logits'].astype(np.float32), goal=str(z['goal_category']).strip().lower())
            row0 = dict(identity=ident, decision=int(dec), map_step_recorded=int(z['map_step']), map_count_recorded=int(z['map_count']), highres_recorded=int(z['highres_point_count']))
            if 'M0' in states:
                row0['m0_sha_match'] = states['M0'].sha() == str(z['map_sha256']); row0['m0_step_match'] = states['M0'].step == int(z['map_step'])
            gtp = Path(a.gt_root) / f'{ident}_{dec:04d}.npz'
            if gtp.exists():
                g = np.load(gtp); gxyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; ginst = g['instance']; gtree = cKDTree(gxyz); targets = set(int(t) for t in g['targets'])
            else:
                gtree = None
            for p, st in states.items():
                row = dict(row0, policy=p, n_map=int(len(st.points)), merge_s=round(st.merge_seconds / max(st.n_merges, 1), 5), map_sha=st.sha(), map_step=int(st.step),
                           n_coarse_map=int(len(st.coarse['points'])), n_protected_before=len(st.protected))
                pkg, n_coarse = st.package(); row['n_coarse'] = n_coarse
                try:
                    t0 = time.perf_counter()
                    prepared = prepare(pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=meta['ref_pose'], config=cfgs[p], normal_neighbors=16)
                    t1 = time.perf_counter()
                    with torch.inference_mode():
                        cache = enc.encode_frozen_backbone(numpy_ptv3_to_torch(prepared, device=device))
                        torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    feats = cache['highres_backbone_features']; locs = cache['highres_point_locs'].detach().float().cpu().numpy()
                    with torch.no_grad():
                        r = propose_with_clusters(proposer, feats, locs, meta['ref_pose'], meta['goal'], meta['ql'], meta['real'])
                    t3 = time.perf_counter()
                    row.update(n_ptv3=int(len(locs)), t_prepare=round(t1 - t0, 3), t_encode=round(t2 - t1, 3), t_p1=round(t3 - t2, 3), p1_reason=r['reason'])
                    if checked < a.check_original and p == pols[0] and len(r['q']):
                        w, aud = proposer.propose({'highres_backbone_features': feats, 'highres_point_locs': cache['highres_point_locs']}, meta['ref_pose'], meta['goal'],
                                                  dict(query_locs=torch.tensor(meta['ql'])[None], real_obj_pad_masks=torch.tensor(meta['real'])[None]), meta['raw'].tolist(), False)
                        row['check_q_equal'] = bool(np.allclose([x['q'] for x in aud['proposals']], r['q'], atol=1e-6)); checked += 1
                    tgt = None
                    if gtree is not None:
                        d, j = gtree.query(r['world'], k=1, distance_upper_bound=0.10)
                        inst = np.where(np.isfinite(d), ginst[np.minimum(j, len(ginst) - 1)], -1); tgt = np.isin(inst, list(targets))
                        row['n_tgt'] = int(tgt.sum())
                    props = []
                    for c, idx in enumerate(r['clusters']):
                        props.append(dict(q=round(float(r['q'][c]), 6), n=int(len(idx)), mean_p=round(float(r['prob'][idx].mean()), 5),
                                          purity=(round(float(tgt[idx].mean()), 5) if tgt is not None else None), ctr=[round(float(x), 3) for x in r['world'][idx].mean(0)]))
                    row['props'] = props
                    del cache, feats
                    torch.cuda.empty_cache()
                    if st.kind == 'protect':
                        A_ = prepared['agent_coord'].astype(np.float32); dm, perm = cKDTree(A_).query(locs, k=1)
                        st.update_protection(np.asarray(prepared['source_indices'], np.int64)[perm], r['prob']); row['n_protected'] = len(st.protected)
                except ValueError as e:
                    row['error'] = str(e)[:160]
                fo.write(json.dumps(row) + '\n')
            fo.flush()
        fo.write(json.dumps(dict(identity=ident, episode_done=True, seconds=round(time.time() - t_ep, 1), merge_s={p: round(st.merge_seconds, 2) for p, st in states.items()})) + '\n'); fo.flush()
        print(json.dumps(dict(identity=ident[:12], decisions=len(files[ident]), seconds=round(time.time() - t_ep, 1))), flush=True)


if __name__ == '__main__':
    main()
