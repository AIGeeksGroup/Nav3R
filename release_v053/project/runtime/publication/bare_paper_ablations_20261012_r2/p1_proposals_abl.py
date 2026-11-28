"""P1: point-cloud goal PROPOSALS for the closed loop (method change, explicitly flagged).

At a decision, the worker's quality-gated point cache holds the frozen Sonata/PTv3 high-resolution features of the
cumulative FIXED-geometry reconstruction (Morton order, with matching agent-frame locations).  The R2 point-wise head
gives every point a goal-category probability; connected components (0.10 m voxels, 26-conn) of points with
p > tau and >= minpts points are proposals; the cluster-level VERIFIER (r1_train_verifier_v1) scores each proposal
from probability statistics, geometry, candidate overlap, category and the cluster-mean PTv3 feature.

Decision rule (all thresholds fixed offline on S2 training/selection scenes, see PREREG_P1_CLOSEDLOOP_ZH.md):
  the best proposal WINS when  q >= theta_q  and rule D of the identity head did not fire  and  q > P_raw(best raw
  MTU3D logit among real candidates)  (P_raw = Platt calibration of raw MTU3D logits fitted on training decisions).
The winning proposal is inserted as one extra REAL-OBJECT candidate right after MTU3D's real objects (so MTU3D's
object-first indexing holds): fused/og3d logit +100 (argmax), Decision := object, gate logit +100 (geometric STOP
allowed, veto skipped).  Nothing else in the frozen MTU3D output changes.  No goal coordinates, labels or semantics
from the simulator are used at run time.
"""
import json, math
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; VOX = 0.10
HAND_DIM = 16 + len(GOAL_CATS)


class PointHead(nn.Module):
    def __init__(self, d=1088, h=256, nc=7):
        super().__init__(); self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, nc))

    def forward(self, x): return self.net(x)


class VerifierMLP(nn.Module):
    def __init__(self, n_hand, use_pt, hidden=256):
        super().__init__(); self.use_pt = use_pt; self.pt = nn.Sequential(nn.LayerNorm(1088), nn.Linear(1088, 64), nn.GELU()) if use_pt else None
        d = n_hand + (64 if use_pt else 0); self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, xh, xp=None):
        z = xh if not self.use_pt else torch.cat([xh, self.pt(xp)], -1); return self.net(z).squeeze(-1)


def agent_to_world(locs, pose):
    """inverse of sonata_bridge: cam = (p - t) @ R ; agent = (x, -z, y)  =>  cam = (ax, az, -ay) ; p = cam @ R.T + t"""
    cam = np.stack([locs[:, 0], locs[:, 2], -locs[:, 1]], axis=1); return cam @ pose[:3, :3].T + pose[:3, 3]


def hand_features(mean_p, max_p, q10, q50, q90, n, n_hi, ext, hb, ht, hc, dist_cam, overlaps, dist_cand, goal):
    ext = sorted(ext, reverse=True); cat = [1.0 if goal == c else 0.0 for c in GOAL_CATS]
    return [mean_p, max_p, q10, q50, q90, math.log(n), math.log1p(n_hi), ext[0], ext[1], ext[2], hb, ht, hc, dist_cam, float(overlaps), dist_cand] + cat


class PointProposer:
    def __init__(self, spec, device):
        self.device = device; self.spec = spec
        self.head = PointHead().to(device); self.head.load_state_dict(torch.load(spec['pointsem_checkpoint'], map_location='cpu', weights_only=False)['state']); self.head.eval()
        v = torch.load(spec['verifier_checkpoint'], map_location='cpu', weights_only=False)
        self.use_pt = bool(v['use_pt']); self.verifier = VerifierMLP(HAND_DIM, self.use_pt).to(device); self.verifier.load_state_dict(v['state']); self.verifier.eval()
        self.mu = np.asarray(v['mu'], np.float32); self.sd = np.asarray(v['sd'], np.float32)
        cal = json.load(open(spec['calibration_json'])); self.platt_a = float(cal['mtu3d_platt']['a']); self.platt_b = float(cal['mtu3d_platt']['b'])
        self.tau = float(spec['tau']); self.minpts = int(spec['minpts']); self.theta_q = float(spec['theta_q']); self.max_proposals = int(spec.get('max_proposals', 16))
        self.persist = int(spec.get('persist', 1)); self.persist_radius = float(spec.get('persist_radius_m', 1.0)); self._streak = None  # (identity, last decision index, length, centre)
        self.compare_mtu3d = bool(spec.get('compare_mtu3d', True))  # PAPER ABLATION abl_nogate: False drops the q > P_raw comparison
        for p in list(self.head.parameters()) + list(self.verifier.parameters()): p.requires_grad_(False)
        self.calls = 0

    def p_raw(self, logit): return 1.0 / (1.0 + math.exp(-(self.platt_a * float(logit) + self.platt_b)))

    @torch.no_grad()
    def propose(self, point_cache, reference_pose_c2w, goal_category, batch, raw_logits, rule_d_fired, episode_identity=None, decision_index=None):
        """returns (winner or None, audit)"""
        self.calls += 1; cat = str(goal_category).strip().lower()
        audit = dict(schema='nav3r-p1-point-proposal-audit/v1', category=cat, n_points=0, n_proposals=0, proposals=[], winner=None, rule_d_fired=bool(rule_d_fired), reason=None)
        if cat not in GOAL_CATS: audit['reason'] = 'category_not_supported'; return None, audit
        if point_cache is None or 'highres_backbone_features' not in point_cache or 'highres_point_locs' not in point_cache: audit['reason'] = 'no_highres_cache'; return None, audit
        feats = point_cache['highres_backbone_features']; locs = point_cache['highres_point_locs']
        feats = feats.to(self.device); locs_np = locs.detach().float().cpu().numpy()
        n = int(feats.shape[0]); audit['n_points'] = n
        if n < self.minpts: audit['reason'] = 'too_few_points'; return None, audit
        gi = GOAL_CATS.index(cat); prob = torch.cat([torch.softmax(self.head(feats[i:i + 131072].float()), -1)[:, gi] for i in range(0, n, 131072)]).float().cpu().numpy()
        pose = np.asarray(reference_pose_c2w, np.float32); world = agent_to_world(locs_np, pose); cam = pose[:3, 3]; floor_y = float(cam[1]) - 1.31
        audit['p_max'] = float(prob.max()); audit['n_p_gt_0.1'] = int((prob > 0.1).sum()); audit['n_p_gt_0.3'] = int((prob > 0.3).sum()); audit['feat_mean'] = float(feats[:4096].float().mean()); audit['feat_std'] = float(feats[:4096].float().std()); audit['feat_dtype'] = str(feats.dtype)
        m = np.nonzero(prob > self.tau)[0]
        if len(m) < self.minpts: audit['reason'] = 'no_points_above_tau'; return None, audit
        v = np.floor(world[m] / VOX).astype(np.int64); v -= v.min(0); shape = tuple(int(x) + 1 for x in v.max(0))
        if np.prod(shape) > 60_000_000: audit['reason'] = 'grid_too_large'; return None, audit
        grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1; lab, nl = ndimage.label(grid, structure=np.ones((3, 3, 3))); pl = lab[v[:, 0], v[:, 1], v[:, 2]]
        clusters = [m[pl == c] for c in range(1, nl + 1) if (pl == c).sum() >= self.minpts]
        if not clusters: audit['reason'] = 'no_cluster'; return None, audit
        clusters = sorted(clusters, key=lambda idx: -float(prob[idx].mean()))[:self.max_proposals]
        ql = batch['query_locs'][0].detach().float().cpu().numpy(); real = batch['real_obj_pad_masks'][0].detach().cpu().numpy().astype(bool)
        cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
        cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
        hand = []; pfeat = []; meta = []
        for idx in clusters:
            pts = world[idx]; ctr = pts.mean(0); ext = (pts.max(0) - pts.min(0)).tolist(); q = np.quantile(prob[idx], [0.1, 0.5, 0.9])
            inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool); dmin = float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else -1.0
            hand.append(hand_features(float(prob[idx].mean()), float(prob[idx].max()), float(q[0]), float(q[1]), float(q[2]), int(len(idx)), int((prob[idx] > 0.9).sum()), ext,
                                      float(pts[:, 1].min() - floor_y), float(pts[:, 1].max() - floor_y), float(ctr[1] - floor_y), float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])), bool(inside.any()), dmin, cat))
            pfeat.append(feats[torch.as_tensor(idx, device=self.device)].float().mean(0))
            meta.append(dict(n=int(len(idx)), mean_p=float(prob[idx].mean()), max_p=float(prob[idx].max()), center_habitat=[float(x) for x in ctr], size_habitat=[float(max(e, 0.2)) for e in ext], overlaps_candidate=bool(inside.any()), dist_nearest_candidate=dmin))
        xh = torch.tensor((np.asarray(hand, np.float32) - self.mu) / self.sd, dtype=torch.float32, device=self.device); xp = torch.stack(pfeat) if self.use_pt else None
        qv = torch.sigmoid(self.verifier(xh, xp)).cpu().numpy()
        for k, mt in enumerate(meta): mt['q'] = float(qv[k])
        audit['n_proposals'] = len(meta); audit['proposals'] = meta
        best = int(np.argmax(qv)); q_best = float(qv[best]); audit['best_q'] = q_best
        raw = np.asarray(raw_logits, np.float64); best_raw = float(raw[real].max()) if real.any() else None; p_raw = self.p_raw(best_raw) if best_raw is not None else 0.0
        audit['best_raw_logit'] = best_raw; audit['p_raw_best'] = p_raw
        if q_best < self.theta_q: audit['reason'] = 'below_theta_q'; return None, audit
        if rule_d_fired: audit['reason'] = 'rule_d_fired'; return None, audit
        if self.compare_mtu3d and q_best <= p_raw: audit['reason'] = 'mtu3d_more_confident'; return None, audit
        if self.persist > 1:
            # temporal persistence: the qualifying proposal must recur at consecutive decisions within persist_radius
            ctr = np.asarray(meta[best]['center_habitat'], np.float32); s = self._streak
            if s is not None and s[0] == episode_identity and decision_index is not None and s[1] == int(decision_index) - 1 and float(np.linalg.norm(ctr - s[3])) <= self.persist_radius:
                self._streak = (episode_identity, int(decision_index), s[2] + 1, ctr)
            else:
                self._streak = (episode_identity, int(decision_index) if decision_index is not None else -1, 1, ctr)
            audit['persist_streak'] = int(self._streak[2])
            if self._streak[2] < self.persist: audit['reason'] = 'persistence_pending'; return None, audit
        audit['winner'] = best; audit['reason'] = 'proposal_wins'; return meta[best], audit


EXTEND_KEYS = ('query_locs', 'query_pad_masks', 'real_obj_pad_masks', 'query_scores', 'obj_labels', 'ptv3_query_locs', 'ground_logits', 'og3d_logits', 'mtu3d_query_features', 'query_cls_logits')


def insert_winner(output, winner, n_real, logit_value=100.0):
    """insert the winning proposal as real-object candidate n_real (after MTU3D's real objects) into every per-query tensor."""
    n_q = int(output['query_pad_masks'].shape[1]); new = dict(output); c = winner['center_habitat']; s = winner['size_habitat']
    box = torch.tensor([c[0], c[2], c[1], s[0], s[2], s[1]], dtype=torch.float32)
    for k in EXTEND_KEYS:
        t = new.get(k)
        if not torch.is_tensor(t) or t.dim() < 2 or t.shape[1] != n_q: continue
        if k in ('query_locs', 'ptv3_query_locs'): row = box.to(t.device, t.dtype).view(1, 1, 6)[..., :t.shape[2]]
        elif k in ('query_pad_masks', 'real_obj_pad_masks'): row = torch.ones((1, 1) + tuple(t.shape[2:]), dtype=t.dtype, device=t.device)
        elif k in ('ground_logits', 'og3d_logits'): row = torch.full((1, 1) + tuple(t.shape[2:]), logit_value, dtype=t.dtype, device=t.device)
        elif k == 'query_scores': row = torch.ones((1, 1) + tuple(t.shape[2:]), dtype=t.dtype, device=t.device)
        else: row = torch.zeros((1, 1) + tuple(t.shape[2:]), dtype=t.dtype, device=t.device)
        new[k] = torch.cat([t[:, :n_real], row, t[:, n_real:]], dim=1)
    dl = new['decision_logits'].clone(); dl[0, 0] = -10.0; dl[0, 1] = 10.0; new['decision_logits'] = dl  # Decision := object (index 1)
    return new
