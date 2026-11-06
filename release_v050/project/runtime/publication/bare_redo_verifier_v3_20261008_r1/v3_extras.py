"""verifier v3 (build-ver3, 2026-10-08): raw per-decision / per-cluster EXTRA fields written by v3_stream_rows.py next to the
unchanged v2_1 row content.  Pure numpy; no learned component.  Every quantity is available to the deployed worker at decision
time (S1 softmax of the encoded points, encoded point locations, the cumulative map arrays + the camera pose of each merge, the
MTU3D real-candidate boxes + frozen baseline ground logits) except the 'lab' block (GT instance composition = training labels only).

decision_extras -> dict(cam, cand_c, cand_hr, cand_lg, map_step)
ClusterContext(...).cluster(idx) -> dict(s1=..., shape=..., shell=..., obs=..., lab=...)
"""
import numpy as np

OFF = 1 << 20
HIST_EDGES = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-6])
SHELL_VOX = 0.10          # = deployed clustering voxel (P1_FIXED vox)
NEIGH = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.int64)


def _r(x, nd=4):
    return [round(float(v), nd) for v in np.asarray(x, np.float64).ravel()]


def _enc(g):
    g = g + OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


def grid(points, voxel):
    return np.floor(np.asarray(points, np.float32) / np.float32(voxel)).astype(np.int64)


def decision_extras(pose, ql, real, raw, map_step):
    """camera position + MTU3D real candidates (habitat xyz centre, RAW half extents, frozen baseline ground logit) in the
    same order as the v2_1 decision row's real_idx / real_logits.  The deployed overlap rule is |c - ctr| <= half + 0.15."""
    ql = np.asarray(ql, np.float32); real = np.asarray(real, bool)
    c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
    h = np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 if real.any() else np.zeros((0, 3), np.float32)
    return dict(cam=_r(pose[:3, 3]), cand_c=[_r(x) for x in c], cand_hr=[_r(x) for x in h], cand_lg=_r(np.asarray(raw, np.float32)[real], 5), map_step=int(map_step))


class ClusterContext:
    """one decision: P7 [n, 7] S1 softmax of the encoded points (6 goal classes in GOAL_CATS order + other), gi goal index, world
    [n, 3] encoded points in habitat world, src [n] map index of every encoded point (exact Morton -> prepare -> map), map arrays
    of the M5t09 state at the decision, cam_of_step [map_step, 3] camera position of each committed merge step; optional GT
    inst [n] (instance id or -1 = unmatched) and tgt [n] (point on a goal instance of the episode)."""

    def __init__(self, P7, gi, world, src, mpoints, mconf, mobs, mlast, mstep, cam_of_step, inst=None, tgt=None):
        self.P7 = P7; self.gi = gi; self.world = world; self.src = src; self.mpoints = mpoints; self.mconf = mconf; self.mobs = mobs; self.mlast = mlast
        self.mstep = int(mstep); self.cam = cam_of_step; self.inst = inst; self.tgt = tgt
        self.g10 = grid(world, SHELL_VOX); self.k10 = _enc(self.g10)
        self.n_all = len(world)

    def cluster(self, idx):
        idx = np.asarray(idx, np.int64); n = len(idx); gi = self.gi
        p = self.P7[idx].astype(np.float64); pg = p[:, gi]
        other_goal = np.delete(p[:, :6], gi, axis=1).max(1); margin = pg - np.maximum(other_goal, p[:, 6])
        ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(1) / np.log(7.0)
        s1 = dict(p7=_r(p.mean(0), 5), frac_argmax=round(float((p.argmax(1) == gi).mean()), 5), ent=round(float(ent.mean()), 5),
                  pconf=round(float(other_goal.mean()), 5), margin_q=_r(np.quantile(margin, [0.1, 0.5]), 5), hist=_r(np.histogram(pg, bins=HIST_EDGES)[0] / n, 5))
        # shape (PCA of the cluster points, habitat y up)
        pts = self.world[idx].astype(np.float64); c = pts - pts.mean(0); w, V = np.linalg.eigh(c.T @ c / max(n, 1)); w = np.clip(w, 0, None)
        l3, l2, l1 = w; s = l1 + 1e-12
        vox05 = int(len(np.unique(_enc(grid(pts, 0.05)))))
        ext = pts.max(0) - pts.min(0)
        shape = dict(lin=round(float((l1 - l2) / s), 5), plan=round(float((l2 - l3) / s), 5), scat=round(float(l3 / s), 5), nrm_y=round(float(abs(V[1, 0])), 5),
                     maj_y=round(float(abs(V[1, 2])), 5), sd1=round(float(np.sqrt(l1)), 5), vox05=vox05, bbox_vol=round(float(np.prod(ext + 0.05)), 6))
        # shell: encoded points in the 26-dilated 0.10 m voxels of the cluster that are not cluster points (all have p_goal <= tau or
        # belong to the voxel of a cluster point without being above tau)
        cv = np.unique(self.g10[idx], axis=0); dil = np.unique(_enc((cv[:, None, :] + NEIGH[None]).reshape(-1, 3)))
        m = np.isin(self.k10, dil); m[idx] = False; ns = int(m.sum())
        if ns:
            ps = self.P7[m].astype(np.float64)
            shell = dict(n=ns, pg_mean=round(float(ps[:, gi].mean()), 5), frac_p03=round(float((ps[:, gi] > 0.3).mean()), 5), frac_argmax=round(float((ps.argmax(1) == gi).mean()), 5))
        else:
            shell = dict(n=0, pg_mean=0.0, frac_p03=0.0, frac_argmax=0.0)
        # map observation statistics of the cluster points
        mi = self.src[idx]; conf = self.mconf[mi].astype(np.float64); obs = self.mobs[mi].astype(np.float64); last = self.mlast[mi]
        age = np.clip(self.mstep - 1 - last, 0, None).astype(np.float64)
        if (last < 0).any() or (last >= len(self.cam)).any() or not np.isfinite(self.cam[last]).all():
            raise RuntimeError('map point with a last-observation step without a recorded camera pose')
        d = np.linalg.norm(self.mpoints[mi].astype(np.float64) - self.cam[last], axis=1); lc = np.log(conf + 1e-6)
        obsd = dict(lconf_mean=round(float(lc.mean()), 5), lconf_q10=round(float(np.quantile(lc, 0.1)), 5), lobs_mean=round(float(np.log1p(obs).mean()), 5),
                    age_med=round(float(np.median(age)), 3), frac_age0=round(float((age == 0).mean()), 5), d_mean=round(float(d.mean()), 4), d_min=round(float(d.min()), 4),
                    d_q90=round(float(np.quantile(d, 0.9)), 4))
        out = dict(s1=s1, shape=shape, shell=shell, obs=obsd)
        if self.inst is not None:
            ii = self.inst[idx]; tt = self.tgt[idx]
            ids, cnt = np.unique(ii[tt], return_counts=True) if tt.any() else (np.zeros(0, np.int64), np.zeros(0, np.int64))
            order = np.argsort(-cnt); cnt = cnt[order]; ids = ids[order]; nm = int((ii >= 0).sum())
            out['lab'] = dict(sing_share=round(float(cnt[0] / n), 5) if len(cnt) else 0.0, sing_share_matched=round(float(cnt[0] / max(nm, 1)), 5) if len(cnt) else 0.0,
                              n_tinst=int(len(cnt)), top=[int(x) for x in cnt[:3]], top_ids=[int(x) for x in ids[:3]], n_matched=nm)
        return out
