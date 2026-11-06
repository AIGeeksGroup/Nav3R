"""F3' head-fusion inference for the closed-loop worker (imported by worker_entry.py via exec-time patch).

Recomputes, from the live candidate-local memory and the fused (candidate-local metric frame) batch, exactly the
per-candidate inputs used offline (f3_pack_decisions_v1.py): 22 geometry descriptors (z-up agent frame, floor at
-1.31 m), PTv3 mean-pooled local backbone features within 1.5 m (stored fp16 -> float), MTU3D's final query feature and
frozen ground logit; applies the trained head to REAL OBJECT candidates only and returns fused ground logits.  The
Decision logits are always the frozen baseline's.  No goal coordinate, label or simulator semantics is read.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
GEOM_DIM = 22
SENSOR_HEIGHT_M = 1.31


class Head(nn.Module):  # identical to f3_head_fusion_train_v1b.Head
    def __init__(self, inputs, hidden=256):
        super().__init__(); self.inputs = inputs; d = len(CATS)
        if 'geom' in inputs: d += 2 * GEOM_DIM
        if 'ptv3' in inputs: self.ptv3 = nn.Sequential(nn.Linear(1088, 64), nn.LayerNorm(64)); d += 64
        if 'qfeat' in inputs: self.qf = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128)); d += 128
        if 'logit' in inputs: d += 1
        self.mlp = nn.Sequential(nn.Linear(d, 1)) if hidden <= 0 else nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.register_buffer('geom_mu', torch.zeros(GEOM_DIM)); self.register_buffer('geom_sd', torch.ones(GEOM_DIM))
        self.register_buffer('logit_mu', torch.zeros(1)); self.register_buffer('logit_sd', torch.ones(1))

    def forward(self, geom, ptv3, ptv3_valid, qfeat, logit, cat_idx):
        parts = [F.one_hot(cat_idx, len(CATS)).float().expand(geom.shape[0], -1)]
        if 'geom' in self.inputs:
            miss = torch.isnan(geom); g = torch.where(miss, self.geom_mu.expand_as(geom), geom); parts += [((g - self.geom_mu) / self.geom_sd).clamp(-6, 6), miss.float()]
        if 'ptv3' in self.inputs: parts.append(self.ptv3(torch.nan_to_num(ptv3.float(), nan=0.0)) * ptv3_valid.float().unsqueeze(-1))
        if 'qfeat' in self.inputs: parts.append(self.qf(qfeat.float()))
        if 'logit' in self.inputs: parts.append(((logit - self.logit_mu) / self.logit_sd).unsqueeze(-1))
        return self.mlp(torch.cat(parts, -1)).squeeze(-1)


def pca_shape(pts):
    c = pts - pts.mean(0); cov = c.T @ c / max(len(pts) - 1, 1)
    w, v = np.linalg.eigh(cov); order = np.argsort(w)[::-1]; w = np.clip(w[order], 1e-12, None); v = v[:, order]
    s = w.sum(); l1, l2, l3 = w / s
    return (l2 - l3) / l1, (l1 - l2) / l1, l3 / l1, v[:, 2]


GEOM = ['n_s0', 'n_s1', 'n_s2', 'min_dist', 'min_dist_rel', 'planarity', 'linearity', 'sphericity', 'normal_vert', 'ext_up_s0', 'ext_h_s0', 'ext_up_all',
        'height_center', 'height_bottom', 'box_x', 'box_y', 'box_z', 'box_vol', 'query_score', 'mean_conf', 'mean_obs', 'sem_cov']


def geometry(batch, memory):
    """Same computation as f3_pack_decisions_v1.geometry, on live tensors (any device)."""
    cpu = lambda t: t.detach().to('cpu')
    real = cpu(batch['real_obj_pad_masks'][0]).numpy().astype(bool); ql = cpu(batch['query_locs'][0]).float().numpy(); pq = cpu(batch['ptv3_query_locs'][0]).float().numpy(); qs = cpu(batch['query_scores'][0]).float().numpy()
    lp = cpu(memory['local_point_locs'][0]).float().numpy(); lm = cpu(memory['local_point_mask'][0]).numpy().astype(bool); ld = cpu(memory['local_point_distance'][0]).float().numpy()
    sh = cpu(memory['local_shell_index'][0]).numpy(); conf = cpu(memory['local_confidence'][0]).float().numpy()[..., 0]; obs = cpu(memory['local_observation_count'][0]).float().numpy(); cov = cpu(memory['local_semantic_coverage'][0]).float().numpy()
    up = np.array([0.0, 0.0, 1.0]); floor = -SENSOR_HEIGHT_M
    G = np.full((len(real), len(GEOM)), np.nan, np.float32)
    for i in range(len(real)):
        if not real[i]: continue
        msk = lm[i]; pts = lp[i][msk]; dist = ld[i][msk]; shell = sh[i][msk]
        f = dict(n_s0=(shell == 0).sum(), n_s1=(shell == 1).sum(), n_s2=(shell == 2).sum(), min_dist=dist.min() if len(dist) else np.nan,
                 box_x=ql[i, 3], box_y=ql[i, 4], box_z=ql[i, 5], query_score=qs[i], mean_conf=conf[i][msk].mean() if msk.any() else np.nan,
                 mean_obs=obs[i][msk].mean() if msk.any() else np.nan, sem_cov=cov[i], height_center=pq[i, 2] - floor)
        f['min_dist_rel'] = f['min_dist'] / max(0.5 * max(ql[i, 3], ql[i, 4], ql[i, 5]), 0.05); f['box_vol'] = ql[i, 3] * ql[i, 4] * ql[i, 5]
        near = pts[dist <= 1.0]
        if len(near) >= 8:
            pl, li, sp, nrm = pca_shape(near); f.update(planarity=pl, linearity=li, sphericity=sp, normal_vert=abs(nrm @ up))
        s0 = pts[shell == 0]
        if len(s0) >= 3:
            h = s0 @ up; f['ext_up_s0'] = h.max() - h.min(); perp = s0 - np.outer(h, up); f['ext_h_s0'] = np.linalg.norm(perp - perp.mean(0), axis=1).max() * 2; f['height_bottom'] = h.min() - floor
        if len(pts) >= 3:
            h = pts @ up; f['ext_up_all'] = h.max() - h.min()
        G[i] = [f.get(n, np.nan) for n in GEOM]
    return torch.from_numpy(G)


def ptv3_pool(memory):
    lm = memory['local_point_mask'][0].bool(); ld = memory['local_point_distance'][0].float(); feat = memory['local_backbone_features'][0].float()
    sel = lm & (ld <= 1.5)
    n = sel.sum(-1).clamp_min(1).unsqueeze(-1).float()
    pooled = (feat * sel.unsqueeze(-1).float()).sum(1) / n
    valid = sel.any(-1)
    pooled = torch.where(valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
    return pooled.half().float(), valid  # offline features were stored as float16


class F3Head:
    def __init__(self, checkpoint, inputs, hidden, device, decision_override_theta=None):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert payload['args']['inputs'] == inputs and int(payload['args']['hidden']) == int(hidden), (payload['args'], inputs, hidden)
        self.head = Head(inputs.split('+'), hidden=int(hidden)); self.head.load_state_dict(payload['state']); self.head.eval().to(device)
        for p in self.head.parameters(): p.requires_grad_(False)
        self.device = device; self.checkpoint = str(checkpoint); self.inputs = inputs; self.hidden = int(hidden); self.calls = 0
        self.decision_override_theta = None if decision_override_theta is None else float(decision_override_theta)

    @torch.no_grad()
    def apply(self, output, baseline, fused_batch, local_memory, goal_category):
        cat = str(goal_category).strip().lower()
        assert cat in CATS, cat
        real = fused_batch['real_obj_pad_masks'][0].bool().to(self.device)
        n = int(real.numel()); use_geom = 'geom' in self.inputs; use_ptv3 = 'ptv3' in self.inputs
        if use_geom or use_ptv3:
            assert local_memory is not None, 'point-cloud head inputs need the candidate-local memory'
        geom = geometry(fused_batch, local_memory).to(self.device) if use_geom else torch.full((n, GEOM_DIM), float('nan'), device=self.device)
        if use_ptv3:
            ptv3, pvalid = ptv3_pool(local_memory); ptv3 = ptv3.to(self.device); pvalid = pvalid.to(self.device)
        else:
            ptv3 = torch.zeros((n, 1088), device=self.device); pvalid = torch.zeros(n, dtype=torch.bool, device=self.device)
        qfeat = baseline['mtu3d_query_features'][0].float().to(self.device)
        logit = baseline['ground_logits'][0].float().to(self.device)
        delta = self.head(geom, ptv3, pvalid, qfeat, logit, torch.tensor(CATS.index(cat), device=self.device)) * real.float()
        fused = (logit + delta).to(baseline['ground_logits'].dtype)
        new = dict(output)
        new['ground_logits'] = fused.unsqueeze(0).to(output['ground_logits'].device); new['og3d_logits'] = new['ground_logits']
        new['decision_logits'] = baseline['decision_logits']
        self.calls += 1
        base_arg = int(torch.argmax(torch.where(real, logit, torch.full_like(logit, -1e9)))); new_arg = int(torch.argmax(torch.where(real, fused.float(), torch.full_like(logit, -1e9))))
        # Decision override (rule D): if the identity head's best real-object fused logit >= theta, commit to that object
        # (Decision := object) and publish a gate logit that passes the geometric-STOP gate / skips the veto for it.
        overridden = False; gate = [float(v) for v in logit.tolist()]
        if self.decision_override_theta is not None and real.any() and float(fused[new_arg]) >= self.decision_override_theta:
            dl = baseline['decision_logits'].clone(); dl[0, 0] = -10.0; dl[0, 1] = 10.0  # index 1 == object (frozen head convention)
            new['decision_logits'] = dl; overridden = True; gate[new_arg] = 100.0
        audit = dict(schema='nav3r-f3-head-fusion-audit/v1', checkpoint=self.checkpoint, inputs=self.inputs, hidden=self.hidden, category=cat,
                     n_query=int(real.numel()), n_real=int(real.sum()), ptv3_valid_real=int((pvalid & real).sum()) if use_ptv3 else None,
                     geom_nan_frac_real=(float(torch.isnan(geom[real]).float().mean()) if (use_geom and real.any()) else None),
                     delta_max_abs=float(delta.abs().max()) if real.any() else 0.0, delta_mean_abs_real=float(delta[real].abs().mean()) if real.any() else 0.0,
                     baseline_argmax_real=base_arg, fused_argmax_real=new_arg, argmax_changed=bool(base_arg != new_arg),
                     baseline_ground_logits=[float(v) for v in logit.tolist()], fused_ground_logits=[float(v) for v in fused.float().tolist()],
                     gate_ground_logits=gate, decision_overridden=overridden, decision_override_theta=self.decision_override_theta,
                     decision_logits_exact_baseline=not overridden, uses_goal_coordinates=False, uses_semantic_labels=False)
        return new, audit
