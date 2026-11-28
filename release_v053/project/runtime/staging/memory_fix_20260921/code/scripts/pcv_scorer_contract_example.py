#!/usr/bin/env python3
"""Reference --scorer-module for the pcv candidate scorer contract (Task A -> Task B hand-off).

Both the offline harness (scripts/pcv_eval_understanding_v1.py) and the ONLINE rerank arm
(scripts/pcv_nav_arms_20260919/worker_entry.py) obtain a scorer through the same single entry
point, `pcv_eval_understanding_v1.scorer_from_spec`.  A module passed as --scorer-module must
define exactly one function:

    build_scorer(payload, feature_spec) -> callable

  payload       the torch-loaded checkpoint dict, or None when no --scorer checkpoint was given
  feature_spec  {"mtu3d_feature_source": "mv_seg_fts" | "vocab_seg_fts" | "mtu3d_query_features",
                 "ptv3_pooling": "masked_mean" | "masked_mean_max" | "masked_mean_shells",
                 "mtu3d_dim": 768, "ptv3_dim": 1088 | 2176 | 4352, "goal_dim": 768}
                The harness EXTRACTS what this says, so a scorer that was fit on pooled-mean PTv3
                features and mv_seg_fts must say so here (or in payload["feature_spec"], which wins).

The returned callable is given ONE state at a time and returns one float per candidate:

    scorer(features: dict[str, np.ndarray]) -> np.ndarray of shape [n_candidates]

  features["mtu3d"]           [n, 768]  per-candidate MTU3D feature (source per feature_spec)
  features["ptv3"]            [n, D]    pooled frozen PTv3 local tokens; a candidate with zero
                                        valid tokens pools to an exact zero vector, never NaN
  features["goal"]            [3, 768]  the frozen MTU3D prompt activation (goal tokens)
  features["goal_valid"]      [3]       bool
  features["geom"]            [n, 6]    candidate box in the PTv3/agent frame (ptv3_query_locs)
  features["has_evidence"]    [n]       bool, local_has_evidence -- use this, not a NaN check
  features["token_count"]     [n]       int, valid PTv3 tokens per candidate (0 for 0.70 % of them)
  features["candidate_index"] [n]       int, the GLOBAL cache candidate index

The candidate set is always the valid & real-object candidates of the state, in increasing global
index order, which is exactly the id set a semantic label file indexes.

HARD REQUIREMENTS, all checked by the harness and by the online arm:
  * the output must be finite for every candidate (no NaN, no inf) -- handle token_count == 0
  * the output must depend on the candidate ONLY through that candidate's own entries; the harness
    runs a derangement of the PTv3 block as a control and a scorer that reads its neighbours'
    features would make that control meaningless
  * the scorer must not read goal coordinates, teacher labels or navigation outcomes

This file is a runnable example: a frozen-feature linear head with an optional goal-conditioned
bilinear term, plus a `selftest` entry point.
"""
from __future__ import annotations

import numpy as np


class ExampleScorer:
    """score(c) = w_m . mtu3d(c) + w_p . ptv3(c) + g . (M mtu3d(c)) + b, with a no-evidence floor."""

    def __init__(self, state, spec):
        self.spec = spec
        m = int(spec.get("mtu3d_dim", 768))
        p = int(spec.get("ptv3_dim", 1088))
        rng = np.random.default_rng(int(state.get("seed", 0)) if state else 0)
        get = (lambda k, shape: np.asarray(state[k], dtype=np.float64).reshape(shape)) if state else None
        self.w_m = get("w_mtu3d", (m,)) if state and "w_mtu3d" in state else rng.normal(0, m ** -0.5, m)
        self.w_p = get("w_ptv3", (p,)) if state and "w_ptv3" in state else rng.normal(0, p ** -0.5, p)
        self.bias = float(state.get("bias", 0.0)) if state else 0.0
        self.goal_projection = (get("goal_projection", (768, m))
                                if state and "goal_projection" in state else None)
        # a candidate with no reconstructed point evidence gets no PTv3 contribution at all
        self.no_evidence_ptv3_weight = float(state.get("no_evidence_ptv3_weight", 0.0)) if state else 0.0

    def __call__(self, f):
        mt = np.asarray(f["mtu3d"], dtype=np.float64)
        pt = np.asarray(f["ptv3"], dtype=np.float64)
        has = np.asarray(f["has_evidence"], dtype=bool) & (np.asarray(f["token_count"]) > 0)
        gate = np.where(has, 1.0, self.no_evidence_ptv3_weight)[:, None]
        score = mt @ self.w_m + (pt * gate) @ self.w_p + self.bias
        if self.goal_projection is not None:
            goal = np.asarray(f["goal"], dtype=np.float64)
            valid = np.asarray(f["goal_valid"], dtype=bool)
            if valid.any():
                pooled = goal[valid].mean(axis=0)
                score = score + mt @ (self.goal_projection.T @ pooled)
        assert np.isfinite(score).all(), "a scorer must return finite scores for every candidate"
        return score


def build_scorer(payload, feature_spec):
    state = (payload or {}).get("state_dict") or {}
    return ExampleScorer(state, feature_spec)


def selftest():
    spec = dict(mtu3d_dim=768, ptv3_dim=1088, ptv3_pooling="masked_mean",
                mtu3d_feature_source="mv_seg_fts")
    rng = np.random.default_rng(1)
    n = 11
    f = dict(mtu3d=rng.normal(size=(n, 768)), ptv3=rng.normal(size=(n, 1088)),
             goal=rng.normal(size=(3, 768)), goal_valid=np.array([True, True, False]),
             geom=rng.normal(size=(n, 6)), has_evidence=np.ones(n, bool),
             token_count=np.full(n, 40), candidate_index=np.arange(n))
    s = build_scorer(None, spec)
    out = s(f)
    assert out.shape == (n,) and np.isfinite(out).all()
    # per-candidate independence: perturbing candidate 0 must not move any other score
    g = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
    g["ptv3"][0] += 10.0
    out2 = s(g)
    assert not np.isclose(out[0], out2[0]) and np.allclose(out[1:], out2[1:])
    # zero-token candidates stay finite
    h = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
    h["ptv3"][3] = 0.0
    h["token_count"][3] = 0
    h["has_evidence"][3] = False
    assert np.isfinite(s(h)).all()
    # a goal projection changes the scores
    s2 = build_scorer({"state_dict": {"goal_projection": rng.normal(size=(768, 768)) * 1e-3}}, spec)
    assert not np.allclose(s2(f), out)
    print("selftest OK: shape, finiteness, per-candidate independence, zero-token guard, goal term")


if __name__ == "__main__":
    selftest()
