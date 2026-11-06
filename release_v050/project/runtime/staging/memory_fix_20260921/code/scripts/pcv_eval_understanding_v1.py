#!/usr/bin/env python3
"""Exp 2 validation harness: same-state candidate-grounding evaluation of a PTv3/MTU3D scorer.

QUESTION (Task B, pcv program 2026-09-19).  Independently of how the paper wired PTv3 in, does the
reconstructed point cloud carry usable, complementary information for picking the *target object*
among the MTU3D candidates?  This harness answers that on states with OFFICIAL semantic-instance GT
and never touches a confirmatory artifact.

POPULATIONS (both scene-disjoint from anything used to fit a scorer; the S2 split's 101 training
scenes are HM3D *train* scenes, the evaluation states below are HM3D *val* scenes):
  e7  189 bare-route states / 36 val scenes, v26 point caches, official GT
      (publication/bare_e7_understanding36_20260918_r3/replay_bare_r1/state_metrics.json)
  g   346 states / 36 val scenes, richer caches that ALSO carry mtu3d_query_features
      (publication/physbench_intermediate_recent_g_20260917_r1/rows_manifest.json)
      *** NOT BARE FRAME ***: G's `baseline` dict carries mtu3d_task_ground_delta (the banned v132
      task adapter) and its correct_route half was rolled out by the OLD point policy.  G may be
      used for an information-content probe only; it can never be cited as bare-frame evidence.
      Every G number produced here is stamped exploratory=true / not_bare_frame=true.

READOUTS, all on EXACTLY the same states and the same candidate sets:
  bare              the cached MTU3D Ground logits (E7: bare; G: the dict named by --g-reference)
  scorer            the supplied scorer alone
  scorer_permuted   the same scorer with the PTv3 feature block DERANGED across candidates inside
                    the state (binding permutation).  This is the control every point-feature claim
                    needs: a scorer that only reads candidate geometry/MTU3D features is unchanged
                    by it, a scorer that truly reads point evidence must degrade.
  mix@L             bare Ground logits + L * sigma * z(scorer), sigma = std of the bare logits over
                    the scored candidates (mix_scale=standardized) or 1.0 (mix_scale=logprob).
                    mix@0 is BITWISE bare, so 0.0 is a real member of --lambda-grid and "do not
                    mix" is a reachable outcome.  L is PICKED ON THE E2 SELECTION SCENES ONLY
                    (`lambda` subcommand, HM3D train scenes, geometric proxy GT) and then applied
                    unchanged to val.  *** mix_delta() is the SINGLE definition of the rerank delta:
                    the Exp 3 online arm imports it, so the lambda validated here is the lambda that
                    runs. ***

SCALE-DEPENDENT METRICS.  positive_nll / positive_mass / best_positive_margin are log-sum-exps of
the raw score vector, so they move under a pure rescaling that changes no ranking.  One temperature
per readout is fit on the E2 SELECTION scenes and applied unchanged to val (`--lambda-selection`
carries them); rank metrics are provably untouched.  Without a calibration the table says
UNCALIBRATED and those three must not be read as rank evidence.

PREREGISTRATION.  `evaluate` REFUSES to run without --preregistration: a JSON fixing the primary
cell, the claim thresholds (including the binding-permutation gate), the Bonferroni family and the
lambda rule.  Its sha256 is pinned into results.json, and the primary cell it names is asserted to
be the cell the pinned decision_rules() actually computes.

METRICS / AGGREGATION are not re-implemented: `metrics`, `compare`, `bootstrap`, `subset`, `avg`,
`panel`, `decision_rules`, `PRIMARY`, `EXPLORATORY`, `BONFERRONI`
are imported from the byte-pinned E7 replay evaluator
(publication/bare_e7_understanding36_20260918_r3/pinned/scripts/evaluate_e7_replay.py,
sha256 c9a7257be14caad7fe264a5b97d31ea9252050a1ddf575921b3e2cceced01e27), so OSG-Acc / MRR / AP /
NLL, the missing-positive-is-a-failure convention, the scene macro average and the paired scene
bootstrap are literally the E7 code.  Populations: all_slots, observed_target, positive_candidates;
stages all/early/middle/late.

CANDIDATE INDEX CONVENTION (the trap): a semantic label file's candidates[].index are GLOBAL cache
candidate indices restricted to valid & real_obj candidates.  This harness scores exactly that id
set and asserts positive_candidates is a subset of it, mirroring evaluate_e7_replay.py:541-543.

BINDING CONTROL.  The PTv3 evidence block is deranged across the candidates of the state, R times
(--permutation-replicates, default 20), each draw seeded from blake2b(identity:decision|seed|
replicate), and the permuted readout is the mean over the draws.  A single draw per state made the
null noisier than the effect it bounds, and a shared RNG made a --limit run incomparable with the
full one.

SCORER CONTRACT (duck-typed; see `scorer_contract` in the JSON output).  A checkpoint is a
torch-saved mapping with at least {"schema","scorer_kind","feature_spec"}; the callable is obtained,
in order, from --scorer-module (a .py exposing build_scorer(payload, feature_spec)->callable), from
a built-in linear head over the declared feature blocks loaded from payload["state_dict"], or from
a --scorer-kind stub when no checkpoint is given.  The callable receives one dict of numpy arrays
per state (mtu3d [n,768], ptv3 [n,D], goal [3,768], goal_valid [3], geom [n,6], has_evidence [n],
token_count [n], candidate_index [n]) and returns float scores [n].  Anything obeying that is fine.

SUBCOMMANDS
  selftest   unit tests (no data, no GPU)
  lambda     pick the mixing weight on the E2 SELECTION scenes (train split, geometric proxy GT)
  evaluate   run the val populations and write results.json + table.md

Nothing here writes to a pre-existing file.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

SCHEMA = "nav3r-pcv-understanding-validation/v1"
SCORER_SCHEMA = "nav3r-pcv-candidate-scorer/v1"
RUNTIME = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
               "physbench_nav3r_objectnav_20260814/runtime")
E7_PACKAGE = RUNTIME / "publication/bare_e7_understanding36_20260918_r3"
E7_REPLAY = E7_PACKAGE / "pinned/scripts/evaluate_e7_replay.py"
E7_REPLAY_SHA = "c9a7257be14caad7fe264a5b97d31ea9252050a1ddf575921b3e2cceced01e27"
E7_STATE_METRICS = E7_PACKAGE / "replay_bare_r1/state_metrics.json"
E7_STATE_METRICS_SHA = "95658a6719aae0e7fe20631e49f2a74338d7e71bcfc663e01bb066795aed6d43"
G_PACKAGE = RUNTIME / "publication/physbench_intermediate_recent_g_20260917_r1"
G_MANIFEST = G_PACKAGE / "rows_manifest.json"
G_MANIFEST_SHA = "adb3708856ff363c74e59395043db022fbd62398631b5103889c9ae976be1a4b"
E2_ROOT = RUNTIME / "objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918"
E2_LABELS = E2_ROOT / "teacher_labels_complete600.jsonl"
E2_LABELS_SHA = "39a987d55b916058946584ae250c05f40f4ec207cef40e7c8419aae433772692"
E2_SELECTION_USED = E2_ROOT / "selection_used.json"
E2_SELECTION_USED_SHA = "e05920a8c3ba08b68679ed132082c6ade3cacc040a79f9cd17b8b3b6ecaa94f1"
S2_SPLIT = RUNTIME / "ptv3/bare_v182b_scene_split_S2_20260919.json"
S2_SPLIT_SHA = "85cab51619282f904f28ca9effae112faf16b1705e8250b6feb199523ecc6918"

STAGES = ("all", "early", "middle", "late")
POPULATIONS = ("all_slots", "observed_target", "positive_candidates")
METRIC_KEYS = ["top1", "mrr", "hit3", "hit5", "ndcg5", "positive_mass", "positive_nll",
               "average_precision", "pairwise_auc", "recall3", "recall5"]
PERCENT = {"top1", "hit3", "hit5", "recall3", "recall5"}
# Geometric proxy semantic label for the E2 TRAIN scenes (no HM3D semantic assets exist there).
# Verified rates in the scout report: 4.4 % of object candidates positive, usable on 57 % of states.
PROXY_RULE = ("candidate center within {center} m of an official goal-instance center, OR a goal "
              "center inside the candidate's own box expanded by {pad} m per axis")
PROXY_CENTER_M = 1.0
PROXY_BOX_PAD_M = 0.5


# --------------------------------------------------------------------------- #
# pinned reuse
# --------------------------------------------------------------------------- #
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_module(name: str, path: Path, expect_sha: str | None = None):
    path = Path(path)
    got = sha256_file(path)
    if expect_sha is not None and got != expect_sha:
        raise AssertionError(f"pin mismatch for {path}: {got} != {expect_sha}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, got


_E7 = None


def e7():
    """The pinned E7 replay evaluator, imported once (stdlib + numpy only at import time)."""
    global _E7
    if _E7 is None:
        _E7 = load_module("pcv_pinned_e7_replay", E7_REPLAY, E7_REPLAY_SHA)[0]
    return _E7


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
POOLINGS = ("masked_mean", "masked_mean_max", "masked_mean_shells")
MTU3D_SOURCES = ("mv_seg_fts", "vocab_seg_fts", "mtu3d_query_features")


def ptv3_dim(pooling: str) -> int:
    return {"masked_mean": 1088, "masked_mean_max": 2176, "masked_mean_shells": 1088 * 4}[pooling]


def _np(t):
    import torch  # local: the habitat env used by the drivers has no torch
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def pool_ptv3(local: dict, ids: np.ndarray, pooling: str) -> np.ndarray:
    """Pool the 64 frozen PTv3 tokens of each candidate.  Candidates with zero valid tokens pool to
    an exact zero vector (never NaN) -- 0.70 % of candidates, guarded by local_has_evidence."""
    feats = _np(local["local_backbone_features"])[0][ids].astype(np.float32)   # [n,64,1088]
    mask = _np(local["local_point_mask"])[0][ids].astype(bool)                 # [n,64]
    w = mask.astype(np.float32)[:, :, None]
    count = w.sum(1)                                                           # [n,1]
    mean = np.divide((feats * w).sum(1), np.maximum(count, 1.0))
    if pooling == "masked_mean":
        out = mean
    elif pooling == "masked_mean_max":
        neg = np.where(w > 0, feats, -np.inf)
        mx = neg.max(1)
        mx[~np.isfinite(mx)] = 0.0
        out = np.concatenate([mean, mx], axis=1)
    elif pooling == "masked_mean_shells":
        shell = _np(local["local_shell_index"])[0][ids].astype(np.int64)       # [n,64], -1 = none
        parts = [mean]
        for s in range(3):
            sw = ((shell == s) & mask).astype(np.float32)[:, :, None]
            parts.append(np.divide((feats * sw).sum(1), np.maximum(sw.sum(1), 1.0)))
        out = np.concatenate(parts, axis=1)
    else:
        raise ValueError(pooling)
    out[count[:, 0] == 0] = 0.0
    assert np.isfinite(out).all()
    return out


def mtu3d_features(payload: dict, batch: dict, ids: np.ndarray, source: str) -> np.ndarray:
    """Per-candidate 768-D MTU3D feature, index-aligned to the GLOBAL candidate index.

    mv_seg_fts / vocab_seg_fts are [1,S,768] over the S OBJECT candidates, which -- by the verified
    invariant real_obj_pad_masks[:S] all True and seg_center == query_locs[:S] -- occupy exactly the
    first S global indices.  mtu3d_query_features is [1,N,768] and only exists in the G caches.
    """
    if source == "mtu3d_query_features":
        for holder in ("baseline", "raw", "deployed"):
            d = payload.get(holder)
            if isinstance(d, dict) and "mtu3d_query_features" in d:
                return _np(d["mtu3d_query_features"])[0][ids].astype(np.float32)
        if "mtu3d_query_features" in payload:
            return _np(payload["mtu3d_query_features"])[0][ids].astype(np.float32)
        raise KeyError("mtu3d_query_features is not in this cache (v26 caches never store it); "
                       "use --mtu3d-feature-source mv_seg_fts or evaluate on the G population")
    arr = _np(batch[source])[0].astype(np.float32)                              # [S,768]
    n_seg = arr.shape[0]
    if int(ids.max(initial=-1)) >= n_seg:
        raise AssertionError(f"candidate index {int(ids.max())} outside the {n_seg} object segments; "
                             "the object-candidates-first invariant does not hold for this cache")
    return arr[ids]


def resolve(payload: dict, *keys):
    """Find the first of `keys` in the batch, the local memory, or one of the stage-2 output dicts.

    v26 caches keep the frozen prompt activation in batch['mtu3d_goal_tokens'] and in
    local_memory['goal_tokens']; the richer G caches keep it only inside baseline/raw/deployed.
    """
    holders = [payload.get("batch"), payload.get("local_memory"),
               payload.get("baseline"), payload.get("raw"), payload.get("deployed"), payload]
    for h in holders:
        if not isinstance(h, dict):
            continue
        for k in keys:
            if k in h:
                return h[k]
    raise KeyError(f"none of {keys} is present in this cache")


def build_features(payload: dict, ids: np.ndarray, *, mtu3d_source: str, pooling: str,
                   context: dict | None = None) -> dict:
    batch = payload["batch"] if "batch" in payload else payload
    local = payload["local_memory"]
    mask = _np(local["local_point_mask"])[0][ids].astype(bool)
    out = dict(
        mtu3d=mtu3d_features(payload, batch, ids, mtu3d_source),
        ptv3=pool_ptv3(local, ids, pooling),
        goal=_np(resolve(payload, "mtu3d_goal_tokens", "goal_tokens"))[0].astype(np.float32),
        goal_valid=_np(resolve(payload, "mtu3d_goal_valid", "goal_valid"))[0].astype(bool),
        geom=_np(resolve(payload, "ptv3_query_locs"))[0][ids].astype(np.float32),
        has_evidence=_np(local["local_has_evidence"])[0][ids].astype(bool),
        token_count=mask.sum(1).astype(np.int64),
        candidate_index=ids.astype(np.int64),
    )
    if context is not None:
        # Raw per-decision objects for a scorer module with its own feature pipeline (Task A's
        # pcv_scorer_loader_v1 wants batch / local_memory / baseline logits / decision_index /
        # mtu3d_query_features).  Optional: the built-in linear head never looks at it.
        out["context"] = context
    return out


def derange(n: int, rng: np.random.Generator) -> np.ndarray:
    """A permutation with no fixed point (identity for n<2, swap for n==2)."""
    if n < 2:
        return np.arange(n)
    for _ in range(64):
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p
    p = np.roll(np.arange(n), 1)
    return p


def state_rng(state_key: str, seed: int, replicate: int = 0) -> np.random.Generator:
    """A generator determined ONLY by (state, seed, replicate).

    The permutation control previously drew from one shared stream in state order, so a --limit
    subsampled run drew different derangements than the same states in the full run and the two were
    not comparable.  Seeding per state fixes that: state i always gets the same R derangements.
    """
    h = hashlib.blake2b(f"{state_key}|{int(seed)}|{int(replicate)}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def permute_features(features: dict, rng: np.random.Generator) -> dict:
    """Binding control: the PTv3 evidence block is re-bound to the WRONG candidates, everything else
    (MTU3D feature, goal tokens, candidate geometry) is untouched.

    `permutation` is also handed to the scorer, so an adapter over a foreign feature pipeline (e.g.
    Task A's block matrix) can apply the identical derangement to its own PTv3 columns instead of
    silently ignoring the control.
    """
    out = dict(features)
    p = derange(len(features["candidate_index"]), rng)
    for key in ("ptv3", "has_evidence", "token_count"):
        out[key] = features[key][p]
    out["permutation"] = p
    return out


# --------------------------------------------------------------------------- #
# scorer loading (duck typed)
# --------------------------------------------------------------------------- #
STUB_KINDS = ("mtu3d_only", "ptv3_only", "concat", "permuted_control")


class LinearScorer:
    """Built-in fallback head: score = w . [selected blocks] + b, with an optional goal projection.

    Used when a checkpoint declares a built-in scorer_kind and carries a state_dict of plain arrays
    ({"w": [...], "b": float} or {"weight": [...], "bias": float}).  A real Task-A checkpoint will
    normally ship --scorer-module instead; this exists so the harness is runnable end to end today.
    """

    def __init__(self, kind: str, spec: dict, w=None, b=0.0, seed: int = 0):
        assert kind in STUB_KINDS, kind
        self.kind = kind
        self.spec = spec
        self.dim = self.block_dim(kind, spec)
        if w is None:
            g = np.random.default_rng(seed)
            w = g.normal(0.0, 1.0 / math.sqrt(self.dim), self.dim)
            self.random_weights = True
        else:
            w = np.asarray(w, dtype=np.float64).reshape(-1)
            self.random_weights = False
            assert w.size == self.dim, (w.size, self.dim)
        self.w = w
        self.b = float(b)

    @staticmethod
    def block_dim(kind: str, spec: dict) -> int:
        m = int(spec.get("mtu3d_dim", 768))
        p = ptv3_dim(spec.get("ptv3_pooling", "masked_mean"))
        return {"mtu3d_only": m, "ptv3_only": p, "concat": m + p, "permuted_control": m + p}[kind]

    def blocks(self, f: dict) -> np.ndarray:
        if self.kind == "mtu3d_only":
            return f["mtu3d"]
        if self.kind == "ptv3_only":
            return f["ptv3"]
        return np.concatenate([f["mtu3d"], f["ptv3"]], axis=1)

    def __call__(self, f: dict) -> np.ndarray:
        x = self.blocks(f).astype(np.float64)
        return (x @ self.w + self.b).astype(np.float64)


def scorer_from_spec(spec: dict) -> tuple[Any, dict]:
    """Single entry point shared by this offline harness and the ONLINE rerank arm.

    spec keys (all optional except one of checkpoint/module/allow_stub):
      checkpoint, checkpoint_sha256, module, module_sha256, kind, allow_stub, stub_seed,
      mtu3d_feature_source, ptv3_pooling
    The *_sha256 entries, when given, are enforced, so an online arm can pin exactly what it ran.
    """
    ns = argparse.Namespace(
        scorer=(Path(spec["checkpoint"]) if spec.get("checkpoint") else None),
        scorer_module=(Path(spec["module"]) if spec.get("module") else None),
        scorer_kind=spec.get("kind", "concat"),
        scorer_adapter=spec.get("adapter", "builtin"),
        scorer_device=spec.get("device", "cpu"),
        allow_stub_scorer=bool(spec.get("allow_stub", False)),
        stub_seed=int(spec.get("stub_seed", 20260919)),
        mtu3d_feature_source=spec.get("mtu3d_feature_source", "mv_seg_fts"),
        ptv3_pooling=spec.get("ptv3_pooling", "masked_mean"))
    fn, prov = load_scorer(ns)
    for key, field in (("checkpoint_sha256", "checkpoint_sha256"), ("module_sha256", "module_sha256")):
        if spec.get(key) is not None:
            assert prov.get(field) == spec[key], f"scorer {key} pin mismatch: {prov.get(field)} != {spec[key]}"
    prov["resolved_mtu3d_feature_source"] = ns.mtu3d_feature_source
    prov["resolved_ptv3_pooling"] = ns.ptv3_pooling
    prov["resolved_adapter"] = ns.scorer_adapter
    prov["needs_context"] = (ns.scorer_adapter == "taska_loader")
    return fn, prov


class TaskAScorer:
    """Adapter for a Task A `pcv_semantic_scorer*.pt` through scripts/pcv_scorer_loader_v1.py.

    Task A's scorer does not take this harness's feature dict; it takes the raw per-decision objects
    (batch, candidate-local memory, baseline logits, decision_index, mtu3d_query_features) and
    builds its own 6068-D block matrix.  This adapter is what makes the two deliverables actually
    couple: the SAME checkpoint that Exp 1 fit is scored here on official val GT, and the SAME
    callable is what the Exp 3 online arm loads.

    The binding control is applied to Task A's own PTv3 block columns (ptv3_pool / ptv3_sem /
    ptv3_geom), i.e. the derangement this harness draws is honoured rather than silently ignored --
    which is the whole point of the control.
    """

    PTV3_BLOCK_PREFIX = "ptv3"

    def __init__(self, checkpoint: Path, device: str = "cpu"):
        import torch
        sys.path.insert(0, str(RUNTIME / "staging/bare_frame_20260918/code"))
        from scripts import pcv_scorer_loader_v1 as loader        # noqa: E402
        from scripts import pcv_probes_v1 as probes               # noqa: E402
        self.torch = torch
        self.loader = loader
        self.scorer = loader.load_scorer(checkpoint, device)
        self.device = self.scorer["device"]
        spans, cursor = [], 0
        for name in self.scorer["blocks"]:
            width = int(probes.BLOCKS[name])
            if name.startswith(self.PTV3_BLOCK_PREFIX):
                spans.append((cursor, cursor + width))
            cursor += width
        self.ptv3_spans = spans
        self.ptv3_blocks = [b for b in self.scorer["blocks"] if b.startswith(self.PTV3_BLOCK_PREFIX)]
        self._key = None
        self._matrix = None

    def matrix(self, ctx: dict):
        if self._key != ctx["state_key"]:
            self._matrix = self.loader.candidate_features(
                self.scorer, ctx["batch"], ctx["local_memory"], ctx["baseline_ground_logits"],
                ctx["baseline_decision_logits"], ctx["decision_index"],
                ctx["mtu3d_query_features"]).detach()
            self._key = ctx["state_key"]
        return self._matrix

    def __call__(self, features: dict) -> np.ndarray:
        torch = self.torch
        ctx = features.get("context")
        assert ctx is not None, "the Task A adapter needs --scorer-adapter taska_loader context"
        ids = torch.as_tensor(np.asarray(features["candidate_index"], dtype=np.int64),
                              device=self.device)
        x = self.matrix(ctx).index_select(0, ids).clone()
        p = features.get("permutation")
        if p is not None and len(self.ptv3_spans):
            perm = torch.as_tensor(np.asarray(p, dtype=np.int64), device=self.device)
            source = x.index_select(0, perm)
            for lo, hi in self.ptv3_spans:
                x[:, lo:hi] = source[:, lo:hi]
        with torch.no_grad():
            z = (x - self.scorer["mean"]) / self.scorer["std"]
            return self.scorer["model"](z).squeeze(-1).float().cpu().numpy().astype(np.float64)


def make_query_feature_context(args):
    """Context builder for --scorer-adapter taska_loader.

    mtu3d_query_features (the per-candidate 768-D frozen stage-2 query state) is NOT in a v26 cache.
    The sidecar produced by pcv_query_feature_sidecar_v1.py holds it per cache sha256, produced by
    an adapter-free frozen forward that is asserted to reproduce the cached baseline ground AND
    decision logits BITWISE.
    """
    import torch
    assert args.query_feature_sidecar, "--scorer-adapter taska_loader needs --query-feature-sidecar"
    side = torch.load(args.query_feature_sidecar, map_location="cpu", weights_only=False)
    assert side.get("schema") == "nav3r-pcv-mtu3d-query-feature-sidecar/v1", side.get("schema")
    table = side["by_cache_sha256"]

    which = getattr(args, "g_reference", "baseline") or "baseline"

    def build(st, payload, ids, key):
        batch = dict(payload["batch"])
        if "ptv3_query_locs" not in batch:
            batch["ptv3_query_locs"] = payload["local_memory"]["query_locs"]
        # v26 caches keep the baseline logits at the top level; the richer G caches keep them
        # inside baseline/raw/deployed, and WHICH dict is read is part of the provenance.
        if "baseline_ground_logits" in payload:
            ground, decision = payload["baseline_ground_logits"], payload["baseline_decision_logits"]
        else:
            src = payload[which]
            ground = src["ground_logits"] if "ground_logits" in src else src["og3d_logits"]
            decision = src["decision_logits"]
        for missing in ("mtu3d_goal_tokens", "mtu3d_goal_valid", "query_scores"):
            if missing not in batch:
                batch[missing] = resolve(payload, missing)
        sha = st.get("cache_sha256") or sha256_file(st["cache"])
        q = table.get(sha)
        if q is None:
            for holder in ("baseline", "raw", "deployed"):
                d = payload.get(holder)
                if isinstance(d, dict) and "mtu3d_query_features" in d:
                    q = d["mtu3d_query_features"]
                    break
        assert q is not None, (
            f"no mtu3d_query_features for cache sha {sha[:12]} -- regenerate the sidecar over this "
            f"population with pcv_query_feature_sidecar_v1.py")
        return dict(state_key=key, batch=batch, local_memory=payload["local_memory"],
                    baseline_ground_logits=ground, baseline_decision_logits=decision,
                    decision_index=int(st["decision"]),
                    mtu3d_query_features=torch.as_tensor(q).float())

    return build


def load_scorer(args) -> tuple[Any, dict]:
    """Returns (callable, provenance).  Resolution order: --scorer-adapter taska_loader,
    --scorer-module, built-in from a checkpoint state_dict, built-in stub (--scorer-kind)."""
    if getattr(args, "scorer_adapter", "builtin") == "taska_loader":
        assert args.scorer, "--scorer-adapter taska_loader needs --scorer <pcv_semantic_scorer*.pt>"
        fn = TaskAScorer(args.scorer, getattr(args, "scorer_device", "cpu"))
        return fn, dict(source="taska_loader", checkpoint=str(args.scorer),
                        checkpoint_sha256=sha256_file(args.scorer),
                        scorer_kind=fn.scorer["meta"]["feature_set"],
                        blocks=list(fn.scorer["blocks"]),
                        ptv3_blocks_deranged_by_the_control=list(fn.ptv3_blocks),
                        input_width=int(fn.scorer["input_width"]),
                        taska_meta={k: v for k, v in fn.scorer["meta"].items()
                                    if k in ("feature_set", "config", "label_rule", "trained_on",
                                             "exploratory")},
                        feature_spec=dict(mtu3d_feature_source="mtu3d_query_features",
                                          ptv3_pooling="taska_blocks"))
    payload, ckpt_sha = None, None
    if args.scorer:
        import torch
        ckpt_sha = sha256_file(args.scorer)
        payload = torch.load(args.scorer, map_location="cpu", weights_only=False)
        assert isinstance(payload, dict), "a scorer checkpoint must be a dict"
    spec = dict(mtu3d_feature_source=args.mtu3d_feature_source, ptv3_pooling=args.ptv3_pooling,
                mtu3d_dim=768, goal_dim=768, ptv3_dim=ptv3_dim(args.ptv3_pooling))
    kind = args.scorer_kind
    if payload is not None:
        spec.update(payload.get("feature_spec") or {})
        kind = payload.get("scorer_kind", kind)
        if payload.get("schema") not in (None, SCORER_SCHEMA):
            print(f"[warn] scorer schema {payload.get('schema')!r} != {SCORER_SCHEMA!r}", file=sys.stderr)
        # a checkpoint's own feature spec wins; the harness must extract what the scorer was fit on
        args.mtu3d_feature_source = spec.get("mtu3d_feature_source", args.mtu3d_feature_source)
        args.ptv3_pooling = spec.get("ptv3_pooling", args.ptv3_pooling)
        spec["ptv3_dim"] = ptv3_dim(args.ptv3_pooling)
    prov = dict(checkpoint=str(args.scorer) if args.scorer else None, checkpoint_sha256=ckpt_sha,
                scorer_kind=kind, feature_spec=spec, module=str(args.scorer_module) if args.scorer_module else None)
    if args.scorer_module:
        mod, prov["module_sha256"] = load_module("pcv_scorer_module", Path(args.scorer_module))
        assert hasattr(mod, "build_scorer"), "--scorer-module must define build_scorer(payload, feature_spec)"
        fn = mod.build_scorer(payload, spec)
        prov["source"] = "scorer_module"
        return fn, prov
    state = (payload or {}).get("state_dict") or {}
    w = state.get("w", state.get("weight"))
    b = state.get("b", state.get("bias", 0.0))
    if w is not None:
        w = np.asarray(_np(w), dtype=np.float64).reshape(-1)
        b = float(_np(b).reshape(-1)[0]) if not isinstance(b, (int, float)) else float(b)
        prov["source"] = "builtin_linear_from_state_dict"
    else:
        assert args.allow_stub_scorer, (
            "no usable scorer: pass --scorer-module, a checkpoint with state_dict{w,b}, or "
            "--allow-stub-scorer to run the harness with RANDOM weights (numbers are meaningless)")
        prov["source"] = "builtin_linear_random_stub"
        prov["stub_seed"] = int(args.stub_seed)
        prov["numbers_meaningless"] = True
    fn = LinearScorer(kind, spec, w=w, b=b, seed=int(args.stub_seed))
    prov["random_weights"] = bool(fn.random_weights)
    prov["input_dim"] = fn.dim
    return fn, prov


# --------------------------------------------------------------------------- #
# readouts
# --------------------------------------------------------------------------- #
def log_softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    return x - m - math.log(float(np.exp(x - m).sum()))


def standardize(x: np.ndarray) -> np.ndarray:
    """Scorer scores are put on a unit-variance scale before mixing, so lambda means the same thing
    for any scorer.  Constant scores map to zeros (never NaN)."""
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-12 else np.zeros_like(x)


MIX_SCALES = ("standardized", "logprob")
SIGMA_FLOOR = 1e-12


def mix_sigma(bare: np.ndarray, scale: str = "standardized") -> tuple[float, bool]:
    """The multiplier that puts one unit of `lambda` on the bare Ground-logit scale.

    standardized: sigma = std(bare over the SCORED candidates), so lambda = 1 means "one bare
                  standard deviation of score movement" -- a genuine relative weight.
    logprob:      sigma = 1, the literal reading of "softmax-normalised MTU3D logits + lambda *
                  scorer"; with peaked bare logits (median top1-top2 gap 1.19 nats) a unit-variance
                  scorer then almost never flips the argmax.
    Returns (sigma, fallback_used); fallback_used is True when the bare logits are constant over
    the scored set and sigma would be 0, in which case 1.0 is used so the scorer can still act.
    """
    assert scale in MIX_SCALES, scale
    if scale != "standardized":
        return 1.0, False
    s = float(np.std(np.asarray(bare, dtype=np.float64)))
    return (s, False) if s > SIGMA_FLOOR else (1.0, True)


def mix_delta(bare: np.ndarray, scorer: np.ndarray, lam: float, scale: str = "standardized") -> np.ndarray:
    """*** THE single definition of the rerank delta, offline and online. ***

    The Exp 3 closed-loop arm (scripts/pcv_nav_arms_20260919/worker_entry.py, anchor 5) imports
    THIS function and adds its return value to the published bare Ground logits of the object
    candidates.  The offline harness adds the same vector to the same bare logits.  Both therefore
    realise exactly the lambda that `lambda` selected -- previously the online arm omitted sigma and
    ran at lambda/sigma, i.e. ~2.7x weaker than the value validated offline.
    """
    sigma, _ = mix_sigma(bare, scale)
    return float(lam) * sigma * standardize(scorer)


def mix_logits(bare: np.ndarray, scorer: np.ndarray, lam: float, scale: str = "standardized") -> np.ndarray:
    return np.asarray(bare, dtype=np.float64) + mix_delta(bare, scorer, lam, scale)


def readout_scores(bare: np.ndarray, scorer: np.ndarray, lambdas, scale: str = "standardized") -> dict:
    """mix@L = bare Ground logits + L * sigma * z(scorer), on the BARE logit scale.

    Keeping the mix on the bare scale has three consequences that matter:
      * mix@0 is bitwise bare, so lambda = 0 is a real member of the grid (it is always added);
      * the scale-dependent metrics (positive_nll / positive_mass / best_positive_margin) are
        comparable to bare's instead of being reported against a z-scored replacement scale;
      * the closed-loop arm can implement the identical rule by importing mix_delta.
    Whichever scale was used is recorded in results.json as mix_scale, beside bare_margin_*.
    """
    out = {"bare": np.asarray(bare, dtype=np.float64), "scorer": np.asarray(scorer, dtype=np.float64)}
    for lam in lambdas:
        out[f"mix@{lam:g}"] = mix_logits(bare, scorer, lam, scale)
    return out


def bare_margin(bare: np.ndarray) -> dict:
    """How peaked the bare Ground logits are: top1 - top2, in log-probability and in z units."""
    if bare.size < 2:
        return dict(logprob=None, standardized=None, sigma=None)
    lp = np.sort(log_softmax(bare))[::-1]
    z = np.sort(standardize(log_softmax(bare)))[::-1]
    return dict(logprob=float(lp[0] - lp[1]), standardized=float(z[0] - z[1]),
                sigma=float(np.std(np.asarray(bare, dtype=np.float64))))


# --------------------------------------------------------------------------- #
# temperature calibration of the SCALE-DEPENDENT metrics
# --------------------------------------------------------------------------- #
# positive_nll / positive_mass / best_positive_margin are log-sum-exps of the raw score vector, so
# they are functions of a readout's SCALE, not only of its ranking.  Different readouts sit on
# different scales (bare: raw logits, sigma ~ 2.7; a scorer: whatever it emits), so comparing their
# NLL directly reports a unit artifact as a finding.  One positive temperature per readout, FIT ON
# THE E2 SELECTION SCENES ONLY and applied unchanged to val, removes the artifact without touching
# any rank metric (dividing a score vector by T > 0 cannot reorder it).
SCALE_DEPENDENT_METRICS = ("positive_nll", "positive_mass", "best_positive_margin")
RANK_METRICS = ("top1", "mrr", "hit3", "hit5", "ndcg5", "average_precision", "pairwise_auc",
                "recall3", "recall5", "standardized_best_positive_margin")


def state_nll(scores: np.ndarray, pos_local, temperature: float = 1.0) -> float | None:
    """-log( sum_{positives} softmax(scores / T) ), the pinned evaluator's positive_nll."""
    if not len(pos_local):
        return None
    x = np.asarray(scores, dtype=np.float64) / float(temperature)
    m = float(np.max(x))
    all_lse = m + math.log(float(np.exp(x - m).sum()))
    p = x[list(pos_local)]
    pm = float(np.max(p))
    pos_lse = pm + math.log(float(np.exp(p - pm).sum()))
    return float(all_lse - pos_lse)


def fit_temperature(samples, *, grid=None) -> dict:
    """One scalar T > 0 per readout minimising the mean positive-set NLL over `samples`.

    samples: iterable of (scores [n], pos_local list).  States with no positive are skipped (their
    NLL is undefined, exactly as in the pinned metrics()).  Coarse log-grid then a local refine;
    the objective is smooth and one-dimensional, so this is exact enough to report.
    """
    rows = [(np.asarray(s, dtype=np.float64), list(p)) for s, p in samples if len(p)]
    if not rows:
        return dict(temperature=1.0, states=0, nll_at_1=None, nll=None, fitted=False)

    def mean_nll(t):
        vals = [state_nll(s, p, t) for s, p in rows]
        return float(np.mean(vals))

    # The grid must span the scales real readouts actually sit on: a bare Ground logit vector
    # (sigma ~ 2.7) and an arbitrary scorer output can be orders of magnitude apart, and a grid that
    # is too narrow silently returns its own edge.
    log_lo, log_hi, points = -9.0, 11.0, 401
    step = (log_hi - log_lo) / (points - 1)
    grid = list(grid) if grid is not None else [float(np.exp(v))
                                                for v in np.linspace(log_lo, log_hi, points)]
    best = min(grid, key=mean_nll)
    assert grid[0] < best < grid[-1] or len(grid) < 3, (
        f"the temperature fit hit the edge of its grid at T={best:g}; widen it")
    lo, hi = best * math.exp(-step), best * math.exp(step)
    for _ in range(40):                      # golden-section refine
        a = lo + 0.382 * (hi - lo)
        b = lo + 0.618 * (hi - lo)
        if mean_nll(a) <= mean_nll(b):
            hi = b
        else:
            lo = a
    t = 0.5 * (lo + hi)
    return dict(temperature=float(t), states=len(rows), nll_at_1=mean_nll(1.0), nll=mean_nll(t),
                fitted=True)


# --------------------------------------------------------------------------- #
# state loading
# --------------------------------------------------------------------------- #
def load_cache(path: Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def object_ids(batch) -> np.ndarray:
    """The GLOBAL candidate indices a semantic label file indexes: valid AND real object."""
    valid = _np(batch["query_pad_masks"])[0].astype(bool)
    real = _np(batch["real_obj_pad_masks"])[0].astype(bool)
    return np.flatnonzero(valid & real)


def read_e7_states(limit=None, verify_sha=True) -> list[dict]:
    rows = json.loads(E7_STATE_METRICS.read_text())
    if verify_sha:
        assert sha256_file(E7_STATE_METRICS) == E7_STATE_METRICS_SHA, "E7 state_metrics.json pin mismatch"
    out = []
    for r in rows[: limit or len(rows)]:
        assert r["cache_kind"] == "v26_point", r["cache_kind"]
        out.append(dict(population="e7", route=r["route"], identity=r["identity"], scene=r["scene"],
                        category=r["category"], decision=int(r["decision"]), slot=int(r["slot"]),
                        stage=r["stage"], observed=bool(r["observed"]), positive=bool(r["positive"]),
                        point_cache_available=bool(r["point_cache_available"]),
                        cache=Path(r["cache_path"]), cache_sha256=r["cache_sha256"],
                        label=Path(r["source_label"]), label_sha256=None,
                        bare_top1_reference=r.get("label_bare_top1"),
                        reference_values=r.get("values", {}).get("bare")))
    return out


def read_g_states(limit=None, verify_sha=True) -> list[dict]:
    rows = json.loads(G_MANIFEST.read_text())
    if verify_sha:
        assert sha256_file(G_MANIFEST) == G_MANIFEST_SHA, "G rows_manifest.json pin mismatch"
    out = []
    for r in rows[: limit or len(rows)]:
        out.append(dict(population="g", route=r["route"], identity=r["identity"], scene=r["scene"],
                        category=r["category"], decision=int(r["decision"]), slot=int(r["slot"]),
                        stage=r["stage"], observed=bool(r["observed"]), positive=bool(r["positive"]),
                        point_cache_available=True, cache=Path(r["cache"]), cache_sha256=r["cache_sha256"],
                        label=Path(r["label"]), label_sha256=r["label_sha256"],
                        bare_top1_reference=None, reference_values=r.get("values")))
    return out


def read_label(path: Path, ids: np.ndarray) -> tuple[list[int], dict]:
    x = json.loads(Path(path).read_text())
    listed = [int(c["index"]) for c in x["candidates"]]
    assert set(listed) == set(int(i) for i in ids), (
        f"label candidate index set != valid&object cache indices for {path.name}: "
        f"{len(listed)} vs {len(ids)}")
    pos = [int(i) for i in (x["positive_candidates"] if x.get("observed_target") else [])]
    assert set(pos) <= set(listed), f"positive_candidates escape the object candidates in {path.name}"
    return pos, x


def g_reference_logits(payload: dict, which: str, ids: np.ndarray) -> np.ndarray:
    d = payload[which]
    key = "ground_logits" if "ground_logits" in d else "og3d_logits"
    return _np(d[key])[0][ids].astype(np.float64)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def average_values(dicts: list[dict]) -> dict:
    """Mean of per-draw metric dicts.  A metric that is None (no positives / no negatives) is None
    for every draw of that state, so `None` in means `None` out."""
    out = {}
    for k in dicts[0]:
        vals = [d[k] for d in dicts if d[k] is not None]
        out[k] = float(np.mean(vals)) if len(vals) == len(dicts) else (None if not vals else float(np.mean(vals)))
    return out


def scored_metrics(scores: np.ndarray, local, pos_local, temperature: float) -> dict:
    """The pinned metrics(), with the readout's calibration temperature applied.

    Dividing by T > 0 cannot reorder a score vector, so every rank metric is untouched; only the
    log-sum-exp metrics (positive_nll / positive_mass / best_positive_margin) change, which is the
    entire point -- see SCALE_DEPENDENT_METRICS above.
    """
    x = np.asarray(scores, dtype=np.float64) / float(temperature)
    return e7().metrics(list(x), list(local), list(pos_local))


def temperature_for(temperatures, readout: str) -> float:
    if not temperatures:
        return 1.0
    if readout in temperatures:
        return float(temperatures[readout]["temperature"])
    base = readout.replace("_permuted@", "@").replace("scorer_permuted", "scorer")
    if base in temperatures:
        return float(temperatures[base]["temperature"])
    return 1.0


def state_readouts(bare, s_true, lambdas, scale):
    return readout_scores(bare, s_true, lambdas, scale)


def permuted_readouts(bare, s_perm, lambdas, scale):
    out = {"scorer_permuted": np.asarray(s_perm, dtype=np.float64)}
    for lam in lambdas:
        out[f"mix_permuted@{lam:g}"] = mix_logits(bare, s_perm, lam, scale)
    return out


def score_one_state(payload, ids, bare, positives, scorer, args, *, lambdas, scale, temperatures,
                    state_key: str, context=None):
    """All readouts of one state, with the permutation control averaged over R derangements."""
    features = build_features(payload, ids, mtu3d_source=args.mtu3d_feature_source,
                              pooling=args.ptv3_pooling, context=context)
    s_true = np.asarray(scorer(features), dtype=np.float64).reshape(-1)
    assert s_true.shape == ids.shape and np.isfinite(s_true).all(), "scorer returned a bad score vector"
    local = np.arange(len(ids))                      # metrics() indexes into the score vector
    pos_local = [int(np.flatnonzero(ids == p)[0]) for p in positives]
    scores = state_readouts(bare, s_true, lambdas, scale)
    values = {k: scored_metrics(v, local, pos_local, temperature_for(temperatures, k))
              for k, v in scores.items()}
    reps = max(1, int(getattr(args, "permutation_replicates", 1)))
    draws = collections.defaultdict(list)
    for r in range(reps):
        fp = permute_features(features, state_rng(state_key, args.permutation_seed, r))
        sp = np.asarray(scorer(fp), dtype=np.float64).reshape(-1)
        assert sp.shape == ids.shape and np.isfinite(sp).all(), "permuted scorer returned a bad vector"
        for k, v in permuted_readouts(bare, sp, lambdas, scale).items():
            draws[k].append(scored_metrics(v, local, pos_local, temperature_for(temperatures, k)))
    spread = {}
    for k, lst in draws.items():
        values[k] = average_values(lst)
        spread[k] = float(np.std([d["top1"] for d in lst])) if reps > 1 else 0.0
    return features, scores, values, spread, pos_local


def evaluate_states(states, scorer, args, *, lambdas, g_reference="baseline",
                    temperatures=None, context_builder=None) -> tuple[list[dict], list[dict]]:
    scale = getattr(args, "mix_scale", "standardized")
    rows, skipped = [], []
    for st in states:
        payload = load_cache(st["cache"])
        batch = payload["batch"]
        ids = object_ids(batch)
        if ids.size == 0:
            skipped.append(dict(identity=st["identity"], decision=st["decision"], reason="no object candidates"))
            continue
        positives, label = read_label(st["label"], ids)
        if st["population"] == "e7":
            bare = _np(payload["baseline_ground_logits"])[0][ids].astype(np.float64)
        else:
            bare = g_reference_logits(payload, g_reference, ids)
        key = f"{st['identity']}:{int(st['decision'])}"
        ctx = context_builder(st, payload, ids, key) if context_builder is not None else None
        features, scores, values, spread, _ = score_one_state(
            payload, ids, bare, positives, scorer, args, lambdas=lambdas, scale=scale,
            temperatures=temperatures, state_key=key, context=ctx)
        rows.append(dict(population=st["population"], route=st["route"], identity=st["identity"],
                         scene=st["scene"], category=st["category"], decision=st["decision"],
                         slot=st["slot"], stage=st["stage"], observed=st["observed"],
                         positive=bool(positives), positive_count=len(positives),
                         candidate_count=int(ids.size),
                         point_cache_available=st["point_cache_available"],
                         token_count_mean=float(features["token_count"].mean()),
                         zero_token_candidates=int((features["token_count"] == 0).sum()),
                         bare_margin=bare_margin(bare),
                         scorer_argmax_changed=bool(int(np.argmax(scores["scorer"])) != int(np.argmax(bare))),
                         values=values, permuted_top1_spread=spread,
                         cache_sha256=st["cache_sha256"],
                         bare_top1_reference=st["bare_top1_reference"]))
        del payload
    return rows, skipped


def panels(rows, readouts, *, replicates, seed):
    """The PINNED E7 panel, per readout x stage x population.

    This now calls evaluate_e7_replay.panel() rather than re-implementing the loop, so the
    Bonferroni-corrected alpha (0.05/3 for the exploratory family positive_nll / mrr /
    average_precision) and the full pinned metric list come from the same pinned code that produced
    the reference numbers.  The local re-implementation applied a nominal 0.05 to every metric.
    """
    out = {}
    for readout in readouts:
        for stage in STAGES:
            sel = [r for r in rows if stage == "all" or r["stage"] == stage]
            for pop in POPULATIONS:
                sub = e7().subset(sel, pop)
                if not sub:
                    continue
                out[f"{readout}/{stage}/{pop}"] = e7().panel(sub, readout, replicates=replicates,
                                                             seed=seed)
    return out


def contrast(rows, left: str, right: str, *, stage: str, population: str, metric: str,
             replicates: int, seed: int, alpha: float = 0.05) -> dict:
    """right - left on one cell, paired by scene, pinned compare().  Used for the readout-vs-readout
    claims (e.g. scorer vs scorer_permuted) that a bare-anchored panel cannot express."""
    sel = [r for r in rows if stage == "all" or r["stage"] == stage]
    sub = e7().subset(sel, population)
    if not sub:
        return dict(states=0, scenes=0, delta=None, ci=None)
    out = e7().compare([(r["scene"], r["values"][left][metric]) for r in sub],
                       [(r["scene"], r["values"][right][metric]) for r in sub],
                       replicates=replicates, seed=seed, alpha=alpha)
    out.pop("scene_scores", None)
    out.update(left=left, right=right, stage=stage, population=population, metric=metric,
               states=len(sub), scenes=len({r["scene"] for r in sub}))
    return out


PREREG_SCHEMA = "nav3r-pcv-exp2-preregistration/v1"


def load_preregistration(path: Path) -> tuple[dict, str]:
    """Read and VALIDATE the preregistration, and pin its sha256 into the result.

    The decisive run refuses to start without one.  Validation also asserts that the declared
    primary cell and the exploratory family are the ones the PINNED evaluator actually computes, so
    the preregistration cannot quietly name a cell the code does not correct for.
    """
    path = Path(path)
    sha = sha256_file(path)
    prereg = json.loads(path.read_text())
    assert prereg.get("schema") == PREREG_SCHEMA, f"preregistration schema {prereg.get('schema')!r}"
    assert prereg.get("created_before_any_val_evaluation") is True, \
        "the preregistration must assert it was written before any val evaluation"
    p = prereg["primary"]
    pin = e7().PRIMARY
    assert (p["stage"], p["population"], p["metric"]) == (pin["stage"], pin["population"], pin["metric"]), (
        f"preregistered primary cell {(p['stage'], p['population'], p['metric'])} is not the cell the "
        f"pinned evaluator's decision_rules() computes {(pin['stage'], pin['population'], pin['metric'])}")
    assert float(p["non_inferiority_margin"]) == float(pin["non_inferiority_margin"]), \
        "preregistered non-inferiority margin differs from the pinned evaluator's"
    assert tuple(prereg["exploratory_family"]) == tuple(e7().EXPLORATORY), \
        "preregistered exploratory family differs from the pinned evaluator's"
    assert int(prereg["bonferroni"]) == int(e7().BONFERRONI), "preregistered Bonferroni factor differs"
    for name, claim in prereg["claims"].items():
        for k in ("statement", "test", "left", "right", "metric", "minimum_delta_pp",
                  "requires_ci95_low_above_zero"):
            assert k in claim, f"claim {name} is missing {k}"
    return prereg, sha


def resolve_readout(name: str, selected_lambda) -> str:
    """'mix@selected' in a preregistration resolves to the lambda the SELECTION scenes chose."""
    if name == "mix@selected":
        assert selected_lambda is not None, "the preregistration names mix@selected but no --lambda-selection was given"
        return f"mix@{float(selected_lambda):g}"
    if name == "mix_permuted@selected":
        assert selected_lambda is not None
        return f"mix_permuted@{float(selected_lambda):g}"
    return name


def evaluate_claims(prereg, rows, *, selected_lambda, replicates, seed) -> dict:
    """Each preregistered claim, decided by its own preregistered threshold.  Never by eyeball."""
    out = {}
    alpha = 0.05 / int(prereg["bonferroni"])
    for name, claim in prereg["claims"].items():
        left = resolve_readout(claim["left"], selected_lambda)
        right = resolve_readout(claim["right"], selected_lambda)
        stage = claim.get("stage", prereg["primary"]["stage"])
        pop = claim.get("population", prereg["primary"]["population"])
        a = alpha if claim.get("bonferroni_family", False) else 0.05
        c = contrast(rows, left, right, stage=stage, population=pop, metric=claim["metric"],
                     replicates=replicates, seed=seed, alpha=a)
        delta_pp = None if c["delta"] is None else 100.0 * c["delta"]
        ci_pp = None if c.get("ci") is None else [100.0 * c["ci"][0], 100.0 * c["ci"][1]]
        supported = None
        if delta_pp is not None and ci_pp is not None:
            supported = bool(delta_pp >= float(claim["minimum_delta_pp"])
                             and (not claim["requires_ci95_low_above_zero"] or ci_pp[0] > 0.0))
        out[name] = dict(statement=claim["statement"], test=claim["test"], left=left, right=right,
                         metric=claim["metric"], stage=stage, population=pop,
                         threshold_pp=float(claim["minimum_delta_pp"]),
                         requires_ci95_low_above_zero=bool(claim["requires_ci95_low_above_zero"]),
                         alpha=a, delta_pp=delta_pp, ci95_pp=ci_pp, states=c["states"],
                         scenes=c["scenes"], supported=supported)
    return out


def crosscheck_bare(rows) -> dict:
    """The bare readout recomputed here must reproduce the E7 package's own per-state bare metrics."""
    checked = mismatched = 0
    for r in rows:
        ref = r.get("bare_top1_reference")
        if ref is None:
            continue
        checked += 1
        if int(r["values"]["bare"]["top1"]) != int(ref):
            mismatched += 1
    # agree is None, not False, when there is nothing to check: the G registry rows carry no
    # published per-state bare Top-1, and "agree: false, states_checked: 0" reads like a failure.
    return dict(states_checked=checked, mismatched=mismatched,
                agree=(None if not checked else not mismatched),
                note=("no published per-state bare Top-1 exists for this population"
                      if not checked else "vs the E7 package's own label_bare_top1"))


# --------------------------------------------------------------------------- #
# lambda selection on the E2 SELECTION scenes (train split, geometric proxy GT)
# --------------------------------------------------------------------------- #
def load_goal_index() -> dict:
    """identity_sha256 -> list of official goal-instance world centers [x,y,z] for that episode."""
    import gzip
    sel = json.loads(E2_SELECTION_USED.read_text())["episodes"]
    by_content: dict[str, Any] = {}
    out = {}
    for identity, e in (sel.items() if isinstance(sel, dict) else ((x["identity_sha256"], x) for x in sel)):
        cpath = e["content_path"]
        if cpath not in by_content:
            with gzip.open(cpath, "rt") as f:
                by_content[cpath] = json.load(f)
        content = by_content[cpath]
        ep = content["episodes"][int(e["episode_index"])]
        assert str(ep["object_category"]) == str(e["object_category"])
        key = f"{Path(ep['scene_id']).name}_{ep['object_category']}"
        goals = content["goals_by_category"][key]
        out[identity] = np.asarray([g["position"] for g in goals], dtype=np.float64)
    return out


def proxy_positives(batch, ids: np.ndarray, goals: np.ndarray, *, center_m=PROXY_CENTER_M,
                    pad_m=PROXY_BOX_PAD_M) -> list[int]:
    """Geometric semantic proxy for HM3D TRAIN scenes, where no semantic assets exist.

    query_locs is [x, z, y] (MTU3D) so habitat world = query_locs[..., [0,2,1]]; box sizes
    (channels 3:6) are NOT reordered anywhere in the codebase, so the per-axis meaning of the half
    extents is an assumption -- the +0.5 m pad dominates typical sizes, which is why it is used.
    """
    q = _np(batch["query_locs"])[0][ids].astype(np.float64)
    centers = q[:, [0, 2, 1]]
    half = np.abs(q[:, 3:6]) / 2.0 + pad_m
    if goals.size == 0:
        return []
    d = np.linalg.norm(centers[:, None, :] - goals[None, :, :], axis=2)
    near = (d <= center_m).any(axis=1)
    delta = np.abs(goals[None, :, :] - centers[:, None, :])
    inside = (delta <= half[:, None, :]).all(axis=2).any(axis=1)
    return [int(ids[i]) for i in np.flatnonzero(near | inside)]


def parse_lambda_grid(text: str) -> list[float]:
    """The grid ALWAYS contains 0.0.

    Without it the selection ranged over mix readouts only, so it could not express "do not mix":
    it had to hand some positive lambda to val even when bare was the better choice.  mix@0 is
    bitwise bare (readout_scores keeps the mix on the bare logit scale), so 0.0 is a real member of
    the grid and "declined to mix" is a reachable outcome.
    """
    vals = [float(x) for x in str(text).split(",") if str(x).strip() != ""]
    if not any(abs(v) < 1e-12 for v in vals):
        vals = [0.0] + vals
    seen, out = set(), []
    for v in vals:
        k = f"{v:g}"
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def select_lambda(args, scorer, prov, *, context_builder=None) -> dict:
    split = json.loads(S2_SPLIT.read_text())
    assert sha256_file(S2_SPLIT) == S2_SPLIT_SHA, "S2 split pin mismatch"
    scenes = set(split["selection_scenes"])
    assert sha256_file(E2_LABELS) == E2_LABELS_SHA, "E2 teacher label pin mismatch"
    assert sha256_file(E2_SELECTION_USED) == E2_SELECTION_USED_SHA, "E2 selection_used pin mismatch"
    goal_index = load_goal_index()
    lambdas = parse_lambda_grid(args.lambda_grid)
    scale = args.mix_scale
    with E2_LABELS.open() as f:
        label_rows = [json.loads(line) for line in f if line.strip()]
    label_rows = [r for r in label_rows if r["scene_id"] in scenes]
    if args.limit:
        rng2 = np.random.default_rng(int(args.subsample_seed))
        idx = rng2.permutation(len(label_rows))[: int(args.limit)]
        label_rows = [label_rows[i] for i in sorted(idx)]

    # -------- pass 1: raw score vectors (no temperature yet) ------------------
    staged = []
    for r in label_rows:
        payload = load_cache(Path(r["training_cache_path"]))
        batch = payload["batch"]
        ids = object_ids(batch)
        if ids.size == 0:
            continue
        goals = goal_index.get(r["episode_identity_sha256"])
        if goals is None:
            continue
        positives = proxy_positives(batch, ids, goals, center_m=args.proxy_center_m,
                                    pad_m=args.proxy_box_pad_m)
        key = f"{r['episode_identity_sha256']}:{int(r['decision_index'])}"
        ctx = (context_builder(dict(identity=r["episode_identity_sha256"], population="e2",
                                    decision=int(r["decision_index"]), scene=r["scene_id"],
                                    cache=Path(r["training_cache_path"])), payload, ids, key)
               if context_builder is not None else None)
        features = build_features(payload, ids, mtu3d_source=args.mtu3d_feature_source,
                                  pooling=args.ptv3_pooling, context=ctx)
        bare = _np(payload["baseline_ground_logits"])[0][ids].astype(np.float64)
        s = np.asarray(scorer(features), dtype=np.float64).reshape(-1)
        reps = max(1, int(getattr(args, "permutation_replicates", 1)))
        sps = []
        for rep in range(reps):
            fp = permute_features(features, state_rng(key, args.permutation_seed, rep))
            sps.append(np.asarray(scorer(fp), dtype=np.float64).reshape(-1))
        pos_local = [int(np.flatnonzero(ids == p)[0]) for p in positives]
        staged.append(dict(scene=r["scene_id"], identity=r["episode_identity_sha256"],
                           decision=int(r["decision_index"]), positive=bool(positives),
                           positive_count=len(positives), candidate_count=int(ids.size),
                           bare=bare, scorer=s, permuted=sps, pos_local=pos_local,
                           local=np.arange(len(ids))))
        del payload

    # -------- temperature per readout, fit HERE (train) and applied to val ----
    def readout_vectors(row) -> dict:
        out = dict(state_readouts(row["bare"], row["scorer"], lambdas, scale))
        out.update(permuted_readouts(row["bare"], row["permuted"][0], lambdas, scale))
        return out

    readout_names = (["bare", "scorer", "scorer_permuted"]
                     + [f"mix@{l:g}" for l in lambdas] + [f"mix_permuted@{l:g}" for l in lambdas])
    temperatures = {}
    if args.fit_temperature:
        for name in readout_names:
            temperatures[name] = fit_temperature(
                (readout_vectors(row)[name], row["pos_local"]) for row in staged)

    # -------- pass 2: metrics with the fitted temperatures --------------------
    rows = []
    for row in staged:
        vectors = state_readouts(row["bare"], row["scorer"], lambdas, scale)
        values = {k: scored_metrics(v, row["local"], row["pos_local"], temperature_for(temperatures, k))
                  for k, v in vectors.items()}
        draws = collections.defaultdict(list)
        for sp in row["permuted"]:
            for k, v in permuted_readouts(row["bare"], sp, lambdas, scale).items():
                draws[k].append(scored_metrics(v, row["local"], row["pos_local"],
                                               temperature_for(temperatures, k)))
        for k, lst in draws.items():
            values[k] = average_values(lst)
        rows.append(dict(scene=row["scene"], identity=row["identity"], decision=row["decision"],
                         positive=row["positive"], positive_count=row["positive_count"],
                         candidate_count=row["candidate_count"], values=values))

    usable = [r for r in rows if r["positive"]]
    by_readout = {}
    for k in readout_names:
        per_scene = collections.defaultdict(list)
        for r in usable:
            per_scene[r["scene"]].append(r["values"][k]["top1"])
        by_readout[k] = dict(
            scene_macro_top1=e7().avg([float(np.mean(v)) for v in per_scene.values()]),
            micro_top1=e7().avg([r["values"][k]["top1"] for r in usable]),
            scene_macro_mrr=e7().avg([float(np.mean([r["values"][k]["mrr"] for r in usable if r["scene"] == s]))
                                      for s in per_scene]),
            scenes=len(per_scene), states=len(usable))
        if k != "bare":
            by_readout[k]["vs_bare"] = e7().compare(
                [(r["scene"], r["values"]["bare"]["top1"]) for r in usable],
                [(r["scene"], r["values"][k]["top1"]) for r in usable],
                replicates=int(args.bootstrap_replicates), seed=int(args.bootstrap_seed))

    # -------- the selection rule (preregistered, and able to decline) ---------
    margin = float(args.lambda_margin)
    strict = (args.lambda_ci_rule == "gt_zero")
    eligible = []
    for lam in lambdas:
        if abs(lam) < 1e-12:
            continue
        c = by_readout[f"mix@{lam:g}"]["vs_bare"]
        # ci_rule ge_zero (default): the paired scene bootstrap must not indicate HARM.  With ~20
        # scenes and a 0/1 per-state Top-1 the 2.5 % quantile of a difference that is >= 0 on every
        # scene is frequently exactly 0.0, so a strict "> 0" gate declines to mix for a discreteness
        # reason rather than a scientific one.  The scientific gate is the point-estimate margin;
        # the CI gate is there to stop a harmful lambda.  "> 0" remains available and is what the
        # VAL claims use (they follow the pinned E7 rule).
        ok = (c["delta"] is not None and c["delta"] >= margin and c["ci"] is not None
              and (c["ci"][0] > 0.0 if strict else c["ci"][0] >= 0.0))
        eligible.append((lam, c, ok))
    winners = [(lam, c) for lam, c, ok in eligible if ok]
    if winners:
        best = max(winners, key=lambda t: by_readout[f"mix@{t[0]:g}"]["scene_macro_top1"])[0]
        declined = False
    else:
        best, declined = 0.0, True
    return dict(schema="nav3r-pcv-lambda-selection/v2", selected_lambda=float(best),
                declined_to_mix=bool(declined),
                mix_scale=scale,
                selection_rule=dict(
                    statistic="scene-macro Top-1 over E2 SELECTION scenes, states with >=1 proxy positive",
                    requirement=f"a non-zero lambda is handed to val only if its paired scene-bootstrap "
                                f"delta vs BARE is >= {margin:g} AND its 95% CI low is "
                                f"{'> 0' if strict else '>= 0'}; otherwise selected_lambda = 0.0 "
                                f"(mix@0 is bitwise bare)",
                    ci_rule=args.lambda_ci_rule,
                    margin=margin, bootstrap_replicates=int(args.bootstrap_replicates),
                    bootstrap_seed=int(args.bootstrap_seed),
                    candidates=[dict(lam=lam, delta=c["delta"], ci=c["ci"], eligible=bool(ok))
                                for lam, c, ok in eligible]),
                criterion="scene-macro Top-1 over E2 SELECTION scenes, states with >=1 proxy positive",
                lambda_grid=lambdas, readouts=by_readout, scorer=prov,
                temperatures=temperatures,
                permutation=dict(replicates=int(getattr(args, "permutation_replicates", 1)),
                                 seed=int(args.permutation_seed),
                                 rule="per-state derangement, seeded from blake2b(identity:decision|seed|replicate)"),
                scale_dependent_metrics=list(SCALE_DEPENDENT_METRICS),
                population=dict(split="train", scenes=sorted(scenes), scene_count=len(scenes),
                                rows_considered=len(rows), rows_with_positive=len(usable),
                                subsampled_to=int(args.limit) if args.limit else None),
                proxy_label=dict(rule=PROXY_RULE.format(center=args.proxy_center_m, pad=args.proxy_box_pad_m),
                                 center_m=args.proxy_center_m, box_pad_m=args.proxy_box_pad_m,
                                 warning="geometric proxy: HM3D train scenes have NO semantic assets; "
                                         "false positives are real, especially for chair"),
                pins=dict(teacher_labels=E2_LABELS_SHA, selection_used=E2_SELECTION_USED_SHA,
                          scene_split=S2_SPLIT_SHA))


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def table(result) -> str:
    lines = []
    if result.get("not_bare_frame"):
        lines.append("> **NOT BARE FRAME / EXPLORATORY** - " + result["not_bare_frame_reason"] + "\n")
    if result["scorer"].get("numbers_meaningless"):
        lines.append("> **NUMBERS MEANINGLESS** - random-weight stub scorer "
                     "(harness plumbing test only, no scorer was fit).\n")
    if not result.get("calibration", {}).get("applied"):
        lines.append("> **UNCALIBRATED** - no temperature was supplied, so "
                     + ", ".join(SCALE_DEPENDENT_METRICS) +
                     " are scale artifacts across readouts and must NOT be read as rank evidence.\n")
    pre = result.get("preregistration")
    if pre:
        lines.append(f"\nPreregistration `{Path(pre['path']).name}` sha256 `{pre['sha256'][:16]}...`; "
                     f"primary cell = **{pre['primary']['resolved_readout']} / "
                     f"{pre['primary']['stage']} / {pre['primary']['population']} / "
                     f"{pre['primary']['metric']}**; Bonferroni {pre['bonferroni']} over "
                     f"{', '.join(pre['exploratory_family'])}.\n")
    if result.get("claims"):
        lines.append("\n### Preregistered claims\n")
        lines.append("| claim | test | delta (pp) | 95% CI (pp) | threshold | supported |")
        lines.append("|---|---|---:|---:|---:|:--:|")
        for name, c in result["claims"].items():
            ci = "-" if c["ci95_pp"] is None else "[%+.2f, %+.2f]" % (c["ci95_pp"][0], c["ci95_pp"][1])
            d = "-" if c["delta_pp"] is None else "%+.2f" % c["delta_pp"]
            sup = {True: "YES", False: "no", None: "-"}[c["supported"]]
            lines.append(f"| {name} | {c['right']} - {c['left']} ({c['metric']}, {c['population']}) "
                         f"| {d} | {ci} | {c['threshold_pp']:.1f} pp | **{sup}** |")
    for pop in POPULATIONS:
        key_any = f"bare/all/{pop}"
        if key_any not in result["panels"]:
            continue
        p0 = result["panels"][key_any]
        lines.append(f"\n### {result['population']} | population={pop} "
                     f"({p0['states']} states / {p0['scenes']} scenes)\n")
        lines.append("| readout | OSG-Acc (Top-1) | d vs bare (pp) | 95% scene CI (pp) | MRR | AP | "
                     "NLL | rescue | harm |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for readout in result["readouts"]:
            k = f"{readout}/all/{pop}"
            p = result["panels"].get(k)
            if p is None:
                continue
            m = p["metrics"]
            t = m["top1"]

            def num(v, pc=False, nd=3):
                if v is None:
                    return "-"
                return f"{100 * v:.2f}" if pc else f"{v:.{nd}f}"

            ci = t["ci"]
            delta = "-" if t["delta"] is None else "%+.2f" % (100 * t["delta"])
            ci_txt = "-" if ci is None else "[%+.2f, %+.2f]" % (100 * ci[0], 100 * ci[1])
            lines.append(
                f"| {readout} | {num(t['readout'], True)} | {delta} | {ci_txt} | "
                f"{num(m['mrr']['readout'])} | {num(m['average_precision']['readout'])} | "
                f"{num(m['positive_nll']['readout'])} | {p['rescue']} | {p['harm']} |")
    lines.append("\n\\* NLL (and positive_mass / best_positive_margin) are SCALE-dependent: "
                 + ("one temperature per readout, fit on the E2 selection scenes and applied "
                    "unchanged here." if result.get("calibration", {}).get("applied")
                    else "UNCALIBRATED in this run - a pure rescaling of a readout changes them "
                         "without changing any ranking."))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# self tests
# --------------------------------------------------------------------------- #
def selftest() -> None:
    e7().metric_tests()
    e7().aggregation_tests()
    # derangement
    g = np.random.default_rng(0)
    for n in (1, 2, 3, 5, 17, 64):
        p = derange(n, g)
        assert sorted(p.tolist()) == list(range(n))
        if n >= 2:
            assert not (p == np.arange(n)).any(), n
    # pooling: zero-token candidate -> exact zeros, never NaN; masked mean is a true mean
    class T:
        pass
    import torch
    feats = torch.zeros(1, 3, 4, 8)
    feats[0, 0, :2] = 1.0
    feats[0, 1, :4] = 2.0
    mask = torch.zeros(1, 3, 4, dtype=torch.bool)
    mask[0, 0, :2] = True
    mask[0, 1, :4] = True          # candidate 2 has no tokens at all
    shell = torch.full((1, 3, 4), -1, dtype=torch.int8)
    shell[0, 0, :2] = 0
    local = {"local_backbone_features": feats, "local_point_mask": mask, "local_shell_index": shell}
    out = pool_ptv3(local, np.array([0, 1, 2]), "masked_mean")
    assert out.shape == (3, 8) and np.allclose(out[0], 1.0) and np.allclose(out[1], 2.0)
    assert np.allclose(out[2], 0.0) and np.isfinite(out).all()
    out2 = pool_ptv3(local, np.array([0, 1, 2]), "masked_mean_max")
    assert out2.shape == (3, 16) and np.allclose(out2[2], 0.0) and np.isfinite(out2).all()
    out3 = pool_ptv3(local, np.array([0, 1, 2]), "masked_mean_shells")
    assert out3.shape == (3, 32) and np.allclose(out3[2], 0.0)
    # standardize / mixing
    assert np.allclose(standardize(np.array([2.0, 2.0, 2.0])), 0.0)
    b = np.array([0.0, 1.0, 2.0])
    s = np.array([5.0, 0.0, -5.0])
    # mix@0 must be BITWISE bare on both scales -- this is what makes lambda = 0 a real grid member
    for scale in MIX_SCALES:
        assert np.array_equal(readout_scores(b, s, [0.0], scale)["mix@0"], b.astype(np.float64)), scale
    zz = readout_scores(b, s, [0.0, 2.0], "standardized")
    assert int(np.argmax(zz["bare"])) == 2, "bare prefers candidate 2"
    assert int(np.argmax(zz["mix@2"])) == 0, "a strong disagreeing scorer must flip the mix"
    # sigma: one unit of lambda is one bare standard deviation under `standardized`, 1.0 under
    # `logprob`.  The online arm previously omitted sigma, so it ran at lambda/sigma.
    sig, fb = mix_sigma(b, "standardized")
    assert abs(sig - float(np.std(b))) < 1e-12 and not fb
    assert mix_sigma(b, "logprob") == (1.0, False)
    assert mix_sigma(np.array([3.0, 3.0, 3.0]), "standardized") == (1.0, True), "constant bare -> fallback"
    assert np.allclose(mix_delta(b, s, 1.0, "standardized"), sig * standardize(s))
    assert np.allclose(mix_delta(b, s, 1.0, "logprob"), standardize(s))
    assert np.allclose(mix_logits(b, s, 0.5, "standardized"), b + 0.5 * sig * standardize(s))
    # the delta the ONLINE arm adds is exactly mix_logits - bare, for every lambda and scale
    for scale in MIX_SCALES:
        for lam in (0.0, 0.25, 1.0, 3.0):
            assert np.allclose(readout_scores(b, s, [lam], scale)[f"mix@{lam:g}"] - b,
                               mix_delta(b, s, lam, scale)), (scale, lam)
    # parse_lambda_grid always contains 0.0, de-duplicated, order preserved
    assert parse_lambda_grid("0.5,1,2")[0] == 0.0
    assert parse_lambda_grid("0,0.5,0.5") == [0.0, 0.5]
    # A peaked bare distribution swamps a unit-variance scorer on the logprob scale: that is why
    # mix_scale exists and why bare_margin/sigma is reported beside every mix.
    peaked = np.array([0.0, 0.0, 40.0])
    assert int(np.argmax(readout_scores(peaked, s, [2.0], "logprob")["mix@2"])) == 2
    assert int(np.argmax(readout_scores(peaked, s, [2.0], "standardized")["mix@2"])) == 0
    m = bare_margin(np.array([0.0, 1.0, 5.0]))
    assert m["logprob"] > 0 and m["standardized"] > 0 and m["sigma"] > 0
    assert bare_margin(np.array([1.0]))["logprob"] is None
    # ---- scale dependence of positive_nll, and what the temperature fixes ----
    rng0 = np.random.default_rng(11)
    samples = []
    for _ in range(40):
        n = int(rng0.integers(4, 16))
        sc = rng0.normal(0.0, 2.5, n)
        pos = [int(rng0.integers(0, n))]
        samples.append((sc, pos))
    raw = float(np.mean([state_nll(sc, p, 1.0) for sc, p in samples]))
    scaled = float(np.mean([state_nll(100.0 * sc, p, 1.0) for sc, p in samples]))
    assert scaled > raw + 1.0, "positive_nll must be scale dependent for this test to mean anything"
    t1 = fit_temperature(samples)
    t2 = fit_temperature([(100.0 * sc, p) for sc, p in samples])
    assert abs(t2["temperature"] / t1["temperature"] - 100.0) < 0.05 * 100.0, (t1, t2)
    assert abs(t1["nll"] - t2["nll"]) < 1e-6, "a pure rescaling must leave the CALIBRATED NLL fixed"
    # and the rank metrics are untouched by any positive temperature
    sc, pos = samples[0]
    ids0 = list(range(len(sc)))
    m1 = scored_metrics(sc, ids0, pos, 1.0)
    m2 = scored_metrics(sc, ids0, pos, 7.3)
    for k in RANK_METRICS:
        if m1.get(k) is None:
            continue
        assert abs(m1[k] - m2[k]) < 1e-9, k
    assert abs(m1["positive_nll"] - m2["positive_nll"]) > 1e-6, "NLL must move with the temperature"
    assert fit_temperature([])["fitted"] is False
    # ---- deterministic, per-state permutation seeding ----
    p1 = derange(9, state_rng("abc:3", 7, 0))
    p2 = derange(9, state_rng("abc:3", 7, 0))
    p3 = derange(9, state_rng("abc:3", 7, 1))
    p4 = derange(9, state_rng("zzz:3", 7, 0))
    assert np.array_equal(p1, p2), "same (state, seed, replicate) must give the same derangement"
    assert not np.array_equal(p1, p3) and not np.array_equal(p1, p4)
    # ---- averaging per-draw metric dicts ----
    assert average_values([{"a": 1.0, "b": None}, {"a": 3.0, "b": None}]) == {"a": 2.0, "b": None}
    # the permuted control must move a ptv3-reading scorer and NOT move an mtu3d-only scorer
    rng = np.random.default_rng(7)
    f = dict(mtu3d=rng.normal(size=(9, 768)), ptv3=rng.normal(size=(9, 1088)),
             goal=rng.normal(size=(3, 768)), goal_valid=np.ones(3, bool),
             geom=rng.normal(size=(9, 6)), has_evidence=np.ones(9, bool),
             token_count=np.full(9, 7), candidate_index=np.arange(9))
    spec = dict(mtu3d_dim=768, ptv3_pooling="masked_mean")
    only_m = LinearScorer("mtu3d_only", spec, seed=1)
    only_p = LinearScorer("ptv3_only", spec, seed=1)
    fp = permute_features(f, np.random.default_rng(3))
    assert np.allclose(only_m(f), only_m(fp)), "mtu3d-only scorer must be invariant to the PTv3 derangement"
    assert not np.allclose(only_p(f), only_p(fp)), "ptv3-only scorer must move under the derangement"
    assert LinearScorer.block_dim("concat", spec) == 768 + 1088
    assert LinearScorer.block_dim("permuted_control", spec) == 768 + 1088
    assert ptv3_dim("masked_mean_max") == 2176 and ptv3_dim("masked_mean_shells") == 4352
    # proxy label rule
    import torch as _t
    batch = {"query_locs": _t.tensor([[[0., 0., 0., .2, .2, .2],
                                       [10., 0., 0., .2, .2, .2],
                                       [0., 0., 3., 12., 12., 12.]]])}
    goals = np.array([[0.0, 0.0, 0.5]])          # habitat [x,y,z]; cand0 world = (0,0,0)
    pos = proxy_positives(batch, np.array([0, 1, 2]), goals)
    assert 0 in pos and 1 not in pos, pos       # cand0 within 1.0 m; cand1 is 10 m away
    assert 2 in pos, pos                         # cand2's huge padded box contains the goal
    assert proxy_positives(batch, np.array([0, 1, 2]), np.zeros((0, 3))) == []
    # object_ids convention
    b2 = {"query_pad_masks": _t.tensor([[True, True, True, False]]),
          "real_obj_pad_masks": _t.tensor([[True, True, False, True]])}
    assert object_ids(b2).tolist() == [0, 1]
    # resolve(): v26 keeps the goal tokens in the batch, G only inside baseline/raw/deployed
    assert resolve({"batch": {"mtu3d_goal_tokens": 1}}, "mtu3d_goal_tokens", "goal_tokens") == 1
    assert resolve({"batch": {}, "baseline": {"mtu3d_goal_tokens": 2}}, "mtu3d_goal_tokens") == 2
    assert resolve({"batch": {}, "local_memory": {"goal_tokens": 3}}, "mtu3d_goal_tokens", "goal_tokens") == 3
    try:
        resolve({"batch": {}}, "nope")
        raise SystemExit("resolve must raise on a missing key")
    except KeyError:
        pass
    # ---- the pinned panel / decision_rules are the ones we call ----
    for name in ("panel", "decision_rules", "PRIMARY", "EXPLORATORY", "BONFERRONI"):
        assert hasattr(e7(), name), f"the pinned evaluator has no {name}"
    assert e7().BONFERRONI == len(e7().EXPLORATORY) == 3
    fake = []
    for scene in "ABCDEFGH":
        for j in range(3):
            v = dict(bare=dict.fromkeys(e7().METRICS, 0.0), good=dict.fromkeys(e7().METRICS, 1.0))
            for d in v.values():
                d["pairwise_auc"] = 0.5
            fake.append(dict(scene=scene, stage="all", observed=True, positive=True,
                             point_cache_available=True, values=v))
    pan = panels(fake, ["bare", "good"], replicates=200, seed=1)
    assert "good/all/observed_target" in pan and pan["good/all/observed_target"]["scenes"] == 8
    assert pan["good/all/observed_target"]["metrics"]["positive_nll"]["ci_level"] == 1 - 0.05 / 3, \
        "the exploratory family must carry the Bonferroni-corrected alpha from the pinned panel()"
    assert pan["good/all/observed_target"]["metrics"]["top1"]["ci_level"] == 0.95
    rules = e7().decision_rules(pan, ["bare", "good"])
    assert rules["good"]["primary"]["gain_claim_supported"] is True
    c = contrast(fake, "bare", "good", stage="all", population="observed_target", metric="top1",
                 replicates=200, seed=1)
    assert abs(c["delta"] - 1.0) < 1e-12 and c["scenes"] == 8
    assert resolve_readout("mix@selected", 0.25) == "mix@0.25"
    assert resolve_readout("bare", None) == "bare"
    print("selftest OK: metrics+aggregation+panel+decision_rules (pinned E7), derangement, "
          "pooling, mix_delta (offline == online), lambda grid, temperature calibration, "
          "per-state permutation seeding, proxy label, index convention")


# --------------------------------------------------------------------------- #
def add_common(p):
    p.add_argument("--scorer", type=Path, default=None, help="scorer checkpoint (.pt)")
    p.add_argument("--scorer-module", type=Path, default=None,
                   help=".py exposing build_scorer(payload, feature_spec) -> callable")
    p.add_argument("--scorer-kind", choices=STUB_KINDS, default="concat")
    p.add_argument("--allow-stub-scorer", action="store_true",
                   help="run with RANDOM weights; every output is stamped numbers_meaningless")
    p.add_argument("--stub-seed", type=int, default=20260919)
    p.add_argument("--mtu3d-feature-source", choices=MTU3D_SOURCES, default="mv_seg_fts")
    p.add_argument("--ptv3-pooling", choices=POOLINGS, default="masked_mean")
    p.add_argument("--lambda-grid", default="0,0.25,0.5,1,2",
                   help="0.0 is always added: mix@0 is bitwise bare, so 'do not mix' is a "
                        "reachable outcome of the selection")
    p.add_argument("--mix-scale", choices=MIX_SCALES, default="standardized",
                   help="standardized (default): mix = bare + lambda * sigma * z(scorer) with "
                        "sigma = std of the bare Ground logits over the scored candidates, so "
                        "lambda is a true relative weight AND the ONLINE rerank arm realises the "
                        "same lambda (it imports mix_delta). logprob: sigma = 1, the literal "
                        "reading; with peaked bare logits the grid is then nearly inert.")
    p.add_argument("--permutation-seed", type=int, default=20260919)
    p.add_argument("--permutation-replicates", type=int, default=20,
                   help="independent derangements per state; the permuted readout is the mean over "
                        "them, which is what makes the control tighter than the effect it bounds")
    p.add_argument("--fit-temperature", dest="fit_temperature", action="store_true", default=True)
    p.add_argument("--no-fit-temperature", dest="fit_temperature", action="store_false",
                   help="report positive_nll / positive_mass / best_positive_margin UNCALIBRATED; "
                        "they are then scale artifacts and must not be read as rank evidence")
    p.add_argument("--scorer-adapter", choices=("builtin", "taska_loader"), default="builtin",
                   help="taska_loader: drive a Task A pcv_semantic_scorer*.pt through "
                        "scripts/pcv_scorer_loader_v1.py (needs mtu3d_query_features; see "
                        "--query-feature-sidecar)")
    p.add_argument("--scorer-device", default="cpu")
    p.add_argument("--query-feature-sidecar", type=Path, default=None,
                   help="sidecar .pt of mtu3d_query_features keyed by cache sha256, from "
                        "pcv_query_feature_sidecar_v1.py; required by --scorer-adapter taska_loader")
    p.add_argument("--bootstrap-replicates", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20260919)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--subsample-seed", type=int, default=20260919)
    p.add_argument("--out", type=Path, required=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("selftest")
    pl = sub.add_parser("lambda", help="pick the mixing weight on the E2 SELECTION scenes")
    add_common(pl)
    pl.add_argument("--proxy-center-m", type=float, default=PROXY_CENTER_M)
    pl.add_argument("--proxy-box-pad-m", type=float, default=PROXY_BOX_PAD_M)
    pl.add_argument("--lambda-ci-rule", choices=("ge_zero", "gt_zero"), default="ge_zero",
                    help="the CI gate on the selection scenes: ge_zero (default) requires the "
                         "paired scene bootstrap not to indicate harm; gt_zero is the stricter "
                         "pinned-E7 gain rule, which with ~20 scenes and a 0/1 per-state metric "
                         "frequently returns exactly 0.0 for discreteness reasons")
    pl.add_argument("--lambda-margin", type=float, default=0.01,
                    help="minimum scene-macro Top-1 gain over BARE (fraction, 0.01 = 1 pp) that a "
                         "non-zero lambda must show on the selection scenes before it is handed to "
                         "val; its 95%% paired scene-bootstrap CI low must also exceed 0")
    pe = sub.add_parser("evaluate", help="same-state grounding on the val populations")
    add_common(pe)
    pe.add_argument("--population", choices=("e7", "g"), required=True)
    pe.add_argument("--g-reference", choices=("baseline", "raw", "deployed"), default="baseline")
    pe.add_argument("--lambda-selection", type=Path, default=None,
                    help="lambda_selection.json from the `lambda` subcommand; its selected_lambda "
                         "is added to the grid and marked as the preregistered mix, and its fitted "
                         "temperatures are applied unchanged (never refit on val)")
    pe.add_argument("--preregistration", type=Path, required=True,
                    help="REQUIRED: the preregistration JSON fixing the primary cell, the claim "
                         "thresholds, the permuted-control gate and the Bonferroni family. Its "
                         "sha256 is pinned into results.json.")
    pe.add_argument("--no-verify-pins", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "selftest":
        selftest()
        return 0
    started = time.time()
    scorer, prov = load_scorer(a)
    context_builder = None
    if a.scorer_adapter == "taska_loader":
        context_builder = make_query_feature_context(a)
        prov["adapter"] = "taska_loader"
        prov["query_feature_sidecar"] = str(a.query_feature_sidecar)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "lambda":
        res = select_lambda(a, scorer, prov, context_builder=context_builder)
        (out / "lambda_selection.json").write_text(json.dumps(res, indent=2, allow_nan=False))
        print(json.dumps({k: res[k] for k in ("selected_lambda", "declined_to_mix", "mix_scale",
                                              "criterion")}, indent=2))
        print(json.dumps(res["selection_rule"], indent=2))
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "vs_bare"}
                          for k, v in res["readouts"].items()}, indent=2))
        return 0
    prereg, prereg_sha = load_preregistration(a.preregistration)
    lambdas = parse_lambda_grid(a.lambda_grid)
    selected, temperatures, selection_pin = None, None, None
    if a.lambda_selection:
        sel = json.loads(Path(a.lambda_selection).read_text())
        selected = float(sel["selected_lambda"])
        temperatures = sel.get("temperatures") or None
        assert sel.get("mix_scale", a.mix_scale) == a.mix_scale, (
            f"the lambda was selected under mix_scale={sel.get('mix_scale')!r} but this run uses "
            f"{a.mix_scale!r}; the two are not interchangeable")
        selection_pin = dict(path=str(a.lambda_selection), sha256=sha256_file(a.lambda_selection),
                             selected_lambda=selected, declined_to_mix=bool(sel.get("declined_to_mix")),
                             mix_scale=sel.get("mix_scale"))
        if not any(abs(selected - l) < 1e-12 for l in lambdas):
            lambdas.append(selected)
    states = (read_e7_states(a.limit or None, not a.no_verify_pins) if a.population == "e7"
              else read_g_states(a.limit or None, not a.no_verify_pins))
    rows, skipped = evaluate_states(states, scorer, a, lambdas=lambdas, g_reference=a.g_reference,
                                    temperatures=temperatures, context_builder=context_builder)
    readouts = (["bare", "scorer", "scorer_permuted"] + [f"mix@{l:g}" for l in lambdas]
                + [f"mix_permuted@{l:g}" for l in lambdas])
    ps = panels(rows, readouts, replicates=a.bootstrap_replicates, seed=a.bootstrap_seed)
    rules = e7().decision_rules(ps, readouts)
    claims = evaluate_claims(prereg, rows, selected_lambda=selected,
                             replicates=a.bootstrap_replicates, seed=a.bootstrap_seed)
    primary_readout = resolve_readout(prereg["primary"]["readout"], selected)
    result = dict(
        schema=SCHEMA, generated=time.time(), runtime_seconds=time.time() - started,
        population=a.population, readouts=readouts, lambda_grid=lambdas, selected_lambda=selected,
        lambda_selection=selection_pin,
        preregistration=dict(path=str(a.preregistration), sha256=prereg_sha,
                             experiment_id=prereg.get("experiment_id"),
                             primary=dict(prereg["primary"], resolved_readout=primary_readout),
                             bonferroni=int(prereg["bonferroni"]),
                             exploratory_family=list(prereg["exploratory_family"])),
        claims=claims,
        decision_rules=rules,
        primary_verdict=rules.get(primary_readout, {}).get("primary"),
        scorer=prov, states=len(rows), skipped=skipped,
        scenes=len({r["scene"] for r in rows}),
        aggregation=dict(rule="scene macro average, paired common scenes, paired scene bootstrap",
                         replicates=a.bootstrap_replicates, seed=a.bootstrap_seed,
                         source="publication/bare_e7_understanding36_20260918_r3/pinned/scripts/"
                                "evaluate_e7_replay.py (metrics/compare/bootstrap/subset/avg/panel/"
                                "decision_rules/PRIMARY/EXPLORATORY/BONFERRONI)",
                         source_sha256=E7_REPLAY_SHA,
                         bonferroni_family=list(e7().EXPLORATORY), bonferroni=int(e7().BONFERRONI),
                         alpha_default=0.05, alpha_exploratory=0.05 / int(e7().BONFERRONI)),
        mix_scale=a.mix_scale,
        mix_rule="mix@L = bare Ground logits + L * sigma * z(scorer); sigma = std(bare over scored "
                 "candidates) under mix_scale=standardized, 1.0 under logprob. The online rerank "
                 "arm imports the same mix_delta(), so offline lambda == online lambda.",
        calibration=dict(applied=bool(temperatures), fitted_on="E2 selection scenes (HM3D train)",
                         temperatures=temperatures,
                         scale_dependent_metrics=list(SCALE_DEPENDENT_METRICS),
                         note="positive_nll / positive_mass / best_positive_margin are log-sum-exps "
                              "of the raw score vector and therefore depend on a readout's SCALE, "
                              "not only its ranking. One temperature per readout, fit on the "
                              "selection scenes and applied unchanged here, removes that artifact "
                              "and leaves every rank metric untouched. Without --lambda-selection "
                              "they are UNCALIBRATED and must not be read as rank evidence."),
        permutation=dict(replicates=int(a.permutation_replicates), seed=int(a.permutation_seed),
                         rule="per-state derangement of the PTv3 evidence block, seeded from "
                              "blake2b(identity:decision|seed|replicate); the permuted readout is "
                              "the mean over the replicates",
                         mean_top1_spread={
                             k: float(np.mean([r["permuted_top1_spread"][k] for r in rows]))
                             for k in (rows[0]["permuted_top1_spread"] if rows else {})}),
        bare_crosscheck=crosscheck_bare(rows),
        bare_margin_median=dict(
            logprob=float(np.median([r["bare_margin"]["logprob"] for r in rows if r["bare_margin"]["logprob"] is not None])) if rows else None,
            standardized=float(np.median([r["bare_margin"]["standardized"] for r in rows if r["bare_margin"]["standardized"] is not None])) if rows else None,
            sigma=float(np.median([r["bare_margin"]["sigma"] for r in rows if r["bare_margin"].get("sigma") is not None])) if rows else None),
        scorer_argmax_change_rate=(float(np.mean([r["scorer_argmax_changed"] for r in rows])) if rows else None),
        point_evidence=dict(mean_tokens_per_candidate=float(np.mean([r["token_count_mean"] for r in rows])) if rows else None,
                            states_with_zero_token_candidates=int(sum(r["zero_token_candidates"] > 0 for r in rows))),
        panels=ps, rows=rows,
        goal_coordinates_used=False, teacher_labels_used=False, navigation_outcomes_used=False,
        confirmatory=False,
        not_bare_frame=(a.population == "g"),
        not_bare_frame_reason=("G caches carry mtu3d_task_ground_delta (the banned v132 task adapter) "
                               f"and the read dict is '{a.g_reference}'; the correct_route half was "
                               "rolled out by the OLD point policy. Information-content probe only."
                               if a.population == "g" else None),
        g_reference=(a.g_reference if a.population == "g" else None),
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "table.md").write_text(table(result))
    print(table(result))
    print(f"[ok] {len(rows)} states / {result['scenes']} scenes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
