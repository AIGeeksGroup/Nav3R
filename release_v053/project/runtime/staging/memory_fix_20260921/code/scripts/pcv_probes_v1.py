#!/usr/bin/env python3
"""pcv_probes_v1 -- information probes on the bare E2 on-policy decision caches.

Question (NOT the paper's mechanism): does the ZPlusM-reconstructed point cloud,
read by the frozen PTv3/Sonata backbone, carry usable information about
  (a) WHICH candidate is the target object   (semantic grounding, label L_sem)
  (b) WHICH candidate the navigation teacher wants  (label L_teacher)
that is (1) genuinely bound to the candidate (vs a within-decision permutation
control) and (2) complementary to the frozen MTU3D candidate state?

Subcommands
-----------
features  stream every E2 decision cache once; write per-candidate feature
          blocks + both labels to sharded .pt files.
summary   print corpus / label statistics from the shards.
probe     train logistic-regression and MLP probes per (label, feature set) on
          the S2 *training* scenes, early-stop on the *selection* scenes and
          evaluate ONCE on the *confirmation* scenes.
export    retrain the chosen scorer on training+selection scenes and export it.

Everything here is EXPLORATORY diagnostic work in the bare frame: it never
touches a confirmatory artifact and never feeds a policy.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

RUNTIME = Path(
    "/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
    "physbench_nav3r_objectnav_20260814/runtime"
)
CODE = RUNTIME / "staging/bare_frame_20260918/code"
MTU3D_ROOT = CODE / "third_party/MTU3D"
CAPTURE = RUNTIME / "objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918"
LABEL_PATH = CAPTURE / "teacher_labels_complete600.jsonl"
SELECTION_USED = CAPTURE / "selection_used.json"
SPLIT_PATH = RUNTIME / "ptv3/bare_v182b_scene_split_S2_20260919.json"
STAGE2_CHECKPOINT = RUNTIME / "mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"

# feature block layout (fp16 on disk) ---------------------------------------
BLOCKS = {
    "ptv3_pool": 2176,   # masked mean || masked max of the 64 frozen PTv3 tokens (1088 each)
    "ptv3_sem": 768,     # masked mean of the lifted-RGB semantic tokens carried by local memory
    "ptv3_geom": 22,     # PTv3 local-memory summaries (counts, shells, distances, quality)
    "cand_geom": 14,     # candidate geometry known WITHOUT point evidence (agent-frame box)
    "mtu3d_query": 768,  # data_dict['mtu3d_query_features'] from the frozen stage-2 forward
    "mv_seg": 768,       # batch['mv_seg_fts']    (object candidates only)
    "vocab_seg": 768,    # batch['vocab_seg_fts'] (object candidates only)
    "mtu3d_scalar": 16,  # baseline logits / ranks / goal-token similarities
}
GOAL_DIM = 1536  # per-decision: mean || max over the valid frozen goal tokens

# named feature sets ---------------------------------------------------------
FEATURE_SETS: dict[str, dict[str, Any]] = {
    "geom_only": {
        "blocks": ["cand_geom"], "goal": True, "permute": [],
        "doc": "candidate box geometry + frozen goal tokens; no point evidence, no MTU3D state",
    },
    "mtu3d": {
        "blocks": ["mtu3d_query", "mv_seg", "vocab_seg", "mtu3d_scalar", "cand_geom"],
        "goal": True, "permute": [],
        "doc": "frozen MTU3D only: per-candidate query state, segment features, baseline logits",
    },
    "ptv3": {
        "blocks": ["ptv3_pool", "ptv3_geom", "cand_geom"], "goal": True, "permute": [],
        "doc": "frozen PTv3 local memory only (no MTU3D 768-D state, no baseline logit)",
    },
    "ptv3_perm": {
        "blocks": ["ptv3_pool", "ptv3_geom", "cand_geom"], "goal": True,
        "permute": ["ptv3_pool", "ptv3_geom"],
        "doc": "CONTROL: identical to 'ptv3' with the PTv3 blocks deranged across "
               "same-class candidates inside each decision (binding destroyed, marginals kept)",
    },
    "concat": {
        "blocks": ["ptv3_pool", "ptv3_geom", "mtu3d_query", "mv_seg", "vocab_seg",
                   "mtu3d_scalar", "cand_geom"],
        "goal": True, "permute": [],
        "doc": "MTU3D + PTv3",
    },
    "concat_perm": {
        "blocks": ["ptv3_pool", "ptv3_geom", "mtu3d_query", "mv_seg", "vocab_seg",
                   "mtu3d_scalar", "cand_geom"],
        "goal": True, "permute": ["ptv3_pool", "ptv3_geom"],
        "doc": "CONTROL: 'concat' with only the PTv3 blocks deranged",
    },
    "ptv3_lifted": {
        "blocks": ["ptv3_pool", "ptv3_sem", "ptv3_geom", "cand_geom"], "goal": True, "permute": [],
        "doc": "descriptive: PTv3 blocks plus the lifted-RGB semantic tokens (same RGB source "
               "as MTU3D's mv_seg_fts, so NOT independent evidence)",
    },
    "concat_lifted": {
        "blocks": ["ptv3_pool", "ptv3_sem", "ptv3_geom", "mtu3d_query", "mv_seg",
                   "vocab_seg", "mtu3d_scalar", "cand_geom"],
        "goal": True, "permute": [],
        "doc": "descriptive: everything",
    },
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_v26():
    sys.path[:0] = [str(CODE), str(MTU3D_ROOT)]
    from scripts import train_online_candidate_local_ptv3_mtu3d_v26 as v26  # noqa: E402
    return v26


def load_split() -> dict[str, list[str]]:
    split = json.loads(SPLIT_PATH.read_text())
    return {
        "training": list(split["training_scenes"]),
        "selection": list(split["selection_scenes"]),
        "confirmation": list(split["confirmation_scenes"]),
    }


# --------------------------------------------------------------------------- #
# goal-instance join (official HM3D ObjectNav-v2 records)
# --------------------------------------------------------------------------- #
class GoalIndex:
    """identity_sha256 -> official goal-instance centres, in MTU3D [x, z, y] order."""

    def __init__(self) -> None:
        payload = json.loads(SELECTION_USED.read_text())
        self.episodes = {str(e["identity_sha256"]): e for e in payload["episodes"]}
        self._content: dict[str, Any] = {}

    def _content_for(self, path: str):
        if path not in self._content:
            self._content.clear()  # rows are scene-sorted; one file at a time is enough
            with gzip.open(path, "rt") as stream:
                self._content[path] = json.load(stream)
        return self._content[path]

    def goal_centers_mtu3d(self, identity: str) -> np.ndarray | None:
        meta = self.episodes.get(identity)
        if meta is None:
            return None
        content = self._content_for(str(meta["content_path"]))
        episode = content["episodes"][int(meta["episode_index"])]
        if str(episode.get("episode_id")) != str(meta["episode_id"]):
            raise RuntimeError(f"episode_id mismatch for {identity}")
        if str(episode["object_category"]) != str(meta["object_category"]):
            raise RuntimeError(f"object_category mismatch for {identity}")
        key = f"{Path(episode['scene_id']).name}_{episode['object_category']}"
        goals = content["goals_by_category"][key]
        centers = np.asarray([g["position"] for g in goals], dtype=np.float64)
        if centers.size == 0:
            return None
        return centers[:, [0, 2, 1]]  # habitat [x,y,z] -> MTU3D [x,z,y]


def semantic_labels(
    query_locs: np.ndarray,
    goal_centers: np.ndarray,
    *,
    center_radius: float,
    box_margin: float,
) -> np.ndarray:
    """L_sem rule. query_locs [N,6] in the MTU3D frame (centre 0:3, box size 3:6).

    positive  <=>  ||centre - goal|| <= center_radius
                   OR a goal centre lies inside the candidate's own box grown by box_margin.

    (HM3D ObjectNav-v2 goal records carry NO bounding box -- only `position` and
    `view_points` -- so the proposed 'goal bbox + 0.5 m' rule is impossible; the
    candidate's own box is substituted.  Box channels 3:6 are stored unreordered
    by the capture code, so their per-axis meaning is an assumption; the +0.5 m
    margin dominates typical sizes.)
    """
    centers = query_locs[:, :3]
    half = 0.5 * np.abs(query_locs[:, 3:6]) + box_margin
    delta = goal_centers[None, :, :] - centers[:, None, :]           # [N,G,3]
    near = np.linalg.norm(delta, axis=-1).min(axis=1) <= center_radius
    inside = (np.abs(delta) <= half[:, None, :]).all(axis=-1).any(axis=1)
    return near | inside


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def masked_mean(values, mask, dim=1):
    import torch
    weight = mask.unsqueeze(-1).to(values.dtype) if values.dim() > mask.dim() else mask.to(values.dtype)
    count = mask.sum(dim=dim, keepdim=True).clamp_min(1).to(values.dtype)
    if values.dim() > mask.dim():
        return (values * weight).sum(dim=dim) / count
    return (values * weight).sum(dim=dim) / count.squeeze(-1)


def build_feature_blocks(payload, fresh, torch):
    """Return {block_name: [N, dim] float32 cpu tensor} plus per-decision goal vector."""
    batch = payload["batch"]
    local = payload["local_memory"]
    device = fresh["ground_logits"].device

    valid = batch["query_pad_masks"][0].bool().to(device)
    is_object = batch["real_obj_pad_masks"][0].bool().to(device)
    n = int(valid.numel())
    seg_count = int(batch["mv_seg_fts"].shape[1])

    # ---- PTv3 local memory ------------------------------------------------
    tokens = local["local_backbone_features"][0].to(device=device, dtype=torch.float32)  # [N,64,1088]
    pmask = local["local_point_mask"][0].bool().to(device)                               # [N,64]
    count = pmask.sum(-1)                                                                # [N]
    has_token = count > 0
    mean_tok = masked_mean(tokens, pmask)
    neg = torch.finfo(torch.float32).min / 4
    max_tok = torch.where(pmask.unsqueeze(-1), tokens, torch.full_like(tokens, neg)).amax(dim=1)
    max_tok = torch.where(has_token.unsqueeze(-1), max_tok, torch.zeros_like(max_tok))
    mean_tok = torch.where(has_token.unsqueeze(-1), mean_tok, torch.zeros_like(mean_tok))
    ptv3_pool = torch.cat([mean_tok, max_tok], dim=-1)
    del tokens, max_tok

    sem = local["local_semantic_features"][0].to(device=device, dtype=torch.float32)     # [N,64,768]
    smask = local["local_semantic_mask"][0].bool().to(device) & pmask
    ptv3_sem = masked_mean(sem, smask)
    ptv3_sem = torch.where(smask.any(-1).unsqueeze(-1), ptv3_sem, torch.zeros_like(ptv3_sem))
    del sem

    dist = local["local_point_distance"][0].to(device=device, dtype=torch.float32)
    conf = local["local_confidence"][0].to(device=device, dtype=torch.float32).squeeze(-1)
    obs = local["local_observation_count"][0].to(device=device, dtype=torch.float32)
    age = local["local_age"][0].to(device=device, dtype=torch.float32)
    shells = local["local_shell_counts"][0].to(device=device, dtype=torch.float32)
    locs = local["local_point_locs"][0].to(device=device, dtype=torch.float32)           # [N,64,3]
    nearest = local["local_semantic_nearest_segment_distance_m"][0].to(device=device, dtype=torch.float32)

    big = torch.finfo(torch.float32).max / 4
    d_mean = masked_mean(dist, pmask)
    d_max = torch.where(pmask, dist, torch.full_like(dist, neg)).amax(-1)
    d_min = torch.where(pmask, dist, torch.full_like(dist, big)).amin(-1)
    c_mean = masked_mean(conf, pmask)
    c_max = torch.where(pmask, conf, torch.full_like(conf, neg)).amax(-1)
    c_sq = masked_mean(conf * conf, pmask)
    c_std = (c_sq - c_mean * c_mean).clamp_min(0).sqrt()
    o_mean = masked_mean(obs, pmask)
    o_max = torch.where(pmask, obs, torch.full_like(obs, neg)).amax(-1)
    a_mean = masked_mean(age, pmask)
    a_min = torch.where(pmask, age, torch.full_like(age, big)).amin(-1)
    loc_mean = masked_mean(locs, pmask)
    loc_sq = masked_mean(locs * locs, pmask)
    loc_std = (loc_sq - loc_mean * loc_mean).clamp_min(0).sqrt()
    near_mean = masked_mean(nearest, smask)
    ptv3_geom = torch.stack(
        [
            count.float() / 64.0,
            has_token.float(),
            shells[:, 0] / 32.0, shells[:, 1] / 20.0, shells[:, 2] / 12.0,
            d_mean, d_max, d_min,
            c_mean, c_max, c_std,
            o_mean / 16.0, o_max / 16.0,
            a_mean / 64.0, a_min / 64.0,
            local["local_semantic_coverage"][0].to(device=device, dtype=torch.float32),
            smask.sum(-1).float() / count.clamp_min(1).float(),
            near_mean,
            loc_std[:, 0], loc_std[:, 1], loc_std[:, 2],
            (locs - loc_mean.unsqueeze(1)).norm(dim=-1).mul(pmask.float()).sum(-1)
            / count.clamp_min(1).float(),
        ],
        dim=-1,
    )
    ptv3_geom = torch.nan_to_num(ptv3_geom, nan=0.0, posinf=0.0, neginf=0.0)
    ptv3_geom = torch.where(has_token.unsqueeze(-1), ptv3_geom, torch.zeros_like(ptv3_geom))
    ptv3_geom[:, 1] = has_token.float()

    # ---- candidate geometry available WITHOUT point evidence ---------------
    agent = batch["ptv3_query_locs"][0].to(device=device, dtype=torch.float32)  # x-right y-forward z-up
    size = batch["query_locs"][0, :, 3:6].to(device=device, dtype=torch.float32).abs()
    rng = agent[:, :2].norm(dim=-1)
    cand_geom = torch.stack(
        [
            agent[:, 0], agent[:, 1], agent[:, 2],
            size[:, 0], size[:, 1], size[:, 2],
            rng,
            torch.atan2(agent[:, 0], agent[:, 1]).sin(),
            torch.atan2(agent[:, 0], agent[:, 1]).cos(),
            agent.norm(dim=-1),
            torch.log1p(size.prod(dim=-1)),
            is_object.float(),
            torch.full((n,), float(int(payload["decision_index"])) / 20.0, device=device),
            torch.full((n,), float(int(valid.sum())) / 128.0, device=device),
        ],
        dim=-1,
    )

    # ---- frozen MTU3D ------------------------------------------------------
    query = fresh["mtu3d_query_features"][0].float()                     # [N,768]
    mv = torch.zeros((n, 768), device=device, dtype=torch.float32)
    vocab = torch.zeros((n, 768), device=device, dtype=torch.float32)
    mv[:seg_count] = batch["mv_seg_fts"][0].to(device=device, dtype=torch.float32)
    vocab[:seg_count] = batch["vocab_seg_fts"][0].to(device=device, dtype=torch.float32)

    goal_tokens = batch["mtu3d_goal_tokens"][0].to(device=device, dtype=torch.float32)  # [K,768]
    goal_valid = batch["mtu3d_goal_valid"][0].bool().to(device)
    gt = goal_tokens[goal_valid]
    goal_mean = gt.mean(0) if gt.numel() else torch.zeros(768, device=device)
    goal_max = gt.amax(0) if gt.numel() else torch.zeros(768, device=device)
    goal_vec = torch.cat([goal_mean, goal_max])

    def sims(block):
        unit = torch.nn.functional.normalize(block, dim=-1)
        if gt.numel() == 0:
            zeros = torch.zeros(block.shape[0], device=device)
            return zeros, zeros, zeros
        gunit = torch.nn.functional.normalize(gt, dim=-1)
        per = unit @ gunit.T                                   # [N,K]
        mean_unit = torch.nn.functional.normalize(goal_mean, dim=-1)
        return unit @ mean_unit, per.amax(-1), per.mean(-1)

    ground = payload["baseline_ground_logits"][0].to(device=device, dtype=torch.float32)
    decision = payload["baseline_decision_logits"][0].to(device=device, dtype=torch.float32)
    masked_valid = ground.masked_fill(~valid, neg)
    masked_obj = ground.masked_fill(~(valid & is_object), neg)
    prob_valid = torch.softmax(masked_valid, dim=-1)
    prob_obj = torch.softmax(masked_obj, dim=-1)
    obj_idx = torch.nonzero(valid & is_object).flatten()
    rank = torch.zeros(n, device=device)
    if obj_idx.numel():
        order = torch.argsort(ground[obj_idx], descending=True)
        positions = torch.empty_like(order, dtype=torch.float32)
        positions[order] = torch.arange(order.numel(), device=device, dtype=torch.float32)
        rank[obj_idx] = positions / max(1, order.numel() - 1)
    q_mean, q_max, q_avg = sims(query)
    m_mean, m_max, m_avg = sims(mv)
    v_mean, v_max, v_avg = sims(vocab)
    mtu3d_scalar = torch.stack(
        [
            ground,
            ground - masked_valid.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1),
            prob_valid, prob_obj, rank,
            batch["query_scores"][0].to(device=device, dtype=torch.float32),
            torch.full((n,), float(decision[0]), device=device),
            torch.full((n,), float(decision[1]), device=device),
            torch.full((n,), float(torch.softmax(decision, dim=-1)[0]), device=device),
            q_mean, q_max, q_avg,
            m_mean, m_max, m_avg,
            v_mean,
        ],
        dim=-1,
    )

    blocks = {
        "ptv3_pool": ptv3_pool, "ptv3_sem": ptv3_sem, "ptv3_geom": ptv3_geom,
        "cand_geom": cand_geom, "mtu3d_query": query, "mv_seg": mv,
        "vocab_seg": vocab, "mtu3d_scalar": mtu3d_scalar,
    }
    for name, tensor in blocks.items():
        if tensor.shape != (n, BLOCKS[name]):
            raise RuntimeError(f"block {name} has shape {tuple(tensor.shape)}, expected {(n, BLOCKS[name])}")
    return blocks, goal_vec, valid, is_object


def command_features(args) -> None:
    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    v26 = import_v26()
    import torch
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device(args.device)

    rows = v26.read_labels([LABEL_PATH])
    scenes = sorted({str(r["scene_id"]) for r in rows})
    mine = {s for i, s in enumerate(scenes) if i % args.shards == args.shard}
    rows = [r for r in rows if str(r["scene_id"]) in mine]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[shard {args.shard}/{args.shards}] {len(rows)} rows over {len(mine)} scenes", flush=True)

    cfg = OmegaConf.load(MTU3D_ROOT / "configs/embodied-pq3d-final/embodied_vle.yaml")
    net = build_model(cfg)
    load_original_mtu3d_checkpoint(
        net, STAGE2_CHECKPOINT, allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS
    )
    net.eval().to(device)

    goals = GoalIndex()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    acc: dict[str, list] = {name: [] for name in BLOCKS}
    goal_rows, meta, offsets = [], [], [0]
    y_sem, y_sem15, y_teacher, valid_all, object_all = [], [], [], [], []
    bitwise_ok = 0
    start = time.time()

    with torch.no_grad():
        for position, row in enumerate(rows):
            # load_decision() re-asserts cache schema v26, captured_before_policy_decision,
            # goal_coordinates_in_artifact == False and teacher/cache identity agreement.
            batch, local, targets, cached = v26.load_decision(row, device)
            payload = {
                "batch": batch, "local_memory": local,
                "baseline_ground_logits": cached["ground_logits"],
                "baseline_decision_logits": cached["decision_logits"],
                "decision_index": int(row["decision_index"]),
            }
            fresh = net(v26.clone_tensors(batch))
            exact = bool(torch.equal(fresh["ground_logits"], cached["ground_logits"])) and bool(
                torch.equal(fresh["decision_logits"], cached["decision_logits"])
            )
            if not exact:
                raise RuntimeError(
                    f"adapter-free frozen MTU3D forward does not reproduce the cached bare baseline "
                    f"bitwise for {row['episode_identity_sha256']}:{row['decision_index']}"
                )
            bitwise_ok += 1

            blocks, goal_vec, valid, is_object = build_feature_blocks(payload, fresh, torch)
            n = int(valid.numel())

            qloc = batch["query_locs"][0].float().cpu().numpy()
            identity = str(row["episode_identity_sha256"])
            centers = goals.goal_centers_mtu3d(identity)
            if centers is None:
                sem = np.zeros(n, dtype=bool)
                sem15 = np.zeros(n, dtype=bool)
                has_goal = False
            else:
                sem = semantic_labels(qloc, centers, center_radius=1.0, box_margin=0.5)
                sem15 = semantic_labels(qloc, centers, center_radius=1.5, box_margin=0.5)
                has_goal = True
            teacher = np.zeros(n, dtype=bool)
            teacher[[int(i) for i in row["target_candidate_indices"]]] = True

            for name, tensor in blocks.items():
                acc[name].append(tensor.to(torch.float16).cpu())
            goal_rows.append(goal_vec.to(torch.float16).cpu())
            valid_all.append(valid.cpu())
            object_all.append(is_object.cpu())
            y_sem.append(torch.from_numpy(sem))
            y_sem15.append(torch.from_numpy(sem15))
            y_teacher.append(torch.from_numpy(teacher))
            offsets.append(offsets[-1] + n)
            meta.append(
                {
                    "scene_id": str(row["scene_id"]),
                    "identity": identity,
                    "decision_index": int(row["decision_index"]),
                    "decision_label": int(row["decision_label"]),
                    "object_category": str(row["object_category"]),
                    "target_kind": str(row["target_kind"]),
                    "has_goal_meta": bool(has_goal),
                    "candidate_count": n,
                    "goal_instance_count": 0 if centers is None else int(centers.shape[0]),
                }
            )
            del blocks, fresh, batch, local, cached, payload
            if (position + 1) % 100 == 0:
                rate = (time.time() - start) / (position + 1)
                print(f"[shard {args.shard}] {position + 1}/{len(rows)} rows, "
                      f"{rate:.3f}s/row, eta {(len(rows) - position - 1) * rate / 60:.1f} min", flush=True)

    out = {
        "schema": "nav3r-pcv-probe-features/v1",
        "shard": args.shard, "shards": args.shards,
        "offsets": torch.tensor(offsets, dtype=torch.long),
        "meta": meta,
        "goal": torch.stack(goal_rows),
        "valid": torch.cat(valid_all),
        "is_object": torch.cat(object_all),
        "y_sem": torch.cat(y_sem),
        "y_sem15": torch.cat(y_sem15),
        "y_teacher": torch.cat(y_teacher),
        "block_dims": dict(BLOCKS),
        "fresh_forward_bitwise_exact_rows": bitwise_ok,
        "stage2_checkpoint": str(STAGE2_CHECKPOINT),
    }
    for name in BLOCKS:
        out[name] = torch.cat(acc[name])
        acc[name] = []
    path = out_dir / f"shard_{args.shard:02d}.pt"
    torch.save(out, path)
    print(f"[shard {args.shard}] wrote {path} ({path.stat().st_size / 1e9:.2f} GB), "
          f"{len(meta)} decisions, {offsets[-1]} candidates, bitwise-exact {bitwise_ok}/{len(rows)}", flush=True)


# --------------------------------------------------------------------------- #
# dataset assembly for the probes
# --------------------------------------------------------------------------- #
BLOCK_ORDER = list(BLOCKS)


class ProbeData:
    """All feature blocks for every kept decision, on one device, fp16."""

    def __init__(self, shard_dir: Path, *, cap: int, device, torch):
        self.torch = torch
        paths = sorted(Path(shard_dir).glob("shard_*.pt"))
        if not paths:
            raise FileNotFoundError(f"no shards under {shard_dir}")
        feats, goals, metas, sizes = [], [], [], []
        valid, is_object, ys = [], [], {"sem": [], "sem15": [], "teacher": []}
        per_scene: dict[str, int] = {}
        self.bitwise_rows = 0
        for path in paths:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            if blob.get("schema") != "nav3r-pcv-probe-features/v1":
                raise ValueError(f"unexpected shard schema in {path}")
            self.bitwise_rows += int(blob["fresh_forward_bitwise_exact_rows"])
            offsets = blob["offsets"].tolist()
            keep_rows = []
            for index, item in enumerate(blob["meta"]):
                scene = item["scene_id"]
                if per_scene.get(scene, 0) >= cap:
                    continue
                per_scene[scene] = per_scene.get(scene, 0) + 1
                keep_rows.append(index)
            if not keep_rows:
                del blob
                continue
            index_tensor = torch.cat(
                [torch.arange(offsets[i], offsets[i + 1]) for i in keep_rows]
            )
            feats.append(
                torch.cat([blob[name][index_tensor] for name in BLOCK_ORDER], dim=-1).to(device)
            )
            goals.append(blob["goal"][torch.tensor(keep_rows)].to(device))
            valid.append(blob["valid"][index_tensor].to(device))
            is_object.append(blob["is_object"][index_tensor].to(device))
            for key, source in (("sem", "y_sem"), ("sem15", "y_sem15"), ("teacher", "y_teacher")):
                ys[key].append(blob[source][index_tensor].to(device))
            for row_index in keep_rows:
                metas.append(blob["meta"][row_index])
                sizes.append(offsets[row_index + 1] - offsets[row_index])
            del blob
        self.features = torch.cat(feats)
        del feats
        self.goal = torch.cat(goals)
        self.valid = torch.cat(valid)
        self.is_object = torch.cat(is_object)
        self.y = {key: torch.cat(value) for key, value in ys.items()}
        self.meta = metas
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        self.row_start = torch.tensor(bounds[:-1], dtype=torch.long, device=device)
        self.row_len = torch.tensor(sizes, dtype=torch.long, device=device)
        self.group_of_row = torch.repeat_interleave(
            torch.arange(len(sizes), device=device), self.row_len
        )
        self.block_slices, cursor = {}, 0
        for name in BLOCK_ORDER:
            self.block_slices[name] = (cursor, BLOCKS[name])
            cursor += BLOCKS[name]
        self.width = cursor
        self.device = device

    def block(self, name: str, rows):
        start, size = self.block_slices[name]
        return self.features.narrow(1, start, size).index_select(0, rows)


def derangement_rows(data, torch, seed: int):
    """Per decision, cyclically shift candidate rows inside each (valid, class) set."""
    rng = np.random.default_rng(seed)
    total = int(data.features.shape[0])
    source = np.arange(total, dtype=np.int64)
    valid = data.valid.cpu().numpy()
    is_object = data.is_object.cpu().numpy()
    starts = data.row_start.cpu().numpy()
    lengths = data.row_len.cpu().numpy()
    for start, length in zip(starts, lengths):
        block = np.arange(start, start + length)
        for want_object in (True, False):
            mask = valid[block] & (is_object[block] == want_object)
            members = block[mask]
            if members.size < 2:
                continue
            shift = int(rng.integers(1, members.size))
            source[members] = np.roll(members, shift)
    return torch.tensor(source, dtype=torch.long, device=data.device)


# --------------------------------------------------------------------------- #
# task views
# --------------------------------------------------------------------------- #
TASKS: dict[str, dict[str, Any]] = {
    "sem": {
        "label": "sem", "eligible": "object", "group_filter": "has_goal_meta",
        "doc": "L_sem (primary): candidate centre within 1.0 m of an official goal-instance centre, "
               "OR a goal centre inside the candidate's own box grown by 0.5 m; ranking restricted "
               "to valid OBJECT candidates; decisions kept when >=1 positive and >=1 negative exist",
    },
    "sem15": {
        "label": "sem15", "eligible": "object", "group_filter": "has_goal_meta",
        "doc": "L_sem sensitivity: identical with a 1.5 m centre radius",
    },
    "teacher_object": {
        "label": "teacher", "eligible": "object", "group_filter": "object_decision",
        "doc": "L_teacher on OBJECT decisions: teacher positives (geodesic <= 1.0 m to an official "
               "goal viewpoint) among valid object candidates -- a NAVIGATION label, not a semantic one",
    },
    "teacher_frontier": {
        "label": "teacher", "eligible": "frontier", "group_filter": "frontier_decision",
        "doc": "L_teacher on FRONTIER decisions: teacher positives among valid frontier candidates",
    },
}


class TaskView:
    def __init__(self, data, task: str, torch):
        spec = TASKS[task]
        eligible = data.valid & (data.is_object if spec["eligible"] == "object" else ~data.is_object)
        y = data.y[spec["label"]] & eligible
        groups = len(data.meta)
        group_ok = np.ones(groups, dtype=bool)
        if spec["group_filter"] == "has_goal_meta":
            group_ok &= np.asarray([m["has_goal_meta"] for m in data.meta])
        elif spec["group_filter"] == "object_decision":
            group_ok &= np.asarray([m["decision_label"] == 1 for m in data.meta])
        elif spec["group_filter"] == "frontier_decision":
            group_ok &= np.asarray([m["decision_label"] == 0 for m in data.meta])
        gid = data.group_of_row
        counts = torch.zeros(groups, device=data.device, dtype=torch.long)
        counts.scatter_add_(0, gid, eligible.long())
        positives = torch.zeros(groups, device=data.device, dtype=torch.long)
        positives.scatter_add_(0, gid, y.long())
        counts_np = counts.cpu().numpy()
        positives_np = positives.cpu().numpy()
        self.drop_reasons = {
            "filtered_out": int((~group_ok).sum()),
            "fewer_than_two_eligible": int((group_ok & (counts_np < 2)).sum()),
            "no_positive": int((group_ok & (counts_np >= 2) & (positives_np < 1)).sum()),
            "no_negative": int((group_ok & (counts_np >= 2) & (positives_np >= 1)
                               & (positives_np >= counts_np)).sum()),
        }
        group_ok &= counts_np >= 2
        group_ok &= positives_np >= 1
        group_ok &= positives_np < counts_np
        self.groups = np.nonzero(group_ok)[0]
        self.scene = np.asarray([data.meta[g]["scene_id"] for g in self.groups])
        keep_group = torch.zeros(groups, dtype=torch.bool, device=data.device)
        keep_group[torch.tensor(self.groups, device=data.device)] = True
        keep_row = eligible & keep_group[gid]
        self.src = torch.nonzero(keep_row).flatten()
        self.y = y[self.src]
        remap = torch.full((groups,), -1, dtype=torch.long, device=data.device)
        remap[torch.tensor(self.groups, device=data.device)] = torch.arange(
            len(self.groups), device=data.device
        )
        self.grp = remap[gid[self.src]]
        self.n_groups = len(self.groups)
        order = torch.argsort(self.grp, stable=True)
        if not bool(torch.equal(order, torch.arange(order.numel(), device=data.device))):
            raise RuntimeError("task rows are not grouped contiguously")
        sizes = torch.bincount(self.grp, minlength=self.n_groups)
        self.sizes = sizes
        self.starts = torch.cat([torch.zeros(1, dtype=torch.long, device=data.device),
                                 sizes.cumsum(0)[:-1]])
        self.local = torch.arange(self.grp.numel(), device=data.device) - self.starts[self.grp]
        self.max_size = int(sizes.max())
        self.positive_count = positives_np[self.groups]
        self.eligible_count = counts_np[self.groups]

    def subset(self, scenes: set[str]) -> np.ndarray:
        return np.nonzero(np.isin(self.scene, list(scenes)))[0]


def build_matrix(data, view, spec: Mapping[str, Any], perm_rows, torch):
    parts = []
    for name in spec["blocks"]:
        rows = view.src if name not in spec["permute"] else perm_rows.index_select(0, view.src)
        parts.append(data.block(name, rows))
    if spec.get("goal"):
        group_meta = torch.tensor(view.groups, device=data.device, dtype=torch.long)
        parts.append(data.goal.index_select(0, group_meta.index_select(0, view.grp)))
    return torch.cat(parts, dim=1)


# --------------------------------------------------------------------------- #
# probe models, loss, metrics
# --------------------------------------------------------------------------- #
def make_model(kind: str, dim: int, torch):
    import torch.nn as nn
    if kind == "lr":
        return nn.Linear(dim, 1)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
    raise ValueError(kind)


def group_scores(scores, local, grp, n_groups, max_size, torch, fill=None):
    if fill is None:
        fill = float("-inf")
    dense = torch.full((n_groups, max_size), fill, device=scores.device, dtype=scores.dtype)
    dense[grp, local] = scores
    return dense


def listwise_loss(scores, y, local, grp, n_groups, max_size, torch):
    dense = group_scores(scores, local, grp, n_groups, max_size, torch)
    denominator = torch.logsumexp(dense, dim=1)
    numerator = torch.logsumexp(
        torch.where(group_scores(y.float(), local, grp, n_groups, max_size, torch, fill=0.0) > 0.5,
                    dense, torch.full_like(dense, float("-inf"))), dim=1)
    return (denominator - numerator).mean()


def scene_bootstrap(values: np.ndarray, scenes: np.ndarray, *, replicates: int, seed: int):
    """Cluster bootstrap over scenes; returns (mean, lo, hi) and the draw matrix for pairing."""
    unique = np.unique(scenes)
    index = {scene: np.nonzero(scenes == scene)[0] for scene in unique}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(replicates, len(unique)))
    stats = np.empty(replicates)
    per_scene_sum = np.asarray([np.nansum(values[index[s]]) for s in unique])
    per_scene_cnt = np.asarray([np.sum(~np.isnan(values[index[s]])) for s in unique])
    total = per_scene_cnt[draws].sum(axis=1)
    stats = np.where(total > 0, per_scene_sum[draws].sum(axis=1) / np.maximum(total, 1), np.nan)
    point = float(np.nansum(values) / max(1, int(np.sum(~np.isnan(values)))))
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi), draws, unique, index


def paired_delta(values_a, values_b, scenes, *, replicates: int, seed: int):
    diff = values_a - values_b
    point, lo, hi, *_ = scene_bootstrap(diff, scenes, replicates=replicates, seed=seed)
    return {"delta": point, "ci95_low": lo, "ci95_high": hi}


def rows_for_groups(view, groups_t, torch):
    lengths = view.sizes.index_select(0, groups_t)
    ends = lengths.cumsum(0)
    begins = ends - lengths
    total = int(ends[-1]) if lengths.numel() else 0
    device = lengths.device
    gpos = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)
    offset = torch.arange(total, device=device) - begins[gpos]
    rows = view.starts.index_select(0, groups_t)[gpos] + offset
    return rows, gpos, offset, lengths


def norm_stats(X, rows, torch, chunk: int = 50_000):
    width = X.shape[1]
    total = 0
    acc = torch.zeros(width, dtype=torch.float64, device=X.device)
    acc2 = torch.zeros(width, dtype=torch.float64, device=X.device)
    for start in range(0, rows.numel(), chunk):
        xb = X.index_select(0, rows[start:start + chunk]).double()
        acc += xb.sum(0)
        acc2 += (xb * xb).sum(0)
        total += xb.shape[0]
        del xb
    mean = (acc / max(total, 1)).float()
    var = (acc2 / max(total, 1)).float() - mean * mean
    return mean, var.clamp_min(1e-8).sqrt().clamp_min(1e-3)


def score_rows(model, X, rows, mean, std, torch, chunk: int = 100_000):
    out = torch.empty(rows.numel(), device=X.device, dtype=torch.float32)
    for start in range(0, rows.numel(), chunk):
        piece = rows[start:start + chunk]
        xb = X.index_select(0, piece).float().sub_(mean).div_(std)
        out[start:start + piece.numel()] = model(xb).squeeze(-1)
        del xb
    return out


def dense_pack(values, gpos, offset, n_groups, max_size, torch, fill):
    dense = torch.full((n_groups, max_size), fill, device=values.device, dtype=torch.float32)
    dense[gpos, offset] = values.float()
    return dense


def eval_top1(model, X, view, groups_t, mean, std, torch) -> float:
    rows, gpos, offset, lengths = rows_for_groups(view, groups_t, torch)
    with torch.no_grad():
        scores = score_rows(model, X, rows, mean, std, torch)
    max_size = int(lengths.max())
    dense = dense_pack(scores, gpos, offset, groups_t.numel(), max_size, torch, float("-inf"))
    ydense = dense_pack(view.y.index_select(0, rows).float(), gpos, offset,
                        groups_t.numel(), max_size, torch, 0.0)
    top = dense.argmax(dim=1)
    return float((ydense.gather(1, top.unsqueeze(1)).squeeze(1) > 0.5).float().mean())


def full_metrics(scores, view, groups_t, torch) -> dict[str, np.ndarray]:
    rows, gpos, offset, lengths = rows_for_groups(view, groups_t, torch)
    max_size = int(lengths.max())
    n = groups_t.numel()
    dense = dense_pack(scores, gpos, offset, n, max_size, torch, float("-inf"))
    ydense = dense_pack(view.y.index_select(0, rows).float(), gpos, offset, n, max_size, torch, 0.0) > 0.5
    valid = dense_pack(torch.ones(rows.numel(), device=dense.device), gpos, offset, n,
                       max_size, torch, 0.0) > 0.5
    top = dense.argmax(dim=1)
    top1 = ydense.gather(1, top.unsqueeze(1)).squeeze(1).float()
    logden = torch.logsumexp(dense, dim=1)
    lognum = torch.logsumexp(torch.where(ydense, dense, torch.full_like(dense, float("-inf"))), dim=1)
    nll = (logden - lognum)
    auc = torch.empty(n, device=dense.device, dtype=torch.float32)
    step = 256
    negative = valid & ~ydense
    for start in range(0, n, step):
        stop = min(start + step, n)
        s = dense[start:stop]
        p = ydense[start:stop]
        q = negative[start:stop]
        pair = p.unsqueeze(2) & q.unsqueeze(1)
        greater = s.unsqueeze(2) > s.unsqueeze(1)
        equal = s.unsqueeze(2) == s.unsqueeze(1)
        num = (greater & pair).sum(dim=(1, 2)).float() + 0.5 * (equal & pair).sum(dim=(1, 2)).float()
        auc[start:stop] = num / pair.sum(dim=(1, 2)).float().clamp_min(1)
    return {
        "top1": top1.cpu().numpy().astype(np.float64),
        "nll": nll.cpu().numpy().astype(np.float64),
        "auc": auc.cpu().numpy().astype(np.float64),
    }


def fit_probe(X, view, train_groups, val_groups, *, kind, lr, wd, epochs, patience,
              batch_groups, seed, torch):
    device = X.device
    train_t = torch.tensor(train_groups, device=device, dtype=torch.long)
    val_t = torch.tensor(val_groups, device=device, dtype=torch.long)
    train_rows, _, _, _ = rows_for_groups(view, train_t, torch)
    mean, std = norm_stats(X, train_rows, torch)
    torch.manual_seed(seed)
    model = make_model(kind, X.shape[1], torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best = {"top1": -1.0, "epoch": -1, "state": None}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(train_t.numel(), generator=generator).to(device)
        for start in range(0, train_t.numel(), batch_groups):
            selected = train_t.index_select(0, perm[start:start + batch_groups])
            rows, gpos, offset, lengths = rows_for_groups(view, selected, torch)
            xb = X.index_select(0, rows).float().sub_(mean).div_(std)
            scores = model(xb).squeeze(-1)
            yb = view.y.index_select(0, rows).float()
            max_size = int(lengths.max())
            dense = dense_pack(scores, gpos, offset, selected.numel(), max_size, torch, float("-inf"))
            ydense = dense_pack(yb, gpos, offset, selected.numel(), max_size, torch, 0.0) > 0.5
            loss = (torch.logsumexp(dense, dim=1) - torch.logsumexp(
                torch.where(ydense, dense, torch.full_like(dense, float("-inf"))), dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            del xb, dense, ydense
        model.eval()
        top1 = eval_top1(model, X, view, val_t, mean, std, torch)
        if top1 > best["top1"]:
            best = {"top1": top1, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    model.eval()
    return model, mean, std, best


GRID = [
    {"kind": "lr", "lr": 1e-3, "wd": 1e-4},
    {"kind": "lr", "lr": 3e-3, "wd": 1e-2},
    {"kind": "lr", "lr": 1e-2, "wd": 1e-2},
    {"kind": "mlp", "lr": 1e-3, "wd": 1e-4},
    {"kind": "mlp", "lr": 3e-3, "wd": 1e-4},
    {"kind": "mlp", "lr": 1e-3, "wd": 1e-2},
]


def _prepare(args, torch):
    device = torch.device(args.device)
    data = ProbeData(Path(args.features), cap=args.cap, device=device, torch=torch)
    view = TaskView(data, args.task, torch)
    perm_rows = derangement_rows(data, torch, seed=args.seed + 101)
    split = load_split()
    groups = {name: view.subset(set(scenes)) for name, scenes in split.items()}
    return data, view, perm_rows, split, groups


def command_probe(args) -> None:
    import torch
    device = torch.device(args.device)
    prereg_path = Path(args.preregistration)
    prereg = json.loads(prereg_path.read_text())
    if not prereg.get("created_before_any_probe_training"):
        raise RuntimeError("preregistration does not declare created_before_any_probe_training")
    data, view, perm_rows, split, groups = _prepare(args, torch)
    out_dir = Path(args.out)
    arms_dir = out_dir / "arms" / args.task
    arms_dir.mkdir(parents=True, exist_ok=True)
    wanted = [name for name in args.feature_sets.split(",") if name]
    print(f"[{args.task}] groups kept={view.n_groups} "
          f"train={len(groups['training'])} sel={len(groups['selection'])} "
          f"conf={len(groups['confirmation'])} dropped={view.drop_reasons} "
          f"eligible_rows={view.src.numel()} max_size={view.max_size}", flush=True)

    if args.stage == "selection":
        report: dict[str, Any] = {
            "schema": "nav3r-pcv-probe-selection/v1",
            "task": args.task, "task_doc": TASKS[args.task]["doc"],
            "preregistration_sha256": sha256_file(prereg_path),
            "cap_decisions_per_scene": args.cap, "seed": args.seed,
            "groups": {k: int(len(v)) for k, v in groups.items()},
            "group_drop_reasons": view.drop_reasons,
            "positive_rate_over_eligible": float(view.y.float().mean()),
            "mean_eligible_per_decision": float(np.mean(view.eligible_count)),
            "mean_positives_per_decision": float(np.mean(view.positive_count)),
            "fresh_forward_bitwise_exact_rows": int(data.bitwise_rows),
            "arms": {},
        }
        for name in wanted:
            spec = FEATURE_SETS[name]
            X = build_matrix(data, view, spec, perm_rows, torch)
            start = time.time()
            trials = []
            best = None
            for config in GRID:
                model, mean, std, info = fit_probe(
                    X, view, groups["training"], groups["selection"],
                    kind=config["kind"], lr=config["lr"], wd=config["wd"],
                    epochs=args.epochs, patience=args.patience,
                    batch_groups=args.batch_groups, seed=args.seed, torch=torch,
                )
                trials.append({**config, "selection_top1": info["top1"], "best_epoch": info["epoch"]})
                if best is None or info["top1"] > best["selection_top1"]:
                    best = {**config, "selection_top1": info["top1"], "best_epoch": info["epoch"]}
                    torch.save(
                        {
                            "schema": "nav3r-pcv-probe-arm/v1",
                            "task": args.task, "feature_set": name,
                            "blocks": list(spec["blocks"]), "permute": list(spec["permute"]),
                            "goal": bool(spec.get("goal")), "dim": int(X.shape[1]),
                            "config": config, "state_dict": info["state"],
                            "mean": mean.cpu(), "std": std.cpu(),
                            "selection_top1": info["top1"], "best_epoch": info["epoch"],
                            "seed": args.seed, "cap": args.cap,
                        },
                        arms_dir / f"{name}.pt",
                    )
                del model
                torch.cuda.empty_cache()
            report["arms"][name] = {
                "doc": spec["doc"], "dim": int(X.shape[1]),
                "trials": trials, "chosen": best, "seconds": round(time.time() - start, 1),
            }
            print(f"[{args.task}] {name:14s} dim={X.shape[1]:5d} best={best['kind']}"
                  f"(lr={best['lr']},wd={best['wd']}) selection_top1={best['selection_top1']:.4f} "
                  f"({time.time()-start:.0f}s)", flush=True)
            del X
            torch.cuda.empty_cache()
        path = out_dir / f"selection_{args.task}.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True))
        print(f"wrote {path}", flush=True)
        return

    # ---- confirmation: ONE evaluation ------------------------------------
    conf_t = torch.tensor(groups["confirmation"], device=device, dtype=torch.long)
    scenes = view.scene[groups["confirmation"]]
    per_group: dict[str, dict[str, np.ndarray]] = {}
    arm_info: dict[str, Any] = {}
    for name in wanted:
        spec = FEATURE_SETS[name]
        blob = torch.load(arms_dir / f"{name}.pt", map_location=device, weights_only=False)
        X = build_matrix(data, view, spec, perm_rows, torch)
        if int(blob["dim"]) != int(X.shape[1]):
            raise RuntimeError(f"arm {name} width drift: {blob['dim']} vs {X.shape[1]}")
        model = make_model(blob["config"]["kind"], X.shape[1], torch).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        mean, std = blob["mean"].to(device), blob["std"].to(device)
        rows, _, _, _ = rows_for_groups(view, conf_t, torch)
        with torch.no_grad():
            scores = score_rows(model, X, rows, mean, std, torch)
        per_group[name] = full_metrics(scores, view, conf_t, torch)
        arm_info[name] = {"doc": spec["doc"], "config": blob["config"], "dim": int(X.shape[1]),
                          "selection_top1": float(blob["selection_top1"]),
                          "best_epoch": int(blob["best_epoch"])}
        del X, model
        torch.cuda.empty_cache()

    bare_rows, _, _, _ = rows_for_groups(view, conf_t, torch)
    bare_scores = data.block("mtu3d_scalar", view.src.index_select(0, bare_rows))[:, 0].float()
    per_group["bare_mtu3d_logit"] = full_metrics(bare_scores, view, conf_t, torch)
    arm_info["bare_mtu3d_logit"] = {
        "doc": "reference: the bare frozen MTU3D baseline_ground_logits, no probe, no training",
        "config": None, "dim": 1, "selection_top1": None, "best_epoch": None,
    }

    results: dict[str, Any] = {}
    for name, metrics in per_group.items():
        entry = {}
        for key, values in metrics.items():
            point, lo, hi, *_ = scene_bootstrap(values, scenes, replicates=args.bootstrap,
                                                seed=args.seed + 7)
            entry[key] = {"value": point, "ci95_low": lo, "ci95_high": hi}
        results[name] = entry

    pairs = [
        ("C1_sem_ptv3_binding", "ptv3", "ptv3_perm"),
        ("C1b_concat_binding", "concat", "concat_perm"),
        ("C2_complementarity", "concat", "mtu3d"),
        ("D_ptv3_vs_geometry", "ptv3", "geom_only"),
        ("D_mtu3d_vs_geometry", "mtu3d", "geom_only"),
        ("D_concat_vs_bare_logit", "concat", "bare_mtu3d_logit"),
        ("D_mtu3d_vs_bare_logit", "mtu3d", "bare_mtu3d_logit"),
        ("D_lifted_gain", "concat_lifted", "concat"),
    ]
    deltas = {}
    for label, a, b in pairs:
        if a not in per_group or b not in per_group:
            continue
        deltas[label] = {
            key: paired_delta(per_group[a][key], per_group[b][key], scenes,
                              replicates=args.bootstrap, seed=args.seed + 7)
            for key in ("top1", "auc", "nll")
        }
    claims = {}
    thresholds = prereg["claims"]
    if "ptv3" in per_group and "ptv3_perm" in per_group:
        delta = deltas["C1_sem_ptv3_binding"]["top1"]
        claims["C1"] = {
            "statement": thresholds["C1"]["statement"],
            "threshold_pp": thresholds["C1"]["minimum_delta_top1_pp"],
            "delta_pp": 100 * delta["delta"],
            "ci95_low_pp": 100 * delta["ci95_low"], "ci95_high_pp": 100 * delta["ci95_high"],
            "supported": bool(100 * delta["delta"] >= thresholds["C1"]["minimum_delta_top1_pp"]
                              and delta["ci95_low"] > 0),
        }
    if "concat" in per_group and "mtu3d" in per_group:
        delta = deltas["C2_complementarity"]["top1"]
        claims["C2"] = {
            "statement": thresholds["C2"]["statement"],
            "threshold_pp": thresholds["C2"]["minimum_delta_top1_pp"],
            "delta_pp": 100 * delta["delta"],
            "ci95_low_pp": 100 * delta["ci95_low"], "ci95_high_pp": 100 * delta["ci95_high"],
            "supported": bool(100 * delta["delta"] >= thresholds["C2"]["minimum_delta_top1_pp"]
                              and delta["ci95_low"] > 0),
        }
    report = {
        "schema": "nav3r-pcv-probe-confirmation/v1",
        "exploratory": True,
        "not_confirmatory_banner": "EXPLORATORY DIAGNOSTIC: this measures information content of the "
                                   "reconstructed point cloud; it is not a mechanism/efficacy claim and "
                                   "no policy was run or changed",
        "task": args.task, "task_doc": TASKS[args.task]["doc"],
        "preregistration_sha256": sha256_file(prereg_path),
        "cap_decisions_per_scene": args.cap, "seed": args.seed,
        "bootstrap_replicates": args.bootstrap,
        "confirmation_scenes": sorted(set(scenes.tolist())),
        "confirmation_decisions": int(len(groups["confirmation"])),
        "group_drop_reasons": view.drop_reasons,
        "positive_rate_over_eligible_all_splits": float(view.y.float().mean()),
        "mean_eligible_per_decision": float(np.mean(view.eligible_count[groups["confirmation"]])),
        "mean_positives_per_decision": float(np.mean(view.positive_count[groups["confirmation"]])),
        "fresh_forward_bitwise_exact_rows": int(data.bitwise_rows),
        "arms": arm_info, "results": results, "paired_deltas": deltas, "claims": claims,
    }
    path = out_dir / f"confirmation_{args.task}.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"task": args.task, "claims": claims}, indent=2), flush=True)
    print(f"wrote {path}", flush=True)


def command_export(args) -> None:
    import torch
    confirmation = json.loads(Path(args.confirmation_report).read_text())
    if confirmation.get("schema") != "nav3r-pcv-probe-confirmation/v1":
        raise RuntimeError("export requires a finished confirmation report")
    device = torch.device(args.device)
    args.task = "sem"
    data, view, perm_rows, split, groups = _prepare(args, torch)
    fit_groups = np.concatenate([groups["training"], groups["selection"]])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = {}
    for name, filename in (("concat", "pcv_semantic_scorer_v1.pt"),
                           ("ptv3", "pcv_semantic_scorer_ptv3_only_v1.pt")):
        spec = FEATURE_SETS[name]
        config = confirmation["arms"][name]["config"]
        X = build_matrix(data, view, spec, perm_rows, torch)
        # hold out 10% of the fit scenes for early stopping so the exported scorer is not overfit
        scenes = sorted({view.scene[g] for g in fit_groups})
        rng = np.random.default_rng(args.seed)
        holdout = set(rng.choice(scenes, size=max(2, len(scenes) // 10), replace=False).tolist())
        inner_train = np.asarray([g for g in fit_groups if view.scene[g] not in holdout])
        inner_val = np.asarray([g for g in fit_groups if view.scene[g] in holdout])
        model, mean, std, info = fit_probe(
            X, view, inner_train, inner_val, kind=config["kind"], lr=config["lr"],
            wd=config["wd"], epochs=args.epochs, patience=6, batch_groups=256,
            seed=args.seed, torch=torch,
        )
        payload = {
            "schema": "nav3r-pcv-semantic-candidate-scorer/v1",
            "feature_set": name, "blocks": list(spec["blocks"]),
            "goal_block": bool(spec.get("goal")), "goal_dim": GOAL_DIM,
            "block_dims": {b: BLOCKS[b] for b in spec["blocks"]},
            "input_width": int(X.shape[1]), "config": config,
            "state_dict": info["state"], "mean": mean.cpu(), "std": std.cpu(),
            "trained_on": {"scenes": sorted(set(view.scene[inner_train].tolist())),
                           "decisions": int(len(inner_train)),
                           "early_stop_scenes": sorted(holdout),
                           "early_stop_top1": info["top1"]},
            "label_rule": TASKS["sem"]["doc"],
            "input_contract": INPUT_CONTRACT,
            "exploratory": True,
            "provenance": {
                "features_dir": str(Path(args.features).resolve()),
                "confirmation_report": str(Path(args.confirmation_report).resolve()),
                "cap_decisions_per_scene": args.cap, "seed": args.seed,
            },
        }
        torch.save(payload, out_dir / filename)
        exported[name] = {"file": str(out_dir / filename), "width": int(X.shape[1]),
                          "early_stop_top1": info["top1"], "config": config}
        print(f"exported {filename} ({name}, dim={X.shape[1]}, holdout_top1={info['top1']:.4f})",
              flush=True)
        del X, model
        torch.cuda.empty_cache()
    (out_dir / "export_summary.json").write_text(json.dumps(exported, indent=2, sort_keys=True))


INPUT_CONTRACT = """
Loader / input contract for pcv_semantic_scorer*.pt
---------------------------------------------------
blob = torch.load(path, map_location='cpu', weights_only=False)
model = torch.nn.Sequential(torch.nn.Linear(blob['input_width'], 256), torch.nn.GELU(),
                            torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))   # if config.kind == 'mlp'
model = torch.nn.Linear(blob['input_width'], 1)                               # if config.kind == 'lr'
model.load_state_dict(blob['state_dict']); model.eval()

Per decision, for EVERY candidate i (0..N-1), build the row by concatenating the blocks named in
blob['blocks'] IN THAT ORDER, then (if blob['goal_block']) the 1536-D goal vector:

  ptv3_pool     2176  masked mean(64 PTv3 tokens, 1088) || masked max(...)      [zeros if no token]
  ptv3_sem       768  masked mean(local_semantic_features[i], local_semantic_mask & local_point_mask)
  ptv3_geom       22  see build_feature_blocks(); order is fixed and documented there
  cand_geom       14  [ptv3_query_locs[i,0:3], query_locs[i,3:6].abs(), horiz_range,
                       sin(atan2(x,y)), cos(atan2(x,y)), |centre|, log1p(box volume),
                       real_obj_pad_masks[i], decision_index/20, valid_candidate_count/128]
  mtu3d_query    768  data_dict['mtu3d_query_features'][0, i] from an adapter-free frozen stage-2 forward
  mv_seg         768  batch['mv_seg_fts'][0, i]     (zeros when i >= S, i.e. frontier candidates)
  vocab_seg      768  batch['vocab_seg_fts'][0, i]  (zeros when i >= S)
  mtu3d_scalar    16  [ground_logit, ground_logit - mean_valid, softmax_valid, softmax_object,
                       object rank in [0,1], query_scores, decision_logit0, decision_logit1,
                       frontier_probability, cos(query,goal_mean), max_k cos(query,goal_k),
                       mean_k cos(query,goal_k), cos(mv,goal_mean), max_k cos(mv,goal_k),
                       mean_k cos(mv,goal_k), cos(vocab,goal_mean)]
  goal          1536  mean || max over the VALID frozen goal tokens batch['mtu3d_goal_tokens']

Then x = (row - blob['mean']) / blob['std'] and score = model(x).  Scores are comparable only
WITHIN one decision (they are trained with a within-decision listwise softmax).  The intended use is
argmax over valid OBJECT candidates.  All inputs come from the v26 decision cache plus one
adapter-free frozen MTU3D forward; NO goal coordinate is used at any point.
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    features = sub.add_parser("features")
    features.add_argument("--out", required=True)
    features.add_argument("--shard", type=int, default=0)
    features.add_argument("--shards", type=int, default=1)
    features.add_argument("--device", default="cuda:0")
    features.add_argument("--limit", type=int, default=0)
    features.set_defaults(func=command_features)

    probe = sub.add_parser("probe")
    probe.add_argument("--features", required=True)
    probe.add_argument("--out", required=True)
    probe.add_argument("--task", required=True, choices=sorted(TASKS))
    probe.add_argument("--stage", required=True, choices=("selection", "confirmation"))
    probe.add_argument("--preregistration", required=True)
    probe.add_argument("--device", default="cuda:0")
    probe.add_argument("--cap", type=int, default=96)
    probe.add_argument("--seed", type=int, default=20260919)
    probe.add_argument("--epochs", type=int, default=30)
    probe.add_argument("--patience", type=int, default=6)
    probe.add_argument("--batch-groups", type=int, default=256)
    probe.add_argument("--bootstrap", type=int, default=10000)
    probe.add_argument("--feature-sets", default=",".join(FEATURE_SETS))
    probe.set_defaults(func=command_probe)

    export = sub.add_parser("export")
    export.add_argument("--features", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--device", default="cuda:0")
    export.add_argument("--cap", type=int, default=96)
    export.add_argument("--seed", type=int, default=20260919)
    export.add_argument("--epochs", type=int, default=30)
    export.add_argument("--confirmation-report", required=True)
    export.set_defaults(func=command_export)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
