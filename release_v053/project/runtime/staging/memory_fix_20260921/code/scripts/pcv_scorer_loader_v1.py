#!/usr/bin/env python3
"""pcv_scorer_loader_v1 -- loader + per-candidate scoring API for pcv_semantic_scorer*.pt.

A worker that wants a PTv3-inclusive semantic score for every candidate of one decision does:

    from scripts.pcv_scorer_loader_v1 import load_scorer, score_candidates
    scorer = load_scorer(path_to_pt, device)                         # once, at startup
    scores = score_candidates(scorer, batch, local_memory,           # once per decision
                              baseline_ground_logits, baseline_decision_logits,
                              decision_index, mtu3d_query_features)
    # scores is [N]; compare ONLY within this decision; the intended use is
    #   argmax over candidates with query_pad_masks & real_obj_pad_masks.

Inputs are exactly what the deployed worker already has in hand at
scripts/mtu3d_objectnav_worker.py:4996 (the stage-2 output dict plus the candidate-local
memory it just built): NO goal coordinate and NO teacher information is used.
`mtu3d_query_features` is data_dict['mtu3d_query_features'] from the same frozen stage-2
forward that produced og3d_logits, so it costs nothing extra.

Running this file executes a self-test that rebuilds the features from RAW v26 caches and
checks them against the sharded feature pipeline.  The sample is spread over distinct
episodes, scenes and target categories and deliberately includes the largest and smallest
candidate sets, a frontier decision (decision_label == 0) and an object decision, the earliest
and latest decision index.  Every VALID candidate is compared feature-by-feature and score-by-
score, and the whole object-restricted ranking must be identical -- not merely the winner,
which in the first version of this test was candidate 0 on every sampled decision and so
asserted nothing.

    python scripts/pcv_scorer_loader_v1.py [device] [n_decisions]
"""
from __future__ import annotations

import sys
from pathlib import Path

RUNTIME = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
               "physbench_nav3r_objectnav_20260814/runtime")
if str(RUNTIME / "staging/bare_frame_20260918/code") not in sys.path:
    sys.path.insert(0, str(RUNTIME / "staging/bare_frame_20260918/code"))

import torch  # noqa: E402

from scripts import pcv_probes_v1 as P  # noqa: E402


def load_scorer(path, device="cpu") -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("schema") != "nav3r-pcv-semantic-candidate-scorer/v1":
        raise ValueError(f"unexpected scorer schema {blob.get('schema')!r}")
    model = P.make_model(blob["config"]["kind"], int(blob["input_width"]), torch)
    model.load_state_dict(blob["state_dict"])
    model.eval().to(device)
    return {
        "model": model,
        "mean": blob["mean"].to(device),
        "std": blob["std"].to(device),
        "blocks": list(blob["blocks"]),
        "goal_block": bool(blob["goal_block"]),
        "input_width": int(blob["input_width"]),
        "device": torch.device(device),
        "meta": {k: blob[k] for k in ("feature_set", "config", "label_rule", "trained_on",
                                      "block_dims", "exploratory", "provenance")},
    }


def candidate_features(scorer, batch, local_memory, baseline_ground_logits,
                       baseline_decision_logits, decision_index, mtu3d_query_features):
    """Assemble the [N, input_width] float32 feature matrix for ONE decision."""
    device = scorer["device"]
    payload = {
        "batch": batch,
        "local_memory": local_memory,
        "baseline_ground_logits": baseline_ground_logits.to(device),
        "baseline_decision_logits": baseline_decision_logits.to(device),
        "decision_index": int(decision_index),
    }
    fresh = {
        "mtu3d_query_features": mtu3d_query_features.to(device),
        "ground_logits": baseline_ground_logits.to(device),
    }
    blocks, goal_vec, _, _ = P.build_feature_blocks(payload, fresh, torch)
    parts = [blocks[name].to(torch.float16).float() for name in scorer["blocks"]]
    if scorer["goal_block"]:
        n = parts[0].shape[0]
        parts.append(goal_vec.to(torch.float16).float().unsqueeze(0).expand(n, -1))
    matrix = torch.cat(parts, dim=1)
    if matrix.shape[1] != scorer["input_width"]:
        raise RuntimeError(f"feature width {matrix.shape[1]} != {scorer['input_width']}")
    return matrix


def score_candidates(scorer, batch, local_memory, baseline_ground_logits,
                     baseline_decision_logits, decision_index, mtu3d_query_features):
    matrix = candidate_features(scorer, batch, local_memory, baseline_ground_logits,
                                baseline_decision_logits, decision_index, mtu3d_query_features)
    with torch.no_grad():
        x = matrix.sub_(scorer["mean"]).div_(scorer["std"])
        return scorer["model"](x).squeeze(-1)


# --------------------------------------------------------------------------- #
def _select_self_test_rows(data, confirmation, n_episodes: int) -> list[tuple[str, int]]:
    """Pick decisions that actually exercise different code paths.

    The first version of this self-test took ``read_labels(...)[:n]``, and because read_labels
    returns rows grouped by episode that slice never left the FIRST episode -- one scene, one
    target category, decision indices 0..3, and an object-restricted argmax that happened to be
    candidate 0 in every case, which made the argmax assertion vacuous.  This instead spreads the
    sample over episodes and deliberately includes the extreme cases: the largest candidate set,
    the smallest, a frontier decision (decision_label == 0), an object decision, the earliest and
    the latest decision index, and a decision whose target category differs from the others.
    """
    rows = []
    for index, item in enumerate(data.meta):
        if str(item["scene_id"]) not in confirmation:
            continue
        rows.append({
            "identity": str(item["identity"]), "decision": int(item["decision_index"]),
            "n": int(data.row_len[index]), "label": int(item["decision_label"]),
            "scene": str(item["scene_id"]), "category": str(item["object_category"]),
        })
    if not rows:
        raise RuntimeError("no confirmation-scene decisions found in the feature shards")
    picked: list[dict] = []

    def take(candidates, why):
        for row in candidates:
            if (row["identity"], row["decision"]) in {(p["identity"], p["decision"]) for p in picked}:
                continue
            picked.append({**row, "why": why})
            return
    take(sorted(rows, key=lambda r: -r["n"]), "largest candidate set")
    take(sorted(rows, key=lambda r: r["n"]), "smallest candidate set")
    take([r for r in rows if r["label"] == 0], "frontier decision (decision_label==0)")
    take([r for r in rows if r["label"] == 1], "object decision (decision_label==1)")
    take(sorted(rows, key=lambda r: r["decision"]), "earliest decision index")
    take(sorted(rows, key=lambda r: -r["decision"]), "latest decision index")
    seen = {p["category"] for p in picked}
    for category in sorted({r["category"] for r in rows} - seen):
        if len(picked) >= n_episodes:
            break
        take([r for r in rows if r["category"] == category], f"category={category}")
    # then fill up with one decision from as many DISTINCT episodes as possible
    by_episode: dict[str, list[dict]] = {}
    for row in rows:
        by_episode.setdefault(row["identity"], []).append(row)
    used = {p["identity"] for p in picked}
    for identity in sorted(by_episode):
        if len(picked) >= n_episodes:
            break
        if identity in used:
            continue
        episode_rows = sorted(by_episode[identity], key=lambda r: r["decision"])
        take(episode_rows[min(len(picked) % 3, len(episode_rows) - 1):], "distinct episode")
        used.add(identity)
    if len({p["identity"] for p in picked}) < 2:
        raise RuntimeError("self-test sample did not reach two distinct episodes")
    return picked


def _self_test(device_name="cuda:0", n_episodes=10) -> None:
    import json
    import os

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(RUNTIME / "staging/bare_frame_20260918/code/third_party/MTU3D"))
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS, load_original_mtu3d_checkpoint)
    from scripts import train_online_candidate_local_ptv3_mtu3d_v26 as v26

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device(device_name)

    out = RUNTIME / "ptv3/pcv_probes_20260919_r1"
    scorer = load_scorer(out / "scorers/pcv_semantic_scorer_v1.pt", device)
    print(f"loaded scorer: feature_set={scorer['meta']['feature_set']} "
          f"width={scorer['input_width']} config={scorer['meta']['config']}")

    cfg = OmegaConf.load(RUNTIME / "staging/bare_frame_20260918/code/third_party/MTU3D/"
                                   "configs/embodied-pq3d-final/embodied_vle.yaml")
    net = build_model(cfg)
    load_original_mtu3d_checkpoint(
        net, RUNTIME / "mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin",
        allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS)
    net.eval().to(device)

    confirmation = set(json.loads((RUNTIME / "ptv3/bare_v182b_scene_split_S2_20260919.json")
                                  .read_text())["confirmation_scenes"])

    # reference: the same decisions scored through the sharded feature pipeline
    data = P.ProbeData(out / "features", cap=96, device=device, torch=torch)
    key = {(m["identity"], m["decision_index"]): i for i, m in enumerate(data.meta)}
    picked = _select_self_test_rows(data, confirmation, n_episodes)
    wanted = {(p["identity"], p["decision"]): p for p in picked}
    rows = [r for r in v26.read_labels([
        RUNTIME / "objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918/"
                  "teacher_labels_complete600.jsonl"])
        if (str(r["episode_identity_sha256"]), int(r["decision_index"])) in wanted]
    if len(rows) != len(wanted):
        raise RuntimeError(f"resolved {len(rows)} label rows for {len(wanted)} selected decisions")
    print(f"self-test sample: {len(rows)} decisions / "
          f"{len({p['identity'] for p in picked})} episodes / "
          f"{len({p['scene'] for p in picked})} scenes / "
          f"{len({p['category'] for p in picked})} categories / "
          f"decision_label {sorted({p['label'] for p in picked})} / "
          f"N {min(p['n'] for p in picked)}..{max(p['n'] for p in picked)}")

    worst_feature, worst_score, checked = 0.0, 0.0, 0
    with torch.no_grad():
        for row in rows:
            note = wanted[(str(row["episode_identity_sha256"]), int(row["decision_index"]))]
            batch, local, _, cached = v26.load_decision(row, device)
            fresh = net(v26.clone_tensors(batch))
            assert torch.equal(fresh["ground_logits"], cached["ground_logits"])
            live_features = candidate_features(
                scorer, batch, local, cached["ground_logits"], cached["decision_logits"],
                int(row["decision_index"]), fresh["mtu3d_query_features"])
            live_scores = scorer["model"](
                live_features.clone().sub_(scorer["mean"]).div_(scorer["std"])).squeeze(-1)
            index = key[(str(row["episode_identity_sha256"]), int(row["decision_index"]))]
            start, length = int(data.row_start[index]), int(data.row_len[index])
            rows_t = torch.arange(start, start + length, device=device)
            parts = [data.block(name, rows_t).float() for name in scorer["blocks"]]
            if scorer["goal_block"]:
                parts.append(data.goal[index].float().unsqueeze(0).expand(length, -1))
            reference_features = torch.cat(parts, 1)
            reference_scores = scorer["model"](
                reference_features.clone().sub_(scorer["mean"]).div_(scorer["std"])).squeeze(-1)

            valid = batch["query_pad_masks"][0].bool()
            objects = valid & batch["real_obj_pad_masks"][0].bool()
            if int(live_features.shape[0]) != length:
                raise RuntimeError(f"candidate count {live_features.shape[0]} != shard {length}")
            # (1) every feature of every VALID candidate, not just the winner
            feature_gap = float((live_features[valid] - reference_features[valid]).abs().max())
            # (2) every score of every valid candidate
            score_gap = float((live_scores[valid] - reference_scores[valid]).abs().max())
            # (3) the full object-restricted RANKING, so an ordering drift fails even when the
            #     magnitudes are close and even when the winner happens to be candidate 0
            object_ids = torch.nonzero(objects).flatten()
            live_order = object_ids[torch.argsort(live_scores[object_ids], descending=True)]
            reference_order = object_ids[torch.argsort(reference_scores[object_ids], descending=True)]
            same_order = bool(torch.equal(live_order, reference_order))
            top = int(object_ids[int(torch.argmax(live_scores[object_ids]))]) if object_ids.numel() else -1
            print(f"  {note['why']:34s} {row['episode_identity_sha256'][:10]}:"
                  f"{int(row['decision_index']):<2d} N={length:3d} objects={int(objects.sum()):3d} "
                  f"max|dfeat|={feature_gap:.3e} max|dscore|={score_gap:.3e} "
                  f"rank_identical={same_order} argmax={top}")
            if not torch.allclose(live_features[valid], reference_features[valid],
                                  rtol=0.0, atol=1e-3):
                raise AssertionError("live features differ from the shard pipeline")
            if not torch.allclose(live_scores[valid], reference_scores[valid], rtol=0.0, atol=1e-4):
                raise AssertionError("live scores differ from the shard pipeline")
            if not same_order:
                raise AssertionError("live object ranking differs from the shard pipeline")
            worst_feature = max(worst_feature, feature_gap)
            worst_score = max(worst_score, score_gap)
            checked += int(valid.sum())
    print(f"self-test OK: {len(rows)} decisions, {checked} valid candidates compared feature-by-"
          f"feature; max|dfeat|={worst_feature:.3e} max|dscore|={worst_score:.3e}; the full "
          f"object-restricted ranking is identical on every decision")


if __name__ == "__main__":
    _self_test(sys.argv[1] if len(sys.argv) > 1 else "cuda:0",
               int(sys.argv[2]) if len(sys.argv) > 2 else 10)
