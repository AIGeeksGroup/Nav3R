#!/usr/bin/env python3
"""Train candidate-local PTv3 -> frozen MTU3D on causal online caches."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CONTROL_MODES = (
    "zero_point_evidence",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)
V30_EXTRA_CONTROL_MODES = (
    "ptv3_backbone_zero",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
)
CONTROL_SEED = 2026081601
V31_MIN_GROUND_GAIN_OVER_BASELINE = 0.02
V31_MIN_JOINT_GAIN_OVER_BASELINE = 0.005
V31_MIN_GROUND_GAIN_OVER_EACH_CONTROL = 0.01
V31_MIN_JOINT_GAIN_OVER_EACH_CONTROL = 0.005
V31_MIN_CONTROL_FRACTION_OF_BASELINE_LOSS_GAIN = 0.20
V31_MIN_ABSOLUTE_CONTROL_LOSS_MARGIN = 0.01
V31_MIN_GROUND_PREDICTION_CHANGE_RATE = 0.03
V31_SCENE_BOOTSTRAP_SAMPLES = 5000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def frozen_module_state_sha256(module: nn.Module) -> str:
    """Hash parameters and persistent buffers without serializing a checkpoint."""

    digest = hashlib.sha256()
    tensors = [
        *(('parameter', name, value) for name, value in module.named_parameters()),
        *(('buffer', name, value) for name, value in module.named_buffers()),
    ]
    for kind, name, value in sorted(tensors, key=lambda item: (item[0], item[1])):
        tensor = value.detach().contiguous()
        digest.update(f"{kind}:{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        raw = tensor.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
        digest.update(raw)
    return digest.hexdigest()


def nested_to(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: nested_to(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [nested_to(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(nested_to(item, device) for item in value)
    return value


def clone_tensors(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tensors(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_tensors(item) for item in value)
    return value


def read_labels(
    paths: Iterable[Path],
    *,
    allowed_rollout_policies: set[str] | None = None,
) -> list[dict[str, Any]]:
    if allowed_rollout_policies is None:
        allowed_rollout_policies = {"frozen_mtu3d_baseline"}
    else:
        allowed_rollout_policies = {str(value) for value in allowed_rollout_policies}
        if not allowed_rollout_policies:
            raise ValueError("allowed rollout policy set cannot be empty")
    rows = []
    seen = set()
    for label_path in paths:
        with label_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("schema") not in {
                    "nav3r-objectnav-training-teacher/v26",
                    "nav3r-objectnav-training-teacher/v86",
                    "nav3r-vlnce-training-teacher/v30",
                }:
                    raise ValueError(f"unsupported teacher schema in {label_path}")
                if (
                    row.get("split") != "train"
                    or row.get("training_collection_role") != "official_train"
                ):
                    raise ValueError("candidate adapter may train only on official train")
                if (
                    not row.get("computed_after_policy_decision")
                    or row.get("used_to_control_rollout")
                    or row.get("teacher_coordinates_used_for_control")
                    or row.get("goal_coordinates_in_training_cache")
                ):
                    raise ValueError("teacher/cache causal isolation failed")
                if str(row.get("rollout_policy")) not in allowed_rollout_policies:
                    raise ValueError(
                        "training trajectory used an unapproved rollout policy: "
                        f"{row.get('rollout_policy')!r}"
                    )
                identity = (
                    str(row["episode_identity_sha256"]),
                    int(row["decision_index"]),
                )
                if identity in seen:
                    raise ValueError(f"duplicate decision identity: {identity}")
                seen.add(identity)
                cache_path = Path(row["training_cache_path"])
                if not cache_path.is_file():
                    raise FileNotFoundError(cache_path)
                rows.append(row)
    if len(rows) < 8:
        raise RuntimeError(f"only {len(rows)} causal decisions were collected")
    return sorted(
        rows,
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        ),
    )


def cap_rows_per_scene(
    rows: list[dict[str, Any]], maximum: int
) -> list[dict[str, Any]]:
    if maximum < 1:
        raise ValueError("maximum decisions per scene must be positive")
    counts: dict[str, int] = {}
    selected = []
    for row in rows:
        scene = str(row["scene_id"])
        if counts.get(scene, 0) >= maximum:
            continue
        selected.append(row)
        counts[scene] = counts.get(scene, 0) + 1
    return selected


def class_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    objects = sum(int(row["decision_label"]) == 1 for row in rows)
    return {"object": objects, "frontier": len(rows) - objects, "total": len(rows)}


def choose_scene_split(
    rows: list[dict[str, Any]], selection_scene_count: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    scenes = sorted(by_scene)
    if not 1 <= selection_scene_count < len(scenes):
        raise ValueError("selection scene count must leave training scenes")
    scene_counts = {
        scene: class_counts(scene_rows)
        for scene, scene_rows in by_scene.items()
    }
    total_counts = class_counts(rows)

    def split_key(chosen: tuple[str, ...]) -> tuple[Any, ...]:
        selection_total = sum(scene_counts[scene]["total"] for scene in chosen)
        selection_objects = sum(
            scene_counts[scene]["object"] for scene in chosen
        )
        selection_frontiers = selection_total - selection_objects
        training_objects = total_counts["object"] - selection_objects
        training_frontiers = total_counts["frontier"] - selection_frontiers
        both = int(
            min(
                selection_objects,
                selection_frontiers,
                training_objects,
                training_frontiers,
            )
            > 0
        )
        balance = min(
            selection_objects,
            selection_frontiers,
            training_objects,
            training_frontiers,
        )
        size_score = -abs(selection_total - 0.2 * len(rows))
        return (both, balance, size_score, chosen)

    combination_count = math.comb(len(scenes), selection_scene_count)
    if combination_count <= 100_000:
        candidate_subsets = itertools.combinations(
            scenes, selection_scene_count
        )
    else:
        # Exhaustive C(120,20) or C(60,12) search is intractable.  Generate a
        # fixed, seed-independent candidate panel, then refine its best member
        # by deterministic one-scene exchanges.  Every training seed therefore
        # uses exactly the same scene-disjoint split.
        candidate_set: set[tuple[str, ...]] = {
            tuple(scenes[:selection_scene_count]),
            tuple(scenes[-selection_scene_count:]),
        }
        generator = random.Random(CONTROL_SEED)
        for _ in range(8192):
            candidate_set.add(
                tuple(
                    sorted(generator.sample(scenes, selection_scene_count))
                )
            )
        initial = max(candidate_set, key=split_key)
        chosen_set = set(initial)
        for _ in range(32):
            current = tuple(sorted(chosen_set))
            current_key = split_key(current)
            best_swap = current
            best_swap_key = current_key
            for removed in current:
                for added in scenes:
                    if added in chosen_set:
                        continue
                    trial = tuple(
                        sorted((chosen_set - {removed}) | {added})
                    )
                    key = split_key(trial)
                    if key > best_swap_key:
                        best_swap = trial
                        best_swap_key = key
            if best_swap_key <= current_key:
                break
            chosen_set = set(best_swap)
        candidate_subsets = (tuple(sorted(chosen_set)),)

    best = None
    best_key = None
    for chosen in candidate_subsets:
        selection_set = set(chosen)
        selection = [row for scene in chosen for row in by_scene[scene]]
        training = [
            row for scene in scenes if scene not in selection_set for row in by_scene[scene]
        ]
        key = split_key(tuple(chosen))
        if best_key is None or key > best_key:
            best_key = key
            best = (training, selection)
    assert best is not None
    if min(class_counts(best[0])["object"], class_counts(best[0])["frontier"]) < 1:
        raise RuntimeError("training split lacks one decision class")
    if min(class_counts(best[1])["object"], class_counts(best[1])["frontier"]) < 1:
        raise RuntimeError("selection split lacks one decision class")
    return best


def choose_scene_oof_split(
    rows: list[dict[str, Any]], fold_count: int, fold_index: int
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Create fixed train/selection/external scene folds for OOF auditing.

    The external fold is never used for optimization or checkpoint selection.
    The next fold is the checkpoint-selection fold and all remaining folds are
    training data. Scene assignment depends only on ``CONTROL_SEED``.
    """

    if fold_count < 3 or not 0 <= fold_index < fold_count:
        raise ValueError("OOF mode requires at least three folds and a valid index")
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    scenes = sorted(by_scene)
    if fold_count > len(scenes):
        raise ValueError("OOF fold count exceeds the number of scenes")
    random.Random(CONTROL_SEED).shuffle(scenes)
    folds = [
        [str(value) for value in values]
        for values in np.array_split(np.asarray(scenes, dtype=object), fold_count)
    ]
    external_fold = int(fold_index)
    selection_fold = int((fold_index + 1) % fold_count)
    training_folds = [
        index
        for index in range(fold_count)
        if index not in {external_fold, selection_fold}
    ]

    def rows_for(fold_indices: Iterable[int]) -> list[dict[str, Any]]:
        selected_scenes = sorted(
            scene for index in fold_indices for scene in folds[int(index)]
        )
        return [row for scene in selected_scenes for row in by_scene[scene]]

    training = rows_for(training_folds)
    selection = rows_for([selection_fold])
    external = rows_for([external_fold])
    for name, split in (
        ("training", training),
        ("selection", selection),
        ("external", external),
    ):
        counts = class_counts(split)
        if min(counts["object"], counts["frontier"]) < 1:
            raise RuntimeError(f"OOF {name} split lacks one decision class")
    scene_sets = [
        {str(row["scene_id"]) for row in split}
        for split in (training, selection, external)
    ]
    if any(
        scene_sets[left] & scene_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("OOF train/selection/external scene split overlaps")
    protocol = {
        "fold_count": int(fold_count),
        "fold_index": int(fold_index),
        "external_fold": external_fold,
        "selection_fold": selection_fold,
        "training_folds": training_folds,
        "scene_partition_seed": CONTROL_SEED,
    }
    return training, selection, external, protocol


def build_wrong_mapping(
    rows: list[dict[str, Any]], replica: int = 1
) -> dict[int, int]:
    if replica < 1:
        raise ValueError("wrong-scene replica must be positive")
    mapping = {}
    for index, row in enumerate(rows):
        target_scene = str(row["scene_id"])
        target_category = row.get("object_category")
        target_stage = int(row.get("decision_index", 0))
        target_candidates = int(row.get("candidate_count", 0))
        target_covered = int(row.get("candidate_with_point_evidence_count", 0))
        target_tokens = int(row.get("local_token_count", 0))
        ranked = sorted(
            (
                candidate_index
                for candidate_index, candidate in enumerate(rows)
                if str(candidate["scene_id"]) != target_scene
                and (
                    target_category is None
                    or candidate.get("object_category") == target_category
                )
            ),
            key=lambda candidate_index: (
                abs(
                    int(rows[candidate_index].get("decision_index", 0))
                    - target_stage
                ),
                abs(
                    int(rows[candidate_index].get("candidate_count", 0))
                    - target_candidates
                ),
                abs(
                    int(
                        rows[candidate_index].get(
                            "candidate_with_point_evidence_count", 0
                        )
                    )
                    - target_covered
                ),
                abs(
                    int(rows[candidate_index].get("local_token_count", 0))
                    - target_tokens
                ),
                str(
                    rows[candidate_index].get(
                        "episode_identity_sha256", candidate_index
                    )
                ),
                candidate_index,
            ),
        )
        candidates = []
        source_scenes = set()
        for candidate_index in ranked:
            source_scene = str(rows[candidate_index]["scene_id"])
            if source_scene in source_scenes:
                continue
            source_scenes.add(source_scene)
            candidates.append(candidate_index)
        if len(candidates) < 3:
            category = "instruction-conditioned" if target_category is None else str(target_category)
            raise RuntimeError(
                "wrong-scene controls require three different source scenes "
                f"with the same target condition; found {len(candidates)} for {category}"
            )
        mapping[index] = candidates[(replica - 1) % 3]
    return mapping


def load_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(row["training_cache_path"])
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "nav3r-online-candidate-local-decision-cache/v26":
        raise ValueError("unsupported decision cache schema")
    if payload.get("goal_coordinates_in_artifact"):
        raise ValueError("goal coordinates leaked into decision cache")
    if not payload.get("captured_before_policy_decision"):
        raise ValueError("decision cache was not captured before policy output")
    if (
        str(payload["episode_identity_sha256"])
        != str(row["episode_identity_sha256"])
        or int(payload["decision_index"]) != int(row["decision_index"])
    ):
        raise ValueError("teacher/cache identity mismatch")
    return payload


def load_decision(
    row: Mapping[str, Any], device: torch.device
) -> tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    payload = load_payload(row)
    batch = nested_to(payload["batch"], device)
    local = nested_to(payload["local_memory"], device)
    # V177+ caches carry causal reconstruction-quality metadata captured
    # before the policy decision.  Keeping the mapping beside local memory is
    # backward compatible; only v178's early candidate quality gate consumes
    # it, and no goal/teacher coordinate is introduced.
    if isinstance(payload.get("reconstruction_quality"), Mapping):
        local["reconstruction_quality"] = dict(payload["reconstruction_quality"])
    query_count = int(batch["query_pad_masks"][0].bool().sum().item())
    target_index = int(row["target_candidate_index"])
    if not 0 <= target_index < query_count:
        raise ValueError("teacher target is outside synchronized candidates")
    real = batch["real_obj_pad_masks"][0].bool()
    if int(real[target_index].item()) != int(row["decision_label"]):
        raise ValueError("teacher class disagrees with synchronized candidate")
    target_indices = [
        int(value)
        for value in row.get("target_candidate_indices", [target_index])
    ]
    if (
        not target_indices
        or target_indices[0] != target_index
        or len(set(target_indices)) != len(target_indices)
        or any(not 0 <= value < query_count for value in target_indices)
        or any(
            int(real[value].item()) != int(row["decision_label"])
            for value in target_indices
        )
    ):
        raise ValueError("multi-positive teacher candidates are invalid")
    if int(row.get("target_positive_count", len(target_indices))) != len(
        target_indices
    ):
        raise ValueError("multi-positive teacher count drifted")
    ground_mask = torch.zeros(
        (1, query_count), dtype=torch.bool, device=device
    )
    ground_mask[0, target_indices] = True
    valid_candidates = batch["query_pad_masks"].bool()
    real_candidates = batch["real_obj_pad_masks"].bool()
    ground_candidate_mask = (
        real_candidates
        if int(row["decision_label"]) == 1
        else ((~real_candidates) & valid_candidates)
    )
    targets = {
        "ground": torch.tensor([target_index], dtype=torch.long, device=device),
        "ground_mask": ground_mask,
        "ground_candidate_mask": ground_candidate_mask,
        "ground_multi_positive": torch.tensor(
            [row.get("schema") == "nav3r-objectnav-training-teacher/v86"],
            dtype=torch.bool,
            device=device,
        ),
        "decision": torch.tensor(
            [int(row["decision_label"])], dtype=torch.long, device=device
        ),
    }
    baseline = {
        "ground_logits": payload["baseline_ground_logits"].to(device),
        "og3d_logits": payload["baseline_ground_logits"].to(device),
        "decision_logits": payload["baseline_decision_logits"].to(device),
    }
    return batch, local, targets, baseline


def _recompute_local_summary(local: dict[str, Any]) -> None:
    mask = local["local_point_mask"].bool()
    shell = local["local_shell_index"].long()
    local["local_has_evidence"] = mask.any(dim=-1)
    local["local_shell_counts"] = torch.stack(
        [((shell == index) & mask).sum(dim=-1) for index in range(3)], dim=-1
    )
    if torch.is_tensor(local.get("local_semantic_mask")):
        local["local_semantic_mask"] &= mask
        local["local_semantic_coverage"] = (
            local["local_semantic_mask"].sum(dim=-1).float()
            / mask.sum(dim=-1).clamp_min(1).float()
        )


def zero_local_memory(local: Mapping[str, Any]) -> dict[str, Any]:
    output = clone_tensors(dict(local))
    for key in (
        "local_backbone_features",
        "local_point_locs",
        "local_point_distance",
        "local_confidence",
        "local_semantic_features",
        "local_semantic_nearest_segment_distance_m",
        "local_observation_count",
        "local_age",
    ):
        if torch.is_tensor(output.get(key)):
            output[key].zero_()
    output["local_point_mask"].zero_()
    output["local_shell_index"].fill_(-1)
    if torch.is_tensor(output.get("local_semantic_mask")):
        output["local_semantic_mask"].zero_()
    _recompute_local_summary(output)
    return output


def zero_ptv3_backbone(local: Mapping[str, Any]) -> dict[str, Any]:
    """Keep geometry/semantics fixed and remove only frozen PTv3 features."""

    output = clone_tensors(dict(local))
    output["local_backbone_features"].zero_()
    return output


def zero_semantics(local: Mapping[str, Any]) -> dict[str, Any]:
    """Keep reconstructed PTv3 evidence fixed and remove lifted RGB semantics."""

    output = clone_tensors(dict(local))
    output["local_semantic_features"].zero_()
    # Preserve the validity mask so v30 still evaluates its PTv3/geometry path.
    # Clearing this mask would make token_valid empty and collapse this control
    # into the zero-evidence control instead of isolating RGB semantics.
    _recompute_local_summary(output)
    return output


def _candidate_derangement(
    candidates: list[int], *, seed: int
) -> dict[int, int]:
    """Return a deterministic candidate-level derangement.

    A one-position roll over flattened points leaves almost every point inside
    its original candidate when each candidate contributes tens of contiguous
    points. Controls need to break candidate/evidence binding, so the unit of
    permutation is the candidate, not an adjacent point.
    """

    if len(candidates) < 2:
        return {}
    shift = 1 + int(seed) % (len(candidates) - 1)
    sources = candidates[-shift:] + candidates[:-shift]
    mapping = dict(zip(candidates, sources))
    if any(target == source for target, source in mapping.items()):
        raise RuntimeError("candidate control permutation contains a fixed point")
    return mapping


def shuffle_coordinates(
    local: Mapping[str, Any], *, seed: int = CONTROL_SEED
) -> dict[str, Any]:
    """Keep features fixed and transplant relative XYZ across candidates."""

    output = clone_tensors(dict(local))
    mask = output["local_point_mask"].bool()
    query = output["query_locs"][..., :3].unsqueeze(-2)
    relative = output["local_point_locs"] - query
    for batch_index in range(mask.shape[0]):
        candidates = [
            index
            for index in range(mask.shape[1])
            if bool(mask[batch_index, index].any())
        ]
        mapping = _candidate_derangement(
            candidates, seed=int(seed) + batch_index
        )
        if not mapping:
            # With only one evidence-bearing candidate there is no meaningful
            # candidate derangement. Remove coordinates only while preserving
            # PTv3 and semantics for an isolated fail-closed geometry control.
            for target_index in candidates:
                target_points = mask[batch_index, target_index].nonzero().flatten()
                output["local_point_locs"][batch_index, target_index, target_points] = (
                    query[batch_index, target_index]
                )
                output["local_point_distance"][
                    batch_index, target_index, target_points
                ] = 0
                output["local_shell_index"][
                    batch_index, target_index, target_points
                ] = 0
            continue
        for target_index, source_index in mapping.items():
            target_points = mask[batch_index, target_index].nonzero().flatten()
            source_points = mask[batch_index, source_index].nonzero().flatten()
            # Local caches are shell/KNN ordered. Position-wise copying would
            # preserve near/mid/far membership even across candidates, making
            # a shell-pooled model insensitive to this supposed control.
            coordinate_sources = torch.flip(source_points, dims=(0,))
            chosen = coordinate_sources[
                torch.arange(len(target_points), device=source_points.device)
                % len(coordinate_sources)
            ]
            shuffled = relative[batch_index, source_index, chosen].clone()
            output["local_point_locs"][batch_index, target_index, target_points] = (
                query[batch_index, target_index] + shuffled
            )
            distance = torch.linalg.vector_norm(shuffled.float(), dim=-1).to(
                output["local_point_distance"].dtype
            )
            output["local_point_distance"][
                batch_index, target_index, target_points
            ] = distance
            shell = torch.full_like(distance, 2, dtype=torch.long)
            shell[distance < 1.5] = 1
            shell[distance < 0.5] = 0
            output["local_shell_index"][
                batch_index, target_index, target_points
            ] = shell.to(output["local_shell_index"].dtype)
    _recompute_local_summary(output)
    return output


def shuffle_semantics(
    local: Mapping[str, Any], *, seed: int = CONTROL_SEED
) -> dict[str, Any]:
    """Keep XYZ/PTv3 fixed and transplant semantics across candidates."""

    output = clone_tensors(dict(local))
    valid = output["local_point_mask"].bool() & output["local_semantic_mask"].bool()
    source = clone_tensors(dict(local))
    for batch_index in range(valid.shape[0]):
        candidates = [
            index
            for index in range(valid.shape[1])
            if bool(valid[batch_index, index].any())
        ]
        mapping = _candidate_derangement(
            candidates, seed=int(seed) + batch_index
        )
        if not mapping:
            for target_index in candidates:
                target_points = valid[batch_index, target_index].nonzero().flatten()
                output["local_semantic_features"][
                    batch_index, target_index, target_points
                ] = 0
                if torch.is_tensor(
                    output.get("local_semantic_nearest_segment_distance_m")
                ):
                    output["local_semantic_nearest_segment_distance_m"][
                        batch_index, target_index, target_points
                    ] = 0
            continue
        for target_index, source_index in mapping.items():
            target_points = valid[batch_index, target_index].nonzero().flatten()
            source_points = valid[batch_index, source_index].nonzero().flatten()
            chosen = source_points[
                torch.arange(len(target_points), device=source_points.device)
                % len(source_points)
            ]
            for key in (
                "local_semantic_features",
                "local_semantic_nearest_segment_distance_m",
            ):
                if torch.is_tensor(output.get(key)):
                    output[key][batch_index, target_index, target_points] = source[key][
                        batch_index, source_index, chosen
                    ].to(output[key].dtype)
    _recompute_local_summary(output)
    return output


def transplant_local_memory(
    target: Mapping[str, Any], source: Mapping[str, Any], *, seed: int
) -> dict[str, Any]:
    """Transplant wrong-scene content with exact target evidence quantity."""
    output = zero_local_memory(target)
    target_valid = output["query_valid"][0].bool().nonzero().flatten()
    source_valid = source["query_valid"][0].bool().nonzero().flatten()
    if not len(target_valid) or not len(source_valid):
        return output
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    order = torch.randperm(len(source_valid), generator=generator).to(source_valid.device)
    source_order = source_valid[order].tolist()
    point_keys = (
        "local_backbone_features",
        "local_point_distance",
        "local_shell_index",
        "local_confidence",
        "local_observation_count",
        "local_age",
    )
    semantic_keys = (
        "local_semantic_features",
        "local_semantic_nearest_segment_distance_m",
    )
    for target_offset, target_index in enumerate(target_valid.tolist()):
        target_points = (
            target["local_point_mask"][0, target_index].bool().nonzero().flatten()
        )
        target_semantics = (
            (
                target["local_point_mask"][0, target_index].bool()
                & target["local_semantic_mask"][0, target_index].bool()
            )
            .nonzero()
            .flatten()
        )
        if not len(target_points):
            continue
        preferred = int(source_order[target_offset % len(source_order)])
        ranked_sources = [preferred] + [
            int(value) for value in source_order if int(value) != preferred
        ]
        source_index = next(
            (
                value
                for value in ranked_sources
                if int(source["local_point_mask"][0, value].bool().sum().item()) > 0
            ),
            None,
        )
        if source_index is None:
            continue
        source_points = (
            source["local_point_mask"][0, source_index].bool().nonzero().flatten()
        )
        chosen_points = source_points[
            torch.arange(len(target_points), device=source_points.device)
            % len(source_points)
        ]
        output["local_point_mask"][0, target_index, target_points] = True
        for key in point_keys:
            if torch.is_tensor(output.get(key)) and torch.is_tensor(source.get(key)):
                output[key][0, target_index, target_points] = source[key][
                    0, source_index, chosen_points
                ].to(output[key].dtype)
        relative = (
            source["local_point_locs"][0, source_index, chosen_points]
            - source["query_locs"][0, source_index, :3].unsqueeze(0)
        )
        output["local_point_locs"][0, target_index, target_points] = (
            output["query_locs"][0, target_index, :3].unsqueeze(0)
            + relative.to(output["local_point_locs"].dtype)
        )
        if len(target_semantics):
            semantic_source = next(
                (
                    value
                    for value in ranked_sources
                    if int(
                        (
                            source["local_point_mask"][0, value].bool()
                            & source["local_semantic_mask"][0, value].bool()
                        ).sum().item()
                    )
                    > 0
                ),
                None,
            )
            if semantic_source is not None:
                source_semantics = (
                    (
                        source["local_point_mask"][0, semantic_source].bool()
                        & source["local_semantic_mask"][0, semantic_source].bool()
                    )
                    .nonzero()
                    .flatten()
                )
                chosen_semantics = source_semantics[
                    torch.arange(
                        len(target_semantics), device=source_semantics.device
                    )
                    % len(source_semantics)
                ]
                output["local_semantic_mask"][
                    0, target_index, target_semantics
                ] = True
                for key in semantic_keys:
                    if torch.is_tensor(output.get(key)) and torch.is_tensor(
                        source.get(key)
                    ):
                        output[key][0, target_index, target_semantics] = source[key][
                            0, semantic_source, chosen_semantics
                        ].to(output[key].dtype)
    _recompute_local_summary(output)
    if not torch.equal(
        output["local_point_mask"].sum(dim=-1),
        target["local_point_mask"].sum(dim=-1),
    ):
        raise RuntimeError("wrong-scene transplant changed per-candidate point counts")
    if not torch.equal(
        (
            output["local_point_mask"].bool()
            & output["local_semantic_mask"].bool()
        ).sum(dim=-1),
        (
            target["local_point_mask"].bool()
            & target["local_semantic_mask"].bool()
        ).sum(dim=-1),
    ):
        raise RuntimeError("wrong-scene transplant changed semantic coverage counts")
    return output


def shuffled_local_memory(local: Mapping[str, Any], *, seed: int) -> dict[str, Any]:
    valid_count = int(local["query_valid"][0].bool().sum().item())
    if valid_count < 2:
        return zero_local_memory(local)
    # A different seed is fixed independently of the training seed.  Rolling
    # by at least one also guarantees that no "shuffle" degenerates to identity.
    shift = 1 + int(seed) % (valid_count - 1)
    source = clone_tensors(dict(local))
    source_indices = torch.arange(valid_count, device=local["query_valid"].device)
    source_indices = torch.roll(source_indices, shifts=shift)
    output = zero_local_memory(local)
    copied_keys = (
        "local_backbone_features",
        "local_point_distance",
        "local_point_mask",
        "local_shell_index",
        "local_confidence",
        "local_semantic_features",
        "local_semantic_mask",
        "local_semantic_nearest_segment_distance_m",
        "local_observation_count",
        "local_age",
    )
    for target_index, source_index in enumerate(source_indices.tolist()):
        for key in copied_keys:
            if torch.is_tensor(output.get(key)) and torch.is_tensor(source.get(key)):
                output[key][0, target_index] = source[key][0, source_index]
        relative = (
            source["local_point_locs"][0, source_index]
            - source["query_locs"][0, source_index, :3].unsqueeze(0)
        )
        output["local_point_locs"][0, target_index] = (
            output["query_locs"][0, target_index, :3].unsqueeze(0) + relative
        )
    _recompute_local_summary(output)
    return output


def supervised_loss(
    output: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    return ground_supervised_loss(output["ground_logits"], targets) + F.cross_entropy(
        output["decision_logits"], targets["decision"]
    )


def ground_supervised_loss(
    logits: torch.Tensor, targets: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Use MTU3D's official BCE for v86 multi-positive grounding labels."""

    multi = targets.get("ground_multi_positive")
    if multi is not None and bool(multi.bool().all().item()):
        mask = targets["ground_mask"].to(device=logits.device)
        if mask.shape != logits.shape:
            raise ValueError("multi-positive grounding mask/logit shapes differ")
        return F.binary_cross_entropy_with_logits(logits, mask.float())
    return F.cross_entropy(logits, targets["ground"])


def multi_positive_listwise_loss(
    logits: torch.Tensor, targets: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Negative log probability mass assigned to any valid positive.

    Unlike unweighted BCE, this objective cannot be reduced merely by pushing
    every candidate negative when positives are sparse.  It directly matches
    MTU3D's any-positive top-1 evaluation while retaining all positive labels.
    """

    positive = targets["ground_mask"].bool()
    if positive.shape != logits.shape:
        raise ValueError("listwise grounding mask/logit shapes differ")
    valid = torch.isfinite(logits)
    candidate_mask = targets.get("ground_candidate_mask")
    if candidate_mask is not None:
        if candidate_mask.shape != logits.shape:
            raise ValueError("ground candidate-class mask/logit shapes differ")
        valid &= candidate_mask.bool()
    positive &= valid
    if not bool(positive.any(dim=-1).all()) or not bool(valid.any(dim=-1).all()):
        raise ValueError("listwise grounding needs finite candidates and positives")
    all_mass = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1)
    positive_mass = torch.logsumexp(
        logits.masked_fill(~positive, -torch.inf), dim=-1
    )
    return (all_mass - positive_mass).mean()


def multi_positive_max_listwise_loss(
    logits: torch.Tensor, targets: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Top-1-aligned multi-instance loss using the strongest valid positive."""

    positive = targets["ground_mask"].bool()
    if positive.shape != logits.shape:
        raise ValueError("max-listwise grounding mask/logit shapes differ")
    valid = torch.isfinite(logits)
    candidate_mask = targets.get("ground_candidate_mask")
    if candidate_mask is not None:
        if candidate_mask.shape != logits.shape:
            raise ValueError("ground candidate-class mask/logit shapes differ")
        valid &= candidate_mask.bool()
    positive &= valid
    if not bool(positive.any(dim=-1).all()) or not bool(valid.any(dim=-1).all()):
        raise ValueError("max-listwise grounding needs candidates and positives")
    all_mass = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1)
    positive_peak = logits.masked_fill(~positive, -torch.inf).amax(dim=-1)
    return (all_mass - positive_peak).mean()


def multi_positive_top1_margin_loss(
    logits: torch.Tensor,
    targets: Mapping[str, torch.Tensor],
    *,
    margin: float,
) -> torch.Tensor:
    """Require the strongest legal positive to beat the strongest class peer."""

    positive = targets["ground_mask"].bool()
    if positive.shape != logits.shape:
        raise ValueError("top1-margin grounding mask/logit shapes differ")
    valid = torch.isfinite(logits)
    candidate_mask = targets.get("ground_candidate_mask")
    if candidate_mask is not None:
        if candidate_mask.shape != logits.shape:
            raise ValueError("ground candidate-class mask/logit shapes differ")
        valid &= candidate_mask.bool()
    positive &= valid
    negative = valid & ~positive
    usable = positive.any(dim=-1) & negative.any(dim=-1)
    if not bool(usable.any()):
        return logits.sum() * 0.0
    positive_peak = logits.masked_fill(~positive, -torch.inf).amax(dim=-1)
    negative_peak = logits.masked_fill(~negative, -torch.inf).amax(dim=-1)
    return F.relu(
        float(margin) - positive_peak[usable] + negative_peak[usable]
    ).mean()


def raw_supervised_loss(
    output: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    return F.cross_entropy(
        output["ptv3_raw_ground_logits"], targets["ground"]
    ) + F.cross_entropy(output["ptv3_raw_decision_logits"], targets["decision"])


def hardest_negative_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    """Penalize a target that is not above its hardest finite rival."""

    if logits.ndim != 2:
        raise ValueError("ranking logits must be two-dimensional")
    valid = torch.isfinite(logits)
    if target.shape == logits.shape:
        positives = target.bool() & valid
        negatives = (~target.bool()) & valid
        if not bool(positives.any(dim=-1).all()):
            raise ValueError("every multi-positive row needs a finite positive")
        # Official BCE supervises every positive.  Use the weakest positive
        # for the auxiliary margin so none is pushed below the best negative.
        target_logit = logits.masked_fill(
            ~positives, torch.finfo(logits.dtype).max
        ).amin(-1)
    elif target.shape == (logits.shape[0],):
        target_logit = logits.gather(1, target[:, None]).squeeze(1)
        negatives = valid.clone()
        negatives.scatter_(1, target[:, None], False)
    else:
        raise ValueError("ranking logits/target shapes do not match")
    usable = negatives.any(dim=-1) & torch.isfinite(target_logit)
    if not bool(usable.any()):
        return logits.sum() * 0.0
    hardest = logits.masked_fill(
        ~negatives, torch.finfo(logits.dtype).min
    ).amax(-1)
    return F.relu(float(margin) - target_logit[usable] + hardest[usable]).mean()


def baseline_consistency_loss(
    baseline: Mapping[str, torch.Tensor], output: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    losses = []
    for key in ("ground_logits", "decision_logits"):
        student = output[key]
        teacher = baseline[key].detach()
        for batch_index in range(student.shape[0]):
            valid = torch.isfinite(student[batch_index]) & torch.isfinite(
                teacher[batch_index]
            )
            if bool(valid.any()):
                losses.append(
                    F.kl_div(
                        F.log_softmax(student[batch_index][valid], dim=-1),
                        F.softmax(teacher[batch_index][valid], dim=-1),
                        reduction="sum",
                    )
                )
    if not losses:
        raise RuntimeError("no finite logits for control consistency")
    return torch.stack(losses).mean()


def logits_bitwise_equal(
    first: Mapping[str, torch.Tensor],
    second: Mapping[str, torch.Tensor],
) -> bool:
    """Require exact equality for the two logits that drive navigation."""

    return all(
        key in first
        and key in second
        and first[key].shape == second[key].shape
        and torch.equal(first[key], second[key])
        for key in ("ground_logits", "decision_logits")
    )


def new_metrics() -> dict[str, float]:
    return {"count": 0, "loss": 0.0, "ground": 0.0, "decision": 0.0, "joint": 0.0}


def update_metrics(
    metrics: dict[str, float],
    output: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
) -> None:
    ground = bool(torch.equal(output["ground_logits"].argmax(-1), targets["ground"]))
    decision = bool(
        torch.equal(output["decision_logits"].argmax(-1), targets["decision"])
    )
    metrics["count"] += 1
    metrics["loss"] += float(supervised_loss(output, targets).detach().cpu())
    metrics["ground"] += float(ground)
    metrics["decision"] += float(decision)
    metrics["joint"] += float(ground and decision)


def finalize_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    count = max(int(metrics["count"]), 1)
    return {
        "sample_count": int(metrics["count"]),
        "mean_loss": float(metrics["loss"] / count),
        "ground_accuracy": float(metrics["ground"] / count),
        "decision_accuracy": float(metrics["decision"] / count),
        "joint_accuracy": float(metrics["joint"] / count),
    }


def paired_effect_summary(
    correct: list[Mapping[str, Any]],
    comparator: list[Mapping[str, Any]],
    *,
    seed: int,
    bootstrap_samples: int = V31_SCENE_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Summarize a pre-paired counterfactual; positive values favour correct points.

    Decisions from one Habitat scene are correlated, so uncertainty is
    estimated by resampling scene means rather than pretending every cached
    decision is independent.
    """

    if len(correct) != len(comparator) or not correct:
        raise ValueError("paired causal effects require equal non-empty records")
    scene_loss: dict[str, list[float]] = {}
    loss_margin = []
    ground_gain = []
    decision_gain = []
    joint_gain = []
    prediction_changed = []
    corrected = []
    broken = []
    for good, control in zip(correct, comparator):
        if str(good["identity"]) != str(control["identity"]):
            raise RuntimeError("counterfactual condition identity drift")
        scene = str(good["scene_id"])
        delta_loss = float(control["loss"]) - float(good["loss"])
        scene_loss.setdefault(scene, []).append(delta_loss)
        loss_margin.append(delta_loss)
        ground_gain.append(float(good["ground_correct"]) - float(control["ground_correct"]))
        decision_gain.append(
            float(good["decision_correct"]) - float(control["decision_correct"])
        )
        joint_gain.append(float(good["joint_correct"]) - float(control["joint_correct"]))
        changed = int(good["ground_prediction"] != control["ground_prediction"])
        prediction_changed.append(changed)
        corrected.append(
            int(bool(good["ground_correct"]) and not bool(control["ground_correct"]))
        )
        broken.append(
            int(not bool(good["ground_correct"]) and bool(control["ground_correct"]))
        )
    scene_means = np.asarray(
        [np.mean(scene_loss[scene]) for scene in sorted(scene_loss)], dtype=np.float64
    )
    rng = np.random.default_rng(int(seed))
    samples = scene_means[
        rng.integers(
            0,
            len(scene_means),
            size=(int(bootstrap_samples), len(scene_means)),
        )
    ].mean(axis=1)
    return {
        "count": len(correct),
        "scene_count": len(scene_means),
        "loss_margin_positive_means_correct_better": float(np.mean(loss_margin)),
        "loss_margin_scene_mean": float(scene_means.mean()),
        "loss_margin_scene_bootstrap_ci95": {
            "low": float(np.quantile(samples, 0.025)),
            "high": float(np.quantile(samples, 0.975)),
            "samples": int(bootstrap_samples),
            "unit": "scene_mean",
        },
        "ground_accuracy_gain": float(np.mean(ground_gain)),
        "decision_accuracy_gain": float(np.mean(decision_gain)),
        "joint_accuracy_gain": float(np.mean(joint_gain)),
        "ground_prediction_change_rate": float(np.mean(prediction_changed)),
        "ground_corrected_rate": float(np.mean(corrected)),
        "ground_broken_rate": float(np.mean(broken)),
        "ground_net_correction_rate": float(np.mean(corrected) - np.mean(broken)),
    }


def trainable_state(system: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable(system: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    named = dict(system.named_parameters())
    expected = {name for name, value in named.items() if value.requires_grad}
    if set(state) != expected:
        raise RuntimeError("adapter state does not match trainable parameters")
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device))


class CachedFrozenPTV3(nn.Module):
    """Type-compatible marker; real frozen PTv3 ran during online capture."""

    retain_high_resolution_cache = True

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Identity()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--stage2-checkpoint-profile",
        choices=("ovon", "pretrain_all", "sg3d"),
        default="ovon",
    )
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--information-probe-checkpoint",
        type=Path,
        help=(
            "required by v34: frozen category-conditioned PTv3 mean+max probe "
            "trained on the official train split only"
        ),
    )
    parser.add_argument(
        "--task-adapter",
        type=Path,
        help=(
            "optional frozen point-free MTU3D task/STOP adapter applied as the "
            "shared baseline before the point residual (required by VLN v31)"
        ),
    )
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--selection-interval", type=int, default=100)
    parser.add_argument("--selection-scene-count", type=int, default=4)
    parser.add_argument(
        "--fold-count",
        type=int,
        default=1,
        help=(
            "fixed scene-level OOF audit; external fold i is evaluated only "
            "after training and fold (i+1) is used for checkpoint selection"
        ),
    )
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--adapter-lr", type=float, default=1.0e-4)
    parser.add_argument("--gate-lr", type=float, default=5.0e-4)
    parser.add_argument("--raw-aux-weight", type=float, default=0.5)
    parser.add_argument("--control-consistency-weight", type=float, default=0.25)
    parser.add_argument("--causal-contrast-weight", type=float, default=0.25)
    parser.add_argument("--causal-margin", type=float, default=0.02)
    parser.add_argument("--point-aux-weight", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.5)
    parser.add_argument("--aux-control-contrast-weight", type=float, default=1.0)
    parser.add_argument(
        "--skip-final-training-metrics",
        action="store_true",
        help=(
            "probe-only speed option; keeps full held-out selection controls, "
            "checkpoint selection, and frozen-state audit"
        ),
    )
    parser.add_argument(
        "--adapter-version",
        choices=(
            "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v41", "v42"
        ),
        default="v26",
        help="v27 applies candidate-local evidence directly to frozen MTU3D logits",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in (
        "project_root",
        "mtu3d_root",
        "stage2_checkpoint",
        "sonata_checkpoint",
        "output_dir",
    ):
        setattr(args, key, getattr(args, key).resolve())
    args.label = [path.resolve() for path in args.label]
    if args.task_adapter is not None:
        args.task_adapter = args.task_adapter.resolve()
    if args.information_probe_checkpoint is not None:
        args.information_probe_checkpoint = args.information_probe_checkpoint.resolve()
    if (args.adapter_version == "v34") != (
        args.information_probe_checkpoint is not None
    ):
        raise ValueError(
            "--information-probe-checkpoint is required exactly for adapter v34"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(args.steps, args.selection_interval) < 1:
        raise ValueError("training steps and selection interval must be positive")
    if min(args.adapter_lr, args.gate_lr) <= 0:
        raise ValueError("learning rates must be positive")
    if min(
        args.point_aux_weight,
        args.ranking_weight,
        args.aux_control_contrast_weight,
    ) < 0 or args.ranking_margin <= 0:
        raise ValueError("auxiliary weights must be non-negative and margin positive")

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [str(args.project_root), str(args.mtu3d_root)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory import (
        MTU3DPTV3CandidateMemorySystem,
        candidate_memory_optimizer_groups,
        configure_frozen_candidate_memory_training,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v32 import (
        MTU3DPTV3CandidateMemoryV32System,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v33 import (
        MTU3DPTV3CandidateMemoryV33System,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v34 import (
        MTU3DPTV3CandidateMemoryV34System,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_logit_residual import (
        MTU3DPTV3CandidateLogitResidualSystem,
    )
    from nav3r.integration.mtu3d_frozen_task_adapter import (
        load_frozen_mtu3d_task_adapter,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("candidate-local adapter training requires CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # cuBLAS is made deterministic by the launcher before Python starts.
    # Force scaled-dot-product attention onto the deterministic math backend;
    # flash/memory-efficient CUDA attention otherwise only emits a warning and
    # silently weakens exact seed reproducibility.
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device("cuda:0")

    rows = cap_rows_per_scene(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    teacher_schemas = sorted({str(row["schema"]) for row in rows})
    if len(teacher_schemas) != 1:
        raise RuntimeError(f"mixed task teacher schemas: {teacher_schemas}")
    external_rows: list[dict[str, Any]] = []
    oof_protocol = None
    if args.fold_count > 1:
        training_rows, selection_rows, external_rows, oof_protocol = (
            choose_scene_oof_split(rows, args.fold_count, args.fold_index)
        )
    else:
        if args.fold_index != 0:
            raise ValueError("fold-index must be zero when fold-count is one")
        training_rows, selection_rows = choose_scene_split(
            rows, args.selection_scene_count
        )
    training_scenes = sorted({str(row["scene_id"]) for row in training_rows})
    selection_scenes = sorted({str(row["scene_id"]) for row in selection_rows})
    external_scenes = sorted({str(row["scene_id"]) for row in external_rows})
    split_scene_sets = [
        set(training_scenes), set(selection_scenes), set(external_scenes)
    ]
    if any(
        split_scene_sets[left] & split_scene_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("scene leakage between train, selection, and external")

    cfg = OmegaConf.load(
        args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml"
    )
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=(
            MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS
            if args.stage2_checkpoint_profile in {"ovon", "sg3d"}
            else ()
        ),
    )
    checkpoint_report["declared_profile"] = args.stage2_checkpoint_profile
    navigation_model.eval().to(device)
    information_probe_payload = None
    information_probe_categories: list[str] = []
    information_probe_weight = None
    information_probe_sha256 = None
    if args.adapter_version == "v34":
        information_probe_payload = torch.load(
            args.information_probe_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        expected_probe_schema = (
            "nav3r-frozen-ptv3-candidate-linear-information-probe/v32"
        )
        if information_probe_payload.get("schema") != expected_probe_schema:
            raise ValueError("v34 information-probe schema mismatch")
        information_probe_categories = [
            str(value) for value in information_probe_payload.get("categories", [])
        ]
        information_probe_weight = information_probe_payload.get(
            "state_dict", {}
        ).get("weight.weight")
        if information_probe_weight is None:
            raise ValueError("v34 information probe lacks weight.weight")
        if tuple(information_probe_weight.shape) != (
            len(information_probe_categories),
            2 * 1088,
        ):
            raise ValueError("v34 information-probe tensor shape mismatch")
        row_categories = {str(row["object_category"]) for row in rows}
        if not row_categories <= set(information_probe_categories):
            raise ValueError("v34 information probe does not cover all training categories")
        information_probe_sha256 = sha256_file(args.information_probe_checkpoint)
    information_probe_category_to_index = {
        name: index for index, name in enumerate(information_probe_categories)
    }
    if args.adapter_version in {"v27", "v28", "v29", "v30", "v31", "v41", "v42"}:
        system = MTU3DPTV3CandidateLogitResidualSystem(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            hidden_size=768,
            num_heads=12,
            # Online MTU3D accumulates stage-1 segment embeddings in 768-D
            # ``mv_seg_fts`` (the raw DINOv2 patch encoder is 1024-D before
            # stage-1 projection).  The cache audit checks this contract.
            semantic_feature_dim=(
                768
                if args.adapter_version in {"v28", "v29", "v30", "v31", "v41", "v42"}
                else None
            ),
            semantic_features_preencoded_by_mtu3d=(
                args.adapter_version in {"v29", "v30", "v31", "v41", "v42"}
            ),
            compatibility_rank=(32 if args.adapter_version == "v30" else None),
            causal_cross_attention_rank=(
                64 if args.adapter_version == "v31" else None
            ),
            final_query_lora_rank=(
                8 if args.adapter_version in {"v41", "v42"} else None
            ),
            final_query_point_auxiliary=(args.adapter_version == "v42"),
        ).to(device)
    elif args.adapter_version == "v34":
        system = MTU3DPTV3CandidateMemoryV34System(
            CachedFrozenPTV3(),
            navigation_model,
            category_probe_weight=information_probe_weight,
            categories=information_probe_categories,
            probe_checkpoint_sha256=information_probe_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            lora_rank=8,
        ).to(device)
    elif args.adapter_version == "v33":
        system = MTU3DPTV3CandidateMemoryV33System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            lora_rank=8,
            auxiliary_rank=64,
        ).to(device)
    elif args.adapter_version == "v32":
        system = MTU3DPTV3CandidateMemoryV32System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
        ).to(device)
    else:
        system = MTU3DPTV3CandidateMemorySystem(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=None,
            layer_index=2,
        ).to(device)
    trainable_report = configure_frozen_candidate_memory_training(system)
    frozen_mtu3d_state_sha256_before = frozen_module_state_sha256(
        system.navigation_model
    )
    task_adapter = None
    task_adapter_payload = None
    if args.task_adapter is not None:
        task_adapter, task_adapter_payload = load_frozen_mtu3d_task_adapter(
            str(args.task_adapter),
            device=device,
            expected_stage2_sha256=sha256_file(args.stage2_checkpoint),
        )
    system.train()
    system.navigation_model.eval()
    optimizer = torch.optim.AdamW(
        candidate_memory_optimizer_groups(
            system, adapter_lr=args.adapter_lr, gate_lr=args.gate_lr
        ),
        weight_decay=0.0,
    )
    wrong_modes = ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
    wrong_training = {
        mode: build_wrong_mapping(training_rows, replica)
        for replica, mode in enumerate(wrong_modes, start=1)
    }
    wrong_selection = {
        mode: build_wrong_mapping(selection_rows, replica)
        for replica, mode in enumerate(wrong_modes, start=1)
    }
    wrong_external = (
        {
            mode: build_wrong_mapping(external_rows, replica)
            for replica, mode in enumerate(wrong_modes, start=1)
        }
        if external_rows
        else {}
    )
    control_modes = (
        (*CONTROL_MODES, *V30_EXTRA_CONTROL_MODES)
        if args.adapter_version in {"v30", "v31", "v32", "v33", "v34", "v41", "v42"}
        else CONTROL_MODES
    )

    def shared_baseline(
        batch: Mapping[str, Any], baseline: Mapping[str, torch.Tensor]
    ) -> dict[str, Any]:
        if args.adapter_version in {"v27", "v28", "v29", "v30", "v31", "v41", "v42"}:
            baseline = system._baseline_with_query(batch, baseline)
        else:
            baseline = dict(baseline)
        if task_adapter is not None:
            baseline = task_adapter.apply(baseline, batch, gate_mode="public")
            if args.adapter_version in {"v32", "v33", "v34"}:
                # Keep the frozen task residual identical for baseline,
                # correct points, and every control.  It must not become an
                # indirect trainable/readout path for point-conditioned query
                # features in the VLN-CE experiment.
                baseline["_nav3r_shared_task_ground_delta"] = baseline[
                    "mtu3d_task_ground_delta"
                ].detach()
                baseline["_nav3r_shared_task_decision_delta"] = baseline[
                    "mtu3d_task_decision_delta"
                ].detach()
        return dict(baseline)

    def apply_shared_point_free_task_delta(
        output: Mapping[str, Any], baseline: Mapping[str, Any]
    ) -> dict[str, Any]:
        if args.adapter_version not in {"v32", "v33", "v34"} or task_adapter is None:
            return dict(output)
        ground_delta = baseline["_nav3r_shared_task_ground_delta"]
        decision_delta = baseline["_nav3r_shared_task_decision_delta"]
        result = dict(output)
        result["ground_logits"] = result["ground_logits"] + ground_delta
        result["og3d_logits"] = result["ground_logits"]
        result["decision_logits"] = result["decision_logits"] + decision_delta
        if "ptv3_raw_ground_logits" in result:
            result["ptv3_raw_ground_logits"] = (
                result["ptv3_raw_ground_logits"] + ground_delta
            )
        if "ptv3_raw_og3d_logits" in result:
            result["ptv3_raw_og3d_logits"] = result["ptv3_raw_ground_logits"]
        if "ptv3_raw_decision_logits" in result:
            result["ptv3_raw_decision_logits"] = (
                result["ptv3_raw_decision_logits"] + decision_delta
            )
        result["nav3r_shared_point_free_task_delta"] = True
        return result

    def control_for(
        mode: str,
        local: Mapping[str, Any],
        rows_for_split: list[dict[str, Any]],
        wrong_mapping: Mapping[str, Mapping[int, int]],
        row_index: int,
    ) -> dict[str, Any]:
        if mode == "zero_point_evidence":
            return zero_local_memory(local)
        if mode == "ptv3_backbone_zero":
            return zero_ptv3_backbone(local)
        if mode == "semantic_zero":
            return zero_semantics(local)
        if mode == "coordinate_shuffle":
            return shuffle_coordinates(local, seed=CONTROL_SEED + row_index)
        if mode == "semantic_shuffle":
            return shuffle_semantics(local, seed=CONTROL_SEED + row_index)
        if mode == "candidate_binding_shuffle":
            return shuffled_local_memory(
                local, seed=CONTROL_SEED + row_index
            )
        if mode not in wrong_mapping:
            raise ValueError(f"unknown causal control mode: {mode}")
        wrong_payload = load_payload(
            rows_for_split[wrong_mapping[mode][row_index]]
        )
        wrong_local = nested_to(wrong_payload["local_memory"], device)
        return transplant_local_memory(
            local,
            wrong_local,
            seed=CONTROL_SEED + row_index,
        )

    @torch.no_grad()
    def evaluate(
        split_rows: list[dict[str, Any]],
        wrong_mapping: Mapping[str, Mapping[int, int]],
    ) -> dict[str, Any]:
        system.eval()
        metrics = {
            name: new_metrics() for name in ("baseline", "correct", *control_modes)
        }
        paired_records = {
            name: [] for name in ("baseline", "correct", *control_modes)
        }
        consistency = {mode: 0.0 for mode in control_modes}
        coverage = {mode: 0.0 for mode in ("correct", *control_modes)}
        exact_logit_match_to_baseline = {
            name: 0 for name in ("correct", *control_modes)
        }
        cached_baseline_recompute_exact = 0
        records = []
        for index, row in enumerate(split_rows):
            batch, local, targets, baseline = load_decision(row, device)
            if args.adapter_version == "v34":
                batch["nav3r_goal_category_index"] = torch.tensor(
                    [information_probe_category_to_index[str(row["object_category"])]],
                    dtype=torch.long,
                    device=device,
                )
            # Recreate the frozen final candidate query once per cached
            # decision, apply the optional point-free shared task baseline,
            # then reuse it across correct and every point control.
            baseline = shared_baseline(batch, baseline)
            if args.adapter_version in {"v32", "v33", "v34"}:
                recomputed_baseline = system.navigation_model(
                    clone_tensors(dict(batch))
                )
                if task_adapter is not None:
                    recomputed_baseline = task_adapter.apply(
                        recomputed_baseline, batch, gate_mode="public"
                    )
                if not logits_bitwise_equal(recomputed_baseline, baseline):
                    raise RuntimeError(
                        "cached baseline logits differ from the current frozen "
                        "MTU3D no-hook forward"
                    )
                cached_baseline_recompute_exact += 1
            outputs = {
                "baseline": baseline,
                "correct": apply_shared_point_free_task_delta(
                    system.forward_public_from_local_memory(
                        batch, local, baseline_output=baseline
                    ),
                    baseline,
                ),
            }
            memories = {"correct": local}
            for mode in control_modes:
                memories[mode] = control_for(
                    mode, local, split_rows, wrong_mapping, index
                )
                outputs[mode] = apply_shared_point_free_task_delta(
                    system.forward_public_from_local_memory(
                        batch, memories[mode], baseline_output=baseline
                    ),
                    baseline,
                )
                consistency[mode] += float(
                    baseline_consistency_loss(baseline, outputs[mode]).cpu()
                )
            for name in ("correct", *control_modes):
                exact_logit_match_to_baseline[name] += int(
                    logits_bitwise_equal(outputs[name], baseline)
                )
            for name, output in outputs.items():
                update_metrics(metrics[name], output, targets)
                ground_prediction = int(output["ground_logits"].argmax(-1)[0].item())
                decision_prediction = int(
                    output["decision_logits"].argmax(-1)[0].item()
                )
                ground_target = int(targets["ground"][0].item())
                decision_target = int(targets["decision"][0].item())
                ground_correct = int(ground_prediction == ground_target)
                decision_correct = int(decision_prediction == decision_target)
                paired_records[name].append(
                    {
                        "identity": (
                            f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
                        ),
                        "scene_id": str(row["scene_id"]),
                        "loss": float(supervised_loss(output, targets).detach().cpu()),
                        "ground_prediction": ground_prediction,
                        "decision_prediction": decision_prediction,
                        "ground_correct": ground_correct,
                        "decision_correct": decision_correct,
                        "joint_correct": int(ground_correct and decision_correct),
                    }
                )
                if name != "baseline":
                    valid = batch["query_pad_masks"].bool()
                    local_has = memories[name]["local_has_evidence"].bool()
                    coverage[name] += float((valid & local_has).sum().item()) / max(
                        int(valid.sum().item()), 1
                    )
            records.append(
                {
                    "scene_id": str(row["scene_id"]),
                    "episode_identity_sha256": str(row["episode_identity_sha256"]),
                    "decision_index": int(row["decision_index"]),
                    "decision_label": int(row["decision_label"]),
                    "target_candidate_index": int(row["target_candidate_index"]),
                }
            )
        finalized = {name: finalize_metrics(value) for name, value in metrics.items()}
        count = max(len(split_rows), 1)
        for name in coverage:
            finalized[name]["candidate_coverage_rate"] = coverage[name] / count
        for name in exact_logit_match_to_baseline:
            finalized[name]["exact_logit_match_to_baseline_rate"] = (
                exact_logit_match_to_baseline[name] / count
            )
        control_mean = {
            key: sum(finalized[mode][key] for mode in control_modes)
            / len(control_modes)
            for key in (
                "mean_loss",
                "ground_accuracy",
                "decision_accuracy",
                "joint_accuracy",
                "candidate_coverage_rate",
            )
        }
        consistency_mean = {
            mode: consistency[mode] / count for mode in control_modes
        }
        paired_effects = {
            "correct_vs_baseline": paired_effect_summary(
                paired_records["correct"],
                paired_records["baseline"],
                seed=CONTROL_SEED,
            )
        }
        for offset, mode in enumerate(control_modes, start=1):
            paired_effects[f"correct_vs_{mode}"] = paired_effect_summary(
                paired_records["correct"],
                paired_records[mode],
                seed=CONTROL_SEED + offset,
            )
        causal_gate = {
            "correct_loss_below_baseline": (
                finalized["correct"]["mean_loss"]
                < finalized["baseline"]["mean_loss"] - 1.0e-4
            ),
            "correct_loss_below_fixed_control_mean": (
                finalized["correct"]["mean_loss"]
                < control_mean["mean_loss"] - 1.0e-4
            ),
            "correct_loss_below_each_fixed_control": all(
                finalized["correct"]["mean_loss"]
                < finalized[mode]["mean_loss"] - 1.0e-4
                for mode in control_modes
            ),
            "correct_ground_not_below_baseline": (
                finalized["correct"]["ground_accuracy"]
                >= finalized["baseline"]["ground_accuracy"]
            ),
            "correct_joint_not_below_baseline": (
                finalized["correct"]["joint_accuracy"]
                >= finalized["baseline"]["joint_accuracy"]
            ),
        }
        if args.adapter_version in {
            "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v41", "v42"
        }:
            # A direct residual is useful only if it actually changes correct
            # candidate rankings on held-out train scenes.  Loss-only gains are
            # insufficient because v26 showed they need not improve actions.
            causal_gate.update(
                {
                    "correct_ground_above_baseline": (
                        finalized["correct"]["ground_accuracy"]
                        > finalized["baseline"]["ground_accuracy"]
                    ),
                    "correct_ground_not_below_each_fixed_control": all(
                        finalized["correct"]["ground_accuracy"]
                        >= finalized[mode]["ground_accuracy"]
                        for mode in control_modes
                    ),
                    "correct_joint_not_below_each_fixed_control": all(
                        finalized["correct"]["joint_accuracy"]
                        >= finalized[mode]["joint_accuracy"]
                        for mode in control_modes
                    ),
                }
            )
        if args.adapter_version in {"v31", "v32", "v33", "v34", "v41", "v42"}:
            baseline_gain = (
                finalized["baseline"]["mean_loss"]
                - finalized["correct"]["mean_loss"]
            )
            control_loss_margins = {
                mode: finalized[mode]["mean_loss"]
                - finalized["correct"]["mean_loss"]
                for mode in control_modes
            }
            required_control_margin = max(
                V31_MIN_ABSOLUTE_CONTROL_LOSS_MARGIN,
                V31_MIN_CONTROL_FRACTION_OF_BASELINE_LOSS_GAIN
                * max(float(baseline_gain), 0.0),
            )
            control_ground_gains = {
                mode: finalized["correct"]["ground_accuracy"]
                - finalized[mode]["ground_accuracy"]
                for mode in control_modes
            }
            control_joint_gains = {
                mode: finalized["correct"]["joint_accuracy"]
                - finalized[mode]["joint_accuracy"]
                for mode in control_modes
            }
            architecture_audit = system.point_memory_adapter.audit()
            exact_ptv3_zero = all(
                finalized["ptv3_backbone_zero"][key]
                == finalized["baseline"][key]
                for key in (
                    "mean_loss",
                    "ground_accuracy",
                    "decision_accuracy",
                    "joint_accuracy",
                )
            ) and (
                finalized["ptv3_backbone_zero"][
                    "exact_logit_match_to_baseline_rate"
                ]
                == 1.0
            )
            exact_no_points = (
                finalized["zero_point_evidence"][
                    "exact_logit_match_to_baseline_rate"
                ]
                == 1.0
            )
            strict_point_use_gate = {
                "ptv3_is_the_only_attention_value_source": (
                    str(architecture_audit.get("attention_value_source", ""))
                    .startswith("frozen_ptv3_backbone_only")
                ),
                "ptv3_backbone_zero_is_exact_baseline": exact_ptv3_zero,
                "no_points_is_exact_baseline": exact_no_points,
                "cached_baseline_matches_recomputed_frozen_mtu3d": (
                    cached_baseline_recompute_exact == len(split_rows)
                    if args.adapter_version in {"v32", "v33", "v34"}
                    else True
                ),
                "ground_gain_over_baseline_at_least_2pp": (
                    paired_effects["correct_vs_baseline"]["ground_accuracy_gain"]
                    >= V31_MIN_GROUND_GAIN_OVER_BASELINE
                ),
                "joint_gain_over_baseline_at_least_0p5pp": (
                    paired_effects["correct_vs_baseline"]["joint_accuracy_gain"]
                    >= V31_MIN_JOINT_GAIN_OVER_BASELINE
                ),
                "ground_prediction_change_rate_at_least_3pct": (
                    paired_effects["correct_vs_baseline"][
                        "ground_prediction_change_rate"
                    ]
                    >= V31_MIN_GROUND_PREDICTION_CHANGE_RATE
                ),
                "correct_loss_margin_is_material_vs_every_control": all(
                    margin >= required_control_margin
                    for margin in control_loss_margins.values()
                ),
                "correct_ground_gain_at_least_1pp_vs_every_control": all(
                    gain >= V31_MIN_GROUND_GAIN_OVER_EACH_CONTROL
                    for gain in control_ground_gains.values()
                ),
                "correct_joint_gain_at_least_0p5pp_vs_every_control": all(
                    gain >= V31_MIN_JOINT_GAIN_OVER_EACH_CONTROL
                    for gain in control_joint_gains.values()
                ),
                "scene_bootstrap_loss_margin_low_above_zero_every_control": all(
                    paired_effects[f"correct_vs_{mode}"][
                        "loss_margin_scene_bootstrap_ci95"
                    ]["low"]
                    > 0.0
                    for mode in control_modes
                ),
                "scene_bootstrap_loss_gain_low_above_zero_vs_baseline": (
                    paired_effects["correct_vs_baseline"][
                        "loss_margin_scene_bootstrap_ci95"
                    ]["low"]
                    > 0.0
                ),
            }
            strict_point_use_gate["passed"] = all(strict_point_use_gate.values())
            causal_gate["strict_point_use_gate"] = strict_point_use_gate
            causal_gate[
                f"strict_thresholds_predeclared_before_{args.adapter_version}_training"
            ] = {
                "minimum_ground_gain_over_baseline": V31_MIN_GROUND_GAIN_OVER_BASELINE,
                "minimum_joint_gain_over_baseline": V31_MIN_JOINT_GAIN_OVER_BASELINE,
                "minimum_ground_gain_over_each_control": V31_MIN_GROUND_GAIN_OVER_EACH_CONTROL,
                "minimum_joint_gain_over_each_control": V31_MIN_JOINT_GAIN_OVER_EACH_CONTROL,
                "minimum_control_fraction_of_baseline_loss_gain": V31_MIN_CONTROL_FRACTION_OF_BASELINE_LOSS_GAIN,
                "minimum_absolute_control_loss_margin": V31_MIN_ABSOLUTE_CONTROL_LOSS_MARGIN,
                "required_control_loss_margin_this_evaluation": required_control_margin,
                "minimum_ground_prediction_change_rate": V31_MIN_GROUND_PREDICTION_CHANGE_RATE,
                "scene_bootstrap_samples": V31_SCENE_BOOTSTRAP_SAMPLES,
            }
        primitive_gate_values = [
            value for value in causal_gate.values() if isinstance(value, bool)
        ]
        strict_gate = causal_gate.get("strict_point_use_gate")
        causal_gate["passed"] = all(primitive_gate_values) and (
            not isinstance(strict_gate, Mapping) or bool(strict_gate.get("passed"))
        )
        system.train()
        system.navigation_model.eval()
        return {
            "conditions": finalized,
            "fixed_control_mean": control_mean,
            "control_consistency_to_baseline": consistency_mean,
            "paired_causal_effects": paired_effects,
            "causal_gate": causal_gate,
            "record_count": len(records),
            "records_identity_sha256": canonical_sha(records),
        }

    def selection_key(result: Mapping[str, Any]) -> tuple[float, ...]:
        conditions = result["conditions"]
        minimum_control_margin = min(
            conditions[mode]["mean_loss"] - conditions["correct"]["mean_loss"]
            for mode in control_modes
        )
        accuracy_terms = (
            conditions["correct"]["joint_accuracy"]
            - conditions["baseline"]["joint_accuracy"],
            conditions["correct"]["ground_accuracy"]
            - conditions["baseline"]["ground_accuracy"],
        )
        if args.adapter_version in {
            "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v41", "v42"
        }:
            return (
                float(result["causal_gate"]["passed"]),
                *accuracy_terms,
                minimum_control_margin,
                result["fixed_control_mean"]["mean_loss"]
                - conditions["correct"]["mean_loss"],
                -conditions["correct"]["mean_loss"],
            )
        return (
            float(result["causal_gate"]["passed"]),
            minimum_control_margin,
            *accuracy_terms,
            result["fixed_control_mean"]["mean_loss"]
            - conditions["correct"]["mean_loss"],
            -conditions["correct"]["mean_loss"],
        )

    best_state = trainable_state(system)
    best_step = 0
    best_selection = evaluate(selection_rows, wrong_selection)
    history = [{"step": 0, "selection": best_selection}]
    order = list(range(len(training_rows)))
    schedule = random.Random(args.seed)
    optimizer_steps = 0
    attempts = 0
    skipped = []
    while optimizer_steps < args.steps:
        attempts += 1
        if attempts > args.steps + max(100, len(training_rows) * 10):
            raise RuntimeError("too many decisions lacked candidate-local evidence")
        if (attempts - 1) % len(order) == 0:
            schedule.shuffle(order)
        row_index = order[(attempts - 1) % len(order)]
        row = training_rows[row_index]
        batch, local, targets, baseline = load_decision(row, device)
        if args.adapter_version == "v34":
            batch["nav3r_goal_category_index"] = torch.tensor(
                [information_probe_category_to_index[str(row["object_category"])]],
                dtype=torch.long,
                device=device,
            )
        baseline = shared_baseline(batch, baseline)
        if not bool(
            (
                local["local_has_evidence"].bool()
                & batch["query_pad_masks"].bool()
            ).any()
        ):
            skipped.append(
                [str(row["episode_identity_sha256"]), int(row["decision_index"])]
            )
            continue
        step = optimizer_steps + 1
        optimizer.zero_grad(set_to_none=True)
        correct = apply_shared_point_free_task_delta(
            system.forward_from_local_memory(
                batch, local, baseline_output=baseline
            ),
            baseline,
        )
        public_loss = supervised_loss(correct, targets)
        raw_loss = raw_supervised_loss(correct, targets)
        if args.adapter_version in {"v33", "v42"}:
            point_aux_loss = F.cross_entropy(
                correct["ptv3_aux_ground_logits"], targets["ground"]
            )
        else:
            point_aux_loss = public_loss.new_zeros(())
        if args.adapter_version in {"v33", "v34"}:
            final_ranking_loss = hardest_negative_ranking_loss(
                correct["ground_logits"],
                targets["ground"],
                margin=args.ranking_margin,
            )
        else:
            final_ranking_loss = public_loss.new_zeros(())
        control_public_losses = {}
        control_consistency_losses = {}
        control_aux_losses = {}
        for mode in control_modes:
            control_memory = control_for(
                mode, local, training_rows, wrong_training, row_index
            )
            control = apply_shared_point_free_task_delta(
                system.forward_public_from_local_memory(
                    batch, control_memory, baseline_output=baseline
                ),
                baseline,
            )
            control_public_losses[mode] = supervised_loss(control, targets)
            control_consistency_losses[mode] = baseline_consistency_loss(
                baseline, control
            )
            if args.adapter_version in {"v33", "v42"}:
                control_aux_losses[mode] = F.cross_entropy(
                    control["ptv3_aux_ground_logits"], targets["ground"]
                )
        consistency_loss = torch.stack(
            list(control_consistency_losses.values())
        ).mean()
        # Optimize against the hardest (lowest-loss) fixed control on every
        # step.  The control side is detached: optimization can improve
        # correct evidence or keep every control baseline-like, never make
        # wrong evidence deliberately bad merely to pass the comparison.
        hardest_control_loss = torch.stack(
            [control_public_losses[mode] for mode in control_modes]
        ).min()
        contrast_loss = F.relu(
            public_loss - hardest_control_loss.detach() + args.causal_margin
        )
        if args.adapter_version in {"v33", "v42"}:
            hardest_aux_control = torch.stack(
                [control_aux_losses[mode] for mode in control_modes]
            ).min()
            auxiliary_contrast_loss = F.relu(
                point_aux_loss
                - hardest_aux_control.detach()
                + args.causal_margin
            )
        else:
            auxiliary_contrast_loss = public_loss.new_zeros(())
        loss = (
            public_loss
            + args.raw_aux_weight * raw_loss
            + args.control_consistency_weight * consistency_loss
            + args.causal_contrast_weight * contrast_loss
            + args.point_aux_weight * point_aux_loss
            + args.ranking_weight * final_ranking_loss
            + args.aux_control_contrast_weight * auxiliary_contrast_loss
        )
        if not bool(torch.isfinite(loss)) or not loss.requires_grad:
            raise RuntimeError(f"invalid training loss at step {step}")
        loss.backward()
        trainable_gradients = [
            parameter.grad
            for parameter in system.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if not trainable_gradients or not all(
            bool(torch.isfinite(value).all()) for value in trainable_gradients
        ):
            raise RuntimeError(f"missing/non-finite adapter gradients at step {step}")
        if any(
            parameter.grad is not None
            for parameter in system.navigation_model.parameters()
        ):
            raise RuntimeError("frozen MTU3D received gradients")
        if task_adapter is not None and any(
            parameter.grad is not None for parameter in task_adapter.parameters()
        ):
            raise RuntimeError("frozen point-free task adapter received gradients")
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in system.parameters() if parameter.requires_grad],
            max_norm=1.0,
        )
        optimizer.step()
        optimizer_steps = step
        if step % args.selection_interval == 0 or step == args.steps:
            selection = evaluate(selection_rows, wrong_selection)
            record = {
                "step": step,
                "train_loss": float(loss.detach().cpu()),
                "public_loss": float(public_loss.detach().cpu()),
                "raw_loss": float(raw_loss.detach().cpu()),
                "point_aux_loss": float(point_aux_loss.detach().cpu()),
                "final_hardest_negative_ranking_loss": float(
                    final_ranking_loss.detach().cpu()
                ),
                "auxiliary_control_contrast_loss": float(
                    auxiliary_contrast_loss.detach().cpu()
                ),
                "control_mode": "all_fixed_controls",
                "control_public_loss_by_mode": {
                    mode: float(value.detach().cpu())
                    for mode, value in control_public_losses.items()
                },
                "control_consistency": float(consistency_loss.detach().cpu()),
                "control_consistency_by_mode": {
                    mode: float(value.detach().cpu())
                    for mode, value in control_consistency_losses.items()
                },
                "selection": selection,
            }
            history.append(record)
            if selection_key(selection) > selection_key(best_selection):
                best_selection = selection
                best_state = trainable_state(system)
                best_step = step
            print(json.dumps(record, ensure_ascii=False), flush=True)

    restore_trainable(system, best_state)
    # ``best_selection`` was evaluated with exactly ``best_state`` under a
    # deterministic inference path before that state was copied. Re-running
    # all ten counterfactual conditions after restoring the same tensors is
    # redundant and adds several minutes per OOF fold.
    final_selection = best_selection
    external_metrics = (
        evaluate(external_rows, wrong_external) if external_rows else None
    )
    training_metrics = (
        {
            "skipped": True,
            "reason": "probe_only_full_heldout_selection_metrics_retained",
            "record_count": len(training_rows),
        }
        if args.skip_final_training_metrics
        else evaluate(training_rows, wrong_training)
    )
    frozen_mtu3d_state_sha256_after = frozen_module_state_sha256(
        system.navigation_model
    )
    if frozen_mtu3d_state_sha256_after != frozen_mtu3d_state_sha256_before:
        raise RuntimeError("frozen MTU3D state changed during adapter training")
    architecture = system.point_memory_adapter.audit()
    adapter_payload = {
        "schema": f"nav3r-candidate-local-ptv3-mtu3d-adapter/{args.adapter_version}",
        "state_dict": trainable_state(system),
        "architecture": architecture,
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
        "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
        "shared_task_adapter_sha256": (
            sha256_file(args.task_adapter) if args.task_adapter is not None else None
        ),
        "training_protocol": (
            "official_train_decision_synchronous_baseline_rollout_"
            f"after_decision_teacher_candidate_local_{args.adapter_version}"
        ),
        "logit_calibration": {"enabled": False},
        "seed": int(args.seed),
        "best_step": int(best_step),
        "selection_causal_gate": final_selection["causal_gate"],
        "frozen_information_probe": (
            {
                "schema": information_probe_payload["schema"],
                "checkpoint_sha256": information_probe_sha256,
                "categories": information_probe_categories,
                "weight": information_probe_weight.detach().cpu(),
            }
            if args.adapter_version == "v34"
            else None
        ),
    }
    adapter_path = args.output_dir / "best_adapter.pt"
    torch.save(adapter_payload, adapter_path)
    report = {
        "schema": f"nav3r-online-candidate-local-training/{args.adapter_version}",
        "status": "complete",
        "seed": int(args.seed),
        "best_step": int(best_step),
        "adapter": str(adapter_path.resolve()),
        "adapter_sha256": sha256_file(adapter_path),
        "labels": [
            {"path": str(path), "sha256": sha256_file(path)} for path in args.label
        ],
        "decision_identity_sha256": canonical_sha(
            [
                [str(row["episode_identity_sha256"]), int(row["decision_index"])]
                for row in rows
            ]
        ),
        "split_audit": {
            "all": class_counts(rows),
            "training": class_counts(training_rows),
            "selection": class_counts(selection_rows),
            "external": class_counts(external_rows),
            "training_scenes": training_scenes,
            "selection_scenes": selection_scenes,
            "external_scenes": external_scenes,
            "pairwise_scene_overlap_count": 0,
            "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene),
            "oof_protocol": oof_protocol,
        },
        "training_metrics": training_metrics,
        "selection_metrics": final_selection,
        "external_metrics": external_metrics,
        "external_metrics_used_for_optimization_or_checkpoint_selection": False,
        "checkpoint_report": checkpoint_report,
        "trainable_report": trainable_report,
        "frozen_mtu3d_gradient_seen": False,
        "frozen_mtu3d_state_sha256_before": frozen_mtu3d_state_sha256_before,
        "frozen_mtu3d_state_sha256_after": frozen_mtu3d_state_sha256_after,
        "frozen_mtu3d_state_bitwise_unchanged": True,
        "frozen_task_adapter_gradient_seen": False,
        "shared_point_free_task_adapter": (
            {
                "path": str(args.task_adapter),
                "sha256": sha256_file(args.task_adapter),
                "schema": task_adapter_payload.get("schema"),
                "selection_gate": task_adapter_payload.get("selection_gate"),
            }
            if args.task_adapter is not None and task_adapter_payload is not None
            else None
        ),
        "frozen_ptv3_executed_only_during_cache_capture": True,
        "frozen_information_probe": (
            {
                "source_path": str(args.information_probe_checkpoint),
                "checkpoint_sha256": information_probe_sha256,
                "schema": information_probe_payload["schema"],
                "categories": information_probe_categories,
                "trained_on_official_train_only": True,
                "frozen_during_v34_training": True,
                "directly_added_to_action_logits": False,
                "influences_ptv3_residual_gate": True,
            }
            if args.adapter_version == "v34"
            else None
        ),
        "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
        "teacher_coordinates_used_for_policy_or_rollout": False,
        "teacher_schema": teacher_schemas[0],
        "point_cache_contains_goal_coordinates": False,
        "control_protocol": {
            "modes": list(control_modes),
            "fixed_seed_independent_of_training_seed": CONTROL_SEED,
            "aggregation": "arithmetic_mean_over_all_predeclared_controls",
            "causal_gate_requires_correct_below_every_control": True,
            "checkpoint_selection_uses_minimum_individual_control_margin": True,
            "control_loss_detached_in_contrastive_term": True,
            "controls_distilled_to_frozen_baseline": True,
            "all_fixed_controls_optimized_every_step": True,
            "contrast_uses_hardest_individual_control": True,
            "wrong_scene_replica_count": 3,
            "wrong_scene_pairing_fixed_before_optimization": True,
            "wrong_scene_selection_uses_navigation_metrics": False,
            "wrong_scene_matching_fields": [
                "official_input_object_category_when_available",
                "decision_index_trajectory_stage",
                "candidate_count",
                "candidate_with_point_evidence_count",
                "local_token_count",
            ],
            "wrong_scene_replicas_prefer_distinct_source_scenes": True,
            "wrong_scene_per_candidate_point_counts_exactly_matched": True,
            "wrong_scene_per_candidate_semantic_counts_exactly_matched": True,
        },
        "hyperparameters": {
            "adapter_version": args.adapter_version,
            "steps": int(args.steps),
            "selection_interval": int(args.selection_interval),
            "selection_scene_count": int(args.selection_scene_count),
            "adapter_lr": float(args.adapter_lr),
            "gate_lr": float(args.gate_lr),
            "raw_aux_weight": float(args.raw_aux_weight),
            "control_consistency_weight": float(args.control_consistency_weight),
            "causal_contrast_weight": float(args.causal_contrast_weight),
            "causal_margin": float(args.causal_margin),
            "point_aux_weight": float(args.point_aux_weight),
            "ranking_weight": float(args.ranking_weight),
            "ranking_margin": float(args.ranking_margin),
            "aux_control_contrast_weight": float(
                args.aux_control_contrast_weight
            ),
            "skip_final_training_metrics": bool(args.skip_final_training_metrics),
            "optimizer_steps": optimizer_steps,
            "attempts": attempts,
        },
        "skipped_no_local_evidence": skipped,
        "history": history,
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
