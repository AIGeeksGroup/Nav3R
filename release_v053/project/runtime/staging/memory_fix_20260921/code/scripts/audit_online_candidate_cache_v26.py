#!/usr/bin/env python3
"""Fail-closed audit of decision-synchronous ObjectNav candidate caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def recorded_training_captures(
    paths: Iterable[Path],
) -> dict[str, dict[str, Any]]:
    captures: dict[str, dict[str, Any]] = {}
    for record in read_rows(paths):
        if record.get("status") != "complete":
            continue
        identity = str(record["identity_sha256"])
        for trace_index, decision in enumerate(record.get("decision_trace") or []):
            details = decision.get("details") or {}
            capture = details.get("training_cache_capture") or {}
            if not bool(capture.get("saved")):
                continue
            path = str(Path(str(capture["path"])).resolve())
            observed = {
                "episode_identity_sha256": identity,
                "trace_index": int(trace_index),
                "teacher_available": decision.get("causal_training_teacher")
                is not None,
            }
            previous = captures.get(path)
            if previous is not None and previous != observed:
                raise ValueError(f"conflicting record entries for cache {path}")
            captures[path] = observed
    return captures


def tensor_shape(value: Any) -> tuple[int, ...]:
    if not torch.is_tensor(value):
        raise TypeError(f"expected tensor, got {type(value).__name__}")
    return tuple(int(item) for item in value.shape)


def audit_row(
    row: Mapping[str, Any],
    *,
    require_semantic_dim: int = 0,
    require_frozen_mtu3d_goal_dim: int = 0,
    expected_rollout_policy: str = "frozen_mtu3d_baseline",
    allow_empty_semantic_decisions: bool = False,
) -> dict[str, Any]:
    if row.get("schema") not in {
        "nav3r-objectnav-training-teacher/v26",
        "nav3r-objectnav-training-teacher/v86",
        "nav3r-vlnce-training-teacher/v30",
    }:
        raise ValueError("unexpected teacher schema")
    if row.get("split") != "train" or row.get("training_collection_role") != "official_train":
        raise ValueError("v26 training rows must come only from official train")
    if not row.get("computed_after_policy_decision") or row.get("used_to_control_rollout"):
        raise ValueError("teacher timing/rollout isolation failed")
    if row.get("teacher_coordinates_used_for_control"):
        raise ValueError("teacher coordinates controlled the rollout")
    if row.get("teacher_coordinates_in_label_artifact"):
        raise ValueError("teacher coordinates leaked into labels")
    if row.get("goal_coordinates_in_training_cache"):
        raise ValueError("goal coordinates leaked into cache")
    if row.get("rollout_policy") != expected_rollout_policy:
        raise ValueError("training rollout policy drift")

    path = Path(str(row["training_cache_path"]))
    if not path.is_file():
        raise FileNotFoundError(path)
    observed_sha = sha256_file(path)
    if observed_sha != row["training_cache_sha256"]:
        raise ValueError(f"cache digest mismatch: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "nav3r-online-candidate-local-decision-cache/v26":
        raise ValueError("unexpected decision cache schema")
    if not payload.get("captured_before_policy_decision"):
        raise ValueError("cache was not captured before the policy decision")
    if payload.get("goal_coordinates_in_artifact"):
        raise ValueError("cache contains official goal coordinates")
    if payload.get("rollout_policy") != expected_rollout_policy:
        raise ValueError("cache rollout policy drift")
    reconstruction_quality = payload.get("reconstruction_quality")
    if expected_rollout_policy == "frozen_v175_bounded_source_policy":
        if not (
            isinstance(reconstruction_quality, Mapping)
            and reconstruction_quality.get("schema")
            == "nav3r-zplusm-reconstruction-quality-snapshot/v1"
            and reconstruction_quality.get("goal_coordinates_used") is False
        ):
            raise ValueError("v177 cache lacks reconstruction quality provenance")
        attempted = int(reconstruction_quality.get("attempted_updates", -1))
        accepted = int(reconstruction_quality.get("accepted_updates", -1))
        rejected = int(reconstruction_quality.get("rejected_updates", -1))
        rate = float(reconstruction_quality.get("acceptance_rate", float("nan")))
        if not (
            attempted >= 0
            and accepted >= 0
            and rejected >= 0
            and accepted + rejected == attempted
            and math.isfinite(rate)
            and 0.0 <= rate <= 1.0
            and math.isclose(
                rate, accepted / attempted if attempted else 0.0, abs_tol=1.0e-12
            )
        ):
            raise ValueError("v177 reconstruction quality counters drifted")
    identity = str(row["episode_identity_sha256"])
    decision_index = int(row["decision_index"])
    if (
        str(payload["episode_identity_sha256"]) != identity
        or int(payload["decision_index"]) != decision_index
    ):
        raise ValueError("teacher/cache identity mismatch")

    batch = payload["batch"]
    local = payload["local_memory"]
    query_shape = tensor_shape(batch["query_pad_masks"])
    prompt_token_count = 0
    if require_frozen_mtu3d_goal_dim:
        if not payload.get("frozen_mtu3d_prompt_activation_in_artifact"):
            raise ValueError("cache lacks frozen MTU3D prompt provenance")
        if payload.get("second_language_model_used_for_point_goal") is not False:
            raise ValueError("point goal used an unapproved second language model")
        if payload.get("frozen_mtu3d_prompt_activation_source") != (
            "same_stage2_forward_used_for_frozen_baseline"
        ):
            raise ValueError("frozen MTU3D prompt activation source drift")
        if not all(
            key in batch for key in ("mtu3d_goal_tokens", "mtu3d_goal_valid")
        ):
            raise ValueError("cache lacks frozen MTU3D prompt tensors")
        goal_tokens = batch["mtu3d_goal_tokens"]
        goal_valid = batch["mtu3d_goal_valid"].bool()
        if tensor_shape(goal_tokens)[0] != query_shape[0]:
            raise ValueError("prompt and candidate batch dimensions disagree")
        if tensor_shape(goal_tokens)[-1] != int(require_frozen_mtu3d_goal_dim):
            raise ValueError("frozen MTU3D prompt feature dimension drift")
        if tensor_shape(goal_valid) != tensor_shape(goal_tokens)[:2]:
            raise ValueError("frozen MTU3D prompt mask does not align")
        if not bool(goal_valid.any(dim=1).all()):
            raise ValueError("an instruction has no valid frozen prompt token")
        if not bool(torch.isfinite(goal_tokens).all()):
            raise ValueError("frozen MTU3D prompt tensor contains non-finite data")
        prompt_token_count = int(goal_valid.sum().item())
    if tensor_shape(batch["query_locs"])[:2] != query_shape:
        raise ValueError("MTU3D candidate tensors are not aligned")
    if tensor_shape(local["local_backbone_features"])[:2] != query_shape:
        raise ValueError("candidate-local features are not aligned")
    if tensor_shape(local["local_backbone_features"])[2] != 64:
        raise ValueError("candidate-local memory does not have 64 tokens")
    if tensor_shape(local["local_point_mask"]) != tensor_shape(
        local["local_backbone_features"]
    )[:3]:
        raise ValueError("candidate-local token masks are not aligned")
    query_valid = batch["query_pad_masks"][0].bool()
    query_count = int(query_valid.sum().item())
    target = int(row["target_candidate_index"])
    if not 0 <= target < query_count:
        raise ValueError("teacher target is outside synchronized candidates")
    real = batch["real_obj_pad_masks"][0].bool()
    if int(real[target].item()) != int(row["decision_label"]):
        raise ValueError("teacher decision class disagrees with candidate mask")
    local_has = local["local_has_evidence"][0].bool()
    covered = int((local_has & query_valid).sum().item())
    semantic_point_count = 0
    semantic_candidate_count = 0
    local_point_count = int(local["local_point_mask"].bool().sum().item())
    if require_semantic_dim:
        required_semantic_keys = {
            "local_semantic_features",
            "local_semantic_mask",
            "local_semantic_coverage",
            "same_source_semantic_lifting",
        }
        missing = sorted(required_semantic_keys.difference(local))
        if missing:
            raise ValueError(f"candidate cache lacks v28 semantics: {missing}")
        if local["same_source_semantic_lifting"] != (
            "nearest_frozen_mtu3d_rgb_segment_in_candidate_local_metric_frame"
        ):
            raise ValueError("unexpected semantic lifting provenance")
        semantic_shape = tensor_shape(local["local_semantic_features"])
        expected_semantic_shape = (
            *tensor_shape(local["local_point_mask"]),
            int(require_semantic_dim),
        )
        if semantic_shape != expected_semantic_shape:
            raise ValueError(
                "candidate-local semantic feature shape does not match: "
                f"observed={semantic_shape}, expected={expected_semantic_shape}"
            )
        semantic_mask = local["local_semantic_mask"].bool()
        if tensor_shape(semantic_mask) != tensor_shape(local["local_point_mask"]):
            raise ValueError("candidate-local semantic masks are not aligned")
        if bool((semantic_mask & ~local["local_point_mask"].bool()).any()):
            raise ValueError("semantic mask marks a padded local point as valid")
        if not all(
            key in batch
            for key in (
                "ptv3_segment_locs",
                "ptv3_segment_semantic_features",
                "ptv3_segment_valid",
            )
        ):
            raise ValueError("same-source MTU3D segment tensors are missing")
        if tensor_shape(batch["ptv3_segment_semantic_features"])[-1] != int(
            require_semantic_dim
        ):
            raise ValueError("source segment semantic dimension does not match")
        semantic_point_count = int(semantic_mask.sum().item())
        semantic_candidate_count = int(
            (semantic_mask.any(dim=-1)[0] & query_valid).sum().item()
        )
        if semantic_point_count == 0 and not allow_empty_semantic_decisions:
            raise ValueError("v28 cache contains no lifted semantic point")
    return {
        "identity": [identity, decision_index],
        "scene_id": str(row["scene_id"]),
        "decision_label": int(row["decision_label"]),
        "candidate_count": query_count,
        "candidate_with_evidence_count": covered,
        "local_point_count": local_point_count,
        "semantic_point_count": semantic_point_count,
        "semantic_candidate_count": semantic_candidate_count,
        "has_lifted_semantic_point": semantic_point_count > 0,
        "frozen_mtu3d_prompt_token_count": prompt_token_count,
        "target_has_point_evidence": bool(local_has[target].item()),
        "reconstruction_quality": reconstruction_quality,
        "cache_bytes": int(path.stat().st_size),
        "cache_path": str(path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--record", type=Path, action="append", default=[])
    parser.add_argument("--cache-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-semantic-dim", type=int, default=0)
    parser.add_argument(
        "--allow-empty-semantic-decisions",
        action="store_true",
        help=(
            "Permit an individual decision to contain geometry/PTv3 points but "
            "no lifted RGB semantic point; dataset-level coverage remains audited."
        ),
    )
    parser.add_argument(
        "--minimum-semantic-decision-coverage-rate",
        type=float,
        default=1.0,
        help=(
            "Minimum fraction of labelled decisions containing at least one "
            "lifted semantic point. Defaults to the legacy per-decision invariant."
        ),
    )
    parser.add_argument(
        "--require-frozen-mtu3d-goal-dim", type=int, default=0
    )
    parser.add_argument(
        "--expected-rollout-policy",
        choices=(
            "frozen_mtu3d_baseline",
            "frozen_mtu3d_plus_shared_point_free_task_adapter",
            "frozen_v171_point_policy",
            "frozen_v175_bounded_source_policy",
        ),
        default="frozen_mtu3d_baseline",
    )
    args = parser.parse_args()
    if not 0.0 <= args.minimum_semantic_decision_coverage_rate <= 1.0:
        raise ValueError("semantic decision coverage threshold must be in [0, 1]")
    rows = read_rows(path.resolve() for path in args.label)
    if not rows:
        raise RuntimeError("no teacher rows were collected")
    identities = [
        (str(row["episode_identity_sha256"]), int(row["decision_index"]))
        for row in rows
    ]
    if len(identities) != len(set(identities)):
        raise RuntimeError("duplicate decision identities across label shards")
    audited = [
        audit_row(
            row,
            require_semantic_dim=args.require_semantic_dim,
            require_frozen_mtu3d_goal_dim=args.require_frozen_mtu3d_goal_dim,
            expected_rollout_policy=args.expected_rollout_policy,
            allow_empty_semantic_decisions=args.allow_empty_semantic_decisions,
        )
        for row in rows
    ]
    labelled_paths = {str(Path(row["cache_path"]).resolve()) for row in audited}
    cache_roots = [path.resolve() for path in args.cache_root]
    all_cache_paths = {
        str(path.resolve())
        for root in cache_roots
        for path in root.glob("*.pt")
    }
    unlabelled_paths = all_cache_paths - labelled_paths
    capture_records = recorded_training_captures(
        path.resolve() for path in args.record
    )
    if unlabelled_paths and not args.record:
        raise RuntimeError(
            "unlabelled caches require complete rollout records for classification"
        )
    unlabelled_classification = []
    for path in sorted(unlabelled_paths):
        capture = capture_records.get(path)
        if capture is None:
            raise RuntimeError(f"unlabelled cache has no complete rollout record: {path}")
        if capture["teacher_available"]:
            raise RuntimeError(
                f"cache has a recorded teacher but is absent from labels: {path}"
            )
        unlabelled_classification.append(
            {
                "cache_path": path,
                **capture,
                "exclusion_reason": "no_reachable_teacher_candidate",
            }
        )
    for path in sorted(labelled_paths):
        if args.record:
            capture = capture_records.get(path)
            if capture is None or not capture["teacher_available"]:
                raise RuntimeError(
                    f"labelled cache lacks a matching recorded teacher: {path}"
                )
    object_count = sum(row["decision_label"] == 1 for row in audited)
    teacher_schemas = sorted({str(row["schema"]) for row in rows})
    if len(teacher_schemas) != 1:
        raise RuntimeError(f"mixed task teacher schemas: {teacher_schemas}")
    target_covered = sum(row["target_has_point_evidence"] for row in audited)
    candidate_total = sum(row["candidate_count"] for row in audited)
    candidate_covered = sum(row["candidate_with_evidence_count"] for row in audited)
    local_point_total = sum(row["local_point_count"] for row in audited)
    semantic_point_total = sum(row["semantic_point_count"] for row in audited)
    semantic_candidate_total = sum(
        row["semantic_candidate_count"] for row in audited
    )
    semantic_decision_count = sum(
        row["has_lifted_semantic_point"] for row in audited
    )
    semantic_decision_coverage_rate = semantic_decision_count / len(audited)
    if semantic_decision_coverage_rate < (
        args.minimum_semantic_decision_coverage_rate
    ):
        raise RuntimeError(
            "semantic decision coverage is below the declared dataset-level "
            f"threshold: {semantic_decision_coverage_rate:.6f} < "
            f"{args.minimum_semantic_decision_coverage_rate:.6f}"
        )
    report = {
        "schema": "nav3r-online-candidate-local-cache-audit/v26",
        "status": "pass",
        "teacher_schema": teacher_schemas[0],
        "label_files": [
            {"path": str(path.resolve()), "sha256": sha256_file(path.resolve())}
            for path in args.label
        ],
        "cache_roots": [str(path) for path in cache_roots],
        "decision_count": len(audited),
        "scene_count": len({row["scene_id"] for row in audited}),
        "class_counts": {
            "object": object_count,
            "frontier": len(audited) - object_count,
        },
        "target_point_evidence_rate": target_covered / len(audited),
        "candidate_point_evidence_rate": candidate_covered / max(candidate_total, 1),
        "required_semantic_feature_dim": int(args.require_semantic_dim),
        "required_frozen_mtu3d_goal_feature_dim": int(
            args.require_frozen_mtu3d_goal_dim
        ),
        "frozen_mtu3d_prompt_token_count": sum(
            row["frozen_mtu3d_prompt_token_count"] for row in audited
        ),
        "semantic_point_coverage_rate": semantic_point_total
        / max(local_point_total, 1),
        "semantic_candidate_coverage_rate": semantic_candidate_total
        / max(candidate_total, 1),
        "semantic_decision_count": semantic_decision_count,
        "semantic_empty_decision_count": len(audited) - semantic_decision_count,
        "semantic_decision_coverage_rate": semantic_decision_coverage_rate,
        "allow_empty_semantic_decisions": bool(
            args.allow_empty_semantic_decisions
        ),
        "minimum_semantic_decision_coverage_rate": float(
            args.minimum_semantic_decision_coverage_rate
        ),
        "cache_bytes": sum(row["cache_bytes"] for row in audited),
        "unlabelled_cache_count": len(unlabelled_paths),
        "unlabelled_cache_policy": (
            "excluded_only_when_complete_rollout_records_no_reachable_teacher"
        ),
        "unlabelled_caches": unlabelled_classification,
        "goal_coordinates_in_cache_or_labels": False,
        "teacher_used_to_control_rollout": False,
        "rollout_policy": args.expected_rollout_policy,
        "records": audited,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
