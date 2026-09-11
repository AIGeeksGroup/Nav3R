#!/usr/bin/env python3
"""Audit decision-synchronous ObjectNav training artifacts for leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def coordinate_leak_keys(value: Any, prefix: str = "") -> list[str]:
    forbidden = {
        "official_goals",
        "official_goal_coordinates",
        "goal_coordinates",
        "goal_position",
        "goal_positions",
        "target_goal_coordinates",
    }
    leaks: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).lower() in forbidden:
                leaks.append(child_path)
            leaks.extend(coordinate_leak_keys(child, child_path))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            leaks.extend(coordinate_leak_keys(child, f"{prefix}[{index}]"))
    return leaks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--provenance", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = read_jsonl(args.label)
    caches = sorted(args.cache_root.glob("*.pt"))
    if not labels or len(caches) != len(labels):
        raise RuntimeError(
            f"cache/label count mismatch: caches={len(caches)}, labels={len(labels)}"
        )
    label_identity = {
        (str(row["episode_identity_sha256"]), int(row["decision_index"])): row
        for row in labels
    }
    if len(label_identity) != len(labels):
        raise RuntimeError("duplicate teacher decision identity")

    cache_sizes = []
    query_counts = []
    point_token_counts = []
    cache_hashes = []
    for cache_path in caches:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("schema") != "nav3r-online-decision-cache/v20":
            raise RuntimeError(f"bad cache schema: {cache_path}")
        identity = (
            str(payload["episode_identity_sha256"]),
            int(payload["decision_index"]),
        )
        if identity not in label_identity:
            raise RuntimeError(f"cache has no exact teacher row: {identity}")
        row = label_identity[identity]
        if Path(row["training_cache_path"]).resolve() != cache_path.resolve():
            raise RuntimeError(f"teacher/cache path mismatch: {identity}")
        if payload.get("goal_coordinates_in_artifact") is not False:
            raise RuntimeError(f"goal-coordinate flag is not false: {identity}")
        leaks = coordinate_leak_keys(payload)
        if leaks:
            raise RuntimeError(f"goal coordinates leaked at {leaks}: {identity}")
        if payload.get("rollout_policy") != "frozen_mtu3d_baseline":
            raise RuntimeError(f"non-baseline collection rollout: {identity}")
        for key in (
            "batch",
            "point_cache",
            "baseline_ground_logits",
            "baseline_decision_logits",
        ):
            if key not in payload:
                raise RuntimeError(f"missing {key}: {identity}")
        batch = payload["batch"]
        query_counts.append(int(batch["query_pad_masks"][0].sum().item()))
        point_mask = payload["point_cache"].get("point_token_mask")
        if point_mask is None:
            raise RuntimeError(f"point-token mask missing: {identity}")
        point_cache = payload["point_cache"]
        if "pooled_backbone_features" not in point_cache:
            raise RuntimeError(f"frozen PTv3 backbone features missing: {identity}")
        post_adapter_keys = {
            "point_tokens",
            "spatial_point_tokens",
            "fusion_scale",
        } & set(point_cache)
        if post_adapter_keys:
            raise RuntimeError(
                f"post-adapter values leaked into frozen cache: "
                f"{sorted(post_adapter_keys)}: {identity}"
            )
        point_token_counts.append(int(point_mask[0].sum().item()))
        cache_sizes.append(cache_path.stat().st_size)
        cache_hashes.append(sha256_file(cache_path))

    for row in labels:
        if row.get("schema") != "nav3r-objectnav-training-teacher/v20":
            raise RuntimeError("bad teacher schema")
        if row.get("training_collection_role") != "scene_disjoint_val_development":
            raise RuntimeError("unexpected training collection role")
        if row.get("split") != "val":
            raise RuntimeError("development teacher does not use val split")
        if not row.get("computed_after_policy_decision"):
            raise RuntimeError("teacher was not computed after decision")
        if row.get("used_to_control_rollout"):
            raise RuntimeError("teacher controlled rollout")
        if row.get("point_cache_contains_goal_coordinates"):
            raise RuntimeError("teacher reports goal-coordinate leakage")

    provenance = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.provenance
    ]
    for row in provenance:
        if row.get("training_collection_role") != "scene_disjoint_val_development":
            raise RuntimeError("provenance has wrong collection role")
        if row.get("collector_rollout_policy") != "frozen_mtu3d_baseline":
            raise RuntimeError("provenance has wrong rollout policy")
        if row.get("heldout_scene_overlap_count") != 0:
            raise RuntimeError("heldout scene leakage")
        if row.get("heldout_identity_overlap_count") != 0:
            raise RuntimeError("heldout episode leakage")
        if row.get("teacher_coordinates_used_for_control"):
            raise RuntimeError("teacher coordinates controlled rollout")

    report = {
        "schema": "nav3r-online-training-cache-audit/v20",
        "status": "passed",
        "cache_count": len(caches),
        "label_count": len(labels),
        "episode_count": len({row["episode_identity_sha256"] for row in labels}),
        "scene_count": len({row["scene_id"] for row in labels}),
        "decision_class_counts": dict(
            Counter(row["target_kind"] for row in labels)
        ),
        "query_count_range": [min(query_counts), max(query_counts)],
        "point_token_count_range": [
            min(point_token_counts),
            max(point_token_counts),
        ],
        "cache_size_bytes_range": [min(cache_sizes), max(cache_sizes)],
        "cache_hashes_sha256": cache_hashes,
        "goal_coordinates_in_cache": False,
        "cache_boundary": "frozen_ptv3_backbone_pre_adapter",
        "post_adapter_values_in_cache": False,
        "teacher_used_to_control_rollout": False,
        "collector_rollout_policy": "frozen_mtu3d_baseline",
        "heldout_scene_overlap_count": 0,
        "heldout_identity_overlap_count": 0,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
