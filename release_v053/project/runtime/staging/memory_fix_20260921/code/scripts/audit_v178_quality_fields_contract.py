#!/usr/bin/env python3
"""Audit real cache delivery of v178's per-point causal quality fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

os.environ["MKL_THREADING_LAYER"] = "GNU"

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.label.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not rows:
        raise RuntimeError("empty quality-contract label file")

    decision_count = 0
    point_count = 0
    observation_min = math.inf
    observation_max = -math.inf
    age_min = math.inf
    age_max = -math.inf
    confidence_min = math.inf
    confidence_max = -math.inf
    source_shas: set[str] = set()
    for row in rows:
        cache_path = Path(row["training_cache_path"])
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("goal_coordinates_in_artifact") is not False:
            raise RuntimeError("quality-contract cache exposes goal coordinates")
        if payload.get("captured_before_policy_decision") is not True:
            raise RuntimeError("quality-contract cache was not captured before action")
        local = payload.get("local_memory")
        if not isinstance(local, Mapping):
            raise RuntimeError("quality-contract cache lacks local memory")
        required = (
            "local_point_mask",
            "local_confidence",
            "local_observation_count",
            "local_age",
        )
        missing = [key for key in required if key not in local]
        if missing:
            raise RuntimeError(f"quality-contract cache missing fields: {missing}")
        mask = torch.as_tensor(local["local_point_mask"]).bool()
        tensors: dict[str, torch.Tensor] = {}
        for key in required[1:]:
            tensor = torch.as_tensor(local[key]).float()
            if tensor.ndim == mask.ndim + 1 and tensor.shape[-1] == 1:
                tensor = tensor.squeeze(-1)
            if tensor.shape != mask.shape:
                raise RuntimeError(
                    f"quality-contract {key} shape {tuple(tensor.shape)} != "
                    f"point mask {tuple(mask.shape)}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(f"quality-contract {key} contains non-finite values")
            tensors[key] = tensor
        if not bool(mask.any()):
            continue
        confidence = tensors["local_confidence"][mask]
        observations = tensors["local_observation_count"][mask]
        age = tensors["local_age"][mask]
        if bool((confidence < 0.0).any()) or bool((confidence > 1.0).any()):
            raise RuntimeError("point confidence is outside [0,1]")
        if bool((observations < 1.0).any()):
            raise RuntimeError("observed local points must have count >= 1")
        if bool((age < 0.0).any()):
            raise RuntimeError("point age must be non-negative")
        observation_min = min(observation_min, float(observations.min()))
        observation_max = max(observation_max, float(observations.max()))
        age_min = min(age_min, float(age.min()))
        age_max = max(age_max, float(age.max()))
        confidence_min = min(confidence_min, float(confidence.min()))
        confidence_max = max(confidence_max, float(confidence.max()))
        point_count += int(mask.sum())
        decision_count += 1
        snapshot = payload.get("reconstruction_quality")
        if not isinstance(snapshot, Mapping) or snapshot.get("goal_coordinates_used") is not False:
            raise RuntimeError("quality-contract reconstruction snapshot is not causal")
        source_shas.add(str(payload.get("collector_point_adapter_sha256")))

    checks = {
        "all_labelled_decisions_have_active_points": decision_count == len(rows),
        "observation_count_has_repeat_evidence": observation_max > 1.0,
        "age_has_stale_and_current_evidence": age_min == 0.0 and age_max > 0.0,
        "confidence_is_nonconstant": confidence_max - confidence_min > 1.0e-6,
        "single_frozen_collector_source": len(source_shas) == 1
        and not (source_shas & {"", "None"}),
    }
    result: dict[str, Any] = {
        "schema": "nav3r-v178-quality-fields-real-cache-contract/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "efficacy_outcomes_used": False,
        "teacher_targets_inspected": False,
        "formal_hm3d_validation_touched": False,
        "label_sha256": sha256_file(args.label),
        "decision_count": decision_count,
        "active_local_point_count": point_count,
        "ranges": {
            "confidence": [confidence_min, confidence_max],
            "observation_count": [observation_min, observation_max],
            "age": [age_min, age_max],
        },
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 3)


if __name__ == "__main__":
    main()
