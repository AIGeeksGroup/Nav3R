#!/usr/bin/env python3
"""Structural preflight for v178's causal quality inputs (no efficacy labels)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from typing import Any, Mapping

# The remote MTU3D shell exports Intel MKL while PyTorch loads libgomp.  Resolve
# that process-level runtime conflict before importing torch; this does not
# alter tensors, model parameters, data selection, or any v178 gate threshold.
os.environ["MKL_THREADING_LAYER"] = "GNU"

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nav3r.integration.mtu3d_ptv3_early_quality_gate_v178 import (
    normalized_reconstruction_quality_features_v178,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_tensor(value: Any) -> torch.Tensor:
    tensor = torch.as_tensor(value).float()
    if not bool(torch.isfinite(tensor).all()):
        raise RuntimeError("non-finite candidate quality tensor")
    return tensor


def candidate_means(
    values: torch.Tensor, points: torch.Tensor
) -> torch.Tensor:
    if values.ndim == points.ndim + 1 and values.shape[-1] == 1:
        values = values.squeeze(-1)
    if values.shape != points.shape:
        raise RuntimeError(
            "candidate quality field shape does not match local_point_mask: "
            f"{tuple(values.shape)} != {tuple(points.shape)}"
        )
    count = points.sum(dim=-1).clamp_min(1).float()
    return (values * points.float()).sum(dim=-1) / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--maximum-records", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.label.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not rows:
        raise RuntimeError("empty v177 teacher label file")
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            (
                f"v178-quality-preflight|{row['episode_identity_sha256']}|"
                f"{int(row['decision_index'])}"
            ).encode("utf-8")
        ).digest(),
    )
    sample = ranked[: min(len(ranked), int(args.maximum_records))]
    active_decisions = 0
    relative_variation_decisions = 0
    quality_available = 0
    feature_ranges: dict[str, list[float]] = {
        "candidate_confidence_mean": [],
        "candidate_observation_mean": [],
        "candidate_freshness_mean": [],
        "candidate_evidence_fraction": [],
        "candidate_semantic_fraction": [],
        "candidate_distance_mean": [],
    }
    reconstruction_vectors: list[tuple[float, ...]] = []
    source_cache_shas: set[str] = set()
    for row in sample:
        cache_path = Path(row["training_cache_path"])
        if not cache_path.is_file():
            raise RuntimeError(f"missing v177 decision cache: {cache_path}")
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("goal_coordinates_used") is True:
            raise RuntimeError("v178 preflight found goal coordinates in cache")
        local = payload.get("local_memory")
        if not isinstance(local, Mapping):
            raise RuntimeError("v177 cache lacks local memory")
        required = (
            "local_point_mask",
            "query_valid",
            "local_confidence",
            "local_observation_count",
            "local_age",
            "local_point_distance",
            "local_semantic_mask",
            "local_shell_index",
        )
        if any(key not in local for key in required):
            raise RuntimeError("v177 cache lacks a v178 candidate quality field")
        points = torch.as_tensor(local["local_point_mask"]).bool()
        queries = torch.as_tensor(local["query_valid"]).bool()
        active = queries & points.any(dim=-1)
        if not bool(active.any()):
            continue
        active_decisions += 1
        confidence = finite_tensor(local["local_confidence"]).clamp(0.0, 1.0)
        observations = torch.log1p(
            finite_tensor(local["local_observation_count"]).clamp_min(0.0)
        )
        age = finite_tensor(local["local_age"]).abs()
        age_scale = age[points].amax().clamp_min(1.0)
        freshness = torch.exp(-age / age_scale)
        distance = finite_tensor(local["local_point_distance"])
        semantic = torch.as_tensor(local["local_semantic_mask"]).bool() & points
        count = points.sum(dim=-1).clamp_min(1).float()
        per_candidate = {
            "candidate_confidence_mean": candidate_means(confidence, points),
            "candidate_observation_mean": candidate_means(observations, points),
            "candidate_freshness_mean": candidate_means(freshness, points),
            "candidate_evidence_fraction": points.float().mean(dim=-1),
            "candidate_semantic_fraction": semantic.sum(dim=-1).float() / count,
            "candidate_distance_mean": candidate_means(distance, points),
        }
        changed = False
        for name, values in per_candidate.items():
            selected = values[active]
            feature_ranges[name].extend(float(value) for value in selected)
            if selected.numel() >= 2 and float(selected.max() - selected.min()) > 1e-6:
                changed = True
        relative_variation_decisions += int(changed)
        snapshot = payload.get("reconstruction_quality")
        if not isinstance(snapshot, Mapping):
            raise RuntimeError("v177 cache lacks causal reconstruction quality")
        if snapshot.get("schema") != "nav3r-zplusm-reconstruction-quality-snapshot/v1":
            raise RuntimeError("v177 reconstruction-quality schema drifted")
        if snapshot.get("goal_coordinates_used") is not False:
            raise RuntimeError("reconstruction quality used goal coordinates")
        vector = normalized_reconstruction_quality_features_v178(snapshot)
        if not bool(torch.isfinite(vector).all()) or bool(
            ((vector < 0.0) | (vector > 1.0)).any()
        ):
            raise RuntimeError("normalized reconstruction quality is invalid")
        reconstruction_vectors.append(tuple(round(float(value), 6) for value in vector))
        quality_available += 1
        source_cache_shas.add(str(row.get("collector_point_adapter_sha256")))

    nonconstant_features = {
        name: {
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
            "nonconstant": bool(values and max(values) - min(values) > 1e-6),
        }
        for name, values in feature_ranges.items()
    }
    checks = {
        "sample_has_at_least_100_decisions": len(sample) >= 100,
        "active_local_point_rate_at_least_half": active_decisions >= len(sample) / 2,
        "quality_snapshot_present_on_every_active_decision": (
            quality_available == active_decisions
        ),
        "candidate_relative_quality_varies_on_at_least_ten_percent": (
            relative_variation_decisions >= max(1, math.ceil(active_decisions * 0.10))
        ),
        "at_least_three_candidate_quality_features_nonconstant": sum(
            value["nonconstant"] for value in nonconstant_features.values()
        ) >= 3,
        "reconstruction_quality_has_at_least_five_unique_states": (
            len(set(reconstruction_vectors)) >= 5
        ),
        "single_frozen_collector_source": len(source_cache_shas) == 1
        and not (source_cache_shas & {"", "None"}),
    }
    result = {
        "schema": "nav3r-v177-v178-quality-feature-preflight/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "efficacy_outcomes_used": False,
        "formal_hm3d_validation_touched": False,
        "teacher_label_sha256": sha256_file(args.label),
        "total_decision_count": len(rows),
        "sampled_decision_count": len(sample),
        "active_local_point_decision_count": active_decisions,
        "active_local_point_rate": active_decisions / len(sample),
        "candidate_relative_variation_rate": (
            relative_variation_decisions / active_decisions
            if active_decisions
            else 0.0
        ),
        "unique_reconstruction_quality_vector_count": len(
            set(reconstruction_vectors)
        ),
        "candidate_feature_ranges": nonconstant_features,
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
