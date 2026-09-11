#!/usr/bin/env python3
"""Quantify how strongly the current post-PTv3 coordinate control changes geometry.

The older v74 audit proves that tensor values and shell assignments change, but
does not measure the size or structural effect of that change.  This audit adds
point-, candidate-, and sampled pairwise-geometry diagnostics while preserving
the exact v26/v142 control implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    CONTROL_SEED,
    shuffle_coordinates,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _flatten_numeric(values: Iterable[Any]) -> Iterable[np.ndarray]:
    for value in values:
        if isinstance(value, (list, tuple)):
            yield from _flatten_numeric(value)
        else:
            yield np.asarray(value, dtype=np.float64).reshape(-1)


def _quantiles(values: Iterable[Any]) -> dict[str, float]:
    arrays = list(_flatten_numeric(values))
    arrays = [value[np.isfinite(value)] for value in arrays if value.size]
    if not arrays:
        return {key: 0.0 for key in ("mean", "p10", "p25", "median", "p75", "p90", "p95", "p99")}
    merged = np.concatenate(arrays)
    q = np.quantile(merged, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "mean": float(merged.mean()),
        "p10": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
    }


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left = left.float().flatten()
    right = right.float().flatten()
    if left.numel() < 3 or right.numel() != left.numel():
        return None
    left = left - left.mean()
    right = right - right.mean()
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if float(denominator) <= 1.0e-12:
        return None
    return float(torch.dot(left, right) / denominator)


def _sample_indices(indices: torch.Tensor, maximum: int) -> torch.Tensor:
    if indices.numel() <= maximum:
        return indices
    positions = torch.linspace(0, indices.numel() - 1, maximum).round().long()
    return indices[positions]


def audit_memory(local: Mapping[str, Any], *, seed: int, pair_candidates: int, pair_points: int) -> dict[str, Any]:
    shuffled = shuffle_coordinates(local, seed=seed)
    mask = torch.as_tensor(local["local_point_mask"]).bool()
    query = torch.as_tensor(local["query_locs"])[..., :3].float().unsqueeze(-2)
    old_locs = torch.as_tensor(local["local_point_locs"]).float()
    new_locs = torch.as_tensor(shuffled["local_point_locs"]).float()
    old_rel = old_locs - query
    new_rel = new_locs - query
    old_radius = torch.linalg.vector_norm(old_rel, dim=-1)
    new_radius = torch.linalg.vector_norm(new_rel, dim=-1)
    displacement = torch.linalg.vector_norm(new_rel - old_rel, dim=-1)
    radial_change = (new_radius - old_radius).abs()
    valid_direction = mask & (old_radius > 1.0e-6) & (new_radius > 1.0e-6)
    direction_cosine = torch.nn.functional.cosine_similarity(old_rel, new_rel, dim=-1)
    old_shell = torch.as_tensor(local["local_shell_index"]).long()
    new_shell = torch.as_tensor(shuffled["local_shell_index"]).long()
    features = torch.as_tensor(local["local_backbone_features"]).float()

    result: dict[str, Any] = {
        "point_count": int(mask.sum()),
        "point_displacement_m": displacement[mask].cpu().numpy(),
        "old_radius_m": old_radius[mask].cpu().numpy(),
        "new_radius_m": new_radius[mask].cpu().numpy(),
        "absolute_radius_change_m": radial_change[mask].cpu().numpy(),
        "direction_cosine": direction_cosine[valid_direction].cpu().numpy(),
        "shell_changed": int(((old_shell != new_shell) & mask).sum()),
        "candidate_centroid_displacement_m": [],
        "candidate_radial_shell_total_variation": [],
        "pairwise_distance_absolute_change_m": [],
        "pairwise_geometry_correlation": [],
        "feature_distance_old_geometry_correlation": [],
        "feature_distance_new_geometry_correlation": [],
        "features_exact": torch.equal(
            torch.as_tensor(local["local_backbone_features"]),
            torch.as_tensor(shuffled["local_backbone_features"]),
        ),
    }

    for batch_index in range(mask.shape[0]):
        candidates = [
            candidate_index
            for candidate_index in range(mask.shape[1])
            if bool(mask[batch_index, candidate_index].any())
        ]
        for candidate_index in candidates:
            points = mask[batch_index, candidate_index].nonzero().flatten()
            old_points = old_rel[batch_index, candidate_index, points]
            new_points = new_rel[batch_index, candidate_index, points]
            result["candidate_centroid_displacement_m"].append(
                float(torch.linalg.vector_norm(new_points.mean(0) - old_points.mean(0)))
            )
            old_counts = torch.stack([(old_shell[batch_index, candidate_index, points] == shell).sum() for shell in range(3)]).float()
            new_counts = torch.stack([(new_shell[batch_index, candidate_index, points] == shell).sum() for shell in range(3)]).float()
            old_probability = old_counts / old_counts.sum().clamp_min(1)
            new_probability = new_counts / new_counts.sum().clamp_min(1)
            result["candidate_radial_shell_total_variation"].append(
                float(0.5 * (old_probability - new_probability).abs().sum())
            )

        for candidate_index in candidates[:pair_candidates]:
            points = _sample_indices(
                mask[batch_index, candidate_index].nonzero().flatten(), pair_points
            )
            if points.numel() < 3:
                continue
            old_points = old_rel[batch_index, candidate_index, points]
            new_points = new_rel[batch_index, candidate_index, points]
            old_pair = torch.pdist(old_points)
            new_pair = torch.pdist(new_points)
            result["pairwise_distance_absolute_change_m"].append(
                (new_pair - old_pair).abs().cpu().numpy()
            )
            correlation = _pearson(old_pair, new_pair)
            if correlation is not None:
                result["pairwise_geometry_correlation"].append(correlation)
            feature_pair = torch.pdist(features[batch_index, candidate_index, points])
            old_feature_correlation = _pearson(feature_pair, old_pair)
            new_feature_correlation = _pearson(feature_pair, new_pair)
            if old_feature_correlation is not None:
                result["feature_distance_old_geometry_correlation"].append(old_feature_correlation)
            if new_feature_correlation is not None:
                result["feature_distance_new_geometry_correlation"].append(new_feature_correlation)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--maximum-records", type=int, default=600)
    parser.add_argument("--pair-candidates-per-record", type=int, default=8)
    parser.add_argument("--pair-points-per-candidate", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.maximum_records, args.pair_candidates_per_record, args.pair_points_per_candidate) < 1:
        raise ValueError("audit sampling limits must be positive")

    labels_path = args.labels.resolve()
    rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line]
    rows.sort(key=lambda row: (str(row["scene_id"]), str(row["episode_identity_sha256"]), int(row["decision_index"])))
    if len(rows) > args.maximum_records:
        chosen = np.linspace(0, len(rows) - 1, args.maximum_records, dtype=int)
        rows = [rows[int(index)] for index in chosen]

    audits = []
    for index, row in enumerate(rows):
        payload = torch.load(row["training_cache_path"], map_location="cpu", weights_only=False)
        audits.append(
            audit_memory(
                payload["local_memory"],
                seed=CONTROL_SEED + index,
                pair_candidates=args.pair_candidates_per_record,
                pair_points=args.pair_points_per_candidate,
            )
        )

    point_count = sum(audit["point_count"] for audit in audits)
    shell_changed = sum(audit["shell_changed"] for audit in audits)
    displacement_arrays = [audit["point_displacement_m"] for audit in audits]
    radial_change_arrays = [audit["absolute_radius_change_m"] for audit in audits]
    displacement = np.concatenate(displacement_arrays)
    radial_change = np.concatenate(radial_change_arrays)
    direction_cosine = np.concatenate([audit["direction_cosine"] for audit in audits if audit["direction_cosine"].size])
    report = {
        "schema": "nav3r-coordinate-shuffle-strength-audit/v154",
        "status": "complete",
        "role": "held-out-train post-PTv3 control-strength diagnostic; not a navigation metric",
        "control_scope": {
            "name": "post_ptv3_explicit_relative_xyz_transplant",
            "coordinates_changed": True,
            "distance_and_shell_recomputed": True,
            "frozen_ptv3_features_recomputed_after_intervention": False,
            "frozen_ptv3_features_preserved_exactly": all(audit["features_exact"] for audit in audits),
            "interpretation": "tests downstream use of explicit relative XYZ/shell binding, not sensitivity of PTv3 encoding to corrupted input geometry",
        },
        "labels_sha256": sha256_file(labels_path),
        "record_count": len(audits),
        "valid_point_count": point_count,
        "point_metrics": {
            "displacement_m": _quantiles(displacement_arrays),
            "original_candidate_radius_m": _quantiles(audit["old_radius_m"] for audit in audits),
            "shuffled_candidate_radius_m": _quantiles(audit["new_radius_m"] for audit in audits),
            "absolute_radius_change_m": _quantiles(radial_change_arrays),
            "shell_changed_fraction": float(shell_changed / point_count),
            "direction_cosine": _quantiles([direction_cosine]),
            "direction_changed_over_90deg_fraction": float((direction_cosine < 0).mean()),
            "displacement_over_0_10m_fraction": float((displacement > 0.10).mean()),
            "displacement_over_0_25m_fraction": float((displacement > 0.25).mean()),
            "displacement_over_0_50m_fraction": float((displacement > 0.50).mean()),
            "radial_change_over_0_25m_fraction": float((radial_change > 0.25).mean()),
            "radial_change_over_0_50m_fraction": float((radial_change > 0.50).mean()),
        },
        "candidate_metrics": {
            "centroid_displacement_m": _quantiles(audit["candidate_centroid_displacement_m"] for audit in audits),
            "radial_shell_total_variation": _quantiles(audit["candidate_radial_shell_total_variation"] for audit in audits),
        },
        "sampled_structural_metrics": {
            "pair_candidates_per_record": args.pair_candidates_per_record,
            "pair_points_per_candidate": args.pair_points_per_candidate,
            "pairwise_distance_absolute_change_m": _quantiles(audit["pairwise_distance_absolute_change_m"] for audit in audits),
            "old_vs_shuffled_pairwise_geometry_correlation": _quantiles(audit["pairwise_geometry_correlation"] for audit in audits),
            "ptv3_feature_distance_vs_original_geometry_correlation": _quantiles(audit["feature_distance_old_geometry_correlation"] for audit in audits),
            "ptv3_feature_distance_vs_shuffled_geometry_correlation": _quantiles(audit["feature_distance_new_geometry_correlation"] for audit in audits),
        },
        "diagnostic_boundaries": [
            "Large coordinate displacement alone does not make this a pre-PTv3 geometry control because frozen PTv3 features still encode the original cloud.",
            "Candidate-relative neighborhoods can retain similar radial marginals after cross-candidate transplantation even when point correspondence changes.",
        ],
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output_path)}))


if __name__ == "__main__":
    main()
