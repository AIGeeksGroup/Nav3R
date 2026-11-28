#!/usr/bin/env python3
"""Paired multi-seed analysis for the fresh held-out ObjectNav protocol."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np


def load_records(paths: list[Path]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = str(row["identity_sha256"])
                if identity in records:
                    raise RuntimeError(f"duplicate episode identity: {identity}")
                records[identity] = row
    return records


def parse_seed_record(value: str) -> tuple[int, Path]:
    seed_text, separator, path_text = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected SEED=PATH")
    try:
        seed = int(seed_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("seed must be an integer") from error
    return seed, Path(path_text)


def episode_metric(
    row: dict[str, Any], threshold: float, require_stop: bool
) -> dict[str, float]:
    success = float(
        (not require_stop or bool(row["stop_called"]))
        and float(row["final_dtg_m"]) <= threshold
    )
    initial = float(row["initial_dtg_m"])
    path = float(row["path_length_m"])
    return {
        "sr": success,
        "spl": success * initial / max(initial, path, 1.0e-8),
    }


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def summarize(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(records.values())
    habitat = [episode_metric(row, 0.10, True) for row in rows]
    mtu3d = [episode_metric(row, 0.25, False) for row in rows]
    stop25 = [episode_metric(row, 0.25, True) for row in rows]
    summary = {
        "episode_count": len(rows),
        "habitat_0p10": {
            "sr": mean([row["sr"] for row in habitat]),
            "spl": mean([row["spl"] for row in habitat]),
        },
        "mtu3d_0p25": {
            "sr": mean([row["sr"] for row in mtu3d]),
            "spl": mean([row["spl"] for row in mtu3d]),
        },
        "stop_aware_0p25_audit": {
            "sr": mean([row["sr"] for row in stop25]),
            "spl": mean([row["spl"] for row in stop25]),
        },
        "soft_spl": mean([float(row["soft_spl"]) for row in rows]),
        "final_dtg_m": mean([float(row["final_dtg_m"]) for row in rows]),
        "path_length_m": mean([float(row["path_length_m"]) for row in rows]),
        "collision_per_action_rate": mean(
            [float(row["collision_per_action_rate"]) for row in rows]
        ),
        "explicit_stop_rate": mean([float(bool(row["stop_called"])) for row in rows]),
    }
    by_category: dict[str, Any] = {}
    for category in sorted({str(row["object_category"]) for row in rows}):
        category_rows = [
            row for row in rows if str(row["object_category"]) == category
        ]
        category_habitat = [
            episode_metric(row, 0.10, True) for row in category_rows
        ]
        category_mtu3d = [
            episode_metric(row, 0.25, False) for row in category_rows
        ]
        by_category[category] = {
            "episode_count": len(category_rows),
            "habitat_0p10_sr": mean([row["sr"] for row in category_habitat]),
            "habitat_0p10_spl": mean([row["spl"] for row in category_habitat]),
            "mtu3d_0p25_sr": mean([row["sr"] for row in category_mtu3d]),
            "mtu3d_0p25_spl": mean([row["spl"] for row in category_mtu3d]),
        }
    summary["by_category"] = by_category
    return summary


def cluster_percentile_ci(
    values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator
) -> list[float]:
    count = len(values)
    if count < 2:
        value = float(values[0]) if count else float("nan")
        return [value, value]
    unique_clusters = np.unique(clusters)
    cluster_totals = np.asarray(
        [values[clusters == cluster].sum() for cluster in unique_clusters]
    )
    cluster_counts = np.asarray(
        [(clusters == cluster).sum() for cluster in unique_clusters]
    )
    indices = rng.integers(
        0, len(unique_clusters), size=(20_000, len(unique_clusters))
    )
    sampled = cluster_totals[indices].sum(axis=1) / cluster_counts[indices].sum(
        axis=1
    )
    return [float(value) for value in np.percentile(sampled, [2.5, 97.5])]


def cluster_sign_flip_pvalue(
    values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator
) -> float:
    if not len(values):
        return float("nan")
    unique_clusters = np.unique(clusters)
    cluster_totals = np.asarray(
        [values[clusters == cluster].sum() for cluster in unique_clusters]
    )
    observed = abs(float(values.mean()))
    signs = rng.choice((-1.0, 1.0), size=(50_000, len(unique_clusters)))
    null = np.abs((signs * cluster_totals[None, :]).sum(axis=1) / len(values))
    return float((1 + np.count_nonzero(null >= observed)) / (len(null) + 1))


def point_audit(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    updates = [
        action["point_cloud_update"]["zplusm_runtime"]
        for record in records.values()
        for action in record.get("action_trace", [])
        if action.get("point_cloud_update")
        and action["point_cloud_update"].get("zplusm_runtime")
    ]
    accepted = [row for row in updates if row.get("zplusm_update_accepted")]
    errors = [
        float(row["current_view_point_error_after_metric_scale"]["median_m"])
        for row in accepted
        if row.get("current_view_point_error_after_metric_scale")
    ]
    trusted = [
        int(row["ptv3_trusted_voxels"])
        for row in accepted
        if row.get("ptv3_trusted_voxels") is not None
    ]
    return {
        "update_count": len(updates),
        "accepted_count": len(accepted),
        "rejected_count": len(updates) - len(accepted),
        "accepted_rate": len(accepted) / max(len(updates), 1),
        "persistent_session_reuse_count": sum(
            bool(row.get("stream_session_reused")) for row in updates
        ),
        "accepted_current_view_point_median_error_mean_m": (
            float(np.mean(errors)) if errors else None
        ),
        "accepted_current_view_point_median_error_max_m": (
            float(np.max(errors)) if errors else None
        ),
        "trusted_voxels_min": min(trusted) if trusted else None,
        "trusted_voxels_max": max(trusted) if trusted else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-record", type=Path, action="append", required=True)
    parser.add_argument(
        "--nav-record", type=parse_seed_record, action="append", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = load_records(args.baseline_record)
    grouped_paths: dict[int, list[Path]] = defaultdict(list)
    for seed, path in args.nav_record:
        grouped_paths[seed].append(path)
    nav_by_seed = {
        seed: load_records(paths) for seed, paths in sorted(grouped_paths.items())
    }
    if len(nav_by_seed) != 3:
        raise RuntimeError(f"expected three seeds, got {sorted(nav_by_seed)}")
    baseline_ids = set(baseline)
    for seed, records in nav_by_seed.items():
        if set(records) != baseline_ids:
            raise RuntimeError(
                f"seed {seed} is not paired to baseline: "
                f"missing={len(baseline_ids-set(records))}, "
                f"extra={len(set(records)-baseline_ids)}"
            )

    report: dict[str, Any] = {
        "schema": "nav3r-objectnav-multiseed-analysis/v21",
        "episode_count": len(baseline),
        "scene_cluster_count": len(
            {str(row["scene_id"]) for row in baseline.values()}
        ),
        "seed_count": len(nav_by_seed),
        "seeds": sorted(nav_by_seed),
        "inference_unit": (
            "HM3D scene cluster; episode point estimates are retained, while "
            "confidence intervals and sign-flip tests resample/flip scenes"
        ),
        "metric_definitions": {
            "habitat_0p10": "STOP and final geodesic DTG <= 0.10 m",
            "mtu3d_0p25": (
                "MTU3D ovon-nav.py reproduction: final geodesic DTG <= 0.25 m; "
                "upstream does not separately test STOP"
            ),
            "stop_aware_0p25_audit": "STOP and final geodesic DTG <= 0.25 m",
        },
        "baseline": summarize(baseline),
        "nav_by_seed": {
            str(seed): {**summarize(records), "point_audit": point_audit(records)}
            for seed, records in nav_by_seed.items()
        },
    }

    scalar_paths: dict[str, Callable[[dict[str, Any]], float]] = {
        "habitat_0p10_sr": lambda row: episode_metric(row, 0.10, True)["sr"],
        "habitat_0p10_spl": lambda row: episode_metric(row, 0.10, True)["spl"],
        "mtu3d_0p25_sr": lambda row: episode_metric(row, 0.25, False)["sr"],
        "mtu3d_0p25_spl": lambda row: episode_metric(row, 0.25, False)["spl"],
        "soft_spl": lambda row: float(row["soft_spl"]),
        "final_dtg_m": lambda row: float(row["final_dtg_m"]),
    }
    identities = sorted(baseline)
    scene_clusters = np.asarray(
        [str(baseline[key]["scene_id"]) for key in identities]
    )
    paired: dict[str, Any] = {}
    rng = np.random.default_rng(20260821)
    for name, function in scalar_paths.items():
        per_seed_deltas = {
            str(seed): np.asarray(
                [function(records[key]) - function(baseline[key]) for key in identities],
                dtype=np.float64,
            )
            for seed, records in nav_by_seed.items()
        }
        episode_seed_mean = np.stack(list(per_seed_deltas.values()), axis=0).mean(axis=0)
        improvement = (
            -episode_seed_mean if name == "final_dtg_m" else episode_seed_mean
        )
        paired[name] = {
            "direction": "lower_is_better" if name == "final_dtg_m" else "higher_is_better",
            "per_seed_mean_nav_minus_baseline": {
                seed: float(values.mean()) for seed, values in per_seed_deltas.items()
            },
            "three_seed_mean_nav_minus_baseline": float(episode_seed_mean.mean()),
            "scene_cluster_bootstrap_95_percent_ci": cluster_percentile_ci(
                episode_seed_mean, scene_clusters, rng
            ),
            "scene_cluster_sign_flip_two_sided_p": cluster_sign_flip_pvalue(
                episode_seed_mean, scene_clusters, rng
            ),
            "episode_wins_ties_losses_after_seed_average": {
                "wins": int((improvement > 1.0e-12).sum()),
                "ties": int((np.abs(improvement) <= 1.0e-12).sum()),
                "losses": int((improvement < -1.0e-12).sum()),
            },
        }
    report["paired_delta"] = paired

    metric_keys = (
        ("habitat_0p10", "sr"),
        ("habitat_0p10", "spl"),
        ("mtu3d_0p25", "sr"),
        ("mtu3d_0p25", "spl"),
    )
    report["three_seed_summary"] = {}
    seed_summaries = [summarize(records) for records in nav_by_seed.values()]
    for group, key in metric_keys:
        values = np.asarray([row[group][key] for row in seed_summaries])
        report["three_seed_summary"][f"{group}_{key}"] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
