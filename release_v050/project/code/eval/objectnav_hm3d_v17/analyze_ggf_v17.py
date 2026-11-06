#!/usr/bin/env python3
"""Aggregate the frozen v17 baseline and three candidate-Adapter seeds."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np


SEEDS = (42, 123, 777)
METRICS = (
    "success",
    "spl",
    "soft_spl",
    "final_dtg_m",
    "path_length_m",
    "steps",
    "decision_count",
)


def read_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("records_*.jsonl")):
        with path.open("r", encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    identities = [str(record["identity_sha256"]) for record in records]
    if len(identities) != 12 or len(set(identities)) != 12:
        raise RuntimeError(f"{root}: expected 12 unique records, got {len(identities)}")
    return records


def bootstrap_ci(values: np.ndarray, seed: int, samples: int = 100_000) -> list[float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(value) for value in np.percentile(means, [2.5, 97.5])]


def exact_sign_flip_pvalue(values: np.ndarray) -> float:
    magnitudes = np.abs(values[np.abs(values) > 1.0e-12])
    if len(magnitudes) == 0:
        return 1.0
    observed = abs(float(values.mean()))
    permutations = np.asarray(
        [
            np.sum(np.asarray(signs, dtype=np.float64) * magnitudes) / len(values)
            for signs in itertools.product((-1.0, 1.0), repeat=len(magnitudes))
        ]
    )
    return float(np.mean(np.abs(permutations) >= observed - 1.0e-12))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    values = {metric: np.asarray([float(r[metric]) for r in records]) for metric in METRICS}
    decisions = [decision for record in records for decision in record["decision_trace"]]
    accepted_voxels: list[int] = []
    rejected_voxels: list[int] = []
    accepted_updates = 0
    rejected_updates = 0
    for record in records:
        for action in record["action_trace"]:
            update = action.get("point_cloud_update") or {}
            runtime = update.get("zplusm_runtime") or {}
            if runtime.get("zplusm_update_accepted") is True:
                accepted_updates += 1
                if runtime.get("ptv3_trusted_voxels") is not None:
                    accepted_voxels.append(int(runtime["ptv3_trusted_voxels"]))
            elif runtime.get("zplusm_update_accepted") is False:
                rejected_updates += 1
                rejected_voxels.append(int(runtime.get("candidate_ptv3_trusted_voxels", 0)))
    return {
        "episode_count": len(records),
        "SR": float(values["success"].mean()),
        "SPL": float(values["spl"].mean()),
        "SoftSPL": float(values["soft_spl"].mean()),
        "mean_final_DTG_m": float(values["final_dtg_m"].mean()),
        "median_final_DTG_m": float(np.median(values["final_dtg_m"])),
        "mean_path_length_m": float(values["path_length_m"].mean()),
        "mean_steps": float(values["steps"].mean()),
        "mean_decisions": float(values["decision_count"].mean()),
        "stop_rate": float(np.mean([bool(record["stop_called"]) for record in records])),
        "legacy_MTU3D_0_25m_arrival_rate": float(
            np.mean(
                [
                    bool(record["stop_called"]) and float(record["final_dtg_m"]) < 0.25
                    for record in records
                ]
            )
        ),
        "collisions": int(sum(int(record["collisions"]) for record in records)),
        "follower_failures": int(
            sum(record["termination_reason"] == "official_follower_failure" for record in records)
        ),
        "decision_count": len(decisions),
        "point_branch_active_decisions": int(
            sum(bool(d["details"].get("nav3r_point_branch_active")) for d in decisions)
        ),
        "ground_argmax_changed_decisions": int(
            sum(
                d["details"].get("nav3r_ground_argmax_equal") is False
                for d in decisions
            )
        ),
        "object_frontier_argmax_changed_decisions": int(
            sum(
                d["details"].get("nav3r_decision_argmax_equal") is False
                for d in decisions
            )
        ),
        "point_memory_append_enabled_any": any(
            bool(d["details"].get("ptv3_point_memory_append_enabled")) for d in decisions
        ),
        "point_decision_residual_enabled_any": any(
            bool(d["details"].get("ptv3_point_decision_residual_enabled")) for d in decisions
        ),
        "accepted_point_updates": accepted_updates,
        "rejected_point_updates": rejected_updates,
        "trusted_voxels_accepted_min_median_max": (
            [
                int(min(accepted_voxels)),
                float(np.median(accepted_voxels)),
                int(max(accepted_voxels)),
            ]
            if accepted_voxels
            else None
        ),
        "candidate_voxels_rejected_min_median_max": (
            [
                int(min(rejected_voxels)),
                float(np.median(rejected_voxels)),
                int(max(rejected_voxels)),
            ]
            if rejected_voxels
            else None
        ),
    }


def paired_stats(
    baseline: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
    ordered_ids: list[str],
    seed: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for offset, metric in enumerate(METRICS):
        deltas = np.asarray(
            [
                float(treatment[identity][metric]) - float(baseline[identity][metric])
                for identity in ordered_ids
            ],
            dtype=np.float64,
        )
        lower_is_better = metric == "final_dtg_m"
        wins = deltas < -1.0e-12 if lower_is_better else deltas > 1.0e-12
        losses = deltas > 1.0e-12 if lower_is_better else deltas < -1.0e-12
        ties = np.abs(deltas) <= 1.0e-12
        output[metric] = {
            "mean_delta_treatment_minus_baseline": float(deltas.mean()),
            "bootstrap_95_percent_ci": bootstrap_ci(deltas, seed + offset),
            "exact_two_sided_sign_flip_p": exact_sign_flip_pvalue(deltas),
            "wins": int(wins.sum()),
            "ties": int(ties.sum()),
            "losses": int(losses.sum()),
            "per_episode_delta": deltas.tolist(),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    ordered_ids = [str(item["identity_sha256"]) for item in selection["episodes"]]
    baseline_records = read_records(root / "baseline")
    seed_records = {seed: read_records(root / f"nav_seed{seed}") for seed in SEEDS}
    baseline = {str(record["identity_sha256"]): record for record in baseline_records}
    treatments = {
        seed: {str(record["identity_sha256"]): record for record in records}
        for seed, records in seed_records.items()
    }
    if set(baseline) != set(ordered_ids) or any(set(values) != set(ordered_ids) for values in treatments.values()):
        raise RuntimeError("paired identities do not match the frozen selection")

    summary: dict[str, Any] = {
        "schema": "nav3r-hm3d-objectnav-mtu3d-ggf-analysis/v17",
        "selection_file_sha256": (root / "selection.file.sha256").read_text(encoding="utf-8").split()[0],
        "episode_count": 12,
        "baseline": summarize(baseline_records),
        "seeds": {},
        "paired": {},
    }
    for seed in SEEDS:
        summary["seeds"][str(seed)] = summarize(seed_records[seed])
        summary["paired"][str(seed)] = paired_stats(
            baseline, treatments[seed], ordered_ids, 20260815 + seed
        )

    headline = ("SR", "SPL", "SoftSPL", "mean_final_DTG_m")
    summary["three_seed_macro"] = {}
    for metric in headline:
        values = np.asarray(
            [float(summary["seeds"][str(seed)][metric]) for seed in SEEDS]
        )
        summary["three_seed_macro"][metric] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "per_seed": values.tolist(),
        }

    averaged_treatment: dict[str, dict[str, Any]] = {}
    for identity in ordered_ids:
        averaged_treatment[identity] = {
            metric: float(np.mean([treatments[seed][identity][metric] for seed in SEEDS]))
            for metric in METRICS
        }
    summary["paired_three_seed_episode_average"] = paired_stats(
        baseline, averaged_treatment, ordered_ids, 20262026
    )

    root.joinpath("formal_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    episode_rows: list[dict[str, Any]] = []
    for index, identity in enumerate(ordered_ids):
        row: dict[str, Any] = {
            "selection_index": index,
            "identity_sha256": identity,
            "scene_id": baseline[identity]["scene_id"],
            "episode_id": baseline[identity]["episode_id"],
            "object_category": baseline[identity]["object_category"],
        }
        for name, record in [("baseline", baseline[identity])] + [
            (f"seed{seed}", treatments[seed][identity]) for seed in SEEDS
        ]:
            for metric in METRICS:
                row[f"{name}_{metric}"] = record[metric]
            row[f"{name}_stop"] = record["stop_called"]
            row[f"{name}_termination"] = record["termination_reason"]
            row[f"{name}_video"] = record["video"]
        episode_rows.append(row)
    with (root / "formal_episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)

    paired_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for metric in METRICS:
            item = summary["paired"][str(seed)][metric]
            paired_rows.append(
                {
                    "seed": seed,
                    "metric": metric,
                    **{key: value for key, value in item.items() if key != "per_episode_delta"},
                }
            )
    with (root / "formal_paired_statistics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
