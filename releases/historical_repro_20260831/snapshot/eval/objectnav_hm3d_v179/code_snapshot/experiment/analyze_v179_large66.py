#!/usr/bin/env python3
"""Pre-registered paired analysis for the v179 large ObjectNav retest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np


SEEDS = (42, 123, 777)
EXPECTED_ADAPTER_SHA256 = {
    42: "8b5900673461ccfdce00413563a983a38da480e1d73979dc33a93aafa96fe707",
    123: "ae602f9747d02f466926df03c0c0b506764c57e2b47d56e0f4ee0b5a52643526",
    777: "886e454edef9a947fa18b426c0197959af79ac62f42e109974e837ad21673e3c",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(directory: Path, expected_policy: str) -> dict[str, dict[str, Any]]:
    paths = sorted(directory.glob("records_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no records under {directory}")
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("policy") != expected_policy:
                raise ValueError(f"policy drift at {path}:{line_number}")
            if row.get("status", "complete") != "complete":
                raise ValueError(f"incomplete record at {path}:{line_number}")
            identity = str(row["identity_sha256"])
            if identity in rows:
                raise ValueError(f"duplicate identity {identity}")
            rows[identity] = row
    return rows


def stopped(row: dict[str, Any]) -> bool:
    return bool(row.get("stop_called"))


def success_at(
    row: dict[str, Any], threshold: float, *, require_stop: bool
) -> float:
    """Evaluate the explicitly named ObjectNav success convention.

    Habitat SR@0.10 m requires STOP.  The MTU3D hm3d-online convention at
    0.25 m only thresholds the final geodesic DTG and does not require STOP.
    Keeping the convention explicit prevents the two reported metrics from
    silently collapsing to the same evaluator.
    """

    inside = float(row["final_dtg_m"]) <= threshold
    return float(inside and (stopped(row) or not require_stop))


def spl_at(
    row: dict[str, Any], threshold: float, *, require_stop: bool
) -> float:
    success = success_at(row, threshold, require_stop=require_stop)
    if not success:
        return 0.0
    shortest = float(row["initial_dtg_m"])
    path = float(row["path_length_m"])
    return float(shortest / max(shortest, path, 1.0e-12))


Metric = tuple[str, bool, Callable[[dict[str, Any]], float]]
METRICS: tuple[Metric, ...] = (
    (
        "success_010m",
        True,
        lambda row: success_at(row, 0.10, require_stop=True),
    ),
    ("spl_010m", True, lambda row: spl_at(row, 0.10, require_stop=True)),
    (
        "success_025m",
        True,
        lambda row: success_at(row, 0.25, require_stop=False),
    ),
    ("spl_025m", True, lambda row: spl_at(row, 0.25, require_stop=False)),
    ("soft_spl", True, lambda row: float(row["soft_spl"])),
    ("final_dtg_m", False, lambda row: float(row["final_dtg_m"])),
    ("collision_rate", False, lambda row: float(row["collisions"]) / max(int(row["steps"]), 1)),
    ("path_length_m", False, lambda row: float(row["path_length_m"])),
    ("steps", False, lambda row: float(row["steps"])),
)


def metric_arrays(
    rows: dict[str, dict[str, Any]], identities: list[str]
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for name, _larger_is_better, function in METRICS:
        values = np.asarray([function(rows[identity]) for identity in identities], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite values for {name}")
        result[name] = values
    return result


def scene_means(values: np.ndarray, scenes: list[str]) -> tuple[list[str], np.ndarray]:
    unique = sorted(set(scenes))
    means = np.asarray(
        [values[np.asarray([scene == current for scene in scenes])].mean() for current in unique],
        dtype=np.float64,
    )
    return unique, means


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, samples: int) -> list[float]:
    sampled = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[sampled].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def exact_sign_p(positive: int, negative: int) -> float:
    count = positive + negative
    if count == 0:
        return 1.0
    tail = min(positive, negative)
    probability = sum(math.comb(count, k) for k in range(tail + 1)) / (2**count)
    return float(min(1.0, 2.0 * probability))


def summarize_condition(values: np.ndarray, scenes: list[str]) -> dict[str, Any]:
    unique, per_scene = scene_means(values, scenes)
    return {
        "episode_micro_mean": float(values.mean()),
        "scene_macro_mean": float(per_scene.mean()),
        "scene_count": len(unique),
        "per_scene": {scene: float(value) for scene, value in zip(unique, per_scene)},
    }


def paired_summary(
    treatment: np.ndarray,
    baseline: np.ndarray,
    scenes: list[str],
    *,
    larger_is_better: bool,
    rng: np.random.Generator,
    samples: int,
) -> dict[str, Any]:
    if len(treatment) == 0:
        return {"status": "empty", "episode_count": 0}
    raw = treatment - baseline
    benefit = raw if larger_is_better else -raw
    unique, per_scene = scene_means(benefit, scenes)
    positive = int((benefit > 1.0e-12).sum())
    negative = int((benefit < -1.0e-12).sum())
    return {
        "treatment_minus_baseline_episode_micro": float(raw.mean()),
        "benefit_episode_micro": float(benefit.mean()),
        "benefit_episode_bootstrap_ci95": bootstrap_ci(benefit, rng, samples),
        "benefit_scene_macro": float(per_scene.mean()),
        "benefit_scene_cluster_bootstrap_ci95": bootstrap_ci(per_scene, rng, samples),
        "episode_direction": {
            "positive": positive,
            "ties": int(len(benefit) - positive - negative),
            "negative": negative,
            "two_sided_exact_sign_p": exact_sign_p(positive, negative),
        },
        "scene_direction": {
            "positive": int((per_scene > 1.0e-12).sum()),
            "ties": int((np.abs(per_scene) <= 1.0e-12).sum()),
            "negative": int((per_scene < -1.0e-12).sum()),
        },
        "per_scene_benefit": {scene: float(value) for scene, value in zip(unique, per_scene)},
    }


def provenance_adapter_hashes(directory: Path) -> list[str]:
    values: set[str] = set()
    for path in sorted(directory.glob("provenance_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = (((payload.get("worker_ready") or {}).get("hashes") or {}).get("adapter"))
        if value:
            values.add(str(value))
    return sorted(values)


def branch_audit(
    directory: Path,
    rows: dict[str, dict[str, Any]],
    expected_adapter: str | None,
) -> dict[str, Any]:
    decisions = [decision for row in rows.values() for decision in row.get("decision_trace", [])]
    details = [decision.get("details") or {} for decision in decisions]
    record_adapter_hashes = sorted(
        {
            str(row.get("point_adapter_checkpoint_sha256"))
            for row in rows.values()
            if row.get("point_adapter_checkpoint_sha256")
        }
    )
    provenance_hashes = provenance_adapter_hashes(directory)
    videos = [str(row.get("video", "")) for row in rows.values()]
    return {
        "episode_count": len(rows),
        "decision_count": len(decisions),
        "point_branch_active_decisions": sum(
            bool(item.get("nav3r_point_branch_active")) for item in details
        ),
        "ground_argmax_changed_decisions": sum(
            item.get("nav3r_ground_argmax_equal") is False for item in details
        ),
        "decision_argmax_changed_decisions": sum(
            item.get("nav3r_decision_argmax_equal") is False for item in details
        ),
        "adapter_hashes_from_records": record_adapter_hashes,
        "adapter_hashes_from_provenance": provenance_hashes,
        "expected_adapter_sha256": expected_adapter,
        "adapter_hash_matches": expected_adapter is None or provenance_hashes == [expected_adapter],
        "stop_count": sum(stopped(row) for row in rows.values()),
        "follower_failure_count": sum(
            row.get("termination_reason") == "official_follower_failure"
            for row in rows.values()
        ),
        "video_path_nonempty_count": sum(bool(path) for path in videos),
        "goal_coordinates_passed_to_policy_any": any(
            bool(row.get("official_goal_coordinates_passed_to_policy"))
            for row in rows.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--original-selection", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260822)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()

    root = args.experiment_root
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    original = json.loads(args.original_selection.read_text(encoding="utf-8"))
    identities = [str(row["identity_sha256"]) for row in selection["episodes"]]
    scenes = [str(row["scene_id"]) for row in selection["episodes"]]
    categories = [str(row["object_category"]) for row in selection["episodes"]]
    old_scenes = {str(row["scene_id"]) for row in original["episodes"]}

    maps = {"baseline": load_records(root / "baseline", "mtu3d_baseline")}
    maps.update(
        {
            f"seed{seed}": load_records(
                root / f"nav_seed{seed}", "nav3r_zplusm_mtu3d"
            )
            for seed in SEEDS
        }
    )
    expected_set = set(identities)
    for name, rows in maps.items():
        if set(rows) != expected_set:
            missing = sorted(expected_set - set(rows))
            extra = sorted(set(rows) - expected_set)
            raise ValueError(f"{name} identity mismatch missing={missing} extra={extra}")

    arrays = {name: metric_arrays(rows, identities) for name, rows in maps.items()}
    rng = np.random.default_rng(args.bootstrap_seed)
    condition_summaries = {
        name: {
            metric: summarize_condition(values, scenes)
            for metric, values in metrics.items()
        }
        for name, metrics in arrays.items()
    }
    comparisons: dict[str, Any] = {}
    for seed in SEEDS:
        comparisons[f"seed{seed}_vs_baseline"] = {}
        for metric, larger_is_better, _function in METRICS:
            comparisons[f"seed{seed}_vs_baseline"][metric] = paired_summary(
                arrays[f"seed{seed}"][metric],
                arrays["baseline"][metric],
                scenes,
                larger_is_better=larger_is_better,
                rng=rng,
                samples=args.bootstrap_samples,
            )

    averaged = {
        metric: np.mean(
            np.stack([arrays[f"seed{seed}"][metric] for seed in SEEDS]), axis=0
        )
        for metric, _larger_is_better, _function in METRICS
    }
    three_seed_comparison = {}
    for metric, larger_is_better, _function in METRICS:
        three_seed_comparison[metric] = paired_summary(
            averaged[metric],
            arrays["baseline"][metric],
            scenes,
            larger_is_better=larger_is_better,
            rng=rng,
            samples=args.bootstrap_samples,
        )

    strata: dict[str, Any] = {}
    for stratum, indices in {
        "original_scene_overlap": [i for i, scene in enumerate(scenes) if scene in old_scenes],
        "new_scenes": [i for i, scene in enumerate(scenes) if scene not in old_scenes],
    }.items():
        stratum_scenes = [scenes[index] for index in indices]
        strata[stratum] = {
            "episode_count": len(indices),
            "scene_count": len(set(stratum_scenes)),
            "three_seed_average_vs_baseline": {
                metric: paired_summary(
                    averaged[metric][indices],
                    arrays["baseline"][metric][indices],
                    stratum_scenes,
                    larger_is_better=larger_is_better,
                    rng=rng,
                    samples=args.bootstrap_samples,
                )
                for metric, larger_is_better, _function in METRICS
            },
        }

    report = {
        "schema": "nav3r-global-semantic-b64-large-objectnav-analysis/v179",
        "status": "complete",
        "experiment_root": str(root),
        "selection_file_sha256": sha256_file(selection_path),
        "selection_sha256": selection.get("selection_sha256"),
        "episode_count": len(identities),
        "scene_count": len(set(scenes)),
        "category_counts": {
            category: categories.count(category) for category in sorted(set(categories))
        },
        "identity_overlap_with_original_12": len(
            set(identities)
            & {str(row["identity_sha256"]) for row in original["episodes"]}
        ),
        "scene_overlap_with_original_12": len(set(scenes) & old_scenes),
        "conditions": condition_summaries,
        "paired_seed_vs_baseline": comparisons,
        "paired_three_seed_average_vs_baseline": three_seed_comparison,
        "scene_strata": strata,
        "branch_audit": {
            "baseline": branch_audit(root / "baseline", maps["baseline"], None),
            **{
                f"seed{seed}": branch_audit(
                    root / f"nav_seed{seed}",
                    maps[f"seed{seed}"],
                    EXPECTED_ADAPTER_SHA256[seed],
                )
                for seed in SEEDS
            },
        },
        "interpretation_boundary": (
            "Closed-loop trajectories are paired by episode identity; after action "
            "divergence they are outcomes, not same-state counterfactuals."
        ),
    }
    output = args.output_json or (root / "v179_large66_analysis.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for index, identity in enumerate(identities):
        row: dict[str, Any] = {
            "index": index,
            "identity_sha256": identity,
            "scene_id": scenes[index],
            "object_category": categories[index],
            "scene_in_original_12": scenes[index] in old_scenes,
        }
        for condition in maps:
            for metric, _larger_is_better, _function in METRICS:
                row[f"{condition}_{metric}"] = arrays[condition][metric][index]
            row[f"{condition}_video"] = maps[condition][identity].get("video")
        rows.append(row)
    csv_output = args.output_csv or (root / "v179_large66_episodes.csv")
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    with csv_output.open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": "complete", "output": str(output)}))


if __name__ == "__main__":
    main()
