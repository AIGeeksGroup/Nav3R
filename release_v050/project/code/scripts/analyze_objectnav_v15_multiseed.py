#!/usr/bin/env python3
"""Paired multiseed analysis for the frozen HM3D ObjectNav-v2 evaluation.

The unit of resampling is an official episode identity.  Adapter seeds are
averaged within each identity before paired inference, so the three correlated
runs of one episode are never treated as three independent samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

import numpy as np


METRICS = (
    "success",
    "spl",
    "success_010m",
    "spl_010m",
    "success_025m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "path_length_m",
    "steps",
    "collision_per_action_rate",
    "collision_per_forward_rate",
    "runtime_seconds",
)
CORE_DUPLICATE_FIELDS = (
    "policy",
    "identity_sha256",
    "scene_id",
    "episode_id",
    "episode_index",
    "object_category",
    "success",
    "spl",
    "success_010m",
    "spl_010m",
    "success_025m",
    "spl_025m",
    "soft_spl",
    "initial_dtg_m",
    "final_dtg_m",
    "path_length_m",
    "stop_called",
    "steps",
    "collisions",
    "forward_actions",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw_path = text.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(raw_path)


def _selection_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("selected", "episodes", "selection"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    raise ValueError("selection JSON has no selected episode list")


def _selection_internal_sha(payload: dict[str, Any]) -> str | None:
    for key in ("selection_sha256", "canonical_selection_sha256", "sha256"):
        value = payload.get(key)
        if isinstance(value, str) and len(value) == 64:
            return value
    return None


def _equivalent_duplicate(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left.get(field) == right.get(field) for field in CORE_DUPLICATE_FIELDS)


def _load_records(directory: Path, expected_policy: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    record_files = sorted(directory.rglob("records_*.jsonl"))
    if not record_files:
        raise FileNotFoundError(f"no records_*.jsonl in {directory}")
    for path in record_files:
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("status") != "complete":
                raise ValueError(f"incomplete record: {path}:{line_number}")
            if record.get("policy") != expected_policy:
                continue
            if (
                expected_policy == "nav3r_zplusm_mtu3d"
                and record.get("candidate_local_control_mode", "none") != "none"
            ):
                raise ValueError(
                    f"main Nav3R analysis contains a causal-control rollout: {path}:{line_number}"
                )
            identity = str(record.get("identity_sha256", ""))
            if len(identity) != 64:
                raise ValueError(f"invalid identity: {path}:{line_number}")
            grouped[identity].append((path, record))

    deduplicated: dict[str, dict[str, Any]] = {}
    for identity, candidates in grouped.items():
        reference = candidates[0][1]
        for source, candidate in candidates[1:]:
            if not _equivalent_duplicate(reference, candidate):
                raise ValueError(
                    f"conflicting duplicate identity {identity} in {source}"
                )
        deduplicated[identity] = reference
    return deduplicated


def _record_metric(record: dict[str, Any], metric: str) -> float:
    value = record.get(metric)
    if value is None:
        raise ValueError(f"record {record.get('identity_sha256')} lacks {metric}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"record {record.get('identity_sha256')} has non-finite {metric}")
    return number


def _metric_summary(values: Iterable[float]) -> dict[str, float | int]:
    materialized = [float(value) for value in values]
    if not materialized:
        raise ValueError("cannot summarize an empty metric")
    return {
        "n": len(materialized),
        "mean": mean(materialized),
        "sample_std": stdev(materialized) if len(materialized) > 1 else 0.0,
        "minimum": min(materialized),
        "maximum": max(materialized),
    }


def _two_sided_sign_test(deltas: np.ndarray, tolerance: float = 1e-12) -> dict[str, Any]:
    positive = int(np.count_nonzero(deltas > tolerance))
    negative = int(np.count_nonzero(deltas < -tolerance))
    ties = int(deltas.size - positive - negative)
    non_ties = positive + negative
    if non_ties == 0:
        p_value = 1.0
    else:
        lower_tail = sum(math.comb(non_ties, k) for k in range(min(positive, negative) + 1))
        p_value = min(1.0, 2.0 * lower_tail / (2**non_ties))
    return {
        "positive": positive,
        "ties": ties,
        "negative": negative,
        "non_tie_count": non_ties,
        "two_sided_exact_p": p_value,
    }


def _paired_analysis(
    baseline: np.ndarray,
    candidate: np.ndarray,
    scene_ids: list[str],
    *,
    larger_is_better: bool,
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> dict[str, Any]:
    raw_delta = candidate - baseline
    improvement = raw_delta if larger_is_better else -raw_delta
    if len(scene_ids) != improvement.size:
        raise ValueError("scene IDs do not align with paired episode deltas")
    scenes = sorted(set(scene_ids))
    scene_sums = np.asarray(
        [
            improvement[np.asarray([value == scene for value in scene_ids])].sum()
            for scene in scenes
        ],
        dtype=np.float64,
    )
    scene_counts = np.asarray(
        [sum(value == scene for value in scene_ids) for scene in scenes],
        dtype=np.float64,
    )
    scene_means = scene_sums / scene_counts
    sampled_scenes = rng.integers(
        0, len(scenes), size=(bootstrap_samples, len(scenes))
    )
    episode_micro_bootstrap = scene_sums[sampled_scenes].sum(axis=1) / scene_counts[
        sampled_scenes
    ].sum(axis=1)
    scene_macro_bootstrap = scene_means[sampled_scenes].mean(axis=1)
    return {
        "larger_is_better": larger_is_better,
        "baseline_mean": float(baseline.mean()),
        "candidate_three_seed_episode_mean": float(candidate.mean()),
        "candidate_minus_baseline": float(raw_delta.mean()),
        "improvement": float(improvement.mean()),
        "scene_count": len(scenes),
        "scene_macro_improvement": float(scene_means.mean()),
        "scene_cluster_bootstrap_episode_micro_improvement_95_percent_ci": [
            float(np.quantile(episode_micro_bootstrap, 0.025)),
            float(np.quantile(episode_micro_bootstrap, 0.975)),
        ],
        "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci": [
            float(np.quantile(scene_macro_bootstrap, 0.025)),
            float(np.quantile(scene_macro_bootstrap, 0.975)),
        ],
        "scene_direction": _two_sided_sign_test(scene_means),
        "per_episode_candidate_minus_baseline": raw_delta.tolist(),
        "per_scene_improvement": {
            scene: float(value) for scene, value in zip(scenes, scene_means)
        },
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    output = {metric: mean(_record_metric(record, metric) for record in records) for metric in METRICS}
    action_count = sum(int(record["steps"]) for record in records)
    collision_count = sum(int(record["collisions"]) for record in records)
    forward_action_count = sum(int(record["forward_actions"]) for record in records)
    output.update(
        {
            "episode_count": len(records),
            "success_count": sum(int(bool(record["success"])) for record in records),
            "success_count_010m": sum(
                int(bool(record["success_010m"])) for record in records
            ),
            "success_count_025m": sum(
                int(bool(record["success_025m"])) for record in records
            ),
            "stop_count": sum(int(bool(record["stop_called"])) for record in records),
            "false_stop_count": sum(
                int(bool(record["stop_called"]) and not bool(record["success"]))
                for record in records
            ),
            "action_count": action_count,
            "collision_count": collision_count,
            "forward_action_count": forward_action_count,
            "collision_per_action_global": collision_count / action_count,
            "collision_per_forward_global": (
                collision_count / forward_action_count
                if forward_action_count
                else 0.0
            ),
            "total_runtime_seconds": sum(
                _record_metric(record, "runtime_seconds") for record in records
            ),
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seed", type=_named_path, action="append", required=True)
    parser.add_argument("--expected-seed-count", type=int, default=3)
    parser.add_argument("--indices", default="0-11")
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260815)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.bootstrap_samples < 1:
        raise ValueError("bootstrap-samples must be positive")
    seed_directories = dict(args.seed)
    if args.expected_seed_count < 1:
        raise ValueError("expected seed count must be positive")
    if (
        len(seed_directories) != args.expected_seed_count
        or len(seed_directories) != len(args.seed)
    ):
        raise ValueError(
            f"exactly {args.expected_seed_count} uniquely named adapter seeds are required"
        )

    if "-" in args.indices and "," not in args.indices:
        start_text, end_text = args.indices.split("-", 1)
        indices = list(range(int(start_text), int(end_text) + 1))
    else:
        indices = [int(value) for value in args.indices.split(",") if value]

    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    all_selection = _selection_items(selection_payload)
    selected = [all_selection[index] for index in indices]
    identities = [str(item["identity_sha256"]) for item in selected]
    if len(set(identities)) != len(identities):
        raise ValueError("selection indices contain duplicate identities")

    baseline_map = _load_records(args.baseline, "mtu3d_baseline")
    seed_maps = {
        name: _load_records(path, "nav3r_zplusm_mtu3d")
        for name, path in seed_directories.items()
    }
    for label, records in [("baseline", baseline_map), *seed_maps.items()]:
        missing = sorted(set(identities) - set(records))
        if missing:
            raise ValueError(f"{label} lacks selected identities: {missing}")

    baseline_records = [baseline_map[identity] for identity in identities]
    seed_records = {
        name: [records[identity] for identity in identities]
        for name, records in seed_maps.items()
    }
    seed_aggregates = {
        name: _aggregate(records) for name, records in seed_records.items()
    }

    three_seed_aggregate: dict[str, Any] = {}
    for metric in METRICS:
        values = [float(aggregate[metric]) for aggregate in seed_aggregates.values()]
        three_seed_aggregate[metric] = _metric_summary(values)

    rng = np.random.default_rng(args.bootstrap_seed)
    paired: dict[str, Any] = {}
    paired_metric_directions = {
        "success": True,
        "spl": True,
        "success_010m": True,
        "spl_010m": True,
        "success_025m": True,
        "spl_025m": True,
        "soft_spl": True,
        "final_dtg_m": False,
        "collision_per_action_rate": False,
    }
    for metric, larger_is_better in paired_metric_directions.items():
        baseline_values = np.asarray(
            [_record_metric(record, metric) for record in baseline_records], dtype=np.float64
        )
        seed_matrix = np.asarray(
            [
                [_record_metric(record, metric) for record in records]
                for records in seed_records.values()
            ],
            dtype=np.float64,
        )
        candidate_values = seed_matrix.mean(axis=0)
        paired[metric] = _paired_analysis(
            baseline_values,
            candidate_values,
            [str(item["scene_id"]) for item in selected],
            larger_is_better=larger_is_better,
            rng=rng,
            bootstrap_samples=args.bootstrap_samples,
        )

    categories: dict[str, Any] = {}
    category_to_positions: dict[str, list[int]] = defaultdict(list)
    for position, item in enumerate(selected):
        category_to_positions[str(item["object_category"])].append(position)
    for category, positions in sorted(category_to_positions.items()):
        category_result: dict[str, Any] = {"episode_count": len(positions)}
        for metric in (
            "success_010m",
            "spl_010m",
            "success_025m",
            "spl_025m",
            "soft_spl",
            "final_dtg_m",
        ):
            baseline_values = [
                _record_metric(baseline_records[position], metric) for position in positions
            ]
            candidate_values = [
                mean(
                    _record_metric(records[position], metric)
                    for records in seed_records.values()
                )
                for position in positions
            ]
            category_result[metric] = {
                "baseline": mean(baseline_values),
                "nav3r_three_seed_episode_mean": mean(candidate_values),
                "candidate_minus_baseline": mean(candidate_values)
                - mean(baseline_values),
            }
        categories[category] = category_result

    category_macro: dict[str, Any] = {}
    for metric in (
        "success_010m",
        "spl_010m",
        "success_025m",
        "spl_025m",
        "soft_spl",
        "final_dtg_m",
    ):
        baseline_values = [
            float(result[metric]["baseline"]) for result in categories.values()
        ]
        candidate_values = [
            float(result[metric]["nav3r_three_seed_episode_mean"])
            for result in categories.values()
        ]
        category_macro[metric] = {
            "category_count": len(categories),
            "baseline": mean(baseline_values),
            "nav3r_three_seed_episode_mean": mean(candidate_values),
            "candidate_minus_baseline": mean(candidate_values)
            - mean(baseline_values),
        }

    episode_rows = []
    for position, (item, identity) in enumerate(zip(selected, identities)):
        row = {
            "selection_index": indices[position],
            "identity_sha256": identity,
            "scene_id": item["scene_id"],
            "episode_id": item["episode_id"],
            "object_category": item["object_category"],
            "baseline": {
                metric: _record_metric(baseline_records[position], metric)
                for metric in (
                    "success_010m",
                    "spl_010m",
                    "success_025m",
                    "spl_025m",
                    "soft_spl",
                    "final_dtg_m",
                    "steps",
                )
            },
            "seeds": {
                name: {
                    metric: _record_metric(records[position], metric)
                    for metric in (
                        "success_010m",
                        "spl_010m",
                        "success_025m",
                        "spl_025m",
                        "soft_spl",
                        "final_dtg_m",
                        "steps",
                    )
                }
                for name, records in seed_records.items()
            },
        }
        episode_rows.append(row)

    output = {
        "schema": "nav3r-hm3d-objectnav-v15-multiseed-analysis/v1",
        "analysis_policy": {
            "episode_is_point_estimate_unit": True,
            "scene_is_cluster_bootstrap_and_sign_test_unit": True,
            "adapter_seeds_averaged_within_episode_before_paired_inference": True,
            "three_seed_runs_treated_as_independent_episodes": False,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
            "sign_test": "two-sided exact binomial over paired scene means after removing ties",
        },
        "selection": {
            "path": str(args.selection.resolve()),
            "file_sha256": _sha256(args.selection),
            "internal_selection_sha256": _selection_internal_sha(selection_payload),
            "indices": indices,
            "episode_count": len(identities),
        },
        "baseline": _aggregate(baseline_records),
        "seeds": seed_aggregates,
        "three_seed_aggregate_across_seed_level_metrics": three_seed_aggregate,
        "paired_episode_analysis": paired,
        "by_category": categories,
        "category_macro": category_macro,
        "episodes": episode_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "schema": output["schema"],
                "episode_count": len(identities),
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
