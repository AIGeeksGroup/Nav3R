#!/usr/bin/env python3
"""Paired three-seed analysis for official online VLN-CE episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np


METRICS = (
    "success",
    "spl",
    "soft_spl",
    "oracle_success",
    "ndtw",
    "sdtw",
    "final_dtg_m",
    "path_length_m",
    "steps",
    "collision_per_action_rate",
    "runtime_seconds",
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


def _selection_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("episodes", "selected", "selection"):
        rows = payload.get(key)
        if isinstance(rows, list):
            return rows
    raise ValueError("selection JSON has no episode list")


def _load_records(directory: Path, policy: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    files = sorted(directory.rglob("records_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no records_*.jsonl below {directory}")
    for path in files:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("policy") != policy:
                continue
            if (
                policy == "nav3r_zplusm_mtu3d"
                and record.get("candidate_local_control_mode", "none") != "none"
            ):
                raise ValueError(
                    f"main Nav3R analysis contains a causal-control rollout at "
                    f"{path}:{line_number}"
                )
            if record.get("status") != "complete" or record.get("task") != "vlnce":
                raise ValueError(f"invalid VLN-CE record at {path}:{line_number}")
            identity = str(record.get("identity_sha256", ""))
            if len(identity) != 64:
                raise ValueError(f"invalid identity at {path}:{line_number}")
            grouped[identity].append((path, record))
    records: dict[str, dict[str, Any]] = {}
    comparable = (
        "scene_id",
        "episode_id",
        "success",
        "spl",
        "soft_spl",
        "oracle_success",
        "ndtw",
        "sdtw",
        "final_dtg_m",
        "path_length_m",
        "steps",
        "stop_called",
    )
    for identity, candidates in grouped.items():
        reference = candidates[0][1]
        for source, candidate in candidates[1:]:
            if any(reference.get(key) != candidate.get(key) for key in comparable):
                raise ValueError(f"conflicting duplicate {identity} in {source}")
        records[identity] = reference
    return records


def _metric(record: dict[str, Any], key: str) -> float:
    value = record.get(key)
    if value is None:
        raise ValueError(f"record {record.get('identity_sha256')} lacks {key}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"record {record.get('identity_sha256')} has non-finite {key}")
    return number


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    output = {
        metric: mean(_metric(record, metric) for record in records)
        for metric in METRICS
    }
    output.update(
        {
            "episode_count": len(records),
            "success_count": sum(int(bool(record["success"])) for record in records),
            "oracle_success_count": sum(
                int(bool(record["oracle_success"])) for record in records
            ),
            "stop_count": sum(int(bool(record["stop_called"])) for record in records),
            "collision_count": sum(int(record["collisions"]) for record in records),
            "total_runtime_seconds": sum(
                _metric(record, "runtime_seconds") for record in records
            ),
        }
    )
    return output


def _seed_summary(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": mean(values),
        "sample_std": stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
    }


def _sign_test(improvement: np.ndarray, tolerance: float = 1e-12) -> dict[str, Any]:
    positive = int(np.count_nonzero(improvement > tolerance))
    negative = int(np.count_nonzero(improvement < -tolerance))
    ties = int(improvement.size - positive - negative)
    non_ties = positive + negative
    if non_ties:
        tail = sum(math.comb(non_ties, k) for k in range(min(positive, negative) + 1))
        p_value = min(1.0, 2.0 * tail / (2**non_ties))
    else:
        p_value = 1.0
    return {
        "positive": positive,
        "ties": ties,
        "negative": negative,
        "two_sided_exact_p": p_value,
    }


def _paired(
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
    samples = rng.integers(0, len(scenes), size=(bootstrap_samples, len(scenes)))
    micro_bootstrap = scene_sums[samples].sum(axis=1) / scene_counts[samples].sum(axis=1)
    macro_bootstrap = scene_means[samples].mean(axis=1)
    return {
        "larger_is_better": larger_is_better,
        "baseline_mean": float(baseline.mean()),
        "candidate_three_seed_episode_mean": float(candidate.mean()),
        "candidate_minus_baseline": float(raw_delta.mean()),
        "improvement": float(improvement.mean()),
        "scene_count": len(scenes),
        "scene_macro_improvement": float(scene_means.mean()),
        "scene_cluster_bootstrap_episode_micro_improvement_95_percent_ci": [
            float(np.quantile(micro_bootstrap, 0.025)),
            float(np.quantile(micro_bootstrap, 0.975)),
        ],
        "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci": [
            float(np.quantile(macro_bootstrap, 0.025)),
            float(np.quantile(macro_bootstrap, 0.975)),
        ],
        "scene_direction": _sign_test(scene_means),
        "per_scene_improvement": {
            scene: float(value) for scene, value in zip(scenes, scene_means)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seed", type=_named_path, action="append", required=True)
    parser.add_argument("--indices", default="0-59")
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seeds = dict(args.seed)
    if len(seeds) != 3 or len(seeds) != len(args.seed):
        raise ValueError("exactly three uniquely named adapter seeds are required")
    if args.bootstrap_samples < 1:
        raise ValueError("bootstrap samples must be positive")
    if "-" in args.indices and "," not in args.indices:
        start, end = (int(value) for value in args.indices.split("-", 1))
        indices = list(range(start, end + 1))
    else:
        indices = [int(value) for value in args.indices.split(",") if value]

    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    all_selected = _selection_rows(selection_payload)
    selected = [all_selected[index] for index in indices]
    identities = [str(row["identity_sha256"]) for row in selected]
    if len(identities) != len(set(identities)):
        raise ValueError("selection indices contain duplicate identities")

    baseline_map = _load_records(args.baseline, "mtu3d_baseline")
    seed_maps = {
        name: _load_records(path, "nav3r_zplusm_mtu3d")
        for name, path in seeds.items()
    }
    for name, records in [("baseline", baseline_map), *seed_maps.items()]:
        missing = sorted(set(identities) - set(records))
        if missing:
            raise ValueError(f"{name} lacks selected identities: {missing}")
    baseline = [baseline_map[identity] for identity in identities]
    candidates = {
        name: [records[identity] for identity in identities]
        for name, records in seed_maps.items()
    }
    seed_aggregates = {
        name: _aggregate(records) for name, records in candidates.items()
    }
    three_seed = {
        metric: _seed_summary(
            [float(aggregate[metric]) for aggregate in seed_aggregates.values()]
        )
        for metric in METRICS
    }

    rng = np.random.default_rng(args.bootstrap_seed)
    directions = {
        "success": True,
        "spl": True,
        "soft_spl": True,
        "oracle_success": True,
        "ndtw": True,
        "sdtw": True,
        "final_dtg_m": False,
        "collision_per_action_rate": False,
    }
    paired: dict[str, Any] = {}
    for metric, larger_is_better in directions.items():
        baseline_values = np.asarray(
            [_metric(record, metric) for record in baseline], dtype=np.float64
        )
        candidate_values = np.asarray(
            [
                mean(_metric(records[position], metric) for records in candidates.values())
                for position in range(len(identities))
            ],
            dtype=np.float64,
        )
        paired[metric] = _paired(
            baseline_values,
            candidate_values,
            [str(item["scene_id"]) for item in selected],
            larger_is_better=larger_is_better,
            rng=rng,
            bootstrap_samples=args.bootstrap_samples,
        )

    output = {
        "schema": "nav3r-vlnce-r2r-multiseed-analysis/v30",
        "analysis_policy": {
            "episode_is_point_estimate_unit": True,
            "scene_is_cluster_bootstrap_and_sign_test_unit": True,
            "adapter_seeds_averaged_within_episode_before_paired_inference": True,
            "three_seed_runs_treated_as_independent_episodes": False,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
            "success_requires_stop_and_final_dtg_below_3m": True,
            "ndtw_uses_official_dense_gt": True,
        },
        "selection": {
            "path": str(args.selection.resolve()),
            "sha256": _sha256(args.selection),
            "indices": indices,
            "episode_count": len(identities),
        },
        "baseline": _aggregate(baseline),
        "seeds": seed_aggregates,
        "three_seed_aggregate_across_seed_level_metrics": three_seed,
        "paired_episode_analysis": paired,
        "episodes": [
            {
                "selection_index": indices[position],
                "identity_sha256": identity,
                "scene_id": selected[position]["scene_id"],
                "episode_id": selected[position]["episode_id"],
                "baseline": {
                    metric: _metric(baseline[position], metric)
                    for metric in METRICS
                },
                "seeds": {
                    name: {
                        metric: _metric(records[position], metric)
                        for metric in METRICS
                    }
                    for name, records in candidates.items()
                },
            }
            for position, identity in enumerate(identities)
        ],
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
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
