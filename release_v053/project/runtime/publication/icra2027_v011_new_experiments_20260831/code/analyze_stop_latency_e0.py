#!/usr/bin/env python3
"""Recompute STOP-aware ObjectNav metrics and latency from immutable raw records.

This script never modifies trajectories.  It validates the archived metric formulas first,
then derives two STOP-conditioned 0.25 m definitions requested by the v011 experiment plan.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np


ARMS = ("baseline", "correct", "raw_rgbd")
SUMMARY_METRICS = (
    "sr_010_stop_strict",
    "spl_010_stop_strict",
    "prox_025_leq",
    "prox_spl_025_leq",
    "stop_sr_025_strict",
    "stop_spl_025_strict",
    "stop_sr_025_mtu3d_leq",
    "stop_spl_025_mtu3d_leq",
    "soft_spl",
    "final_dtg_m",
    "stop_call_rate",
)
LOWER_IS_BETTER = {"final_dtg_m"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_selection(path: Path) -> tuple[dict[str, Any], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise RuntimeError("selection has no episodes")
    identities = {str(row.get("identity_sha256", "")) for row in episodes}
    if "" in identities or len(identities) != len(episodes):
        raise RuntimeError("selection contains missing or duplicate identity")
    return payload, identities


def read_rows(root: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    rows: dict[str, dict[str, Any]] = {}
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("records_*.jsonl")):
        count = 0
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = str(row.get("identity_sha256", ""))
                if not identity or identity in rows:
                    raise RuntimeError(f"missing/duplicate identity under {root}: {identity}")
                rows[identity] = row
                count += 1
        files.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "row_count": count,
            }
        )
    if not rows:
        raise RuntimeError(f"no records under {root}")
    return rows, files


def spl(success: float, initial_distance: float, path_length: float) -> float:
    if success <= 0.0:
        return 0.0
    denominator = max(float(initial_distance), float(path_length))
    return float(initial_distance) / denominator if denominator > 0.0 else 0.0


def action_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("action", "")).upper()
    return str(item).upper()


def ever_entered_distance(row: dict[str, Any], threshold: float) -> bool:
    values = [float(row["final_dtg_m"])]
    for action in row.get("action_trace") or []:
        if isinstance(action, dict) and action.get("evaluation_only_dtg_m") is not None:
            values.append(float(action["evaluation_only_dtg_m"]))
    return min(values) < threshold


def derive_row(row: dict[str, Any]) -> dict[str, Any]:
    initial = float(row["initial_dtg_m"])
    final = float(row["final_dtg_m"])
    length = float(row["path_length_m"])
    trace = row.get("action_trace") or []
    trace_stop = bool(trace and action_name(trace[-1]) == "STOP")
    stop = bool(row.get("stop_called", False))
    if trace and trace_stop != stop:
        raise RuntimeError(f"STOP mismatch for {row['identity_sha256']}")

    sr010 = float(stop and final < 0.10)
    prox025 = float(final <= 0.25)
    stop025_strict = float(stop and final < 0.25)
    stop025_leq = float(stop and final <= 0.25)
    entered025 = ever_entered_distance(row, 0.25)
    return {
        "identity_sha256": str(row["identity_sha256"]),
        "scene_id": str(row["scene_id"]),
        "episode_id": str(row["episode_id"]),
        "sr_010_stop_strict": sr010,
        "spl_010_stop_strict": spl(sr010, initial, length),
        "prox_025_leq": prox025,
        "prox_spl_025_leq": spl(prox025, initial, length),
        "stop_sr_025_strict": stop025_strict,
        "stop_spl_025_strict": spl(stop025_strict, initial, length),
        "stop_sr_025_mtu3d_leq": stop025_leq,
        "stop_spl_025_mtu3d_leq": spl(stop025_leq, initial, length),
        "soft_spl": float(row["soft_spl"]),
        "final_dtg_m": final,
        "stop_call_rate": float(stop),
        "stop_called": stop,
        "ever_entered_025_strict": entered025,
        "ever_entered_025_without_stop": bool(entered025 and not stop),
        "final_prox_025_without_stop": bool(prox025 and not stop),
        "runtime_seconds": float(row["runtime_seconds"]),
    }


def close(a: float, b: float, tolerance: float = 1.0e-9) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def audit_archived_formulas(
    raw: dict[str, dict[str, Any]], derived: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    mapping = {
        "success": "sr_010_stop_strict",
        "success_010m": "sr_010_stop_strict",
        "success_025m": "prox_025_leq",
        "spl": "spl_010_stop_strict",
        "spl_010m": "spl_010_stop_strict",
        "spl_025m": "prox_spl_025_leq",
    }
    metadata_checks = {
        "success_010m_requires_stop": True,
        "success_025m_requires_stop": False,
    }
    for identity, row in raw.items():
        d = derived[identity]
        for archived, recomputed in mapping.items():
            if archived not in row or not close(float(row[archived]), float(d[recomputed])):
                mismatches.append(
                    {
                        "identity_sha256": identity,
                        "field": archived,
                        "archived": row.get(archived),
                        "recomputed": d[recomputed],
                    }
                )
        for field, expected in metadata_checks.items():
            if row.get(field) is not expected:
                mismatches.append(
                    {
                        "identity_sha256": identity,
                        "field": field,
                        "archived": row.get(field),
                        "recomputed": expected,
                    }
                )
    return {
        "passed": not mismatches,
        "checked_episode_count": len(raw),
        "checked_fields": list(mapping) + list(metadata_checks),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:100],
    }


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = {metric: mean(float(row[metric]) for row in rows.values()) for metric in SUMMARY_METRICS}
    result.update(
        {
            "episode_count": len(rows),
            "scene_count": len({str(row["scene_id"]) for row in rows.values()}),
            "stop_called_count": sum(bool(row["stop_called"]) for row in rows.values()),
            "ever_entered_025_without_stop_count": sum(
                bool(row["ever_entered_025_without_stop"]) for row in rows.values()
            ),
            "final_prox_025_without_stop_count": sum(
                bool(row["final_prox_025_without_stop"]) for row in rows.values()
            ),
        }
    )
    return result


def benefit_delta(treatment: float, control: float, metric: str) -> float:
    delta = float(treatment) - float(control)
    return -delta if metric in LOWER_IS_BETTER else delta


def paired_direction(
    treatment: dict[str, dict[str, Any]], control: dict[str, dict[str, Any]], metric: str
) -> dict[str, int]:
    rescue = harm = ties = 0
    for identity, row in treatment.items():
        delta = benefit_delta(row[metric], control[identity][metric], metric)
        if delta > 1.0e-12:
            rescue += 1
        elif delta < -1.0e-12:
            harm += 1
        else:
            ties += 1
    return {"rescue_or_better": rescue, "harm_or_worse": harm, "ties": ties}


def scene_values(
    treatment: dict[str, dict[str, Any]], control: dict[str, dict[str, Any]], metric: str
) -> np.ndarray:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for identity, row in treatment.items():
        by_scene[str(row["scene_id"])].append(
            benefit_delta(row[metric], control[identity][metric], metric)
        )
    return np.asarray([mean(values) for _, values in sorted(by_scene.items())], dtype=np.float64)


def scene_cluster_bootstrap(
    treatment: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    metric: str,
    *,
    seed: int,
    samples: int,
) -> dict[str, Any]:
    values = scene_values(treatment, control, metric)
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(values), size=(samples, len(values)))
    boot = values[choices].mean(axis=1)
    return {
        "scene_count": int(len(values)),
        "equal_scene_weight_point_estimate": float(values.mean()),
        "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "bootstrap_samples": samples,
    }


def compare(
    treatment: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    *,
    seed: int,
    samples: int,
) -> dict[str, Any]:
    treatment_summary = summarize(treatment)
    control_summary = summarize(control)
    return {
        "episode_weighted_benefit": {
            metric: benefit_delta(treatment_summary[metric], control_summary[metric], metric)
            for metric in SUMMARY_METRICS
        },
        "scene_equal_weight": {
            metric: scene_cluster_bootstrap(
                treatment, control, metric, seed=seed + index, samples=samples
            )
            for index, metric in enumerate(SUMMARY_METRICS)
        },
        "episode_direction": {
            metric: paired_direction(treatment, control, metric) for metric in SUMMARY_METRICS
        },
    }


def percentile(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "p50_seconds": None, "p95_seconds": None, "mean_seconds": None}
    return {
        "count": int(array.size),
        "p50_seconds": float(np.quantile(array, 0.50)),
        "p95_seconds": float(np.quantile(array, 0.95)),
        "mean_seconds": float(array.mean()),
    }


def is_reconstruction_or_commit(decision: dict[str, Any]) -> bool:
    runtime = decision.get("zplusm_runtime") or {}
    if not isinstance(runtime, dict):
        return False
    keys = (
        "point_map_commit_requested",
        "zplusm_update_requested",
        "zplusm_stream_state_advance_requested",
        "zplusm_update_accepted",
        "point_update_accepted",
    )
    return any(bool(runtime.get(key)) for key in keys)


def latency_summary(raw: dict[str, dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    episode_runtime: list[float] = []
    for row in raw.values():
        episode_runtime.append(float(row["runtime_seconds"]))
        for index, decision in enumerate(row.get("decision_trace") or []):
            if not isinstance(decision, dict):
                continue
            if index == 0:
                bucket = "initial_post_scan_decision"
            elif is_reconstruction_or_commit(decision):
                bucket = "reconstruction_or_commit_decision"
            else:
                bucket = "ordinary_decision"
            for field in ("worker_seconds", "roundtrip_seconds"):
                if decision.get(field) is not None:
                    buckets[bucket][field].append(float(decision[field]))
                    buckets["all_decisions"][field].append(float(decision[field]))
    return {
        "episode_runtime": percentile(episode_runtime),
        "decision_latency": {
            bucket: {field: percentile(values) for field, values in fields.items()}
            for bucket, fields in sorted(buckets.items())
        },
        "classification_rule": {
            "initial_post_scan_decision": "first decision_trace row per episode",
            "reconstruction_or_commit_decision": "non-first decision with a true ZPlusM update/state/commit field",
            "ordinary_decision": "remaining non-first decisions",
        },
    }


def write_csv(path: Path, summaries: dict[str, dict[str, Any]], comparisons: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["section", "arm_or_comparison", "metric", "value"])
        for arm, summary in summaries.items():
            for metric, value in summary.items():
                writer.writerow(["summary", arm, metric, value])
        for label, comparison in comparisons.items():
            for metric, value in comparison["episode_weighted_benefit"].items():
                writer.writerow(["episode_weighted_benefit", label, metric, value])
            for metric, payload in comparison["scene_equal_weight"].items():
                writer.writerow(["scene_equal_weight", label, metric, payload["equal_scene_weight_point_estimate"]])
                writer.writerow(["scene_bootstrap_ci_low", label, metric, payload["ci95"][0]])
                writer.writerow(["scene_bootstrap_ci_high", label, metric, payload["ci95"][1]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    args = parser.parse_args()

    selection, expected_ids = read_selection(args.selection)
    if int(selection.get("episode_count", -1)) != 320 or len(expected_ids) != 320:
        raise RuntimeError("E0 requires the immutable v191 fresh320 selection")

    raw: dict[str, dict[str, dict[str, Any]]] = {}
    source_files: dict[str, list[dict[str, Any]]] = {}
    derived: dict[str, dict[str, dict[str, Any]]] = {}
    formula_audits: dict[str, Any] = {}
    for arm in ARMS:
        raw[arm], source_files[arm] = read_rows(args.root / arm)
        actual_ids = set(raw[arm])
        if actual_ids != expected_ids:
            raise RuntimeError(
                f"{arm} identity mismatch: missing={len(expected_ids-actual_ids)}, "
                f"extra={len(actual_ids-expected_ids)}"
            )
        derived[arm] = {identity: derive_row(row) for identity, row in raw[arm].items()}
        formula_audits[arm] = audit_archived_formulas(raw[arm], derived[arm])

    summaries = {arm: summarize(derived[arm]) for arm in ARMS}
    comparisons = {
        "correct_vs_baseline": compare(
            derived["correct"],
            derived["baseline"],
            seed=2026083101,
            samples=args.bootstrap_samples,
        ),
        "correct_vs_raw_rgbd": compare(
            derived["correct"],
            derived["raw_rgbd"],
            seed=2026083111,
            samples=args.bootstrap_samples,
        ),
    }
    latency = {arm: latency_summary(raw[arm]) for arm in ARMS}
    gates = {
        "all_three_arms_have_exact_320_identities": all(len(raw[arm]) == 320 for arm in ARMS),
        "identity_sets_exactly_match_selection": all(set(raw[arm]) == expected_ids for arm in ARMS),
        "archived_metric_formulas_recompute_exactly": all(
            formula_audits[arm]["passed"] for arm in ARMS
        ),
        "scene_count_is_14": all(summaries[arm]["scene_count"] == 14 for arm in ARMS),
    }
    output = {
        "schema": "nav3r-icra2027-v011-e0-stop-aware-latency/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "gates": gates,
        "metric_definitions": {
            "sr_010_stop_strict": "1[STOP and final_dtg_m < 0.10]",
            "prox_025_leq": "1[final_dtg_m <= 0.25], no STOP requirement",
            "stop_sr_025_strict": "1[STOP and final_dtg_m < 0.25]",
            "stop_sr_025_mtu3d_leq": "1[STOP and final_dtg_m <= 0.25]",
            "spl": "success * initial_dtg_m / max(initial_dtg_m, path_length_m)",
        },
        "scope": {
            "selection_schema": selection.get("schema"),
            "episode_count_per_arm": 320,
            "scene_count": 14,
            "new_navigation_episodes": 0,
            "bootstrap_samples": args.bootstrap_samples,
        },
        "summaries": summaries,
        "comparisons": comparisons,
        "latency": latency,
        "archived_formula_audit": formula_audits,
        "input_provenance": {
            "selection": {
                "path": str(args.selection),
                "sha256": sha256_file(args.selection),
            },
            "raw_record_files": source_files,
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(args.output_csv, summaries, comparisons)
    print(json.dumps({"status": output["status"], "gates": gates, "summaries": summaries}, ensure_ascii=False))


if __name__ == "__main__":
    main()
