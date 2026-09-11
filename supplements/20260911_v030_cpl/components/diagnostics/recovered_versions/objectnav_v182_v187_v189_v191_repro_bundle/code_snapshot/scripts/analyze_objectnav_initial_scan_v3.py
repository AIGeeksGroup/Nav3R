#!/usr/bin/env python3
"""Cross-seed analysis for the target-free initial-scan ObjectNav protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


METRICS = (
    "success",
    "spl",
    "soft_spl",
    "final_dtg_m",
    "path_length_m",
    "collision_per_action_rate",
    "collision_per_forward_rate",
    "steps",
    "decision_count",
    "runtime_seconds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument(
        "--indices",
        default="",
        help="optional comma-separated frozen-selection indices for staged analysis",
    )
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument(
        "--seed",
        action="append",
        required=True,
        help="LABEL=DIRECTORY; repeat once per Nav3R adapter seed",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    return records


def metric_summary(records: list[dict[str, Any]]) -> dict[str, float]:
    result = {metric: float(np.mean([float(row[metric]) for row in records])) for metric in METRICS}
    result["episode_count"] = len(records)
    result["collision_count"] = int(sum(int(row["collisions"]) for row in records))
    result["forward_action_count"] = int(
        sum(int(row["forward_actions"]) for row in records)
    )
    result["global_collision_per_forward_rate"] = (
        result["collision_count"] / max(result["forward_action_count"], 1)
    )
    return result


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "min": float(array.min()),
        "p05": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    all_selection_rows = selection["episodes"]
    requested_indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(all_selection_rows)))
    )
    if (
        len(requested_indices) != len(set(requested_indices))
        or any(index < 0 or index >= len(all_selection_rows) for index in requested_indices)
    ):
        raise ValueError("analysis indices must be unique and within the selection")
    ordered_ids = [
        all_selection_rows[index]["identity_sha256"] for index in requested_indices
    ]
    selection_index = {
        identity: index for identity, index in zip(ordered_ids, requested_indices)
    }

    baseline_records = read_jsonl(
        sorted(args.baseline_dir.glob("records_mtu3d_baseline_*.jsonl"))
    )
    baseline = {row["identity_sha256"]: row for row in baseline_records}
    if set(baseline) != set(ordered_ids) or len(baseline_records) != len(ordered_ids):
        raise RuntimeError("baseline records are not a complete unique pairing")

    seed_dirs: dict[str, Path] = {}
    seeds: dict[str, dict[str, dict[str, Any]]] = {}
    for item in args.seed:
        label, separator, directory = item.partition("=")
        if not separator or not label or not directory:
            raise ValueError(f"invalid --seed value: {item}")
        seed_dir = Path(directory)
        records = read_jsonl(
            sorted(seed_dir.glob("records_nav3r_zplusm_mtu3d_*.jsonl"))
        )
        indexed = {row["identity_sha256"]: row for row in records}
        if set(indexed) != set(ordered_ids) or len(records) != len(ordered_ids):
            raise RuntimeError(f"{label} records are not a complete unique pairing")
        seed_dirs[label] = seed_dir
        seeds[label] = indexed
    if len(seeds) < 2:
        raise ValueError("at least two Nav3R seeds are required")

    per_seed = {
        label: metric_summary([records[identity] for identity in ordered_ids])
        for label, records in seeds.items()
    }
    baseline_summary = metric_summary([baseline[identity] for identity in ordered_ids])
    three_seed_summary: dict[str, Any] = {}
    for metric in METRICS:
        values = np.asarray([per_seed[label][metric] for label in seeds], dtype=np.float64)
        three_seed_summary[metric] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "min_seed": float(values.min()),
            "max_seed": float(values.max()),
            "delta_mean_minus_baseline": float(values.mean() - baseline_summary[metric]),
        }

    paired_seed_mean_delta: dict[str, Any] = {}
    rng = np.random.default_rng(20260814)
    for metric in ("success", "spl", "soft_spl", "final_dtg_m", "collision_per_action_rate"):
        deltas = np.asarray(
            [
                np.mean([float(seeds[label][identity][metric]) for label in seeds])
                - float(baseline[identity][metric])
                for identity in ordered_ids
            ],
            dtype=np.float64,
        )
        bootstrap_indices = rng.integers(0, len(deltas), size=(10_000, len(deltas)))
        bootstrap_means = deltas[bootstrap_indices].mean(axis=1)
        paired_seed_mean_delta[metric] = {
            "mean": float(deltas.mean()),
            "bootstrap_95_percent_ci": [
                float(value) for value in np.percentile(bootstrap_means, [2.5, 97.5])
            ],
            "wins": int((deltas > 1.0e-12).sum()),
            "ties": int((np.abs(deltas) <= 1.0e-12).sum()),
            "losses": int((deltas < -1.0e-12).sum()),
        }

    categories = sorted({row["object_category"] for row in baseline_records})
    category_summary: dict[str, Any] = {}
    category_csv_rows: list[dict[str, Any]] = []
    for category in categories:
        identities = [
            identity for identity in ordered_ids
            if baseline[identity]["object_category"] == category
        ]
        baseline_category = metric_summary([baseline[identity] for identity in identities])
        seed_categories = {
            label: metric_summary([records[identity] for identity in identities])
            for label, records in seeds.items()
        }
        nav_mean = {
            metric: float(np.mean([seed_categories[label][metric] for label in seeds]))
            for metric in METRICS
        }
        category_summary[category] = {
            "episode_count": len(identities),
            "baseline": baseline_category,
            "nav3r_by_seed": seed_categories,
            "nav3r_three_seed_mean": nav_mean,
        }
        category_csv_rows.append(
            {
                "category": category,
                "episode_count": len(identities),
                "baseline_sr": baseline_category["success"],
                "nav3r_sr_three_seed_mean": nav_mean["success"],
                "baseline_softspl": baseline_category["soft_spl"],
                "nav3r_softspl_three_seed_mean": nav_mean["soft_spl"],
                "delta_softspl": nav_mean["soft_spl"] - baseline_category["soft_spl"],
                "baseline_final_dtg_m": baseline_category["final_dtg_m"],
                "nav3r_final_dtg_m_three_seed_mean": nav_mean["final_dtg_m"],
                "delta_final_dtg_m": nav_mean["final_dtg_m"] - baseline_category["final_dtg_m"],
            }
        )

    scan_by_seed: dict[str, Any] = {}
    scan_csv_rows: list[dict[str, Any]] = []
    all_scan_voxels: list[float] = []
    all_first_voxels: list[float] = []
    all_rejected_candidate_voxels: list[float] = []
    scan_accepted_updates = 0
    scan_rejected_updates = 0
    decision_rejected_updates = 0
    branch_decisions = 0
    grounding_nonzero = 0
    grounding_argmax_changed = 0
    grounding_delta_max = 0.0
    argmax_equal = 0
    decision_delta_max = 0.0
    full_action_equal_to_baseline = 0
    all_scan_prefixes_equal = True
    max_scan_displacement = 0.0
    for label, records in seeds.items():
        scan_voxels: list[float] = []
        first_voxels: list[float] = []
        for identity in ordered_ids:
            row = records[identity]
            scan_actions = row["action_trace"][: int(row["initial_scan_steps"])]
            baseline_scan = baseline[identity]["action_trace"][: int(row["initial_scan_steps"])]
            all_scan_prefixes_equal &= [action["action"] for action in scan_actions] == [
                action["action"] for action in baseline_scan
            ]
            max_scan_displacement = max(
                max_scan_displacement,
                max(float(action.get("displacement_m", 0.0)) for action in scan_actions),
            )
            updates = [
                action["scan_update"]
                for action in scan_actions
                if action.get("scan_update") is not None
            ]
            accepted = [
                update
                for update in updates
                if bool((update.get("zplusm_runtime") or {}).get(
                    "zplusm_update_accepted", True
                ))
            ]
            rejected = [update for update in updates if update not in accepted]
            values = [
                float(update["zplusm_runtime"]["ptv3_trusted_voxels"])
                for update in accepted
            ]
            rejected_candidate_voxels = [
                float((update.get("zplusm_runtime") or {}).get(
                    "candidate_ptv3_trusted_voxels", 0
                ))
                for update in rejected
            ]
            scan_accepted_updates += len(accepted)
            scan_rejected_updates += len(rejected)
            all_rejected_candidate_voxels.extend(rejected_candidate_voxels)
            first = float(
                row["decision_trace"][0]["zplusm_runtime"]["ptv3_trusted_voxels"]
            )
            scan_voxels.extend(values)
            first_voxels.append(first)
            all_scan_voxels.extend(values)
            all_first_voxels.append(first)
            scan_csv_rows.append(
                {
                    "seed": label,
                    "selection_index": selection_index[identity],
                    "identity_sha256": identity,
                    "category": row["object_category"],
                    "scan_update_count": len(values),
                    "scan_update_request_count": len(updates),
                    "scan_update_accepted_count": len(accepted),
                    "scan_update_rejected_count": len(rejected),
                    "rejected_candidate_voxels_min": (
                        min(rejected_candidate_voxels)
                        if rejected_candidate_voxels else None
                    ),
                    "scan_voxels_min": min(values),
                    "scan_voxels_median": float(np.median(values)),
                    "scan_voxels_max": max(values),
                    "first_decision_voxels": first,
                }
            )
            nav_actions = [action["action"] for action in row["action_trace"]]
            base_actions = [action["action"] for action in baseline[identity]["action_trace"]]
            full_action_equal_to_baseline += int(nav_actions == base_actions)
            for decision in row["decision_trace"]:
                branch_decisions += 1
                decision_rejected_updates += int(
                    not bool((decision.get("zplusm_runtime") or {}).get(
                        "zplusm_update_accepted", True
                    ))
                )
                details = decision["details"]
                ground_delta = float(details["nav3r_ground_max_abs_delta"])
                grounding_nonzero += int(ground_delta > 1.0e-12)
                grounding_argmax_changed += int(
                    details["nav3r_ground_argmax_equal"] is False
                )
                grounding_delta_max = max(grounding_delta_max, ground_delta)
                argmax_equal += int(bool(details.get("nav3r_decision_argmax_equal")))
                decision_delta_max = max(
                    decision_delta_max,
                    float(details.get("nav3r_decision_max_abs_delta", 0.0)),
                )
        scan_by_seed[label] = {
            "scan_update_voxels": percentiles(scan_voxels),
            "first_decision_voxels": percentiles(first_voxels),
        }

    video_records = baseline_records + [row for records in seeds.values() for row in records.values()]
    video_paths = [Path(row["video"]) for row in video_records]
    provenance_hashes: dict[str, Any] = {}
    for label, directory in {"baseline": args.baseline_dir, **seed_dirs}.items():
        provenance_pattern = (
            "provenance_mtu3d_baseline_*.json"
            if label == "baseline"
            else "provenance_nav3r_zplusm_mtu3d_*.json"
        )
        provenances = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob(provenance_pattern))
        ]
        provenance_hashes[label] = {
            key: sorted({str(item["worker_ready"]["hashes"].get(key)) for item in provenances})
            for key in ("mtu3d_stage1", "mtu3d_stage2", "sonata", "adapter", "fastsam", "zplusm")
        }

    paired_rows: list[dict[str, Any]] = []
    for identity in ordered_ids:
        row: dict[str, Any] = {
            "selection_index": selection_index[identity],
            "identity_sha256": identity,
            "category": baseline[identity]["object_category"],
        }
        for metric in ("success", "spl", "soft_spl", "final_dtg_m", "collision_per_action_rate"):
            row[f"baseline_{metric}"] = baseline[identity][metric]
            values = [float(seeds[label][identity][metric]) for label in seeds]
            for label, value in zip(seeds, values):
                row[f"{label}_{metric}"] = value
            row[f"nav3r_three_seed_mean_{metric}"] = float(np.mean(values))
            row[f"delta_{metric}"] = float(np.mean(values) - float(baseline[identity][metric]))
        paired_rows.append(row)

    payload = {
        "schema": "nav3r-hm3d-objectnav-initial-scan-three-seed-analysis/v2",
        "status": "complete",
        "selection_sha256": selection["selection_sha256"],
        "selection_indices": requested_indices,
        "episode_count": len(ordered_ids),
        "seeds": list(seeds),
        "baseline": baseline_summary,
        "nav3r_per_seed": per_seed,
        "nav3r_three_seed": three_seed_summary,
        "paired_three_seed_mean_minus_baseline": paired_seed_mean_delta,
        "categories": category_summary,
        "scan_diagnostics": {
            "per_seed": scan_by_seed,
            "all_scan_update_voxels": percentiles(all_scan_voxels),
            "all_first_decision_voxels": percentiles(all_first_voxels),
            "accepted_update_count": scan_accepted_updates,
            "rejected_update_count": scan_rejected_updates,
            "rejected_candidate_voxels": (
                percentiles(all_rejected_candidate_voxels)
                if all_rejected_candidate_voxels else None
            ),
            "all_scan_action_prefixes_equal_to_baseline": bool(all_scan_prefixes_equal),
            "maximum_scan_displacement_m": max_scan_displacement,
        },
        "point_effect_audit": {
            "decision_count": branch_decisions,
            "decision_rejected_geometry_update_count": decision_rejected_updates,
            "grounding_nonzero_effect_count": grounding_nonzero,
            "grounding_nonzero_effect_rate": grounding_nonzero / max(branch_decisions, 1),
            "grounding_argmax_changed_count": grounding_argmax_changed,
            "grounding_argmax_changed_rate": grounding_argmax_changed / max(branch_decisions, 1),
            "grounding_max_abs_delta": grounding_delta_max,
            "decision_argmax_equal_count": argmax_equal,
            "decision_argmax_equal_rate": argmax_equal / max(branch_decisions, 1),
            "decision_max_abs_delta": decision_delta_max,
            "full_episode_action_trace_equal_to_baseline_count_across_36_pairs": full_action_equal_to_baseline,
        },
        "videos": {
            "expected": len(video_records),
            "existing": sum(path.is_file() for path in video_paths),
            "total_bytes": int(sum(path.stat().st_size for path in video_paths if path.is_file())),
        },
        "provenance_hashes": provenance_hashes,
    }

    (args.output_dir / "three_seed_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for filename, rows in (
        ("three_seed_episode_comparison.csv", paired_rows),
        ("category_summary.csv", category_csv_rows),
        ("scan_voxel_summary.csv", scan_csv_rows),
    ):
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
