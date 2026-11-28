#!/usr/bin/env python3
"""Aggregate the pre-registered 5-fold x 3-seed v166 external OOF panel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SEEDS = (42, 123, 777)
FOLDS = tuple(range(5))
CONDITIONS = ("baseline", "correct", "coordinate_shuffle", "ptv3_backbone_zero")
REPORT_SCHEMA = "nav3r-mtu3d-ptv3-joint-action-cross-attention-training/v166"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(rows: Iterable[dict[str, Any]], condition: str) -> dict[str, dict[str, Any]]:
    selected = {
        str(row["identity"]): row for row in rows if row.get("condition") == condition
    }
    if not selected:
        raise RuntimeError(f"condition {condition} is empty")
    return selected


def paired_summary(
    reference: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if set(reference) != set(treatment):
        raise RuntimeError("paired OOF identities differ across conditions")
    deltas: list[float] = []
    rescues = 0
    harms = 0
    changes = 0
    by_scene: dict[str, list[float]] = defaultdict(list)
    for identity in sorted(reference):
        first = reference[identity]
        second = treatment[identity]
        if first["scene"] != second["scene"]:
            raise RuntimeError("paired OOF scenes differ")
        before = int(first["online_action_correct"])
        after = int(second["online_action_correct"])
        delta = float(after - before)
        deltas.append(delta)
        by_scene[str(first["scene"])].append(delta)
        rescues += int(before == 0 and after == 1)
        harms += int(before == 1 and after == 0)
        first_action = (
            int(first["online_decision_prediction"]),
            int(first["online_candidate_prediction"]),
        )
        second_action = (
            int(second["online_decision_prediction"]),
            int(second["online_candidate_prediction"]),
        )
        changes += int(first_action != second_action)
    return {
        "row_count": len(deltas),
        "scene_count": len(by_scene),
        "gain": float(np.mean(deltas)),
        "rescue_count": rescues,
        "harm_count": harms,
        "net_rescue_count": rescues - harms,
        "prediction_change_rate": changes / len(deltas),
        "scene_deltas": {
            scene: float(np.mean(values)) for scene, values in sorted(by_scene.items())
        },
    }


def scene_bootstrap(
    scene_deltas: dict[str, float], *, samples: int, seed: int
) -> dict[str, float]:
    values = np.asarray(list(scene_deltas.values()), dtype=np.float64)
    if values.size < 2:
        raise RuntimeError("scene-cluster bootstrap requires at least two scenes")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(samples, values.size))
    distribution = values[indices].mean(axis=1)
    low, high = np.percentile(distribution, (2.5, 97.5))
    return {
        "estimate": float(values.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "samples": int(samples),
    }


def accuracy(rows: dict[str, dict[str, Any]]) -> float:
    return float(np.mean([int(row["online_action_correct"]) for row in rows.values()]))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    fold_reports: list[dict[str, Any]] = []
    missing: list[str] = []
    for seed in SEEDS:
        for fold in FOLDS:
            directory = args.experiment_root / (
                f"objectnav_v166_joint_action_e2e_oof_seed{seed}_fold{fold}_20260819"
            )
            report_path = directory / "training_report.json"
            records_path = directory / "final_causal_records.jsonl"
            if not report_path.is_file() or not records_path.is_file():
                missing.append(f"seed{seed}-fold{fold}")
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("schema") != REPORT_SCHEMA:
                raise RuntimeError(f"unexpected report schema: {report_path}")
            split = report.get("split_protocol") or {}
            if int(split.get("fold_count", -1)) != 5 or int(split.get("fold_index", -1)) != fold:
                raise RuntimeError(f"fold identity drifted: {report_path}")
            if int(report.get("seed", -1)) != seed:
                raise RuntimeError(f"seed identity drifted: {report_path}")
            if report.get("formal_hm3d_validation_touched") is not False:
                raise RuntimeError(f"formal HM3D validation was touched: {report_path}")
            integrity = report.get("frozen_integrity") or {}
            fold_reports.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "status": report.get("status"),
                    "frozen_integrity": integrity,
                    "source_quality": report.get("v166_v140_source_quality_stratum"),
                    "best_step": report.get("best_step"),
                    "records": str(records_path),
                }
            )
            per_seed_rows[seed].extend(read_jsonl(records_path))

    complete = not missing and len(fold_reports) == 15
    if not complete:
        raise RuntimeError(f"v166 requires all 15 external OOF folds; missing={missing}")

    seed_summaries: dict[str, Any] = {}
    aggregate_scene_cb: dict[str, list[float]] = defaultdict(list)
    aggregate_scene_cc: dict[str, list[float]] = defaultdict(list)
    aggregate_rescue_cb = aggregate_harm_cb = 0
    aggregate_rescue_cc = aggregate_harm_cc = 0
    aggregate_changes_cc = aggregate_rows = 0
    ptv3_zero_exact = True
    for seed in SEEDS:
        rows = per_seed_rows[seed]
        panel = {condition: indexed(rows, condition) for condition in CONDITIONS}
        baseline = panel["baseline"]
        correct = panel["correct"]
        coordinate = panel["coordinate_shuffle"]
        zero = panel["ptv3_backbone_zero"]
        cb = paired_summary(baseline, correct)
        cc = paired_summary(coordinate, correct)
        cb["scene_cluster_bootstrap"] = scene_bootstrap(
            cb["scene_deltas"], samples=args.bootstrap_samples, seed=166000 + seed
        )
        cc["scene_cluster_bootstrap"] = scene_bootstrap(
            cc["scene_deltas"], samples=args.bootstrap_samples, seed=167000 + seed
        )
        for scene, value in cb.pop("scene_deltas").items():
            aggregate_scene_cb[scene].append(value)
        for scene, value in cc.pop("scene_deltas").items():
            aggregate_scene_cc[scene].append(value)
        aggregate_rescue_cb += cb["rescue_count"]
        aggregate_harm_cb += cb["harm_count"]
        aggregate_rescue_cc += cc["rescue_count"]
        aggregate_harm_cc += cc["harm_count"]
        aggregate_changes_cc += round(cc["prediction_change_rate"] * cc["row_count"])
        aggregate_rows += cc["row_count"]
        for identity, row in zero.items():
            ptv3_zero_exact &= bool(row.get("ground_logits_exact_baseline"))
            ptv3_zero_exact &= bool(row.get("decision_logits_exact_baseline"))
            ptv3_zero_exact &= (
                int(row["online_decision_prediction"])
                == int(baseline[identity]["online_decision_prediction"])
                and int(row["online_candidate_prediction"])
                == int(baseline[identity]["online_candidate_prediction"])
            )
        seed_summaries[str(seed)] = {
            "online_action_accuracy": {
                condition: accuracy(panel[condition]) for condition in CONDITIONS
            },
            "correct_minus_baseline": cb,
            "correct_minus_coordinate": cc,
        }

    mean_scene_cb = {
        scene: float(np.mean(values)) for scene, values in aggregate_scene_cb.items()
    }
    mean_scene_cc = {
        scene: float(np.mean(values)) for scene, values in aggregate_scene_cc.items()
    }
    aggregate_cb = scene_bootstrap(
        mean_scene_cb, samples=args.bootstrap_samples, seed=166042
    )
    aggregate_cc = scene_bootstrap(
        mean_scene_cc, samples=args.bootstrap_samples, seed=166777
    )
    aggregate_cb.update(
        rescue_count=aggregate_rescue_cb,
        harm_count=aggregate_harm_cb,
        net_rescue_count=aggregate_rescue_cb - aggregate_harm_cb,
    )
    aggregate_cc.update(
        rescue_count=aggregate_rescue_cc,
        harm_count=aggregate_harm_cc,
        net_rescue_count=aggregate_rescue_cc - aggregate_harm_cc,
        prediction_change_rate=aggregate_changes_cc / aggregate_rows,
    )
    frozen_ok = all(
        row["frozen_integrity"].get("mtu3d_state_unchanged") is True
        and row["frozen_integrity"].get(
            "shared_point_free_task_adapter_state_unchanged"
        ) is True
        and row["frozen_integrity"].get(
            "point_ranker_state_matches_declared_policy"
        ) is True
        for row in fold_reports
    )
    gates = {
        "complete_15_of_15": complete,
        "each_seed_correct_minus_baseline_gain_positive": all(
            seed_summaries[str(seed)]["correct_minus_baseline"]["gain"] > 0.0
            for seed in SEEDS
        ),
        "mean_correct_minus_baseline_gain_at_least_1pp": aggregate_cb["estimate"] >= 0.01,
        "correct_minus_baseline_scene_ci_low_positive": aggregate_cb["ci95_low"] > 0.0,
        "mean_correct_minus_coordinate_gain_at_least_1pp": aggregate_cc["estimate"] >= 0.01,
        "correct_minus_coordinate_scene_ci_low_positive": aggregate_cc["ci95_low"] > 0.0,
        "correct_minus_baseline_rescue_exceeds_harm": aggregate_rescue_cb > aggregate_harm_cb,
        "correct_minus_coordinate_rescue_exceeds_harm": aggregate_rescue_cc > aggregate_harm_cc,
        "correct_coordinate_prediction_change_rate_at_least_5pct": (
            aggregate_cc["prediction_change_rate"] >= 0.05
        ),
        "ptv3_zero_exact_baseline": ptv3_zero_exact,
        "frozen_integrity": frozen_ok,
    }
    payload = {
        "schema": "nav3r-objectnav-v166-e2e-oof-aggregate/v1",
        "passed": all(gates.values()),
        "gates": gates,
        "aggregate": {
            "correct_minus_baseline": aggregate_cb,
            "correct_minus_coordinate": aggregate_cc,
        },
        "per_seed": seed_summaries,
        "fold_reports": fold_reports,
        "formal_hm3d_dev_or_validation_touched": False,
    }
    output = args.output_dir / "v166_e2e_oof_aggregate.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "passed": payload["passed"], "gates": gates}, ensure_ascii=False))


if __name__ == "__main__":
    main()
