#!/usr/bin/env python3
"""Aggregate the pre-registered 5-fold x 3-seed v169 external OOF panel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SEEDS = (42, 123, 777)
FOLDS = tuple(range(5))
CONDITIONS = ("baseline", "correct", "coordinate_shuffle", "ptv3_backbone_zero")
REPORT_SCHEMA = "nav3r-mtu3d-ptv3-selective-candidate-poe-training/v169"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(
    rows: list[dict[str, Any]], condition: str
) -> dict[str, dict[str, Any]]:
    result = {
        str(row["identity"]): row
        for row in rows
        if row.get("condition") == condition
    }
    if not result:
        raise RuntimeError(f"empty v169 condition: {condition}")
    return result


def paired(
    reference: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if set(reference) != set(treatment):
        raise RuntimeError("v169 paired identities differ")
    by_scene: dict[str, list[float]] = defaultdict(list)
    rescue = harm = changes = 0
    for identity in sorted(reference):
        before = reference[identity]
        after = treatment[identity]
        if before["scene"] != after["scene"]:
            raise RuntimeError("v169 paired scenes differ")
        first = int(before["online_action_correct"])
        second = int(after["online_action_correct"])
        by_scene[str(before["scene"])].append(float(second - first))
        rescue += int(first == 0 and second == 1)
        harm += int(first == 1 and second == 0)
        changes += int(
            (
                int(before["online_decision_prediction"]),
                int(before["online_candidate_prediction"]),
            )
            != (
                int(after["online_decision_prediction"]),
                int(after["online_candidate_prediction"]),
            )
        )
    scene = {
        name: float(np.mean(values)) for name, values in sorted(by_scene.items())
    }
    return {
        "row_count": len(reference),
        "scene_count": len(scene),
        "gain": float(np.mean(list(scene.values()))),
        "rescue_count": rescue,
        "harm_count": harm,
        "net_rescue_count": rescue - harm,
        "prediction_change_rate": changes / len(reference),
        "scene_deltas": scene,
    }


def bootstrap(
    values: dict[str, float], *, samples: int, seed: int
) -> dict[str, float | int]:
    data = np.asarray(list(values.values()), dtype=np.float64)
    if data.size < 2:
        raise RuntimeError("v169 scene bootstrap needs at least two scenes")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, data.size, size=(samples, data.size))
    distribution = data[indices].mean(axis=1)
    low, high = np.percentile(distribution, (2.5, 97.5))
    return {
        "estimate": float(data.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "samples": samples,
    }


def accuracy(rows: dict[str, dict[str, Any]]) -> float:
    return float(
        np.mean([int(row["online_action_correct"]) for row in rows.values()])
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    fold_audits = []
    missing = []
    for seed in SEEDS:
        for fold in FOLDS:
            directory = args.experiment_root / (
                f"objectnav_v169_selective_poe_e2e_oof_seed{seed}_"
                f"fold{fold}_20260820"
            )
            report_path = directory / "training_report.json"
            records_path = directory / "final_causal_records.jsonl"
            if not report_path.is_file() or not records_path.is_file():
                missing.append(f"seed{seed}-fold{fold}")
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            split = report.get("split_protocol") or {}
            if report.get("schema") != REPORT_SCHEMA:
                raise RuntimeError(f"v169 report schema drift: {report_path}")
            if int(report.get("seed", -1)) != seed:
                raise RuntimeError(f"v169 seed drift: {report_path}")
            if int(split.get("fold_count", -1)) != 5 or int(
                split.get("fold_index", -1)
            ) != fold:
                raise RuntimeError(f"v169 fold drift: {report_path}")
            integrity = report.get("frozen_integrity") or {}
            dynamic = report.get("v169_dynamic_selective_audit") or {}
            fold_audits.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "status": report.get("status"),
                    "best_step": report.get("best_step"),
                    "formal_hm3d_validation_touched": report.get(
                        "formal_hm3d_validation_touched"
                    ),
                    "frozen_integrity_passed": all(
                        bool(value) for value in integrity.values()
                    ),
                    "dynamic_selective_audit_passed": dynamic.get("passed"),
                    "controls_used_for_checkpoint_selection": report.get(
                        "controls_used_for_checkpoint_selection"
                    ),
                }
            )
            by_seed[seed].extend(read_jsonl(records_path))
    if missing or len(fold_audits) != 15:
        raise RuntimeError(f"v169 OOF panel incomplete: {missing}")

    seed_results: dict[str, Any] = {}
    aggregate_cb: dict[str, list[float]] = defaultdict(list)
    aggregate_cc: dict[str, list[float]] = defaultdict(list)
    total_cb_rescue = total_cb_harm = 0
    total_cc_rescue = total_cc_harm = 0
    correct_gate_values = []
    correct_gate_active = []
    correct_wrong_decision_preserved = []
    all_decision_exact = True
    zero_exact = True
    zero_gate_inactive = True
    for seed in SEEDS:
        panel = {
            name: indexed(by_seed[seed], name) for name in CONDITIONS
        }
        cb = paired(panel["baseline"], panel["correct"])
        cc = paired(panel["coordinate_shuffle"], panel["correct"])
        cb["scene_cluster_bootstrap"] = bootstrap(
            cb["scene_deltas"],
            samples=args.bootstrap_samples,
            seed=169000 + seed,
        )
        cc["scene_cluster_bootstrap"] = bootstrap(
            cc["scene_deltas"],
            samples=args.bootstrap_samples,
            seed=170000 + seed,
        )
        for scene, value in cb.pop("scene_deltas").items():
            aggregate_cb[scene].append(value)
        for scene, value in cc.pop("scene_deltas").items():
            aggregate_cc[scene].append(value)
        total_cb_rescue += int(cb["rescue_count"])
        total_cb_harm += int(cb["harm_count"])
        total_cc_rescue += int(cc["rescue_count"])
        total_cc_harm += int(cc["harm_count"])
        correct_rows = list(panel["correct"].values())
        zero_rows = list(panel["ptv3_backbone_zero"].values())
        correct_gate_values.extend(
            float(row["v169_gate_probability"]) for row in correct_rows
        )
        correct_gate_active.extend(
            int(row["v169_hard_gate_active"]) for row in correct_rows
        )
        correct_wrong_decision_preserved.extend(
            int(
                row["online_candidate_prediction"]
                == row["baseline_online_candidate_prediction"]
            )
            for row in correct_rows
            if not row["baseline_online_decision_correct"]
        )
        all_decision_exact &= all(
            bool(row["decision_logits_exact_baseline"])
            for condition in CONDITIONS
            for row in panel[condition].values()
        )
        zero_exact &= all(
            bool(row["ground_logits_exact_baseline"])
            and bool(row["decision_logits_exact_baseline"])
            and int(row["online_candidate_prediction"])
            == int(row["baseline_online_candidate_prediction"])
            for row in zero_rows
        )
        zero_gate_inactive &= all(
            int(row["v169_hard_gate_active"]) == 0 for row in zero_rows
        )
        seed_results[str(seed)] = {
            "baseline_online_action_accuracy": accuracy(panel["baseline"]),
            "correct_online_action_accuracy": accuracy(panel["correct"]),
            "coordinate_online_action_accuracy": accuracy(
                panel["coordinate_shuffle"]
            ),
            "correct_minus_baseline": cb,
            "correct_minus_coordinate": cc,
            "correct_gate_activation_rate": float(
                np.mean(
                    [row["v169_hard_gate_active"] for row in correct_rows]
                )
            ),
        }

    aggregate_cb_mean = {
        scene: float(np.mean(values))
        for scene, values in aggregate_cb.items()
    }
    aggregate_cc_mean = {
        scene: float(np.mean(values))
        for scene, values in aggregate_cc.items()
    }
    cb_bootstrap = bootstrap(
        aggregate_cb_mean, samples=args.bootstrap_samples, seed=16920260820
    )
    cc_bootstrap = bootstrap(
        aggregate_cc_mean, samples=args.bootstrap_samples, seed=17020260820
    )
    gate_activation_rate = float(np.mean(correct_gate_active))
    wrong_preservation = (
        float(np.mean(correct_wrong_decision_preserved))
        if correct_wrong_decision_preserved
        else 1.0
    )
    checks = {
        "all_15_seed_fold_reports_present": len(fold_audits) == 15,
        "all_fold_status_pass": all(
            row["status"] == "pass" for row in fold_audits
        ),
        "all_fold_frozen_integrity_pass": all(
            row["frozen_integrity_passed"] for row in fold_audits
        ),
        "all_fold_dynamic_selective_audit_pass": all(
            row["dynamic_selective_audit_passed"] is True
            for row in fold_audits
        ),
        "formal_hm3d_validation_untouched": all(
            row["formal_hm3d_validation_touched"] is False
            for row in fold_audits
        ),
        "controls_not_used_for_checkpoint_selection": all(
            row["controls_used_for_checkpoint_selection"] is False
            for row in fold_audits
        ),
        "every_seed_correct_above_baseline": all(
            seed_results[str(seed)]["correct_minus_baseline"]["gain"] > 0.0
            for seed in SEEDS
        ),
        "every_seed_correct_above_coordinate": all(
            seed_results[str(seed)]["correct_minus_coordinate"]["gain"] > 0.0
            for seed in SEEDS
        ),
        "mean_correct_gain_over_baseline_at_least_1pp": (
            float(cb_bootstrap["estimate"]) >= 0.01
        ),
        "correct_baseline_scene_ci95_low_above_zero": (
            float(cb_bootstrap["ci95_low"]) > 0.0
        ),
        "mean_correct_gain_over_coordinate_at_least_1pp": (
            float(cc_bootstrap["estimate"]) >= 0.01
        ),
        "correct_coordinate_scene_ci95_low_above_zero": (
            float(cc_bootstrap["ci95_low"]) > 0.0
        ),
        "correct_baseline_rescue_exceeds_harm": total_cb_rescue > total_cb_harm,
        "correct_coordinate_rescue_exceeds_harm": total_cc_rescue > total_cc_harm,
        "coordinate_changes_at_least_2pct_actions": float(
            np.mean(
                [
                    seed_results[str(seed)]["correct_minus_coordinate"][
                        "prediction_change_rate"
                    ]
                    for seed in SEEDS
                ]
            )
        ) >= 0.02,
        "correct_gate_activation_between_half_and_25pct": (
            0.005 <= gate_activation_rate <= 0.25
        ),
        "decision_wrong_prediction_preservation_at_least_95pct": (
            wrong_preservation >= 0.95
        ),
        "decision_logits_exact_baseline_all_conditions": all_decision_exact,
        "ptv3_zero_exact_baseline_every_record": zero_exact,
        "ptv3_zero_hard_gate_inactive_every_record": zero_gate_inactive,
    }
    checks["passed"] = all(checks.values())
    report = {
        "schema": "nav3r-v169-selective-poe-oof-aggregate/v1",
        "passed": checks["passed"],
        "seeds": list(SEEDS),
        "folds": list(FOLDS),
        "official_hm3d_train_external_oof_only": True,
        "formal_hm3d_validation_touched": False,
        "seed_results": seed_results,
        "aggregate": {
            "correct_minus_baseline_scene_cluster_bootstrap": cb_bootstrap,
            "correct_minus_coordinate_scene_cluster_bootstrap": cc_bootstrap,
            "correct_minus_baseline_rescue_count": total_cb_rescue,
            "correct_minus_baseline_harm_count": total_cb_harm,
            "correct_minus_coordinate_rescue_count": total_cc_rescue,
            "correct_minus_coordinate_harm_count": total_cc_harm,
            "correct_gate_probability_mean": float(
                np.mean(correct_gate_values)
            ),
            "correct_gate_activation_rate": gate_activation_rate,
            "decision_wrong_prediction_preservation_rate": wrong_preservation,
        },
        "checks": checks,
        "fold_audits": fold_audits,
        "predeclared_thresholds": {
            "minimum_mean_correct_gain_over_baseline": 0.01,
            "minimum_mean_correct_gain_over_coordinate": 0.01,
            "minimum_scene_cluster_ci95_low": 0.0,
            "minimum_coordinate_action_change_rate": 0.02,
            "minimum_correct_gate_activation_rate": 0.005,
            "maximum_correct_gate_activation_rate": 0.25,
            "minimum_wrong_decision_prediction_preservation": 0.95,
            "bootstrap_samples": args.bootstrap_samples,
        },
    }
    output = args.output_dir / "v169_selective_poe_oof_aggregate.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"passed": report["passed"], "report": str(output)}))
    if not report["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
