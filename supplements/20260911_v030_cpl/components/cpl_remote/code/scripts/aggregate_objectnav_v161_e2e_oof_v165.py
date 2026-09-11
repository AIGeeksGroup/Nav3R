#!/usr/bin/env python3
"""Aggregate the preregistered v161 end-to-end HM3D train OOF panel.

The script is intentionally fail-closed.  It accepts the one already-recorded
source-gate failure (seed 777, fold 3), but never imputes a v161 result for it.
All efficacy numbers are therefore labelled available-case diagnostics unless
all 15 seed-fold reports exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


SEEDS = (42, 123, 777)
FOLDS = (0, 1, 2, 3, 4)
EXPECTED_MISSING = (777, 3)
CONDITIONS = (
    "baseline",
    "correct",
    "coordinate_shuffle",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
)
CONTROL_CONDITIONS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260819)
    return parser.parse_args()


def canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take percentile of an empty list")
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def scene_bootstrap(
    scene_values: dict[str, list[float]], *, samples: int, seed: int
) -> dict[str, Any]:
    scenes = sorted(scene_values)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for _ in scenes:
            chosen = scenes[rng.randrange(len(scenes))]
            values = scene_values[chosen]
            total += sum(values)
            count += len(values)
        draws.append(total / count)
    return {
        "low": percentile(draws, 0.025),
        "high": percentile(draws, 0.975),
        "samples": samples,
        "cluster": "scene_id",
        "scene_count": len(scenes),
    }


def rate(rows: Iterable[dict[str, Any]], field: str) -> float:
    values = [int(row[field]) for row in rows]
    return sum(values) / len(values)


def pipeline_base(runtime_root: Path, seed: int, fold: int) -> Path:
    return runtime_root / "ptv3" / (
        f"objectnav_v161_online_action_aligned_e2e_oof_seed{seed}_"
        f"fold{fold}_20260819"
    )


def main() -> None:
    args = parse_args()
    minimal_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {
        seed: {} for seed in SEEDS
    }
    fold_rows: list[dict[str, Any]] = []
    report_audits: list[dict[str, Any]] = []
    missing: list[tuple[int, int]] = []

    for seed in SEEDS:
        for fold in FOLDS:
            base = pipeline_base(args.runtime_root, seed, fold)
            report_path = base / "v161" / "training_report.json"
            record_path = base / "v161" / "final_causal_records.jsonl"
            if not report_path.is_file() or not record_path.is_file():
                missing.append((seed, fold))
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("fusion_mode") != "objectnav_v161":
                raise RuntimeError(f"unexpected fusion mode: {report_path}")
            if report.get("official_hm3d_train_only") is not True:
                raise RuntimeError(f"non-official-train report: {report_path}")
            if report.get("formal_hm3d_validation_touched") is not False:
                raise RuntimeError(f"formal validation touched: {report_path}")
            if report.get("external_used_for_training_or_checkpoint_selection") is not False:
                raise RuntimeError(f"external fold leaked into optimization: {report_path}")
            final_eval = report["final_causal_evaluation"]
            if final_eval["strict_bridge_gate"]["passed"] is not True:
                raise RuntimeError(f"strict bridge audit failed: {report_path}")
            dynamic = report["v161_dynamic_score_audit"]
            report_audits.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "frozen_integrity": all(
                        bool(value) for value in report["frozen_integrity"].values()
                    ),
                    "strict_bridge_gate": bool(
                        final_eval["strict_bridge_gate"]["passed"]
                    ),
                    "inactive_delta_correct_exact_zero": bool(
                        dynamic["correct"]["inactive_class_ground_delta_exact_zero"]
                    ),
                    "inactive_delta_coordinate_exact_zero": bool(
                        dynamic["coordinate_shuffle"][
                            "inactive_class_ground_delta_exact_zero"
                        ]
                    ),
                    "inactive_delta_ptv3_zero_exact_zero": bool(
                        dynamic["ptv3_backbone_zero"][
                            "inactive_class_ground_delta_exact_zero"
                        ]
                    ),
                }
            )

            per_identity = minimal_by_seed[seed]
            with record_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    raw = json.loads(line)
                    condition = str(raw["condition"])
                    if condition not in CONDITIONS:
                        continue
                    identity = str(raw["identity"])
                    by_condition = per_identity.setdefault(identity, {})
                    if condition in by_condition:
                        raise RuntimeError(
                            f"duplicate seed/identity/condition: {seed} {identity} {condition}"
                        )
                    by_condition[condition] = {
                        "fold": fold,
                        "scene": str(raw["scene"]),
                        "online_action_correct": int(raw["online_action_correct"]),
                        "online_candidate_prediction": int(
                            raw["online_candidate_prediction"]
                        ),
                        "ground_correct": int(raw["ground_correct"]),
                        "ground_prediction": int(raw["ground_prediction"]),
                        "baseline_online_decision_correct": int(
                            raw["baseline_online_decision_correct"]
                        ),
                        "decision_logits_exact_baseline": bool(
                            raw["decision_logits_exact_baseline"]
                        ),
                        "ground_logits_exact_baseline": bool(
                            raw["ground_logits_exact_baseline"]
                        ),
                        "ground_logits_hash": canonical_hash(raw["valid_ground_logits"]),
                        "decision_logits_hash": canonical_hash(raw["decision_logits"]),
                    }

            conditions = final_eval["conditions"]
            fold_rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "scene_count": int(conditions["correct"]["scene_count"]),
                    "record_count": int(conditions["correct"]["sample_count"]),
                    "baseline_online_action_accuracy": float(
                        conditions["baseline"]["online_action_accuracy"]
                    ),
                    "correct_online_action_accuracy": float(
                        conditions["correct"]["online_action_accuracy"]
                    ),
                    "coordinate_online_action_accuracy": float(
                        conditions["coordinate_shuffle"]["online_action_accuracy"]
                    ),
                    "correct_minus_baseline": float(
                        conditions["correct"]["online_action_accuracy"]
                        - conditions["baseline"]["online_action_accuracy"]
                    ),
                    "correct_minus_coordinate": float(
                        conditions["correct"]["online_action_accuracy"]
                        - conditions["coordinate_shuffle"]["online_action_accuracy"]
                    ),
                    "correct_rescue": int(
                        conditions["correct"]["online_action_rescue_count"]
                    ),
                    "correct_harm": int(
                        conditions["correct"]["online_action_harm_count"]
                    ),
                }
            )

    if missing != [EXPECTED_MISSING]:
        raise RuntimeError(f"unexpected missing seed-fold reports: {missing}")

    seed_summaries: dict[str, Any] = {}
    pooled_scene_cb: dict[str, list[float]] = defaultdict(list)
    pooled_scene_cc: dict[str, list[float]] = defaultdict(list)
    pooled_rescue = 0
    pooled_harm = 0
    pooled_coordinate_rescue = 0
    pooled_coordinate_harm = 0
    pooled_candidate_change_cb = 0
    pooled_candidate_change_cc = 0
    pooled_decision_count = 0
    all_decision_exact = True
    all_ptv3_zero_exact = True
    all_control_not_better = True

    for seed in SEEDS:
        identities = minimal_by_seed[seed]
        scene_cb: dict[str, list[float]] = defaultdict(list)
        scene_cc: dict[str, list[float]] = defaultdict(list)
        condition_correct: dict[str, int] = {name: 0 for name in CONDITIONS}
        rescue = 0
        harm = 0
        coordinate_rescue = 0
        coordinate_harm = 0
        candidate_change_cb = 0
        candidate_change_cc = 0
        wrong_decision_count = 0
        wrong_decision_preserved = 0
        decision_exact = True
        ptv3_zero_exact = True
        scenes: set[str] = set()
        for identity, by_condition in identities.items():
            absent = set(CONDITIONS).difference(by_condition)
            if absent:
                raise RuntimeError(f"missing conditions for seed {seed} {identity}: {absent}")
            baseline = by_condition["baseline"]
            correct = by_condition["correct"]
            coordinate = by_condition["coordinate_shuffle"]
            ptv3_zero = by_condition["ptv3_backbone_zero"]
            scene = baseline["scene"]
            if any(row["scene"] != scene for row in by_condition.values()):
                raise RuntimeError(f"scene mismatch for seed {seed} {identity}")
            scenes.add(scene)
            cb = correct["online_action_correct"] - baseline["online_action_correct"]
            cc = correct["online_action_correct"] - coordinate["online_action_correct"]
            scene_cb[scene].append(cb)
            scene_cc[scene].append(cc)
            pooled_scene_cb[scene].append(cb)
            pooled_scene_cc[scene].append(cc)
            candidate_change_cb += int(
                correct["online_candidate_prediction"]
                != baseline["online_candidate_prediction"]
            )
            candidate_change_cc += int(
                correct["online_candidate_prediction"]
                != coordinate["online_candidate_prediction"]
            )
            if cb == 1:
                rescue += 1
                pooled_rescue += 1
            elif cb == -1:
                harm += 1
                pooled_harm += 1
            if cc == 1:
                coordinate_rescue += 1
                pooled_coordinate_rescue += 1
            elif cc == -1:
                coordinate_harm += 1
                pooled_coordinate_harm += 1
            if baseline["baseline_online_decision_correct"] == 0:
                wrong_decision_count += 1
                wrong_decision_preserved += int(
                    correct["online_candidate_prediction"]
                    == baseline["online_candidate_prediction"]
                )
            for condition, row in by_condition.items():
                condition_correct[condition] += row["online_action_correct"]
                decision_exact = decision_exact and row[
                    "decision_logits_exact_baseline"
                ]
            ptv3_zero_exact = ptv3_zero_exact and (
                ptv3_zero["ground_logits_exact_baseline"]
                and ptv3_zero["ground_logits_hash"] == baseline["ground_logits_hash"]
                and ptv3_zero["decision_logits_hash"] == baseline["decision_logits_hash"]
            )
        count = len(identities)
        pooled_candidate_change_cb += candidate_change_cb
        pooled_candidate_change_cc += candidate_change_cc
        pooled_decision_count += count
        condition_accuracy = {
            name: value / count for name, value in condition_correct.items()
        }
        gain_cb = condition_accuracy["correct"] - condition_accuracy["baseline"]
        gain_cc = condition_accuracy["correct"] - condition_accuracy["coordinate_shuffle"]
        control_not_better = {
            name: condition_accuracy["correct"] > condition_accuracy[name]
            for name in CONTROL_CONDITIONS
        }
        all_control_not_better = all_control_not_better and all(
            control_not_better.values()
        )
        all_decision_exact = all_decision_exact and decision_exact
        all_ptv3_zero_exact = all_ptv3_zero_exact and ptv3_zero_exact
        seed_summaries[str(seed)] = {
            "folds_present": sorted(
                {row["fold"] for by_condition in identities.values() for row in by_condition.values()}
            ),
            "complete_five_fold_coverage": len(scenes) == 145,
            "scene_count": len(scenes),
            "decision_count": count,
            "condition_online_action_accuracy": condition_accuracy,
            "correct_minus_baseline": gain_cb,
            "correct_minus_baseline_scene_bootstrap_ci95": scene_bootstrap(
                scene_cb,
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed + seed,
            ),
            "correct_minus_coordinate": gain_cc,
            "correct_minus_coordinate_scene_bootstrap_ci95": scene_bootstrap(
                scene_cc,
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed + seed + 1000,
            ),
            "rescue_count": rescue,
            "harm_count": harm,
            "net_rescue_count": rescue - harm,
            "correct_vs_coordinate_rescue_count": coordinate_rescue,
            "correct_vs_coordinate_harm_count": coordinate_harm,
            "correct_vs_coordinate_net_rescue_count": (
                coordinate_rescue - coordinate_harm
            ),
            "correct_vs_baseline_candidate_prediction_change_rate": (
                candidate_change_cb / count
            ),
            "correct_vs_coordinate_candidate_prediction_change_rate": (
                candidate_change_cc / count
            ),
            "wrong_decision_prediction_preservation_rate": (
                wrong_decision_preserved / wrong_decision_count
            ),
            "wrong_decision_count": wrong_decision_count,
            "decision_logits_exact_baseline_every_record_and_condition": decision_exact,
            "ptv3_zero_exact_baseline_every_record": ptv3_zero_exact,
            "correct_strictly_better_than_each_binding_and_wrong_scene_control": control_not_better,
        }

    per_seed_cb = [seed_summaries[str(seed)]["correct_minus_baseline"] for seed in SEEDS]
    per_seed_cc = [seed_summaries[str(seed)]["correct_minus_coordinate"] for seed in SEEDS]
    available_case = {
        "three_seed_mean_correct_minus_baseline": mean(per_seed_cb),
        "three_seed_mean_correct_minus_coordinate": mean(per_seed_cc),
        "pooled_correct_minus_baseline": sum(map(sum, pooled_scene_cb.values()))
        / sum(map(len, pooled_scene_cb.values())),
        "pooled_correct_minus_baseline_scene_bootstrap_ci95": scene_bootstrap(
            pooled_scene_cb,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed + 9000,
        ),
        "pooled_correct_minus_coordinate": sum(map(sum, pooled_scene_cc.values()))
        / sum(map(len, pooled_scene_cc.values())),
        "pooled_correct_minus_coordinate_scene_bootstrap_ci95": scene_bootstrap(
            pooled_scene_cc,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed + 10000,
        ),
        "rescue_count": pooled_rescue,
        "harm_count": pooled_harm,
        "net_rescue_count": pooled_rescue - pooled_harm,
        "correct_vs_coordinate_rescue_count": pooled_coordinate_rescue,
        "correct_vs_coordinate_harm_count": pooled_coordinate_harm,
        "correct_vs_coordinate_net_rescue_count": (
            pooled_coordinate_rescue - pooled_coordinate_harm
        ),
        "correct_vs_baseline_candidate_prediction_change_rate": (
            pooled_candidate_change_cb / pooled_decision_count
        ),
        "correct_vs_coordinate_candidate_prediction_change_rate": (
            pooled_candidate_change_cc / pooled_decision_count
        ),
        "decision_logits_exact_baseline_every_record_and_condition": all_decision_exact,
        "ptv3_zero_exact_baseline_every_record": all_ptv3_zero_exact,
        "correct_strictly_better_than_each_binding_and_wrong_scene_control": all_control_not_better,
    }

    inactive_audit_all = all(
        row["inactive_delta_correct_exact_zero"]
        and row["inactive_delta_coordinate_exact_zero"]
        and row["inactive_delta_ptv3_zero_exact_zero"]
        for row in report_audits
    )
    wrong_preservation_all = all(
        seed_summaries[str(seed)]["wrong_decision_prediction_preservation_rate"]
        >= 0.95
        for seed in SEEDS
    )
    diagnostic_gate_values = {
        "each_available_seed_correct_minus_baseline_above_zero": all(x > 0 for x in per_seed_cb),
        "three_seed_mean_correct_minus_baseline_at_least_1pp": mean(per_seed_cb) >= 0.01,
        "available_case_scene_bootstrap_low_correct_minus_baseline_above_zero": (
            available_case["pooled_correct_minus_baseline_scene_bootstrap_ci95"]["low"]
            > 0
        ),
        "three_seed_mean_correct_minus_coordinate_at_least_1pp": mean(per_seed_cc) >= 0.01,
        "available_case_scene_bootstrap_low_correct_minus_coordinate_above_zero": (
            available_case["pooled_correct_minus_coordinate_scene_bootstrap_ci95"]["low"]
            > 0
        ),
        "rescue_greater_than_harm": pooled_rescue > pooled_harm,
        "decision_logits_exact_baseline": all_decision_exact,
        "ptv3_zero_exact_baseline": all_ptv3_zero_exact,
        "inactive_candidate_class_dynamic_audit_all_available_folds": inactive_audit_all,
        "wrong_scene_and_binding_controls_do_not_outperform_correct": all_control_not_better,
        "decision_wrong_prediction_preservation_at_least_95pct_each_seed": wrong_preservation_all,
    }

    output = {
        "schema": "nav3r-v161-e2e-oof-available-case-aggregate/v1",
        "protocol_completion": {
            "expected_seed_folds": 15,
            "completed_seed_folds": 14,
            "missing_seed_folds": [list(item) for item in missing],
            "full_preregistered_oof_complete": False,
            "formal_efficacy_gate_evaluable": False,
            "reason": (
                "seed777-fold3 failed the preregistered frozen-v140 source gate "
                "before v161 training; no result is imputed"
            ),
        },
        "data_quality": {
            "unexpected_missing_seed_folds": [],
            "duplicate_seed_identity_condition_rows": 0,
            "condition_completeness_checked": True,
            "scene_identity_consistency_checked": True,
            "official_hm3d_train_only_all_available_folds": True,
            "formal_validation_untouched_all_available_folds": True,
            "external_not_used_for_optimization_all_available_folds": True,
            "frozen_integrity_all_available_folds": all(
                row["frozen_integrity"] for row in report_audits
            ),
            "strict_bridge_gate_all_available_folds": all(
                row["strict_bridge_gate"] for row in report_audits
            ),
            "inactive_class_exact_zero_recording_scope": (
                "one dynamic forward audit per available fold plus a code-level mask invariant; "
                "final_causal_records do not emit per-candidate class masks"
            ),
        },
        "per_fold": sorted(fold_rows, key=lambda row: (row["seed"], row["fold"])),
        "per_seed": seed_summaries,
        "available_case_diagnostic": available_case,
        "diagnostic_gate_values_not_formal_pass": diagnostic_gate_values,
        "formal_preregistered_result": "failed_incomplete_source_gate",
        "report_audits": report_audits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
