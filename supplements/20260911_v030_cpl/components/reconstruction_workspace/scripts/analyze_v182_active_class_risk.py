#!/usr/bin/env python3
"""Analyze frozen v182 ranking risk in the deployed candidate class."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean
from typing import Any, Callable


MARGIN_THRESHOLDS = (0.0, 0.025, 0.05, 0.1, 0.25)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    return parser.parse_args()


def top2_margin(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    first, second = sorted((float(value) for value in values), reverse=True)[:2]
    return first - second


def decision_index(identity: str) -> int:
    return int(identity.rsplit(":", 1)[1])


def active_indices(row: dict[str, Any]) -> list[int]:
    count = int(row["online_active_candidate_count"])
    total = len(row["valid_ground_logits"])
    if not 1 <= count <= total:
        raise RuntimeError("invalid active candidate count")
    # MTU3D orders real-object queries first and frontier queries last.
    if int(row["online_decision_prediction"]) == 1:
        return list(range(count))
    return list(range(total - count, total))


def scene_bootstrap(
    rows: list[dict[str, Any]],
    gain: Callable[[dict[str, Any]], float],
    *,
    seed: int,
    draws: int,
) -> dict[str, float | int]:
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[str(row["scene"])].append(row)
    scenes = sorted(by_scene)
    scene_sums = {
        scene: sum(gain(row) for row in scene_rows)
        for scene, scene_rows in by_scene.items()
    }
    scene_counts = {scene: len(scene_rows) for scene, scene_rows in by_scene.items()}
    observed = sum(scene_sums.values()) / sum(scene_counts.values())
    generator = random.Random(seed)
    samples = []
    for _ in range(draws):
        selected = [generator.choice(scenes) for _ in scenes]
        samples.append(
            sum(scene_sums[scene] for scene in selected)
            / sum(scene_counts[scene] for scene in selected)
        )
    samples.sort()
    return {
        "estimate": observed,
        "ci95_low": samples[int(0.025 * draws)],
        "ci95_high": samples[min(draws - 1, int(0.975 * draws))],
        "scene_count": len(scenes),
        "resamples": draws,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "row_count": 0,
            "prediction_change_count": 0,
            "rescue": 0,
            "harm": 0,
            "net_rescue": 0,
        }
    rescue = sum(int(row["rescue"]) for row in rows)
    harm = sum(int(row["harm"]) for row in rows)
    return {
        "row_count": len(rows),
        "prediction_change_count": sum(
            int(row["active_prediction_changed"]) for row in rows
        ),
        "prediction_change_rate": mean(
            float(row["active_prediction_changed"]) for row in rows
        ),
        "baseline_online_action_accuracy": mean(
            int(row["baseline_online_action_correct"]) for row in rows
        ),
        "v182_online_action_accuracy": mean(
            int(row["correct_online_action_correct"]) for row in rows
        ),
        "gain": mean(
            int(row["correct_online_action_correct"])
            - int(row["baseline_online_action_correct"])
            for row in rows
        ),
        "rescue": rescue,
        "harm": harm,
        "net_rescue": rescue - harm,
        "mean_baseline_active_margin": mean(
            float(row["baseline_active_top2_margin"]) for row in rows
        ),
        "mean_flip_support_ratio": mean(
            float(row["flip_support_ratio"]) for row in rows
            if row["active_prediction_changed"]
        )
        if any(row["active_prediction_changed"] for row in rows)
        else None,
    }


def rule_summary(
    rows: list[dict[str, Any]],
    accept: Callable[[dict[str, Any]], bool],
    *,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    for row in rows:
        # V183 will publish the frozen baseline decision logits.  A v182 point
        # branch that changes the object/frontier decision is therefore always
        # rejected before any candidate-level trust rule is considered.
        row["_rule_accept"] = bool(
            accept(row) and not row["decision_prediction_changed"]
        )

    def selected_correct(row: dict[str, Any]) -> int:
        key = (
            "correct_online_action_correct"
            if row["_rule_accept"]
            else "baseline_online_action_correct"
        )
        return int(row[key])

    rescue = sum(
        int(not row["baseline_online_action_correct"] and selected_correct(row))
        for row in rows
    )
    harm = sum(
        int(row["baseline_online_action_correct"] and not selected_correct(row))
        for row in rows
    )
    output = {
        "open_rate": mean(float(row["_rule_accept"]) for row in rows),
        "online_action_accuracy": mean(selected_correct(row) for row in rows),
        "gain_over_baseline": mean(
            selected_correct(row) - int(row["baseline_online_action_correct"])
            for row in rows
        ),
        "rescue": rescue,
        "harm": harm,
        "net_rescue": rescue - harm,
        "scene_cluster_bootstrap": scene_bootstrap(
            rows,
            lambda row: selected_correct(row)
            - int(row["baseline_online_action_correct"]),
            seed=seed,
            draws=draws,
        ),
    }
    for row in rows:
        del row["_rule_accept"]
    return output


def main() -> None:
    args = parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("created_before_probe_metrics") is not True:
        raise RuntimeError("active-class probe lacks a valid preregistration")
    conditions: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with args.records.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            conditions[str(row["identity"])][str(row["condition"])] = row
    required = {"baseline", "correct", "ptv3_backbone_zero"}
    if not conditions or any(set(value) != required for value in conditions.values()):
        raise RuntimeError("probe records do not contain the three locked conditions")

    rows = []
    zero_exact = True
    for identity, triplet in sorted(conditions.items()):
        baseline = triplet["baseline"]
        correct = triplet["correct"]
        zero = triplet["ptv3_backbone_zero"]
        if any(str(value["scene"]) != str(baseline["scene"]) for value in triplet.values()):
            raise RuntimeError("condition scenes differ")
        decision_tensor_changed = (
            baseline["decision_logits"] != correct["decision_logits"]
        )
        decision_prediction_changed = (
            int(baseline["online_decision_prediction"])
            != int(correct["online_decision_prediction"])
        )
        indices = active_indices(baseline)
        point_indices = active_indices(correct)
        base_logits = [float(value) for value in baseline["valid_ground_logits"]]
        point_logits = [float(value) for value in correct["valid_ground_logits"]]
        base_active = [base_logits[index] for index in indices]
        point_active = [point_logits[index] for index in point_indices]
        base_prediction = indices[max(range(len(indices)), key=lambda i: base_active[i])]
        point_prediction = point_indices[
            max(range(len(point_indices)), key=lambda i: point_active[i])
        ]
        if base_prediction != int(baseline["online_candidate_prediction"]):
            raise RuntimeError("active baseline prediction was not reproduced")
        if point_prediction != int(correct["online_candidate_prediction"]):
            raise RuntimeError("active v182 prediction was not reproduced")
        residual = [point - base for point, base in zip(point_logits, base_logits)]
        margin = top2_margin(base_active)
        changed = base_prediction != point_prediction
        support = (
            residual[point_prediction] - residual[base_prediction]
            if changed
            else 0.0
        )
        index = decision_index(identity)
        row = {
            "identity": identity,
            "scene": str(baseline["scene"]),
            "decision_index": index,
            "decision_bucket": (
                "0_to_3_forced_frontier"
                if index <= 3
                else ("4_to_7" if index <= 7 else "8_or_later")
            ),
            "candidate_class": (
                "object"
                if int(baseline["online_decision_prediction"]) == 1
                else "frontier"
            ),
            "active_candidate_count": len(indices),
            "v182_active_candidate_count": len(point_indices),
            "decision_logits_tensor_changed": decision_tensor_changed,
            "decision_prediction_changed": decision_prediction_changed,
            "baseline_active_top2_margin": margin,
            "v182_active_top2_margin": top2_margin(point_active),
            "active_prediction_changed": changed,
            "baseline_prediction": base_prediction,
            "v182_prediction": point_prediction,
            "flip_support": support,
            "flip_support_ratio": support / max(margin, 1e-12),
            "baseline_online_action_correct": int(
                baseline["online_action_correct"]
            ),
            "correct_online_action_correct": int(correct["online_action_correct"]),
        }
        row["rescue"] = bool(
            not row["baseline_online_action_correct"]
            and row["correct_online_action_correct"]
        )
        row["harm"] = bool(
            row["baseline_online_action_correct"]
            and not row["correct_online_action_correct"]
        )
        rows.append(row)
        zero_exact &= bool(
            zero["valid_ground_logits"] == baseline["valid_ground_logits"]
            and zero["decision_logits"] == baseline["decision_logits"]
            and zero["online_candidate_prediction"]
            == baseline["online_candidate_prediction"]
            and zero["online_action_correct"] == baseline["online_action_correct"]
        )

    by_decision = {
        name: summarize([row for row in rows if row["decision_bucket"] == name])
        for name in ("0_to_3_forced_frontier", "4_to_7", "8_or_later")
    }
    margin_bins = {}
    bounds = (*MARGIN_THRESHOLDS, math.inf)
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        name = f"[{lower:g},{'inf' if math.isinf(upper) else f'{upper:g}'})"
        margin_bins[name] = summarize(
            [
                row
                for row in rows
                if lower <= row["baseline_active_top2_margin"] < upper
            ]
        )

    rules = {
        "v182_open_everywhere": rule_summary(
            rows, lambda row: True, seed=18200, draws=args.bootstrap_resamples
        ),
        "hard_abstain_decision_0_to_3": rule_summary(
            rows,
            lambda row: row["decision_index"] > 3,
            seed=18201,
            draws=args.bootstrap_resamples,
        ),
    }
    for offset, threshold in enumerate(MARGIN_THRESHOLDS[1:], start=2):
        rules[f"allow_only_margin_at_least_{threshold:g}"] = rule_summary(
            rows,
            lambda row, threshold=threshold: row["baseline_active_top2_margin"]
            >= threshold,
            seed=18200 + offset,
            draws=args.bootstrap_resamples,
        )
        rules[
            f"abstain_early_and_allow_margin_at_least_{threshold:g}"
        ] = rule_summary(
            rows,
            lambda row, threshold=threshold: (
                row["decision_index"] > 3
                and row["baseline_active_top2_margin"] >= threshold
            ),
            seed=18300 + offset,
            draws=args.bootstrap_resamples,
        )
    # Candidate class, decision bucket, and the fixed margin bins were all
    # preregistered.  This cross-stratum replay is a mechanism candidate for
    # the next preregistration, not a claim on this diagnostic panel.
    for offset, threshold in enumerate((0.025, 0.05), start=20):
        rules[
            f"abstain_early_object_open_late_frontier_margin_at_least_{threshold:g}"
        ] = rule_summary(
            rows,
            lambda row, threshold=threshold: (
                row["decision_index"] > 3
                and (
                    row["candidate_class"] == "object"
                    or row["baseline_active_top2_margin"] >= threshold
                )
            ),
            seed=18300 + offset,
            draws=args.bootstrap_resamples,
        )

    early = by_decision["0_to_3_forced_frontier"]
    low_margin = summarize(
        [row for row in rows if row["baseline_active_top2_margin"] < 0.05]
    )
    mechanism = {
        "forced_frontier_abstention_supported": early["net_rescue"] <= 0,
        "low_margin_trust_region_supported": low_margin["net_rescue"] <= 0,
        "ptv3_zero_exact_baseline_every_record": zero_exact,
    }
    output = {
        "schema": "nav3r-v182-heldout-active-class-risk-analysis/v1",
        "role": "official_hm3d_train_heldout_mechanism_diagnosis",
        "formal_hm3d_val_touched": False,
        "record_count": len(rows),
        "scene_count": len({row["scene"] for row in rows}),
        "integrity": {
            "three_conditions_exactly_present": True,
            "v182_decision_logits_tensor_changed_count": sum(
                int(row["decision_logits_tensor_changed"]) for row in rows
            ),
            "v182_decision_prediction_changed_count": sum(
                int(row["decision_prediction_changed"]) for row in rows
            ),
            "v183_rule_replays_force_baseline_on_decision_prediction_change": True,
            "active_candidate_predictions_reproduced": True,
            "ptv3_zero_exact_baseline_every_record": zero_exact,
        },
        "overall": summarize(rows),
        "by_decision_bucket": by_decision,
        "by_candidate_class": {
            name: summarize([row for row in rows if row["candidate_class"] == name])
            for name in ("frontier", "object")
        },
        "by_baseline_active_margin_bin": margin_bins,
        "low_margin_below_0_05": low_margin,
        "predeclared_rule_replays": rules,
        "mechanism_acceptance": mechanism,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "record_count": len(rows),
                "overall": output["overall"],
                "by_decision_bucket": by_decision,
                "mechanism_acceptance": mechanism,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
