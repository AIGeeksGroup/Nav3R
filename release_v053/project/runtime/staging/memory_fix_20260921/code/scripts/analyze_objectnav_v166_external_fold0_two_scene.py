#!/usr/bin/env python3
"""Aggregate the preregistered v166 two-scene external-fold ObjectNav pilot."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


SEEDS = (42, 123, 777)
CONDITIONS = ("baseline", "correct", "coordinate", "ptv3_zero")
EXPECTED_CONTROLS = {
    "baseline": "none",
    "correct": "none",
    "coordinate": "pre_ptv3_axis_scramble",
    "ptv3_zero": "ptv3_backbone_zero",
}
METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)


def read_condition(
    root: Path, seed: int, condition: str, expected_episodes: int
) -> list[dict[str, Any]]:
    files = list((root / f"seed{seed}" / condition).rglob("records_*.jsonl"))
    if not files:
        raise RuntimeError(f"seed{seed}/{condition}: no records found")
    rows = [
        json.loads(line)
        for path in sorted(files)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected_episodes:
        raise RuntimeError(
            f"seed{seed}/{condition}: expected {expected_episodes} episodes, found {len(rows)}"
        )
    return rows


def action_names(row: dict[str, Any]) -> list[str]:
    return [str(step["action"]) for step in row["action_trace"]]


def first_action_divergence(left: dict[str, Any], right: dict[str, Any]) -> int | None:
    left_actions, right_actions = action_names(left), action_names(right)
    for index, (a, b) in enumerate(zip(left_actions, right_actions)):
        if a != b:
            return index
    if len(left_actions) != len(right_actions):
        return min(len(left_actions), len(right_actions))
    return None


def percentile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return sorted_values[low] * (1.0 - fraction) + sorted_values[high] * fraction


def scene_cluster_bootstrap(
    paired: list[dict[str, Any]], *, left: str, right: str, metric: str
) -> dict[str, Any]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for item in paired:
        by_scene[str(item["scene_id"])].append(
            float(item["metrics"][left][metric]) - float(item["metrics"][right][metric])
        )
    scene_values = [mean(values) for _, values in sorted(by_scene.items())]
    rng = random.Random(20260820)
    draws = sorted(
        mean(scene_values[rng.randrange(len(scene_values))] for _ in scene_values)
        for _ in range(10_000)
    )
    return {
        "scene_count": len(scene_values),
        "point_estimate": mean(scene_values),
        "ci95_low": percentile(draws, 0.025),
        "ci95_high": percentile(draws, 0.975),
        "resamples": len(draws),
        "seed": 20260820,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    allowed_prereg_schemas = {
        "nav3r-objectnav-v166-external-fold0-two-scene-preregistration/v1",
        "nav3r-objectnav-v166-external-next10-preregistration/v1",
        "nav3r-objectnav-v167-conservative-two-scene-preregistration/v1",
        "nav3r-objectnav-v167-conservative-next10-preregistration/v1",
    }
    if prereg.get("schema") not in allowed_prereg_schemas:
        raise RuntimeError("unexpected preregistration schema")
    if prereg.get("formal_hm3d_dev_or_validation_touched") is not False:
        raise RuntimeError("pilot preregistration is not train-only")

    expected_episode_count = len(prereg.get("indices") or [])
    if expected_episode_count < 1:
        raise RuntimeError("preregistration has no episode indices")
    table: dict[int, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    all_rows: dict[str, list[dict[str, Any]]] = {condition: [] for condition in CONDITIONS}
    ptv3_zero_exact = True
    coordinate_audits: list[dict[str, Any]] = []
    point_runtime_audits: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    expected_identities: set[str] | None = None

    for seed in SEEDS:
        by_condition = {
            condition: read_condition(args.root, seed, condition, expected_episode_count)
            for condition in CONDITIONS
        }
        indexed = {
            condition: {str(row["identity_sha256"]): row for row in rows}
            for condition, rows in by_condition.items()
        }
        identities = set(indexed["baseline"])
        if len(identities) != expected_episode_count or any(
            set(indexed[c]) != identities for c in CONDITIONS
        ):
            raise RuntimeError(f"seed{seed}: condition identities do not pair exactly")
        if expected_identities is None:
            expected_identities = identities
        elif identities != expected_identities:
            raise RuntimeError(f"seed{seed}: episode identities drifted across seeds")

        table[seed] = {}
        for condition in CONDITIONS:
            rows = by_condition[condition]
            all_rows[condition].extend(rows)
            if any(row.get("status") != "complete" for row in rows):
                raise RuntimeError(f"seed{seed}/{condition}: incomplete row")
            if any(row.get("candidate_local_control_mode") != EXPECTED_CONTROLS[condition] for row in rows):
                raise RuntimeError(f"seed{seed}/{condition}: control-mode drift")
            if any(not Path(row["video"]).is_file() or Path(row["video"]).stat().st_size <= 1000 for row in rows):
                raise RuntimeError(f"seed{seed}/{condition}: missing/truncated video")
            if condition != "baseline":
                for row in rows:
                    if row.get("point_adapter_kind") != "candidate_local_v166":
                        raise RuntimeError(f"seed{seed}/{condition}: wrong adapter kind")
                    acceptance = row.get("v166_runtime_acceptance") or {}
                    if not acceptance.get("heldout_fold_checks_passed"):
                        raise RuntimeError(f"seed{seed}/{condition}: external-fold acceptance missing")
                    if acceptance.get("formal_efficacy_claim_eligible") is not False:
                        raise RuntimeError(f"seed{seed}/{condition}: pilot mislabeled formal")
                    if prereg.get("schema") in {
                        "nav3r-objectnav-v167-conservative-two-scene-preregistration/v1",
                        "nav3r-objectnav-v167-conservative-next10-preregistration/v1",
                    }:
                        policy = row.get("v166_deployment_residual_policy") or {}
                        if not (
                            policy.get("schema") == "nav3r-v166-conservative-deployment/v167"
                            and float(policy.get("candidate_multiplier", -1.0))
                            == float(prereg["candidate_multiplier"])
                            and float(policy.get("type_multiplier", -1.0))
                            == float(prereg["type_multiplier"])
                            and policy.get("decision_logits_required_exact_baseline") is True
                        ):
                            raise RuntimeError(
                                f"seed{seed}/{condition}: v167 deployment policy drift"
                            )
                    for decision in row.get("decision_trace") or []:
                        audit = (decision.get("details") or {}).get("v166_joint_action_audit") or {}
                        if audit.get("gate_mode") != "public" or int(audit.get("valid_candidate_count", 0)) <= 0:
                            raise RuntimeError(f"seed{seed}/{condition}: v166 decision audit missing")
                        point_runtime_audits.append(audit)
                        if prereg.get("schema") in {
                            "nav3r-objectnav-v167-conservative-two-scene-preregistration/v1",
                            "nav3r-objectnav-v167-conservative-next10-preregistration/v1",
                        } and not (
                            float(audit.get("deployment_candidate_scale_multiplier", -1.0))
                            == float(prereg["candidate_multiplier"])
                            and float(audit.get("deployment_type_scale_multiplier", -1.0))
                            == float(prereg["type_multiplier"])
                            and float(audit.get("decision_delta_max_abs", -1.0)) == 0.0
                            and audit.get("decision_logits_exact_baseline") is True
                        ):
                            raise RuntimeError(
                                f"seed{seed}/{condition}: v167 conservative decision audit failed"
                            )
                        if condition == "ptv3_zero" and not (
                            audit.get("ground_delta_max_abs") == 0.0
                            and audit.get("decision_delta_max_abs") == 0.0
                            and audit.get("decision_logits_exact_baseline") is True
                        ):
                            raise RuntimeError(f"seed{seed}: PTv3-zero residual is not exact zero")
                        if condition == "coordinate":
                            control = (decision.get("details") or {}).get("pre_ptv3_coordinate_control") or {}
                            if control:
                                coordinate_audits.append(control)
            table[seed][condition] = {
                metric: mean(float(row[metric]) for row in rows) for metric in METRICS
            }

        for identity in sorted(identities):
            baseline = indexed["baseline"][identity]
            correct = indexed["correct"][identity]
            coordinate = indexed["coordinate"][identity]
            zero = indexed["ptv3_zero"][identity]
            zero_exact = (
                action_names(baseline) == action_names(zero)
                and baseline["final_dtg_m"] == zero["final_dtg_m"]
                and baseline["path_length_m"] == zero["path_length_m"]
                and baseline["collisions"] == zero["collisions"]
            )
            ptv3_zero_exact = ptv3_zero_exact and zero_exact
            paired.append(
                {
                    "seed": seed,
                    "identity_sha256": identity,
                    "scene_id": baseline["scene_id"],
                    "episode_id": baseline["episode_id"],
                    "object_category": baseline["object_category"],
                    "ptv3_zero_online_trajectory_exact_baseline": zero_exact,
                    "correct_first_action_divergence_from_baseline": first_action_divergence(correct, baseline),
                    "coordinate_first_action_divergence_from_correct": first_action_divergence(coordinate, correct),
                    "metrics": {
                        condition: {metric: float(indexed[condition][identity][metric]) for metric in METRICS}
                        for condition in CONDITIONS
                    },
                }
            )

    if not coordinate_audits:
        raise RuntimeError("coordinate intervention was never audited at a decision")
    if any(
        audit.get("mode") != "pre_ptv3_axis_scramble"
        or audit.get("input_feature_tensor_exact") is not True
        or audit.get("ptv3_reencoded_after_intervention") is not True
        or float(audit.get("coordinate_changed_fraction", 0.0)) <= 0.99
        for audit in coordinate_audits
    ):
        raise RuntimeError("coordinate intervention strength/binding audit failed")

    aggregate = {
        condition: {metric: mean(float(row[metric]) for row in rows) for metric in METRICS}
        for condition, rows in all_rows.items()
    }
    paired_differences: dict[str, dict[str, float]] = {}
    bootstrap: dict[str, dict[str, Any]] = {}
    for comparison, left, right in (
        ("correct_minus_baseline", "correct", "baseline"),
        ("correct_minus_coordinate", "correct", "coordinate"),
        ("correct_minus_ptv3_zero", "correct", "ptv3_zero"),
    ):
        paired_differences[comparison] = {
            metric: mean(
                item["metrics"][left][metric] - item["metrics"][right][metric]
                for item in paired
            )
            for metric in METRICS
        }
        bootstrap[comparison] = {
            metric: scene_cluster_bootstrap(paired, left=left, right=right, metric=metric)
            for metric in METRICS
        }
    rescue_harm: dict[str, dict[str, int]] = {}
    for threshold in ("success_010m", "success_025m"):
        rescue_harm[threshold] = {
            "rescue": sum(
                item["metrics"]["correct"][threshold] > item["metrics"]["baseline"][threshold]
                for item in paired
            ),
            "harm": sum(
                item["metrics"]["correct"][threshold] < item["metrics"]["baseline"][threshold]
                for item in paired
            ),
        }

    report = {
        "schema": "nav3r-objectnav-v166-external-pilot-analysis/v2",
        "status": "passed",
        "preregistration_schema": prereg["schema"],
        "role": prereg.get(
            "role", "exploratory_closed_loop_pilot_not_formal_efficacy_estimate"
        ),
        "formal_hm3d_dev_or_validation_touched": False,
        "formal_efficacy_claim_eligible": False,
        "episode_identity_count": len(expected_identities or ()),
        "seed_episode_pair_count": len(paired),
        "video_count": sum(len(rows) for rows in all_rows.values()),
        "all_conditions_complete": True,
        "ptv3_zero_online_trajectory_exact_baseline": ptv3_zero_exact,
        "coordinate_audit_count": len(coordinate_audits),
        "coordinate_changed_fraction_min": min(float(a["coordinate_changed_fraction"]) for a in coordinate_audits),
        "coordinate_features_exact": True,
        "aggregate": aggregate,
        "paired_differences": paired_differences,
        "scene_cluster_bootstrap": bootstrap,
        "rescue_harm": rescue_harm,
        "per_seed": table,
        "paired": paired,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
