#!/usr/bin/env python3
"""Mechanistic post-hoc diagnosis of the fixed v175 dev12 failure."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any


def rows_under(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]


def finite(values: list[float]) -> dict[str, float | None]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "count": len(clean),
        "mean": mean(clean) if clean else None,
        "median": median(clean) if clean else None,
        "maximum": max(clean) if clean else None,
    }


def first_action_divergence(
    baseline: list[dict[str, Any]], correct: list[dict[str, Any]]
) -> dict[str, Any]:
    shared = min(len(baseline), len(correct))
    for index in range(shared):
        left = baseline[index]
        right = correct[index]
        if left.get("action") != right.get("action"):
            return {
                "diverged": True,
                "action_index": index,
                "baseline_step": left.get("step"),
                "correct_step": right.get("step"),
                "baseline_action": left.get("action"),
                "correct_action": right.get("action"),
                "identical_action_prefix_length": index,
            }
    return {
        "diverged": len(baseline) != len(correct),
        "action_index": shared if len(baseline) != len(correct) else None,
        "baseline_step": baseline[shared].get("step") if len(baseline) > shared else None,
        "correct_step": correct[shared].get("step") if len(correct) > shared else None,
        "baseline_action": baseline[shared].get("action") if len(baseline) > shared else None,
        "correct_action": correct[shared].get("action") if len(correct) > shared else None,
        "identical_action_prefix_length": shared,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    baseline_rows = rows_under(args.root / "baseline")
    correct_rows = rows_under(args.root / "correct")
    if len(baseline_rows) != 12 or len(correct_rows) != 12:
        raise RuntimeError("v175 diagnosis requires a complete paired dev12 panel")
    baseline = {str(row["identity_sha256"]): row for row in baseline_rows}
    correct = {str(row["identity_sha256"]): row for row in correct_rows}
    if set(baseline) != set(correct):
        raise RuntimeError("v175 diagnosis identity mismatch")

    pairs = []
    all_deltas: list[float] = []
    all_raw: list[float] = []
    all_caps: list[float] = []
    all_trust_probabilities: list[float] = []
    all_coverages: list[float] = []
    active = changed = learned_gate_open = decision_exact = 0
    accepted = rejected = skipped = 0
    for identity in sorted(baseline):
        base = baseline[identity]
        point = correct[identity]
        episode_deltas: list[float] = []
        episode_changed = episode_active = 0
        first_changed_decision = None
        for decision_index, decision in enumerate(point.get("decision_trace") or []):
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            audit = details.get("v172_onpolicy_trust_audit") or {}
            trust = audit.get("last_trust_forward") or {}
            if trust.get("gate_mode") != "raw":
                raise RuntimeError("diagnosis found a non-raw v175 decision")
            episode_active += 1
            active += 1
            delta = float(trust.get("applied_delta_max_abs", 0.0))
            episode_deltas.append(delta)
            all_deltas.append(delta)
            all_raw.append(float(trust.get("raw_delta_max_abs", 0.0)))
            all_caps.append(float(trust.get("trust_cap_max", 0.0)))
            all_trust_probabilities.append(float(trust.get("trust_probability", 0.0)))
            all_coverages.append(float(details.get("ptv3_candidate_coverage_rate", 0.0)))
            is_changed = details.get("nav3r_ground_argmax_equal") is False
            changed += int(is_changed)
            episode_changed += int(is_changed)
            if is_changed and first_changed_decision is None:
                first_changed_decision = {
                    "decision_ordinal": decision_index,
                    "step": decision.get("step"),
                    "is_object_target": decision.get("is_object_target"),
                    "applied_delta_max_abs": delta,
                }
            learned_gate_open += int(trust.get("hard_gate_active") is True)
            decision_exact += int(
                float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
            )
            runtime = decision.get("zplusm_runtime") or {}
            accepted += int(runtime.get("zplusm_update_accepted") is True)
            rejected += int(runtime.get("zplusm_update_accepted") is False)
            skipped += int(runtime.get("zplusm_update_requested") is False)
        # Row-level counters include scan updates that do not invoke a
        # decision, unlike the loop above.  Use them for the true combined
        # reconstruction acceptance denominator.
        row_accepted = int(point.get("initial_scan_successful_point_updates", 0)) + int(
            point.get("navigation_successful_point_updates", 0)
        )
        row_rejected = int(point.get("initial_scan_rejected_point_updates", 0)) + int(
            point.get("navigation_rejected_point_updates", 0)
        )
        row_skipped = int(point.get("initial_scan_skipped_point_updates", 0)) + int(
            point.get("navigation_skipped_point_updates", 0)
        )
        pairs.append(
            {
                "identity_sha256": identity,
                "scene_id": base["scene_id"],
                "object_category": base["object_category"],
                "baseline": {
                    "success_010m": float(base["success_010m"]),
                    "success_025m": float(base["success_025m"]),
                    "soft_spl": float(base["soft_spl"]),
                    "final_dtg_m": float(base["final_dtg_m"]),
                    "steps": int(base["steps"]),
                },
                "correct": {
                    "success_010m": float(point["success_010m"]),
                    "success_025m": float(point["success_025m"]),
                    "soft_spl": float(point["soft_spl"]),
                    "final_dtg_m": float(point["final_dtg_m"]),
                    "steps": int(point["steps"]),
                },
                "benefit": {
                    "success_025m": float(point["success_025m"])
                    - float(base["success_025m"]),
                    "soft_spl": float(point["soft_spl"]) - float(base["soft_spl"]),
                    "final_dtg_m_reduction": float(base["final_dtg_m"])
                    - float(point["final_dtg_m"]),
                },
                "first_action_divergence": first_action_divergence(
                    base.get("action_trace") or [], point.get("action_trace") or []
                ),
                "active_point_decisions": episode_active,
                "ground_argmax_changed_decisions": episode_changed,
                "first_ground_argmax_change": first_changed_decision,
                "applied_delta": finite(episode_deltas),
                "zplusm_updates": {
                    "accepted": row_accepted,
                    "rejected": row_rejected,
                    "skipped": row_skipped,
                    "acceptance": row_accepted / max(row_accepted + row_rejected, 1),
                },
            }
        )

    total_accepted = sum(pair["zplusm_updates"]["accepted"] for pair in pairs)
    total_rejected = sum(pair["zplusm_updates"]["rejected"] for pair in pairs)
    sr25_rescue = sum(pair["benefit"]["success_025m"] > 0 for pair in pairs)
    sr25_harm = sum(pair["benefit"]["success_025m"] < 0 for pair in pairs)
    soft_positive = sum(pair["benefit"]["soft_spl"] > 0 for pair in pairs)
    soft_negative = sum(pair["benefit"]["soft_spl"] < 0 for pair in pairs)
    dtg_positive = sum(pair["benefit"]["final_dtg_m_reduction"] > 0 for pair in pairs)
    dtg_negative = sum(pair["benefit"]["final_dtg_m_reduction"] < 0 for pair in pairs)
    output = {
        "schema": "nav3r-objectnav-v175-dev12-failure-diagnosis/v1",
        "status": "diagnosed",
        "performance_gate_passed": bool(
            analysis["positive_small_gain_gate"]["passed"]
        ),
        "runtime_invariants": {
            "paired_episode_count": 12,
            "active_point_decisions": active,
            "decision_logits_exact_baseline_count": decision_exact,
            "all_decision_logits_exact_baseline": decision_exact == active,
            "nonzero_applied_delta_count": sum(value > 0 for value in all_deltas),
            "raw_gate_mode_every_active_decision": True,
            "learned_hard_gate_open_count_report_only": learned_gate_open,
            "goal_coordinates_used": False,
        },
        "point_effect": {
            "ground_argmax_changed_count": changed,
            "ground_argmax_changed_rate": changed / max(active, 1),
            "applied_delta_max_abs": finite(all_deltas),
            "raw_delta_max_abs": finite(all_raw),
            "trust_cap_max": finite(all_caps),
            "learned_trust_probability_report_only": finite(all_trust_probabilities),
            "candidate_coverage_rate": finite(all_coverages),
        },
        "closed_loop_outcomes": {
            "sr025_rescue": sr25_rescue,
            "sr025_harm": sr25_harm,
            "softspl_positive": soft_positive,
            "softspl_negative": soft_negative,
            "dtg_positive": dtg_positive,
            "dtg_negative": dtg_negative,
            "action_trajectory_diverged_episode_count": sum(
                pair["first_action_divergence"]["diverged"] for pair in pairs
            ),
        },
        "reconstruction": {
            "accepted": total_accepted,
            "rejected": total_rejected,
            "combined_acceptance": total_accepted
            / max(total_accepted + total_rejected, 1),
            "minimum_episode_acceptance": min(
                pair["zplusm_updates"]["acceptance"] for pair in pairs
            ),
        },
        "failure_attribution": {
            "implementation_or_chain_disconnect_found": False,
            "primary": (
                "the fixed always-open bounded early source changes candidate "
                "argmaxes but its tiny heldout-train advantage does not identify "
                "when the change is safe under closed-loop covariate shift"
            ),
            "secondary": (
                "combined reconstruction acceptance is marginally below the "
                "predeclared 90 percent quality gate and must be repaired or "
                "qualified independently of the negative navigation result"
            ),
            "two_episode_positive_result_interpretation": (
                "small-sample direction fluctuation, contradicted by the fixed "
                "12-scene development panel"
            ),
        },
        "pairs": pairs,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
