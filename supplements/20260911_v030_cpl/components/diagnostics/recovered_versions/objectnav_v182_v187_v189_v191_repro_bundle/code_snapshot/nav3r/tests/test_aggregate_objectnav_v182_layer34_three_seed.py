from __future__ import annotations

from scripts.aggregate_objectnav_v182_layer34_three_seed import aggregate


def _report(seed: int, online_gain: float, ground_gain: float, rescue: int, harm: int):
    baseline = {
        "ground": 0.38,
        "joint": 0.31,
        "decision": 0.75,
        "online_action": 0.27,
    }
    selected = {
        "ground": baseline["ground"] + ground_gain,
        "joint": baseline["joint"] + ground_gain / 2,
        "decision": baseline["decision"],
        "online_action": baseline["online_action"] + online_gain,
    }
    def row(step, values):
        result = {"step": step}
        for name, value in values.items():
            result[f"selection_{name}_accuracy"] = value
        return result
    selected_row = row(500, selected)
    selected_row.update({
        "selection_online_action_rescue_count": rescue,
        "selection_online_action_harm_count": harm,
        "selection_online_action_net_rescue_count": rescue - harm,
    })
    return {
        "schema": "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182",
        "fusion_mode": "objectnav_v182_gate",
        "status": "phase1_ready",
        "seed": seed,
        "best_step": 500,
        "adapter_checkpoint_sha256": f"adapter-{seed}",
        "v182_frozen_source_adapter_sha256": f"source-{seed}",
        "shared_task_adapter_checkpoint_sha256": "task",
        "teacher_label_sha256": "labels",
        "formal_hm3d_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "history": [row(0, baseline), selected_row],
        "overall_gates": {"frozen_integrity_passed": True},
        "v182_onpolicy_label_acceptance": {"passed": True},
        "v182_dynamic_layer34_source_audit": {
            "passed": True,
            "ptv3_zero_public_query_delta_exact_zero": True,
            "ptv3_zero_public_ground_exact_cached_baseline": True,
            "ptv3_zero_public_decision_exact_cached_baseline": True,
        },
    }


def test_v182_aggregate_accepts_small_consistent_gain_and_selects_best_seed():
    result = aggregate([
        _report(42, 0.001, 0.001, 3, 2),
        _report(123, 0.003, 0.004, 7, 2),
        _report(777, 0.002, 0.005, 5, 2),
    ])
    assert result["passed"] is True
    assert result["positive_online_action_seed_count"] == 3
    assert result["predeclared_online_seed_selection"]["selected_seed"] == 123


def test_v182_aggregate_rejects_unstable_negative_seed():
    result = aggregate([
        _report(42, -0.01, -0.01, 1, 7),
        _report(123, 0.003, 0.004, 7, 2),
        _report(777, 0.002, 0.005, 5, 2),
    ])
    assert result["passed"] is False
    assert result["checks"][
        "no_seed_online_action_below_baseline_by_more_than_half_pp"
    ] is False
