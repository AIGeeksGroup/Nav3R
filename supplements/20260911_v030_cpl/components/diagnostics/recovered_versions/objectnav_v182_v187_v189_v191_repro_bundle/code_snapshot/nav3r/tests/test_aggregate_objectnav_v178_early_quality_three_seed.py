from __future__ import annotations

from scripts.aggregate_objectnav_v178_early_quality_three_seed import aggregate


def _report(seed: int, gain: float, rescue: int, harm: int):
    baseline = 0.30
    return {
        "schema": "nav3r-mtu3d-ptv3-early-quality-gate-training/v178",
        "status": "pass",
        "seed": seed,
        "best_step": 500,
        "adapter_checkpoint_sha256": f"adapter-{seed}",
        "v178_bounded_source_adapter_sha256": "source",
        "shared_task_adapter_checkpoint_sha256": "task",
        "teacher_label_sha256": "labels",
        "formal_hm3d_validation_touched": False,
        "frozen_integrity": {"mtu3d": True, "ptv3": True, "optimized": True},
        "v178_onpolicy_label_acceptance": {"passed": True},
        "v178_dynamic_early_quality_audit": {"passed": True},
        "final_causal_evaluation": {
            "record_count": 600,
            "conditions": {
                "baseline": {"online_action_accuracy": baseline},
                "correct": {
                    "online_action_accuracy": baseline + gain,
                    "online_action_rescue_count": rescue,
                    "online_action_harm_count": harm,
                    "decision_logits_exact_baseline_every_record": True,
                },
                "ptv3_backbone_zero": {
                    "ground_logits_exact_baseline_every_record": True,
                    "decision_logits_exact_baseline_every_record": True,
                },
            },
        },
    }


def test_v178_aggregate_accepts_small_stable_gain_and_selects_lower_harm_tie():
    result = aggregate(
        [
            _report(42, 0.002, 4, 2),
            _report(123, 0.002, 3, 1),
            _report(777, 0.0, 2, 2),
        ]
    )
    assert result["passed"] is True
    assert result["predeclared_online_seed_selection"]["selected_seed"] == 123
    assert result["controls_deferred_until_positive_online_direction"]


def test_v178_aggregate_rejects_one_unstable_negative_seed():
    result = aggregate(
        [
            _report(42, 0.02, 14, 2),
            _report(123, -0.01, 1, 7),
            _report(777, 0.0, 2, 2),
        ]
    )
    assert result["passed"] is False
    assert result["checks"]["no_seed_below_baseline_by_more_than_half_pp"] is False
