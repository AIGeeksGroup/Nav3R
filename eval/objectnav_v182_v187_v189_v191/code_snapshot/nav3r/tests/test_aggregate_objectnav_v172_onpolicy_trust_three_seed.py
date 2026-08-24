from __future__ import annotations

from scripts.aggregate_objectnav_v172_onpolicy_trust_three_seed import aggregate


def _report(seed: int, gain: float):
    baseline = 0.30
    frozen = {
        "mtu3d": True,
        "v171": True,
        "task": True,
        "optimized": True,
    }
    return {
        "schema": "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172",
        "status": "pass",
        "seed": seed,
        "best_step": 250,
        "adapter_checkpoint_sha256": f"adapter-{seed}",
        "v172_frozen_v171_source_adapter_sha256": "source",
        "shared_task_adapter_checkpoint_sha256": "task",
        "formal_hm3d_validation_touched": False,
        "frozen_integrity": frozen,
        "v172_onpolicy_label_acceptance": {"passed": True},
        "v172_dynamic_onpolicy_trust_audit": {"passed": True},
        "final_causal_evaluation": {
            "conditions": {
                "baseline": {"online_action_accuracy": baseline},
                "correct": {
                    "online_action_accuracy": baseline + gain,
                    "online_action_rescue_count": 3,
                    "online_action_harm_count": 2,
                    "decision_logits_exact_baseline_every_record": True,
                },
                "ptv3_backbone_zero": {
                    "ground_logits_exact_baseline_every_record": True,
                    "decision_logits_exact_baseline_every_record": True,
                },
            }
        },
    }


def test_v172_aggregate_accepts_small_consistent_mean_gain():
    result = aggregate([_report(42, 0.004), _report(123, 0.0), _report(777, 0.002)])
    assert result["passed"] is True
    assert result["predeclared_online_seed_selection"]["selected_seed"] == 42


def test_v172_aggregate_rejects_unstable_large_negative_seed():
    result = aggregate([_report(42, 0.02), _report(123, -0.01), _report(777, 0.0)])
    assert result["passed"] is False
    assert result["checks"]["no_seed_below_baseline_by_more_than_half_pp"] is False
