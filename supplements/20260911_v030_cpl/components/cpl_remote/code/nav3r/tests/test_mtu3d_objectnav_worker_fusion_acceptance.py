import pytest

from scripts.mtu3d_objectnav_worker import deployment_fusion_gate_acceptance


FAILURES = [
    "correct_loss_advantage_ci_low_above_zero_primary_controls",
    "correct_loss_below_frozen_mtu3d_baseline",
]


def _payload() -> dict:
    gate = {
        "correct_loss_below_frozen_mtu3d_baseline": False,
        "correct_joint_gain_at_least_1pp_over_baseline": True,
        "correct_ground_not_worse_than_baseline_by_more_than_0_5pp": True,
        "correct_joint_at_least_1pp_over_primary_control_mean": True,
        "correct_loss_advantage_ci_low_above_zero_primary_controls": False,
        "ptv3_zero_exact_frozen_mtu3d_baseline_every_record": True,
        "passed": False,
    }
    return {
        "selection_gate": gate,
        "fusion_selection_acceptance": {
            "mode": "explicit_user_approved_probability_loss_family_shortfall",
            "original_gate_passed": False,
            "original_gate_failures": FAILURES,
            "user_approved_override": True,
            "observed_joint_accuracy_gain": 0.01085,
            "observed_ground_accuracy_gain": 0.0222,
            "probability_calibration_claim_eligible": False,
            "formal_navigation_evaluation_eligible": True,
        },
        "formal_navigation_evaluation_eligible": True,
        "full_predeclared_causal_claim_eligible": False,
    }


def test_worker_accepts_exact_probability_loss_family_override() -> None:
    result = deployment_fusion_gate_acceptance(_payload())
    assert result["override"] is True


def test_worker_rejects_missing_or_broadened_override() -> None:
    for mutation in ("missing", "extra_failure", "weak_joint"):
        payload = _payload()
        if mutation == "missing":
            payload.pop("fusion_selection_acceptance")
        elif mutation == "extra_failure":
            payload["selection_gate"][
                "correct_joint_gain_at_least_1pp_over_baseline"
            ] = False
        else:
            payload["fusion_selection_acceptance"][
                "observed_joint_accuracy_gain"
            ] = 0.009
        with pytest.raises(RuntimeError):
            deployment_fusion_gate_acceptance(payload)
