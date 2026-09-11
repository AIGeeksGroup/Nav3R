from scripts.package_objectnav_v105_deploy import fusion_selection_acceptance


def _report(*, failures: tuple[str, ...]) -> dict:
    gate = {
        "correct_loss_below_frozen_mtu3d_baseline": True,
        "correct_joint_gain_at_least_1pp_over_baseline": True,
        "correct_ground_not_worse_than_baseline_by_more_than_0_5pp": True,
        "correct_joint_at_least_1pp_over_primary_control_mean": True,
        "correct_loss_advantage_ci_low_above_zero_primary_controls": True,
        "ptv3_zero_exact_frozen_mtu3d_baseline_every_record": True,
        "passed": not failures,
    }
    for failure in failures:
        gate[failure] = False
    return {
        "status": "phase1_ready" if not failures else "fail",
        "formal_navigation_evaluation_eligible": True,
        "best_selection": {
            "strict_fusion_gate": gate,
            "conditions": {
                "baseline": {"ground_accuracy": 0.34, "joint_accuracy": 0.272},
                "correct": {"ground_accuracy": 0.362, "joint_accuracy": 0.283},
            },
        },
    }


def test_discrete_fusion_approval_is_limited_to_loss_shortfall() -> None:
    accepted = fusion_selection_acceptance(
        _report(
            failures=(
                "correct_loss_below_frozen_mtu3d_baseline",
                "correct_loss_advantage_ci_low_above_zero_primary_controls",
            )
        ),
        allow_user_approved_loss_shortfall=True,
    )
    assert accepted["user_approved_override"] is True
    assert accepted["probability_calibration_claim_eligible"] is False


def test_discrete_fusion_shortfall_requires_approval_and_no_other_failure() -> None:
    for report, approved in (
        (
            _report(
                failures=(
                    "correct_loss_below_frozen_mtu3d_baseline",
                    "correct_loss_advantage_ci_low_above_zero_primary_controls",
                )
            ),
            False,
        ),
        (
            _report(
                failures=(
                    "correct_loss_below_frozen_mtu3d_baseline",
                    "correct_loss_advantage_ci_low_above_zero_primary_controls",
                    "correct_joint_gain_at_least_1pp_over_baseline",
                )
            ),
            True,
        ),
    ):
        try:
            fusion_selection_acceptance(
                report, allow_user_approved_loss_shortfall=approved
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("fusion override must fail closed")
