from __future__ import annotations

from scripts.compare_zplusm_rejection_policies_v45 import POLICIES, select_policy


def summaries(rates, minimum=0.80):
    return {
        policy: {
            "acceptance_rate": rates[policy],
            "minimum_episode_acceptance": minimum,
            "quality_gates": {"quality": rates[policy] >= 0.90},
        }
        for policy in POLICIES
    }


def test_anchor_selected_when_default_fails_and_anchor_passes() -> None:
    selected, eligibility = select_policy(
        summaries(
            {
                "reset_recent_pair": 0.89,
                "retain_rejected_state": 0.95,
                "reset_last_accepted_anchor": 0.91,
            }
        )
    )
    assert selected == "reset_last_accepted_anchor"
    assert eligibility["retain_rejected_state"]["eligible"] is False


def test_default_retained_for_tiny_anchor_gain() -> None:
    selected, _ = select_policy(
        summaries(
            {
                "reset_recent_pair": 0.91,
                "retain_rejected_state": 0.99,
                "reset_last_accepted_anchor": 0.913,
            }
        )
    )
    assert selected == "reset_recent_pair"


def test_no_policy_selected_when_both_causal_reset_strategies_fail() -> None:
    selected, _ = select_policy(
        summaries(
            {
                "reset_recent_pair": 0.89,
                "retain_rejected_state": 0.99,
                "reset_last_accepted_anchor": 0.899,
            }
        )
    )
    assert selected is None
