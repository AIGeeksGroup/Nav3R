from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import (
    V183_FRONTIER_MARGIN_THRESHOLD,
    V183_RULE_SCHEMA,
    apply_v183_active_class_safe_arbitration,
    validate_v183_mechanism_report,
)


def _mechanism_report():
    return {
        "schema": "nav3r-v182-heldout-active-class-risk-analysis/v1",
        "role": "official_hm3d_train_heldout_mechanism_diagnosis",
        "formal_hm3d_val_touched": False,
        "record_count": 1758,
        "scene_count": 29,
        "integrity": {
            "three_conditions_exactly_present": True,
            "active_candidate_predictions_reproduced": True,
            "ptv3_zero_exact_baseline_every_record": True,
            "v183_rule_replays_force_baseline_on_decision_prediction_change": True,
        },
        "mechanism_acceptance": {
            "forced_frontier_abstention_supported": True,
            "ptv3_zero_exact_baseline_every_record": True,
        },
        "predeclared_rule_replays": {
            "abstain_early_object_open_late_frontier_margin_at_least_0.025": {
                "open_rate": 0.6467576791808873,
                "gain_over_baseline": 0.006257110352673493,
                "rescue": 11,
                "harm": 0,
                "scene_cluster_bootstrap": {
                    "ci95_low": 0.002905287623474724,
                    "scene_count": 29,
                },
            }
        },
    }


def _case(*, index: int, choose_object: bool, frontier_margin: float = 0.1):
    # Candidates 0/1 are objects and 2/3 are frontiers.
    batch = {
        "query_pad_masks": torch.tensor([[True, True, True, True]]),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
    }
    baseline_ground = torch.tensor(
        [[2.0, 1.0, 0.5 + frontier_margin, 0.5]], dtype=torch.float32
    )
    baseline_decision = torch.tensor(
        [[-1.0, 1.0] if choose_object else [1.0, -1.0]], dtype=torch.float32
    )
    baseline = {
        "ground_logits": baseline_ground,
        "og3d_logits": baseline_ground,
        "decision_logits": baseline_decision,
    }
    point = {
        "ground_logits": baseline_ground + torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
        "og3d_logits": baseline_ground + torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
        "decision_logits": baseline_decision + 0.2,
        "point_metadata": "preserved",
    }
    return batch, baseline, point, index


def test_v183_first_four_decisions_are_exact_baseline():
    batch, baseline, point, index = _case(index=3, choose_object=True)
    output = apply_v183_active_class_safe_arbitration(
        batch=batch,
        baseline_output=baseline,
        point_output=point,
        decision_index=index,
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert output["nav3r_v183_accept_point_branch"].tolist() == [False]


def test_v183_late_object_accepts_complete_point_branch():
    batch, baseline, point, index = _case(index=4, choose_object=True)
    output = apply_v183_active_class_safe_arbitration(
        batch=batch,
        baseline_output=baseline,
        point_output=point,
        decision_index=index,
    )
    assert torch.equal(output["ground_logits"], point["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert output["nav3r_v183_accept_point_branch"].tolist() == [True]
    assert output["point_metadata"] == "preserved"


def test_v183_late_frontier_uses_predeclared_margin_threshold():
    low = _case(
        index=4,
        choose_object=False,
        frontier_margin=V183_FRONTIER_MARGIN_THRESHOLD - 0.001,
    )
    high = _case(
        index=4,
        choose_object=False,
        frontier_margin=V183_FRONTIER_MARGIN_THRESHOLD + 0.001,
    )
    low_output = apply_v183_active_class_safe_arbitration(
        batch=low[0], baseline_output=low[1], point_output=low[2], decision_index=low[3]
    )
    high_output = apply_v183_active_class_safe_arbitration(
        batch=high[0],
        baseline_output=high[1],
        point_output=high[2],
        decision_index=high[3],
    )
    assert low_output["nav3r_v183_accept_point_branch"].tolist() == [False]
    assert high_output["nav3r_v183_accept_point_branch"].tolist() == [True]


def test_v183_rejects_point_decision_class_change():
    batch, baseline, point, index = _case(index=5, choose_object=True)
    point["decision_logits"] = torch.tensor([[2.0, -2.0]])
    output = apply_v183_active_class_safe_arbitration(
        batch=batch,
        baseline_output=baseline,
        point_output=point,
        decision_index=index,
    )
    assert output["nav3r_v183_point_decision_prediction_changed"].tolist() == [True]
    assert output["nav3r_v183_accept_point_branch"].tolist() == [False]
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v183_metadata_declares_no_teacher_or_coordinates():
    batch, baseline, point, index = _case(index=5, choose_object=True)
    output = apply_v183_active_class_safe_arbitration(
        batch=batch,
        baseline_output=baseline,
        point_output=point,
        decision_index=index,
    )
    assert output["nav3r_v183_rule_schema"] == V183_RULE_SCHEMA
    assert output["nav3r_v183_goal_coordinates_used"] is False
    assert output["nav3r_v183_teacher_labels_used"] is False
    assert output["nav3r_v183_navigation_outcomes_used"] is False


def test_v183_mechanism_report_is_fail_closed():
    accepted = validate_v183_mechanism_report(_mechanism_report())
    assert accepted["mechanism_replay_rescue"] == 11
    assert accepted["mechanism_replay_harm"] == 0
    bad = _mechanism_report()
    bad["predeclared_rule_replays"][
        "abstain_early_object_open_late_frontier_margin_at_least_0.025"
    ]["harm"] = 1
    try:
        validate_v183_mechanism_report(bad)
    except RuntimeError:
        pass
    else:
        raise AssertionError("v183 accepted drifted mechanism evidence")
