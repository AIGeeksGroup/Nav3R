import copy

import pytest

from scripts.audit_objectnav_v44_pilot_causality import (
    audit_candidate_adapter_architecture,
    decision_topology_equal,
    exact_baseline_rollout,
    frozen_stack_manifest,
    max_logit_delta,
)


def test_v108_architecture_audit_reads_embedded_ranker_invariants():
    audit_candidate_adapter_architecture(
        adapter_kind="candidate_local_v108",
        architecture={
            "ranker_frozen": True,
            "ptv3_zero_exact_frozen_mtu3d_baseline": True,
            "ranker_audit": {
                "candidate_local_token_attention": True,
                "global_scene_pool_used": False,
            },
        },
        label="seed 42",
    )
    with pytest.raises(RuntimeError, match="global scene pooling"):
        audit_candidate_adapter_architecture(
            adapter_kind="candidate_local_v108",
            architecture={
                "ranker_frozen": True,
                "ptv3_zero_exact_frozen_mtu3d_baseline": True,
                "ranker_audit": {
                    "candidate_local_token_attention": True,
                    "global_scene_pool_used": True,
                },
            },
            label="seed 42",
        )


def _decision(ground=(1.0, 2.0), decision=(0.25, 0.75)):
    return {
        "step": 12,
        "target_world": [1.0, 0.0, 2.0],
        "is_object_target": True,
        "details": {
            "object_candidate_count": 1,
            "frontier_candidate_count": 1,
            "candidate_locs_mtu3d_xzy": [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
            "candidate_locs_world_xyz": [[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]],
            "ground_logits": [list(ground)],
            "decision_logits": [list(decision)],
            "nav3r_ground_max_abs_delta": 0.0,
            "nav3r_decision_max_abs_delta": 0.0,
        },
    }


def _record():
    return {
        "identity_sha256": "a" * 64,
        "steps": 2,
        "collisions": 0,
        "stop_called": True,
        "success_010m": 1.0,
        "spl_010m": 0.75,
        "success_025m": 1.0,
        "spl_025m": 0.75,
        "final_dtg_m": 0.05,
        "path_length_m": 4.0,
        "mtu3d_stage2_coordinate_frame": "official_world",
        "mtu3d_stage1_checkpoint_sha256": "1" * 64,
        "mtu3d_stage2_checkpoint_sha256": "2" * 64,
        "point_encoder_checkpoint_sha256": "3" * 64,
        "fastsam_checkpoint_sha256": "4" * 64,
        "zplusm_checkpoint_sha256": "5" * 64,
        "mvsplat_checkpoint_sha256": "6" * 64,
        "mvsplat_config_sha256": "7" * 64,
        "shared_task_adapter_checkpoint_sha256": None,
        "decision_trace": [_decision()],
        "action_trace": [
            {"step": 0, "phase": "initial_scan", "action": "TURN_LEFT", "collision": False},
            {"step": 1, "phase": "navigation", "action": "STOP", "collision": False},
        ],
    }


def test_ptv3_zero_exact_baseline_audit_accepts_bounded_cross_gpu_replay_noise():
    baseline = _record()
    replay = copy.deepcopy(baseline)
    replay["decision_trace"][0]["details"]["ground_logits"][0][0] += 3.5e-4
    replay["decision_trace"][0]["details"]["candidate_locs_mtu3d_xzy"][0][0] += 2.0e-6
    exact_baseline_rollout(baseline, replay)


def test_ptv3_zero_exact_baseline_audit_rejects_logit_only_drift():
    baseline = _record()
    changed = copy.deepcopy(baseline)
    changed["decision_trace"][0]["details"]["ground_logits"][0][0] += 6.0e-4
    with pytest.raises(RuntimeError, match="exceeds replay tolerance"):
        exact_baseline_rollout(baseline, changed)


def test_ptv3_zero_exact_baseline_audit_rejects_nonzero_in_process_residual():
    baseline = _record()
    changed = copy.deepcopy(baseline)
    changed["decision_trace"][0]["details"]["nav3r_ground_max_abs_delta"] = 1.0e-8
    with pytest.raises(RuntimeError, match="nonzero in-process"):
        exact_baseline_rollout(baseline, changed)


def test_same_state_point_intervention_delta_and_topology():
    correct = _decision()
    wrong = _decision(ground=(1.5, 1.0), decision=(0.5, 0.5))
    assert decision_topology_equal(correct, wrong)
    assert max_logit_delta(correct, wrong) == pytest.approx(1.0)


def test_frozen_stack_manifest_requires_complete_checkpoint_identity():
    record = _record()
    manifest = frozen_stack_manifest(record)
    assert manifest["mtu3d_stage2_checkpoint_sha256"] == "2" * 64
    changed = copy.deepcopy(record)
    changed["point_encoder_checkpoint_sha256"] = ""
    with pytest.raises(RuntimeError, match="point_encoder_checkpoint_sha256"):
        frozen_stack_manifest(changed)
