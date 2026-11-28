from copy import deepcopy
from pathlib import Path

import pytest

from scripts.mtu3d_objectnav_worker import validate_v152_training_report


ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "scripts" / "mtu3d_objectnav_worker.py"
DRIVER = ROOT / "scripts" / "run_mtu3d_objectnav_ab.py"
LAUNCHER = ROOT / "scripts" / "run_objectnav_v26_eval_h100.sh"
PILOT = (
    ROOT / "scripts" / "run_objectnav_v153_v152_three_seed_two_scene_parallel_h100.sh"
)


def passing_report() -> dict:
    return {
        "schema": (
            "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152"
        ),
        "fusion_mode": "objectnav_v152",
        "status": "pass",
        "adapter_checkpoint_sha256": "adapter-sha",
        "official_hm3d_train_only": True,
        "official_train_split_only": True,
        "formal_hm3d_validation_touched": False,
        "formal_validation_touched": False,
        "controls_evaluated": True,
        "controls_evaluated_only_after_checkpoint_freeze": True,
        "controls_used_for_checkpoint_selection": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "shared_point_free_task_adapter_used": True,
        "same_shared_task_delta_for_baseline_correct_and_controls": True,
        "point_modified_query_read_by_shared_task_adapter": False,
        "frozen_integrity": {
            "mtu3d_state_unchanged": True,
            "point_ranker_state_unchanged_or_absent": True,
            "trainable_bridge_state_changed": True,
        },
        "overall_gates": {
            "cached_baseline_exact_on_selection": True,
            "frozen_integrity_passed": True,
            "causal_bridge_gate_passed": True,
            "selection_and_external_controls_not_used_for_checkpoint_selection": True,
            "control_protocol_passed": True,
            "external_not_used_for_training_or_checkpoint_selection": True,
        },
        "final_causal_evaluation": {
            "strict_bridge_gate": {
                "correct_above_baseline": True,
                "correct_above_controls": True,
                "ptv3_zero_exact_cached_baseline_every_record": True,
                "passed": True,
            }
        },
        "point_ranker_causal_specificity_gate": {
            "passed": False,
            "remediated_by_v152_train_only_hard_negative_gate": True,
        },
    }


def test_v152_runtime_accepts_only_the_matching_fully_passed_report() -> None:
    acceptance = validate_v152_training_report(
        passing_report(), adapter_sha256="adapter-sha"
    )
    assert acceptance["heldout_causal_gate_passed"] is True
    assert acceptance["formal_hm3d_validation_touched"] is False


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("status",), "fail"),
        (("adapter_checkpoint_sha256",), "wrong"),
        (("formal_hm3d_validation_touched",), True),
        (("controls_used_for_checkpoint_selection",), True),
        (("frozen_integrity", "mtu3d_state_unchanged"), False),
        (("overall_gates", "causal_bridge_gate_passed"), False),
        (("final_causal_evaluation", "strict_bridge_gate", "passed"), False),
    ),
)
def test_v152_runtime_rejects_protocol_or_causal_drift(
    path: tuple[str, ...], value: object
) -> None:
    report = deepcopy(passing_report())
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(RuntimeError):
        validate_v152_training_report(report, adapter_sha256="adapter-sha")


def test_v152_online_plumbing_requires_report_and_preserves_shared_delta() -> None:
    worker = WORKER.read_text(encoding="utf-8")
    driver = DRIVER.read_text(encoding="utf-8")
    launcher = LAUNCHER.read_text(encoding="utf-8")
    assert 'adapter_kind = "candidate_local_v152"' in worker
    assert "MTU3DPTV3AdvantageQueryFusionV152System" in worker
    assert '"candidate_local_v152"' in worker
    assert "v152 loaded adapter architecture/parameter audit drift" in worker
    assert '"v152_runtime_acceptance": v152_runtime_acceptance' in worker
    assert '"--adapter-report", str(args.adapter_report.resolve())' in driver
    assert '"v152_runtime_acceptance": worker.ready.get(' in driver
    assert 'adapter_report="${OBJECTNAV_V26_ADAPTER_REPORT:-}"' in launcher
    assert 'adapter_report_args=(--adapter-report "$adapter_report")' in launcher


def test_v152_two_scene_launcher_is_three_seed_parallel_and_fail_closed() -> None:
    source = PILOT.read_text(encoding="utf-8")
    assert "seeds=(42 123 777)" in source
    assert "gpus=(0 1 2 3 4 5 6 7)" in source
    assert 'and .status == "pass"' in source
    assert "and .overall_gates.causal_bridge_gate_passed == true" in source
    assert "OBJECTNAV_V26_ADAPTER_REPORT" in source
    assert "--expected-adapter-kind candidate_local_v152" in source
    assert "--expected-seed-count 3" in source
    assert 'jq -e \'.status == "pass"\'' in source
    assert "audit_navigation_videos_v30.py" in source
    assert "navigation_outcomes_used_for_selection" in source
