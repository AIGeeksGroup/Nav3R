import ast
from pathlib import Path

from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
    POINT_MEMORY_FUSION_MODES,
)


TRAINER = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
)


def test_v76_uses_direct_point_memory_without_legacy_ranker():
    assert "objectnav_v76" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v77" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v78" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v79" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v80" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v98" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v99" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v100" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v101" in POINT_MEMORY_FUSION_MODES
    assert "objectnav_v44" not in POINT_MEMORY_FUSION_MODES
    assert "instruction_v60" not in POINT_MEMORY_FUSION_MODES


def test_v80_report_declares_gain_only_and_weight_aware_auxiliary_usage():
    source = TRAINER.read_text(encoding="utf-8")
    ast.parse(source)
    assert '"frozen_v77_base_semantic_channel_gain_768_only"' in source
    assert "args.point_aux_weight > 0" in source
    assert "args.semantic_aux_weight > 0" in source
    assert "or args.semantic_aux_weight <= 0" in source
    assert "and args.point_aux_weight > 0" in source
    assert "and args.semantic_aux_weight > 0" in source


def test_point_memory_can_share_the_frozen_v132_objectnav_baseline_safely():
    source = TRAINER.read_text(encoding="utf-8")
    assert '"--shared-task-report"' in source
    assert '"--allow-user-approved-shared-task-ground-shortfall"' in source
    assert '"nav3r-frozen-mtu3d-goal-conditioned-task-adapter/v132"' in source
    assert '"shared_point_free_objectnav_task_alignment_v119"' in source
    assert '"positive_set_objective": "probability_mass"' in source
    assert '"shared_task_selection_acceptance"' in source
    assert '"point_modified_query_read_by_shared_task_adapter": False' in source


def test_internal_point_memory_uses_the_preregistered_shuffle_margin():
    source = TRAINER.read_text(encoding="utf-8")
    assert (
        '"correct_ground_gain_at_least_1pp_over_each_coordinate_semantic_shuffle"'
        in source
    )


def test_v139_requires_a_strict_v107_ranker_and_the_shared_v132_baseline():
    source = TRAINER.read_text(encoding="utf-8")
    assert '"objectnav_v139"' in source
    assert '"v107_max_type_hierarchical"' in source
    assert 'hierarchical_causal_specificity_gate(' in source
    assert (
        '"nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"'
        in source
    )
    assert "v139 refuses a v107 ranker without coordinate/semantic" in source
    assert "v139 requires the frozen shared v132 ObjectNav adapter" in source
    assert '"positive_set_objective"' in source
    assert '"point_ranker_causal_specificity_gate"' in source
    assert (
        '"preregistered_minimum_ground_gain_each_coordinate_semantic_shuffle": 0.01'
        in source
    )


def test_formal_v77_to_v80_defers_external_fold_until_phase2():
    source = TRAINER.read_text(encoding="utf-8")
    assert '"--defer-external-causal-evaluation"' in source
    assert '"phase1_ready"' in source
    assert '"deferred_to_phase2_v80"' in source
    assert 'v80_source_report.get("final_causal_evaluation") is not None' in source
    assert 'v80_source_report.get("external_fold_evaluated") is not False' in source
    assert 'v80_source_report.get("controls_evaluated") is not False' in source
    assert 'v80_source_report.get("teacher_label_sha256") != teacher_label_sha256' in source
    assert 'source_payload.get("teacher_label_sha256") != teacher_label_sha256' in source
    assert "v80 step0 does not exactly reproduce selected v77" in source
    assert '"objectnav_v77", "objectnav_v98", "objectnav_v99"' in source
    assert '"objectnav_v100"' in source
    assert "configure_frozen_v100_gate_training" in source
    assert "load_frozen_v99_scorer" in source
    assert '"v100_frozen_v99_scorer_state_unchanged_or_absent"' in source
    assert '"objectnav_v101"' in source
    assert '"selection_rows_filtered": False' in source
    assert '"external_rows_filtered": False' in source
    assert '"joint_aligned_training_filter"' in source


def test_raw_gate_warmup_trains_bridge_without_opening_public_gate():
    source = TRAINER.read_text(encoding="utf-8")
    assert '"--raw-gate-warmup-steps"' in source
    assert '"raw" if step <= args.raw_gate_warmup_steps else "public"' in source
    assert "gate_mode=training_gate_mode" in source
    assert '"training_gate_mode": training_gate_mode' in source
    assert '"raw_gate_warmup_steps": args.raw_gate_warmup_steps' in source
    assert 'gate_mode="raw"' in source
    assert '"raw_selection_ground_accuracy"' in source
    assert '"raw_selection_joint_accuracy"' in source
