from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = (
    ROOT / "scripts" / "launch_objectnav_v139_v132_internal_ranker_seed_h100.sh"
)
WAITER = ROOT / "scripts" / "wait_and_launch_objectnav_v139_seed42_h100.sh"
TRAINER = ROOT / "scripts" / "train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"


def test_v139_launcher_is_fail_closed_and_uses_only_train_development_data() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "v128_positive_mass_accum8_v107_seed${seed}" in source
    assert 'report.get("formal_hm3d_validation_touched") is not False' in source
    assert 'report.get("positive_set_objective") != "probability_mass"' in source
    assert 'gate.get("passed") is not True' in source
    assert '"semantic_shuffle": 0.01' in source
    assert '"coordinate_shuffle": 0.01' in source
    assert '"ptv3_backbone_zero": 0.03' in source
    assert "--fusion-mode objectnav_v139" in source
    assert "--shared-task-adapter" in source
    assert "--shared-task-report" in source
    assert "--maximum-decisions-per-scene 96" in source
    assert "--selection-scene-count 29" in source
    assert "--multi-positive-ground-loss listwise" in source


def test_v139_waiter_does_not_select_a_faster_nonseed42_ranker() -> None:
    source = WAITER.read_text(encoding="utf-8")
    assert "v107_seed42" in source
    assert 'bash "$launcher" 42' in source
    assert "seed123" not in source
    assert "seed777" not in source


def test_hierarchical_specificity_gate_is_aggregated_without_missing_key() -> None:
    source = TRAINER.read_text(encoding="utf-8")
    assert "specificity_passed = bool(specificity) and all(" in source
    assert 'specificity["passed"]' not in source


def test_v152_records_weak_source_specificity_and_must_remediate_it() -> None:
    source = TRAINER.read_text(encoding="utf-8")
    assert 'args.fusion_mode == "objectnav_v139" and not specificity_passed' in source
    assert '"required_at_source": args.fusion_mode == "objectnav_v139"' in source
    assert '"remediated_by_v152_train_only_hard_negative_gate"' in source
