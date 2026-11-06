from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "launch_objectnav_v152_advantage_query_smoke_h100.sh"
LONG_LAUNCHER = ROOT / "scripts" / "launch_objectnav_v152_advantage_query_seed_h100.sh"


def test_v152_smoke_separates_architecture_from_efficacy() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "--steps 2 --selection-interval 1" in source
    assert "--maximum-decisions-per-scene 4" in source
    assert '[[ "$trainer_rc" -ne 0 && "$trainer_rc" -ne 3 ]]' in source
    assert ".frozen_integrity.nonzero_bridge_gradient_steps_positive == true" in source
    assert (
        ".final_causal_evaluation.strict_bridge_gate."
        "ptv3_zero_exact_cached_baseline_every_record == true"
    ) in source
    assert "efficacy remains the responsibility" in source.lower()


def test_v152_long_launcher_is_train_only_and_fail_closed() -> None:
    source = LONG_LAUNCHER.read_text(encoding="utf-8")
    assert "official_hm3d_train_and_scene_disjoint_heldout_train_only" in source
    assert '"formal_hm3d_validation_touched": False' in source
    assert '"controls_used_for_checkpoint_selection": False' in source
    assert '"controls_opened_only_after_checkpoint_freeze": True' in source
    assert "--steps 1500" in source
    assert "--selection-interval 250" in source
    assert "--maximum-decisions-per-scene 96" in source
    assert "--multi-positive-ground-loss listwise" in source
    assert "--causal-hard-negative-weight 1.0" in source
    assert "--control-abstention-weight 2.0" in source
    assert "--harmful-override-weight 4.0" in source
    assert "--causal-hard-negative-margin 0.05" in source
    assert "--defer-external-causal-evaluation" not in source
    assert "formal HM3D validation" in source
