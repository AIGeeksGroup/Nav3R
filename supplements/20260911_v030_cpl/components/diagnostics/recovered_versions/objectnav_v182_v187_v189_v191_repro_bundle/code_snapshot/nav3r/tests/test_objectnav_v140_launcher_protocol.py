from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "launch_objectnav_v140_geometric_shell_seed_h100.sh"


def test_v140_launcher_is_fail_closed_and_train_only() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "candidate_control_binding_v128_label600_20260818.json" in source
    assert "labels_sha256" in source
    assert "coordinate_changed_evidence_candidate_fraction" in source
    assert "shell_changed_evidence_candidate_fraction" in source
    assert "correct - coordinate < 0.01" in source
    assert "correct - semantic >= 0.01" in source
    assert "correct - zero >= 0.03" in source
    assert "formal_hm3d_validation_touched" in source
    assert "--ranker-variant v140_geometric_shell_hierarchical" in source
    assert "--positive-set-objective probability_mass" in source
    assert 'OBJECTNAV_V140_STEPS:-24000' in source
    assert '--steps "$steps"' in source
    assert 'OBJECTNAV_V140_SELECTION_INTERVAL:-4000' in source
    assert 'OBJECTNAV_V140_GRADIENT_ACCUMULATION_ROWS:-8' in source
    assert '--gradient-accumulation-rows "$gradient_accumulation_rows"' in source
    assert "formal386" not in source
    assert "final390" not in source
