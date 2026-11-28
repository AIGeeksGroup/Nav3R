from pathlib import Path


SCRIPT = Path("scripts/launch_objectnav_v80_oof12_h100.sh")


def test_formal_oof_launcher_excludes_development_fold_and_defers_phase1():
    source = SCRIPT.read_text(encoding="utf-8")
    expected = {
        "42:1",
        "42:2",
        "42:3",
        "42:4",
        "123:1",
        "123:2",
        "123:3",
        "123:4",
        "777:1",
        "777:2",
        "777:3",
        "777:4",
    }
    for combination in expected:
        assert f'"{combination}"' in source
    assert '"42:0"' not in source
    assert '"123:0"' not in source
    assert '"777:0"' not in source
    assert "OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION=1" in source
    assert source.index("OBJECTNAV_V68_FUSION_MODE=objectnav_v77") < source.index(
        "OBJECTNAV_V68_FUSION_MODE=objectnav_v80"
    )


def test_formal_phase2_uses_frozen_fixed_development_hyperparameters():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "OBJECTNAV_V68_STEPS=750" in source
    assert "OBJECTNAV_V68_SELECTION_INTERVAL=50" in source
    assert "OBJECTNAV_V68_BRIDGE_LR=5e-3" in source
    assert "OBJECTNAV_V68_RANKING_WEIGHT=1.0" in source
    assert "OBJECTNAV_V68_POINT_AUX_WEIGHT=0" in source
    assert "OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=0" in source
    assert "OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss" in source
