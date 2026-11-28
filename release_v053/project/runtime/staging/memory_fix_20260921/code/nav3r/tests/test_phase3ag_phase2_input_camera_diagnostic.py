from pathlib import Path

import pytest

from scripts.summarize_phase2_input_camera_diagnostic import _changes


def test_phase2_diagnostic_attributes_phase3x_change_without_training() -> None:
    source = Path("scripts/run_phase3ag_phase2_input_camera_diagnostic.sh").read_text(
        encoding="utf-8"
    )

    assert "phase2_maskconf_guarded_pose_s100/model.safetensors" in source
    assert "--geometry_camera_policy input_both" in source
    assert "--in_chans 6" in source
    assert "--hint_confidence_mode mask_confidence" in source
    assert "--local_hint_fusion" not in source
    assert "val_phase3ae_phase1_input_both" in source
    assert "val_phase3ae_phase3x_seed42_input_both" in source
    assert "train.py" not in source
    assert "hm3d_nav3r_v1_test.txt" not in source


def test_phase2_change_direction_matches_raw_distance_and_normal_conventions() -> None:
    reference = {
        "raw_acc": 2.0,
        "raw_comp": 4.0,
        "raw_nc": 0.5,
        "metric_acc": 2.0,
        "metric_comp": 4.0,
        "metric_nc": 0.5,
    }
    candidate = {
        "raw_acc": 1.0,
        "raw_comp": 2.0,
        "raw_nc": 0.6,
        "metric_acc": 1.0,
        "metric_comp": 2.0,
        "metric_nc": 0.6,
    }

    changes = _changes(reference, candidate)

    assert changes["raw_acc"] == 0.5
    assert changes["raw_comp"] == 0.5
    assert changes["raw_nc"] == pytest.approx(0.2)
