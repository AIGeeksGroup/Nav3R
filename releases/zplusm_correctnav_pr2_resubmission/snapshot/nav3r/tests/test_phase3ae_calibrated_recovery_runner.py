from pathlib import Path


def test_phase3ae_recovery_is_summary_only_and_reuses_all_metrics() -> None:
    source = Path("scripts/run_phase3ae_calibrated_summary_recovery.sh").read_text(
        encoding="utf-8"
    )

    assert "summarize_input_camera_multiseed_calibrated.py" in source
    assert "phase3ae_input_camera_global_multiseed.json" in source
    assert "phase3ae_input_camera_global_multiseed_calibrated.json" in source
    assert "val_phase3ae_phase1_input_both" in source
    for seed in (42, 123, 777):
        assert f"val_phase3ae_phase3x_seed{seed}_input_both" in source
    assert "nav3r/eval/in_domain.py" not in source
    assert "CUDA_VISIBLE_DEVICES" not in source
    assert "official" not in source.lower()
