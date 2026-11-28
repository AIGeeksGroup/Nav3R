import json
from pathlib import Path


def test_phase3ah_step400_is_fixed_from_existing_depth_global_evidence() -> None:
    report = json.loads(
        Path(
            "reports/phase3_phase3x_ratio_preserved_global_seed42_n500_checkpoint_selection.json"
        ).read_text(encoding="utf-8")
    )
    best = min(
        report["candidates"],
        key=lambda item: item["metrics"]["depth_global_log_scale_error"],
    )

    assert best["name"] == "step400"


def test_phase3ah_probes_seed42_before_spending_on_other_seeds() -> None:
    source = Path(
        "scripts/run_phase3ah_depth_selected_checkpoint_multiseed.sh"
    ).read_text(encoding="utf-8")

    assert "STEP=400" in source
    assert "depth_global_log_scale_error" in source
    assert "select_input_camera_global_checkpoint.py" in source
    assert source.index("seed42_status=$?") < source.index("for seed in 123 777")
    assert "complete_no_candidate seed=42" in source
    assert "--geometry_camera_policy" in source
    assert "summarize_input_camera_multiseed_calibrated.py" in source
    assert "depth_global_selected_step400_new_gpu_evaluation" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "train.py" not in source
