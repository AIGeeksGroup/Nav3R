from pathlib import Path


def test_phase3ae_reuses_exact_existing_three_long_run_weights() -> None:
    source = Path("scripts/run_phase3ae_input_camera_global_multiseed.sh").read_text(
        encoding="utf-8"
    )
    for seed in (42, 123, 777):
        assert f"phase3_phase3x_ratio_preserved_global_seed{seed}_n500_step50/model.safetensors" in source
    assert "for seed in 42 123 777" in source
    assert "summarize_input_camera_multiseed.py" in source
    assert "verify_single_scene_metrics_refresh.py" in source
    assert "--tolerance 0" in source
    assert "selected_production_camera_policy" in source
    assert '"supplied_extrinsics": "input_extrinsics"' in source
    assert '"supplied_both": "input_both"' in source
    assert "--geometry_camera_policy" in source
    assert "hm3d_nav3r_v1_val.txt" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "--split train" in source
    assert "--max_views 8" in source
    assert "train-long" not in source


def test_phase3ae_single_scene_preflight_uses_only_one_scene_selector() -> None:
    source = Path("scripts/run_phase3ae_input_camera_global_multiseed.sh").read_text(
        encoding="utf-8"
    )
    preflight = source.split("DEFAULT_REFRESH_ROOT=", 1)[1].split("COMMON_ARGS=", 1)[0]
    assert "--scene_ids hm3d-66seV3BWPoX" in preflight
    assert "--scene_list_file" not in preflight
