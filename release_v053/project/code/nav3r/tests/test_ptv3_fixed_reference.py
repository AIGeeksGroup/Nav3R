import numpy as np

from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
from nav3r.integration.sonata_bridge import select_fixed_reference_camera


def test_selects_reference_with_most_in_range_voxels():
    points = np.stack(
        [np.linspace(-1.0, 1.0, 40), np.zeros(40), np.linspace(-2.0, -4.0, 40)],
        axis=1,
    ).astype(np.float32)
    package = {
        "point_cloud_world": points,
        "point_colors_uint8": np.full((40, 3), 127, dtype=np.uint8),
        "point_confidence": np.linspace(0.5, 1.0, 40, dtype=np.float32),
    }
    bad_pose = np.eye(4, dtype=np.float32)
    bad_pose[:3, 3] = [100.0, 0.0, 0.0]
    good_pose = np.eye(4, dtype=np.float32)
    selection = select_fixed_reference_camera(
        package,
        sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
        camera_poses_c2w_opengl=[bad_pose, good_pose],
        config=PTV3PreprocessConfig(
            grid_size_m=0.01,
            min_points=10,
            confidence_percentile=0.0,
            max_range_m=12.0,
        ),
    )
    assert selection["selected_index"] == 1
    assert selection["trusted_voxels"] >= 10
    assert selection["meets_minimum_trusted_voxels"] is True
    assert selection["candidates"][0]["status"] == "invalid"
    assert selection["candidates"][1]["status"] == "valid"


def test_uses_coarsest_grid_that_clears_safety_floor():
    points = np.stack(
        [np.linspace(0.0, 0.12, 30), np.zeros(30), -np.ones(30)], axis=1
    ).astype(np.float32)
    package = {
        "point_cloud_world": points,
        "point_colors_uint8": np.full((30, 3), 127, dtype=np.uint8),
        "point_confidence": np.ones(30, dtype=np.float32),
    }
    selection = select_fixed_reference_camera(
        package,
        sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
        camera_poses_c2w_opengl=[np.eye(4, dtype=np.float32)],
        config=PTV3PreprocessConfig(
            grid_size_m=0.02,
            min_points=10,
            confidence_percentile=0.0,
        ),
        grid_size_candidates_m=(0.02, 0.01, 0.005),
    )
    assert selection["preprocess_config"]["grid_size_m"] == 0.01
    assert [trial["grid_size_m"] for trial in selection["grid_trials"]] == [
        0.02,
        0.01,
    ]
