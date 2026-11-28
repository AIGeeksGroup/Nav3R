from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.precompute_zplusm_ptv3_hm3d_scene import select_geometry_path_frames


def make_pose(x: float, yaw_quarter_turns: int = 0) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = x
    angle = yaw_quarter_turns * np.pi / 2
    c, s = np.cos(angle), np.sin(angle)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return pose


def test_geometry_path_selects_distinct_local_positions() -> None:
    paths = []
    poses = []
    for position in range(12):
        for view in range(4):
            paths.append(Path(f"{len(paths):04d}.png"))
            poses.append(make_pose(position * 0.25, view))
    selected, metadata = select_geometry_path_frames(paths, np.stack(poses), 8)
    indices = metadata["selected_frame_indices"]
    assert len(selected) == 8
    assert len(set(indices)) == 8
    assert metadata["distinct_position_count"] == 12
    assert np.isclose(metadata["path_length_m"], 1.75)
    assert metadata["maximum_step_m"] <= 0.75
    selected_x = [poses[index][0, 3] for index in indices]
    assert np.allclose(np.diff(selected_x), 0.25)


def test_geometry_path_rejects_large_pose_jumps() -> None:
    paths = [Path(f"{index}.png") for index in range(8)]
    poses = np.stack([make_pose(index * 2.0) for index in range(8)])
    try:
        select_geometry_path_frames(paths, poses, 8)
    except RuntimeError as error:
        assert "local-step gate" in str(error)
    else:
        raise AssertionError("Expected large trajectory jumps to be rejected")
