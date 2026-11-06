from __future__ import annotations

import numpy as np

from scripts.mtu3d_objectnav_worker import (
    relative_pose_motion,
    select_zplusm_reconstruction_input,
)


def pose(x: float = 0.0, yaw_degrees: float = 0.0) -> np.ndarray:
    angle = np.radians(yaw_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    value = np.eye(4, dtype=np.float32)
    value[:3, :3] = np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float32,
    )
    value[0, 3] = x
    return value


def sequence():
    images = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
    depths = np.arange(4 * 2 * 2, dtype=np.float32).reshape(4, 2, 2)
    poses = np.stack([pose(float(index), 10.0 * index) for index in range(4)])
    return images, depths, poses


def test_recent_pair_policy_uses_last_two_observations() -> None:
    images, depths, poses = sequence()
    selected = select_zplusm_reconstruction_input(
        images=images,
        depths=depths,
        poses=poses,
        reconstruction_window_views=2,
        rejection_state_policy="reset_recent_pair",
        pending_last_accepted_anchor_rebootstrap=True,
        last_accepted_rgb=images[0],
        last_accepted_depth=depths[0],
        last_accepted_pose=poses[0],
    )
    assert selected[3] == "recent_observation_window"
    assert np.array_equal(selected[0], images[-2:])


def test_transactional_policy_uses_recent_observation_window() -> None:
    images, depths, poses = sequence()
    selected = select_zplusm_reconstruction_input(
        images=images,
        depths=depths,
        poses=poses,
        reconstruction_window_views=2,
        rejection_state_policy="rollback_last_accepted_state",
        pending_last_accepted_anchor_rebootstrap=False,
        last_accepted_rgb=None,
        last_accepted_depth=None,
        last_accepted_pose=None,
    )
    assert selected[3] == "recent_observation_window"
    assert np.array_equal(selected[0], images[-2:])


def test_rotation_reset_policy_uses_recent_observation_window() -> None:
    images, depths, poses = sequence()
    selected = select_zplusm_reconstruction_input(
        images=images,
        depths=depths,
        poses=poses,
        reconstruction_window_views=2,
        rejection_state_policy="reset_before_rotation_after_rejection",
        pending_last_accepted_anchor_rebootstrap=False,
        last_accepted_rgb=None,
        last_accepted_depth=None,
        last_accepted_pose=None,
    )
    assert selected[3] == "recent_observation_window"
    assert np.array_equal(selected[0], images[-2:])


def test_anchor_policy_uses_last_accepted_and_current_only() -> None:
    images, depths, poses = sequence()
    selected = select_zplusm_reconstruction_input(
        images=images,
        depths=depths,
        poses=poses,
        reconstruction_window_views=2,
        rejection_state_policy="reset_last_accepted_anchor",
        pending_last_accepted_anchor_rebootstrap=True,
        last_accepted_rgb=images[0],
        last_accepted_depth=depths[0],
        last_accepted_pose=poses[0],
    )
    assert selected[3] == "last_accepted_anchor_plus_current"
    assert np.array_equal(selected[0][0], images[0])
    assert np.array_equal(selected[0][1], images[-1])


def test_relative_pose_motion_reports_translation_and_rotation() -> None:
    translation_m, rotation_deg = relative_pose_motion(pose(), pose(0.25, 30.0))
    assert np.isclose(translation_m, 0.25, atol=1.0e-6)
    assert np.isclose(rotation_deg, 30.0, atol=1.0e-5)
