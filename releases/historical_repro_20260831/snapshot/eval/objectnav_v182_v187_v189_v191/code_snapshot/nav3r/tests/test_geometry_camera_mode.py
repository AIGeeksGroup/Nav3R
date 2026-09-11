import pytest

from nav3r.eval.common import resolve_geometry_camera_mode


def test_geometry_camera_mode_preserves_predicted_default() -> None:
    assert (
        resolve_geometry_camera_mode(
            diagnostic_input_pose_geometry=False,
            diagnostic_camera_component=None,
            geometry_camera_policy="predicted",
        )
        == "predicted"
    )


def test_geometry_camera_mode_accepts_explicit_production_policy() -> None:
    assert (
        resolve_geometry_camera_mode(
            diagnostic_input_pose_geometry=False,
            diagnostic_camera_component=None,
            geometry_camera_policy="input_both",
        )
        == "input_both"
    )


def test_geometry_camera_mode_rejects_production_diagnostic_mix() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_geometry_camera_mode(
            diagnostic_input_pose_geometry=False,
            diagnostic_camera_component="supplied_extrinsics",
            geometry_camera_policy="input_both",
        )
