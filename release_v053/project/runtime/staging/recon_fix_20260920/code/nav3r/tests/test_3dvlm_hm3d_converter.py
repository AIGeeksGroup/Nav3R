import numpy as np
import pytest

from scripts.prepare_3dvlm_hm3d_training_rgbd import (
    camera_baseline,
    opencv_w2c_to_opengl_c2w,
    scene_id_from_archive,
)


def test_scene_id_from_archive_requires_official_name() -> None:
    assert scene_id_from_archive("00255-NGyoyh91xXJ.tar") == (
        "00255-NGyoyh91xXJ",
        "NGyoyh91xXJ",
    )
    with pytest.raises(ValueError):
        scene_id_from_archive("NGyoyh91xXJ.tar")


def test_opencv_w2c_to_opengl_c2w_changes_only_camera_axes() -> None:
    w2c = np.eye(4)
    w2c[:3, 3] = [1.0, 2.0, 3.0]
    result = opencv_w2c_to_opengl_c2w(w2c)
    np.testing.assert_allclose(result[:3, 3], [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(result[:3, :3], np.diag([1.0, -1.0, -1.0]))


def test_camera_baseline_uses_camera_centres() -> None:
    w2c = np.repeat(np.eye(4)[None], 3, axis=0)
    # For identity rotation, c2w translation is the negative w2c translation.
    w2c[1, 0, 3] = -1.0
    w2c[2, 0, 3] = -3.0
    assert camera_baseline(w2c) == pytest.approx(3.0)
