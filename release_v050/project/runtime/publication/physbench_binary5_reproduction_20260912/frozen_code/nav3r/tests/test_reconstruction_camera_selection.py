import pytest
import torch

from nav3r.eval.common import select_reconstruction_cameras


def _cameras() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    predicted_w2c = torch.zeros(1, 2, 3, 4)
    predicted_w2c[..., :3, :3] = torch.eye(3)
    predicted_w2c[:, 1, 0, 3] = -2.0
    predicted_k = torch.eye(3).repeat(1, 2, 1, 1) * 2.0
    supplied_c2w = torch.eye(4).repeat(1, 2, 1, 1)
    supplied_c2w[:, :, 0, 3] = 5.0
    supplied_c2w[:, 1, 1, 3] = 3.0
    supplied_k = torch.eye(3).repeat(1, 2, 1, 1) * 4.0
    return predicted_w2c, predicted_k, supplied_c2w, supplied_k


def test_default_geometry_preserves_predicted_camera() -> None:
    predicted_w2c, predicted_k, supplied_c2w, supplied_k = _cameras()
    w2c, intrinsics, c2w = select_reconstruction_cameras(
        predicted_w2c,
        predicted_k,
        supplied_c2w,
        supplied_k,
        use_supplied_pose=False,
    )
    assert torch.equal(w2c, predicted_w2c)
    assert torch.equal(intrinsics, predicted_k)
    assert torch.allclose(c2w[:, 1, 0, 3], torch.tensor([2.0]))


def test_diagnostic_geometry_uses_supplied_camera() -> None:
    predicted_w2c, predicted_k, supplied_c2w, supplied_k = _cameras()
    w2c, intrinsics, c2w = select_reconstruction_cameras(
        predicted_w2c,
        predicted_k,
        supplied_c2w,
        supplied_k,
        use_supplied_pose=True,
    )
    relative_c2w = torch.linalg.inv(supplied_c2w[:, :1]) @ supplied_c2w
    assert torch.allclose(w2c, torch.linalg.inv(relative_c2w)[..., :3, :])
    assert torch.equal(intrinsics, supplied_k)
    assert torch.allclose(c2w, relative_c2w)
    assert torch.allclose(c2w[:, 0], torch.eye(4).unsqueeze(0))
    assert torch.allclose(c2w[:, 1, :3, 3], torch.tensor([[0.0, 3.0, 0.0]]))


def test_camera_components_can_be_isolated() -> None:
    predicted_w2c, predicted_k, supplied_c2w, supplied_k = _cameras()
    pose_w2c, pose_k, pose_c2w = select_reconstruction_cameras(
        predicted_w2c,
        predicted_k,
        supplied_c2w,
        supplied_k,
        use_supplied_pose=True,
        use_supplied_intrinsics=False,
    )
    intr_w2c, intr_k, intr_c2w = select_reconstruction_cameras(
        predicted_w2c,
        predicted_k,
        supplied_c2w,
        supplied_k,
        use_supplied_pose=False,
        use_supplied_intrinsics=True,
    )
    assert torch.equal(pose_k, predicted_k)
    assert torch.equal(intr_k, supplied_k)
    assert not torch.equal(pose_w2c, predicted_w2c)
    assert torch.equal(intr_w2c, predicted_w2c)
    assert not torch.equal(pose_c2w, intr_c2w)


def test_camera_selection_rejects_shape_mismatch() -> None:
    predicted_w2c, predicted_k, supplied_c2w, supplied_k = _cameras()
    with pytest.raises(ValueError, match=r"share \[B,S\]"):
        select_reconstruction_cameras(
            predicted_w2c[:, :1],
            predicted_k[:, :1],
            supplied_c2w,
            supplied_k,
            use_supplied_pose=True,
        )
