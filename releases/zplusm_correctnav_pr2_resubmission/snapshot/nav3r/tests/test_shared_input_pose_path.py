import torch

from nav3r.eval.common import prepare_nav3r_input_poses


def _views() -> list[dict[str, torch.Tensor]]:
    poses = torch.eye(4).reshape(1, 4, 4).repeat(3, 1, 1)
    poses[:, 0, 3] = torch.arange(3, dtype=torch.float32)
    return [{"camera_pose": pose.unsqueeze(0)} for pose in poses]


def test_prepared_input_pose_is_deterministic_and_keeps_anchor() -> None:
    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)
    first = prepare_nav3r_input_poses(
        _views(),
        pose_noise_translation_std=0.02,
        pose_noise_rotation_deg_std=1.0,
        pose_noise_probability=1.0,
        pose_noise_generator=generator_a,
    )
    second = prepare_nav3r_input_poses(
        _views(),
        pose_noise_translation_std=0.02,
        pose_noise_rotation_deg_std=1.0,
        pose_noise_probability=1.0,
        pose_noise_generator=generator_b,
    )
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first[:, 0], _views()[0]["camera_pose"])
    assert not torch.allclose(first[:, 1:], torch.stack([v["camera_pose"] for v in _views()[1:]], dim=1))
