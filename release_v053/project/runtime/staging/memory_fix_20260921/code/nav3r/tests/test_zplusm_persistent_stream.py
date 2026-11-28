from __future__ import annotations

import numpy as np
import torch

from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider
from nav3r.stream_session import StreamSession


class _FakePersistentSession:
    instances = 0

    def __init__(self, model, mode):
        del model
        type(self).instances += 1
        self.mode = mode
        self.predictions = {}
        self.forward_calls = 0

    def forward_stream(self, image, depth_hints=None):
        del depth_hints
        self.forward_calls += 1
        batch = image.shape[0]
        current = torch.full((batch, 1, 1), float(self.forward_calls))
        previous = self.predictions.get("depth")
        self.predictions["depth"] = (
            current if previous is None else torch.cat((previous, current), dim=1)
        )
        return self.predictions

    def get_last_prediction(self):
        return {key: value[:, -1:] for key, value in self.predictions.items()}

    def retain_last_prediction(self):
        self.predictions = self.get_last_prediction()

    def clear(self):
        self.predictions = {}

    def snapshot_state(self):
        return {
            "predictions": dict(self.predictions),
            "forward_calls": self.forward_calls,
        }

    def restore_state(self, snapshot):
        self.predictions = dict(snapshot["predictions"])
        self.forward_calls = int(snapshot["forward_calls"])


def test_provider_reuses_one_stream_session_across_incremental_updates():
    _FakePersistentSession.instances = 0
    provider = ZPlusMGeometryProvider.__new__(ZPlusMGeometryProvider)
    provider.StreamSession = _FakePersistentSession
    provider.model = object()
    provider.stream_mode = "window"
    provider.session = None
    provider.stream_frames_processed = 0
    images = torch.zeros((2, 3, 4, 4))

    first, first_reused = provider._forward_persistent(images)
    second, second_reused = provider._forward_persistent(images[-1:])

    assert _FakePersistentSession.instances == 1
    assert first_reused is False
    assert second_reused is True
    assert provider.stream_frames_processed == 3
    assert first["depth"].item() == 2
    assert second["depth"].item() == 3
    assert provider.session.mode == "window"


def test_stream_session_transaction_restores_container_and_tensor_references():
    session = StreamSession.__new__(StreamSession)
    accepted = torch.tensor([1.0])
    session.predictions = {"depth": accepted}
    session.aggregator_kv_cache_list = [[accepted, None]]
    session.camera_head_kv_cache_list = [[[None, accepted]]]
    snapshot = session.snapshot_state()
    session.predictions = {"depth": torch.tensor([9.0])}
    session.aggregator_kv_cache_list[0][0] = torch.tensor([9.0])
    session.camera_head_kv_cache_list[0][0][1] = torch.tensor([9.0])

    session.restore_state(snapshot)

    assert session.predictions["depth"] is accepted
    assert session.aggregator_kv_cache_list[0][0] is accepted
    assert session.camera_head_kv_cache_list[0][0][1] is accepted


def test_provider_transaction_restores_session_counters_and_predictions():
    provider = ZPlusMGeometryProvider.__new__(ZPlusMGeometryProvider)
    provider.StreamSession = _FakePersistentSession
    provider.model = object()
    provider.stream_mode = "window"
    provider.session = _FakePersistentSession(provider.model, provider.stream_mode)
    provider.session.predictions = {"depth": torch.tensor([1.0])}
    provider.session.forward_calls = 3
    provider.stream_frames_processed = 3
    provider.bootstrap_views = 2
    snapshot = provider.snapshot_stream_state()
    provider.session.predictions = {"depth": torch.tensor([9.0])}
    provider.session.forward_calls = 4
    provider.stream_frames_processed = 4
    provider.bootstrap_views = 1

    provider.restore_stream_state(snapshot)

    assert provider.session.predictions["depth"].item() == 1.0
    assert provider.session.forward_calls == 3
    assert provider.stream_frames_processed == 3
    assert provider.bootstrap_views == 2


def test_habitat_opengl_pose_is_converted_only_in_camera_axes():
    provider = ZPlusMGeometryProvider.__new__(ZPlusMGeometryProvider)
    provider.torch = torch
    provider.device = torch.device("cpu")
    provider.sensor_hfov_deg = 42.0
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = np.asarray([3.0, 2.0, 1.0], dtype=np.float32)

    poses, intrinsics = provider._opencv_poses_and_intrinsics(
        pose[None], image_hw=(392, 518)
    )

    assert torch.equal(poses[0, :3, 3], torch.tensor([3.0, 2.0, 1.0]))
    assert torch.equal(
        poses[0, :3, :3], torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    )
    assert intrinsics.shape == (1, 3, 3)
    assert intrinsics[0, 0, 0] > 0
    assert torch.isclose(intrinsics[0, 0, 2], torch.tensor(258.5))


def test_late_two_view_bootstrap_supplies_current_hint_when_map_is_empty():
    provider = ZPlusMGeometryProvider.__new__(ZPlusMGeometryProvider)
    provider.torch = torch
    provider.device = torch.device("cpu")
    provider.session = object()
    provider.bootstrap_views = 2
    provider.stream_mode = "window"
    provider.stream_frames_processed = 2
    provider._images_to_tensor = lambda images: torch.zeros(
        (len(images), 3, 4, 4), dtype=torch.float32
    )
    provider._map_projection_hint = lambda **kwargs: (
        None,
        0.0,
        "none_empty_accumulated_map",
    )
    provider._bootstrap_hints = lambda images, poses: (
        torch.ones((2, 6, 4, 4), dtype=torch.float32),
        0.5,
        1,
        "mvsplat_known_camera",
    )
    captured = {}

    def forward(images, depth_hints):
        captured["images"] = images
        captured["depth_hints"] = depth_hints
        return {"fake": torch.ones(1)}, True

    provider._forward_persistent = forward
    points = np.zeros((2, 2, 3), dtype=np.float32)
    points[..., 2] = 1.0
    provider.predictions_to_export_dict = lambda **kwargs: {
        "world_points": [points],
        "world_points_from_depth": [points * 2.0],
        "extrinsic": [
            np.concatenate(
                (np.eye(3, dtype=np.float32), np.zeros((3, 1), dtype=np.float32)),
                axis=1,
            )
        ],
        "world_points_conf": [np.ones((2, 2), dtype=np.float32)],
    }
    poses = np.stack([np.eye(4, dtype=np.float32)] * 2)
    poses[1, 0, 3] = 0.25

    result = provider.reconstruct(
        np.zeros((2, 4, 4, 3), dtype=np.uint8),
        sensor_poses_c2w=poses,
        accumulated_points_world=np.empty((0, 3), dtype=np.float32),
        accumulated_confidence=np.empty((0,), dtype=np.float32),
    )

    assert captured["images"].shape[0] == 1
    assert captured["depth_hints"].shape[0] == 1
    assert result["runtime"]["mvsplat_pairs"] == 1
    assert result["runtime"]["hint_source"] == "late_mvsplat_known_camera"
    assert result["runtime"]["late_mvsplat_bootstrap"] is True
    assert result["runtime"]["geometry_output"] == "world_points_from_depth"
    assert np.allclose(result["current_points_camera"][..., 2], 2.0)


def test_habitat_sensor_depth_uses_depth_mask_confidence_hint_layout():
    provider = ZPlusMGeometryProvider.__new__(ZPlusMGeometryProvider)
    provider.torch = torch
    provider.device = torch.device("cpu")
    provider.compose_depth_hint_channels = lambda **values: torch.cat(
        (
            values["depth_hints"],
            values["depth_masks"],
            values["depth_confidence"],
        ),
        dim=2,
    )
    depths = np.full((2, 3, 5), 2.0, dtype=np.float32)
    depths[0, 0, 0] = 0.0

    hints, coverage = provider._sensor_depth_hints(
        depths, image_hw=(4, 6), dtype=torch.float32
    )

    assert hints.shape == (1, 2, 3, 4, 6)
    assert torch.all(hints[:, :, 0] >= 0)
    assert torch.equal(hints[:, :, 1], hints[:, :, 2])
    assert 0.0 < coverage < 1.0
