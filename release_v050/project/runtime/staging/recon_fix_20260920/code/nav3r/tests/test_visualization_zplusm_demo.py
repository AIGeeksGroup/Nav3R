from __future__ import annotations

import torch

from nav3r.visualization.app import _uniformly_limit_image_paths
from nav3r.visualization.utils import compose_depth_hint_channels


def test_zplusm_composes_depth_mask_and_continuous_confidence() -> None:
    depth = torch.full((1, 2, 1, 3, 4), 2.0)
    mask = torch.full((1, 2, 1, 3, 4), 1.0)
    confidence = torch.full((1, 2, 1, 3, 4), 0.35)

    hints = compose_depth_hint_channels(
        depth_hints=depth,
        depth_masks=mask,
        depth_confidence=confidence,
        in_chans=6,
        hint_confidence_mode="mask_confidence",
    )

    assert hints is not None
    assert hints.shape == (1, 2, 3, 3, 4)
    torch.testing.assert_close(hints[:, :, 0:1], depth)
    torch.testing.assert_close(hints[:, :, 1:2], mask)
    torch.testing.assert_close(hints[:, :, 2:3], confidence)


def test_frame_limit_is_uniform_and_keeps_endpoints() -> None:
    paths = [f"{index:02d}.png" for index in range(10)]
    selected = _uniformly_limit_image_paths(paths, max_frames=4)
    assert selected == ["00.png", "03.png", "06.png", "09.png"]
