from __future__ import annotations

import pytest
import torch

from scripts.mix_safetensors_by_prefix import mix_state_dicts


def test_mix_uses_base_except_selected_and_donor_only_tensors() -> None:
    base = {
        "backbone.weight": torch.tensor([1.0]),
        "camera_head.weight": torch.tensor([2.0]),
        "depth_head.weight": torch.tensor([3.0]),
    }
    donor = {
        "backbone.weight": torch.tensor([10.0]),
        "camera_head.weight": torch.tensor([20.0]),
        "depth_head.weight": torch.tensor([30.0]),
        "aggregator.hint_local_gate.weight": torch.tensor([40.0]),
    }

    mixed, provenance = mix_state_dicts(base, donor, ["camera_head."])

    torch.testing.assert_close(mixed["backbone.weight"], base["backbone.weight"])
    torch.testing.assert_close(mixed["depth_head.weight"], base["depth_head.weight"])
    torch.testing.assert_close(mixed["camera_head.weight"], donor["camera_head.weight"])
    torch.testing.assert_close(
        mixed["aggregator.hint_local_gate.weight"],
        donor["aggregator.hint_local_gate.weight"],
    )
    assert provenance["donor_selected_count"] == 1
    assert provenance["donor_only_count"] == 1


def test_mix_rejects_empty_prefixes_and_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="donor prefix"):
        mix_state_dicts({"x": torch.ones(1)}, {"x": torch.ones(1)}, [])
    with pytest.raises(ValueError, match="Shape mismatch"):
        mix_state_dicts({"x": torch.ones(1)}, {"x": torch.ones(2)}, ["x"])


def test_mix_rejects_base_tensors_missing_from_donor() -> None:
    with pytest.raises(ValueError, match="missing tensors"):
        mix_state_dicts(
            {"backbone.weight": torch.ones(1), "legacy.weight": torch.ones(1)},
            {"backbone.weight": torch.ones(1)},
            ["backbone."],
        )


def test_mix_interpolates_only_selected_floating_tensors() -> None:
    base = {
        "backbone.weight": torch.tensor([1.0]),
        "camera_head.weight": torch.tensor([2.0, 6.0]),
    }
    donor = {
        "backbone.weight": torch.tensor([9.0]),
        "camera_head.weight": torch.tensor([10.0, 2.0]),
    }

    mixed, provenance = mix_state_dicts(
        base, donor, ["camera_head."], donor_alpha=0.25
    )

    torch.testing.assert_close(mixed["backbone.weight"], base["backbone.weight"])
    torch.testing.assert_close(
        mixed["camera_head.weight"], torch.tensor([4.0, 5.0])
    )
    assert provenance["donor_alpha"] == 0.25
    assert provenance["donor_interpolated_count"] == 1


def test_mix_rejects_invalid_alpha_and_nonfloating_interpolation() -> None:
    with pytest.raises(ValueError, match="donor_alpha"):
        mix_state_dicts(
            {"camera_head.weight": torch.ones(1)},
            {"camera_head.weight": torch.ones(1)},
            ["camera_head."],
            donor_alpha=1.1,
        )
    with pytest.raises(ValueError, match="non-floating"):
        mix_state_dicts(
            {"camera_head.counter": torch.tensor([1])},
            {"camera_head.counter": torch.tensor([2])},
            ["camera_head."],
            donor_alpha=0.5,
        )
