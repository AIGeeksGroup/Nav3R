import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from nav3r.integration.ptv3_bridge import (
    PTV3PreprocessConfig,
    collate_ptv3_numpy,
    prepare_ptv3_from_navr1_package,
    prepare_ptv3_point_dict,
)
from nav3r.integration.ptv3_navr1_pipeline import PTV3NavR1Pipeline
from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder
from nav3r.integration.mtu3d_ptv3_bridge import (
    FixedLogitCalibrator,
    GlobalPointSemanticAdapter,
    MTU3DPTV3System,
    SpatialPointResidualAdapter,
    adapter_optimizer_groups,
    add_ptv3_tokens_to_mtu3d_batch,
    append_to_mtu3d_visual_memory,
    configure_frozen_adapter_training,
    habitat_opengl_c2w_to_agent_transform,
    load_original_mtu3d_checkpoint,
    transform_mtu3d_hm3d_locations_to_agent_frame,
    transform_mtu3d_locations_to_agent_frame,
)
from nav3r.integration.sonata_bridge import (
    prepare_sonata_from_navr1_package,
    prepare_sonata_from_sim3_aligned_navr1_package,
)
from nav3r.integration.sim3_alignment import apply_sim3, estimate_sim3


def test_checkpoint_loader_allows_only_the_exact_declared_text_goal_gap(
    tmp_path: Path,
) -> None:
    model = nn.Linear(3, 2)
    checkpoint = tmp_path / "text_goal_only.pt"
    torch.save({"weight": model.weight.detach().clone()}, checkpoint)

    report = load_original_mtu3d_checkpoint(
        model, checkpoint, allowed_missing_keys=("bias",)
    )
    assert report["missing_keys"] == ["bias"]
    assert report["strict_original_coverage"] is False
    assert report["strict_text_goal_coverage"] is True

    with pytest.raises(RuntimeError, match="disallowed_missing"):
        load_original_mtu3d_checkpoint(model, checkpoint)
    with pytest.raises(RuntimeError, match="unused_allowance"):
        load_original_mtu3d_checkpoint(
            model, checkpoint, allowed_missing_keys=("bias", "not_a_parameter")
        )


def test_checkpoint_loader_accepts_complete_pretrain_checkpoint_without_allowance(
    tmp_path: Path,
) -> None:
    model = nn.Linear(3, 2)
    checkpoint = tmp_path / "pretrain_all.pt"
    torch.save(model.state_dict(), checkpoint)

    report = load_original_mtu3d_checkpoint(model, checkpoint)

    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert report["strict_original_coverage"] is True


def _small_config(**overrides):
    values = dict(
        grid_size_m=0.1,
        max_points=128,
        min_points=1,
        min_confidence=1e-5,
        confidence_percentile=0.0,
        max_range_m=20.0,
    )
    values.update(overrides)
    return PTV3PreprocessConfig(**values)


def test_sonata_loader_disables_random_order_shuffle_for_eval(monkeypatch):
    calls = []

    def fake_load(*args, **kwargs):
        calls.append((args, kwargs))
        return nn.Linear(1, 1)

    monkeypatch.setitem(sys.modules, "sonata", SimpleNamespace(load=fake_load))
    PTV3TokenEncoder.from_sonata_pretrained(checkpoint="local-checkpoint")
    assert calls[-1][1]["custom_config"]["shuffle_orders"] is False

    PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint="local-checkpoint", shuffle_orders=True
    )
    assert calls[-1][1]["custom_config"]["shuffle_orders"] is True


def test_restored_sonata_points_use_canonical_morton_order():
    grid = torch.tensor(
        [[2, 0, 0], [0, 1, 0], [0, 0, 2], [0, 0, 1], [9, 9, 9]],
        dtype=torch.int32,
    )
    batch = torch.tensor([0, 0, 0, 0, 1], dtype=torch.long)
    order = PTV3TokenEncoder._stable_spatial_order(grid, batch)
    assert order.tolist() == [1, 3, 0, 2, 4]


def test_frozen_backbone_seed_is_repeatable_without_leaking_rng_state():
    class RandomBackbone(nn.Module):
        def forward(self, point_dict):
            return SimpleNamespace(
                feat=point_dict["feat"] + torch.rand_like(point_dict["feat"]),
                batch=point_dict["batch"],
                coord=point_dict["coord"],
            )

    encoder = PTV3TokenEncoder(
        RandomBackbone(),
        backbone_dim=3,
        hidden_size=4,
        num_tokens=2,
        deterministic_inference_seed=123,
    )
    point_input = {
        "feat": torch.zeros((4, 3)),
        "coord": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "grid_coord": torch.arange(12, dtype=torch.int32).reshape(4, 3),
        "batch": torch.zeros(4, dtype=torch.long),
        "offset": torch.tensor([4]),
    }
    torch.manual_seed(999)
    rng_before = torch.random.get_rng_state().clone()
    first = encoder.encode_frozen_backbone(point_input)
    rng_after = torch.random.get_rng_state().clone()
    second = encoder.encode_frozen_backbone(point_input)
    assert torch.equal(rng_before, rng_after)
    assert torch.equal(
        first["pooled_backbone_features"], second["pooled_backbone_features"]
    )


def test_preprocess_uses_agent_frame_and_six_continuous_features():
    x, y = np.meshgrid(np.arange(4), np.arange(3))
    points = np.stack([x * 0.2, y * 0.2, np.ones_like(x)], axis=-1).astype(np.float32)
    confidence = np.linspace(0.1, 1.0, 12, dtype=np.float32).reshape(3, 4)
    colors = np.zeros((3, 4, 3), dtype=np.uint8)
    colors[..., 0] = 255
    extrinsic = np.eye(4, dtype=np.float32)
    extrinsic[0, 3] = 1.0

    result = prepare_ptv3_point_dict(
        world_points=points,
        confidence=confidence,
        colors=colors,
        extrinsic_w2c=extrinsic,
        config=_small_config(),
    )

    assert result["coord"].shape == (12, 3)
    assert np.isclose(result["coord"][:, 0].min(), 1.0)
    assert result["feat"].shape == (12, 6)
    assert np.allclose(result["feat"][:, 0], 1.0)
    assert np.allclose(result["feat"][:, 1:3], -1.0)
    assert result["feat"][:, 3].min() >= 0.0
    assert result["feat"][:, 3].max() <= 1.0
    assert result["grid_coord"].min() == 0
    assert result["metadata"]["coordinate_frame"] == "current_agent_metric_x_right_y_forward_z_up"
    assert np.allclose(result["coord"][:, 1], 1.0)


def test_voxelization_keeps_highest_confidence_representative():
    points = np.asarray(
        [[0.01, 0.01, 1.0], [0.02, 0.02, 1.0], [0.4, 0.0, 1.0]],
        dtype=np.float32,
    )
    confidence = np.asarray([0.2, 0.9, 0.5], dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.float32)
    result = prepare_ptv3_point_dict(
        world_points=points,
        confidence=confidence,
        colors=colors,
        extrinsic_w2c=np.eye(4, dtype=np.float32),
        config=_small_config(grid_size_m=0.1),
    )
    assert len(result["coord"]) == 2
    assert np.isclose(result["confidence"].max(), 0.9)
    assert not np.any(np.isclose(result["confidence"], 0.2))


def test_collation_creates_official_batch_and_offset_contract():
    first = {
        "coord": np.zeros((2, 3), np.float32),
        "grid_coord": np.zeros((2, 3), np.int32),
        "feat": np.zeros((2, 6), np.float32),
    }
    second = {
        "coord": np.ones((3, 3), np.float32),
        "grid_coord": np.ones((3, 3), np.int32),
        "feat": np.ones((3, 6), np.float32),
    }
    batch = collate_ptv3_numpy([first, second])
    assert batch["offset"].tolist() == [2, 5]
    assert batch["batch"].tolist() == [0, 0, 1, 1, 1]
    assert batch["feat"].shape == (5, 6)


def test_existing_navr1_scene_package_is_reusable_without_reconstruction():
    package = {
        "point_cloud_world": np.asarray(
            [[0.0, 0.0, 1.0], [0.2, 0.0, 1.0]], dtype=np.float32
        ),
        "point_colors_uint8": np.asarray([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
        "point_confidence": np.asarray([0.8, 0.9], dtype=np.float32),
        "poses_c2w": np.eye(4, dtype=np.float32)[None],
    }
    result = prepare_ptv3_from_navr1_package(package, config=_small_config())
    assert result["metadata"]["source_schema"] == "nav3r-navr1-scene/v1"
    assert result["metadata"]["current_view"] == 0
    assert result["coord"].shape == (2, 3)


def test_sonata_contract_has_pretrained_features_and_ego_auxiliaries():
    points = np.asarray(
        [
            [-0.2, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.0, 1.0],
            [-0.2, 0.2, 1.2],
            [0.0, 0.2, 1.2],
            [0.2, 0.2, 1.2],
        ],
        dtype=np.float32,
    )
    package = {
        "point_cloud_world": points,
        "point_colors_uint8": np.full((6, 3), 128, dtype=np.uint8),
        "point_confidence": np.linspace(0.5, 1.0, 6, dtype=np.float32),
        "poses_c2w": np.eye(4, dtype=np.float32)[None],
    }
    result = prepare_sonata_from_navr1_package(
        package, config=_small_config(grid_size_m=0.02)
    )
    assert result["feat"].shape == (6, 9)
    assert result["agent_coord"].shape == (6, 3)
    assert np.isclose(result["coord"][:, 2].min(), 0.0)
    assert np.allclose(np.linalg.norm(result["feat"][:, 6:9], axis=1), 1.0)
    assert result["metadata"]["schema"] == "nav3r-sonata-input/v1"


class _FakePTV3(nn.Module):
    def forward(self, point_dict):
        return SimpleNamespace(feat=point_dict["feat"], batch=point_dict["batch"])


class _MutatingFakePTV3(nn.Module):
    def forward(self, point_dict):
        point_dict["feat"].add_(100.0)
        point_dict["temporary_backbone_field"] = torch.ones(1)
        return SimpleNamespace(feat=point_dict["feat"], batch=point_dict["batch"])


def test_ptv3_backbone_cannot_mutate_cached_scene_input():
    encoder = PTV3TokenEncoder(
        _MutatingFakePTV3(), backbone_dim=6, hidden_size=8, num_tokens=2
    )
    point_input = {
        "feat": torch.zeros(2, 6),
        "batch": torch.zeros(2, dtype=torch.long),
        "agent_coord": torch.zeros(2, 3),
    }
    original_feat = point_input["feat"].clone()

    encoder(point_input)

    assert torch.equal(point_input["feat"], original_feat)
    assert "temporary_backbone_field" not in point_input


class _FakeNavR1Policy(nn.Module):
    def forward(self, **kwargs):
        tokens = kwargs["point_tokens"]
        mask = kwargs["point_token_mask"]
        assert tokens.shape == (2, 4, 8)
        assert mask.tolist() == [[True, True, True, False], [True, True, False, False]]
        return {
            "action_logits": tokens.mean(dim=(1, 2)).unsqueeze(-1).repeat(1, 4),
            "value": tokens.mean(dim=(1, 2)).unsqueeze(-1),
            "reasoning_logits": tokens[:, :1, :],
        }


def test_ptv3_tokens_reach_both_navr1_action_and_reasoning_outputs():
    point_encoder = PTV3TokenEncoder(
        _FakePTV3(), backbone_dim=6, hidden_size=8, num_tokens=4
    )
    pipeline = PTV3NavR1Pipeline(point_encoder, _FakeNavR1Policy())
    point_input = {
        "coord": torch.zeros(5, 3),
        "grid_coord": torch.zeros(5, 3, dtype=torch.int32),
        "feat": torch.arange(30, dtype=torch.float32).reshape(5, 6),
        "batch": torch.tensor([0, 0, 0, 1, 1]),
        "offset": torch.tensor([3, 5]),
        "confidence": torch.linspace(0.1, 0.9, 5),
        "agent_coord": torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10.0,
    }
    output = pipeline(
        ptv3_input=point_input,
        images=torch.zeros(2, 1, 3, 8, 8),
        input_ids=torch.ones(2, 3, dtype=torch.long),
        attention_mask=torch.ones(2, 3, dtype=torch.long),
        image_mask=torch.ones(2, 1, dtype=torch.bool),
        return_reasoning=True,
    )
    assert output["action_logits"].shape == (2, 4)
    assert output["reasoning_logits"].shape == (2, 1, 8)
    assert output["point_token_mask"].sum().item() == 5
    assert output["point_token_locs"].shape == (2, 4, 3)
    assert output["encoded_point_count"].tolist() == [3, 2]
    assert np.isclose(float(output["fusion_scale"].detach()), 0.01, atol=1e-6)


def test_candidate_local_stream_retains_more_spatial_tokens_than_mtu3d_memory():
    encoder = PTV3TokenEncoder(
        _FakePTV3(),
        backbone_dim=6,
        hidden_size=8,
        num_tokens=4,
        spatial_residual_num_tokens=8,
    )
    point_input = {
        "feat": torch.arange(120, dtype=torch.float32).reshape(20, 6),
        "batch": torch.zeros(20, dtype=torch.long),
        "confidence": torch.linspace(0.1, 0.9, 20),
        "agent_coord": torch.arange(60, dtype=torch.float32).reshape(20, 3) / 10.0,
    }
    output = encoder(point_input)
    assert output["point_tokens"].shape == (1, 4, 8)
    assert output["spatial_point_tokens"].shape == (1, 8, 8)
    assert output["spatial_point_token_mask"].all()
    assert output["spatial_point_token_locs"].shape == (1, 8, 3)
    assert output["spatial_point_token_locs"][:, :, 0].unique().numel() == 8


def test_auxiliary_values_follow_ptv3_pooling_hierarchy():
    original = SimpleNamespace()
    encoded = SimpleNamespace(
        feat=torch.zeros(2, 4),
        pooling_inverse=torch.tensor([0, 0, 1, 1]),
        pooling_parent=original,
    )
    values = torch.tensor([1.0, 3.0, 6.0, 10.0])
    pooled = PTV3TokenEncoder._map_values_to_encoded(encoded, values)
    assert pooled.shape == (2, 1)
    assert torch.allclose(pooled[:, 0], torch.tensor([2.0, 8.0]))


def test_sonata_addict_point_does_not_auto_create_missing_hierarchy_fields():
    class AutoCreatingPoint(dict):
        def __getattr__(self, key):
            value = AutoCreatingPoint()
            self[key] = value
            return value

    root = AutoCreatingPoint()
    middle = AutoCreatingPoint(
        pooling_inverse=torch.tensor([0, 0, 1, 1]),
        pooling_parent=root,
    )
    encoded = AutoCreatingPoint(
        feat=torch.zeros(2, 4),
        pooling_inverse=torch.tensor([0, 1]),
        pooling_parent=middle,
    )
    values = torch.tensor([1.0, 3.0, 6.0, 10.0])
    pooled = PTV3TokenEncoder._map_values_to_encoded(encoded, values)
    assert torch.allclose(pooled[:, 0], torch.tensor([2.0, 8.0]))
    assert "pooling_inverse" not in root
    assert "pooling_parent" not in root


def test_sonata_official_multiscale_restoration_returns_input_resolution():
    root = {
        "feat": torch.ones(4, 2),
        "batch": torch.zeros(4, dtype=torch.long),
    }
    middle = {
        "feat": torch.full((2, 3), 2.0),
        "batch": torch.zeros(2, dtype=torch.long),
        "pooling_inverse": torch.tensor([0, 0, 1, 1]),
        "pooling_parent": root,
    }
    encoded = {
        "feat": torch.full((1, 5), 3.0),
        "batch": torch.zeros(1, dtype=torch.long),
        "pooling_inverse": torch.tensor([0, 0]),
        "pooling_parent": middle,
    }
    restored, batch, levels = PTV3TokenEncoder._restore_sonata_hierarchy(
        encoded, merge_levels=2
    )
    assert restored.shape == (4, 10)
    assert torch.equal(batch, root["batch"])
    assert levels == 2
    assert torch.allclose(restored[:, :2], root["feat"])


def test_mtu3d_batch_contract_uses_768d_tokens_and_agent_locations():
    batch = {}
    point_output = {
        "point_tokens": torch.zeros(2, 4, 768),
        "point_token_mask": torch.tensor(
            [[True, True, False, False], [True, True, True, False]]
        ),
        "point_token_locs": torch.randn(2, 4, 3),
    }
    add_ptv3_tokens_to_mtu3d_batch(batch, point_output)
    assert batch["ptv3_tokens"].shape == (2, 4, 768)
    assert batch["ptv3_token_mask"].sum().item() == 5
    assert batch["ptv3_token_locs"].shape == (2, 4, 3)


def test_mtu3d_visual_memory_appends_valid_point_tokens_and_positions():
    coord_encoder = nn.Linear(3, 768, bias=False)
    box_encoder = nn.Linear(3, 768, bias=False)
    visual_feat = torch.randn(2, 3, 768)
    visual_mask = torch.tensor([[False, False, True], [False, False, False]])
    visual_pos = torch.randn(2, 3, 768)
    point_feat = torch.randn(2, 4, 768)
    point_valid = torch.tensor(
        [[True, True, False, False], [True, True, True, False]]
    )
    point_locs = torch.randn(2, 4, 3)
    feat, mask, pos = append_to_mtu3d_visual_memory(
        visual_feat,
        visual_mask,
        visual_pos,
        point_feat=point_feat,
        point_valid=point_valid,
        point_locs=point_locs,
        coord_encoder=coord_encoder,
        box_encoder=box_encoder,
    )
    assert feat.shape == (2, 7, 768)
    assert pos.shape == (2, 7, 768)
    assert torch.equal(mask[:, :3], visual_mask)
    assert torch.equal(mask[:, 3:], point_valid.logical_not())


def test_mtu3d_locations_are_aligned_to_the_same_agent_frame_as_ptv3():
    batch = {
        "query_locs": torch.tensor([[[1.0, 2.0, 3.0, 0.4, 0.5, 0.6]]]),
        "seg_center": torch.tensor([[[2.0, 2.0, 3.0, 1.0, 1.0, 1.0]]]),
    }
    world_to_agent = torch.eye(4)
    world_to_agent[:3, 3] = torch.tensor([-1.0, -2.0, -3.0])
    transform_mtu3d_locations_to_agent_frame(batch, world_to_agent)
    assert torch.allclose(batch["query_locs"][0, 0, :3], torch.zeros(3))
    assert torch.allclose(batch["seg_center"][0, 0, :3], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(
        batch["query_locs"][0, 0, 3:], torch.tensor([0.4, 0.5, 0.6])
    )


def test_habitat_camera_pose_maps_world_to_right_forward_up_agent_axes():
    pose_c2w = torch.eye(4)
    pose_c2w[:3, 3] = torch.tensor([10.0, 1.0, -4.0])
    world_to_agent = habitat_opengl_c2w_to_agent_transform(pose_c2w)
    point_world = torch.tensor([[[11.0, 3.0, -7.0, 0.5, 0.6, 0.7]]])
    batch = {"query_locs": point_world}
    transform_mtu3d_locations_to_agent_frame(batch, world_to_agent)
    assert torch.allclose(
        batch["query_locs"][0, 0, :3], torch.tensor([1.0, 3.0, 2.0])
    )
    assert torch.allclose(
        batch["query_locs"][0, 0, 3:], torch.tensor([0.5, 0.6, 0.7])
    )


def test_mtu3d_hm3d_xzy_order_is_recovered_before_camera_alignment():
    # MTU3D [x,z,y]=[1,-3,2] represents Habitat world [x,y,z]=[1,2,-3].
    batch = {"query_locs": torch.tensor([[[1.0, -3.0, 2.0, 0.5, 0.6, 0.7]]])}
    transform_mtu3d_hm3d_locations_to_agent_frame(batch, torch.eye(4))
    assert torch.allclose(
        batch["query_locs"][0, 0, :3], torch.tensor([1.0, 3.0, 2.0])
    )


class _FakeMTU3D(nn.Module):
    def forward(self, data_dict):
        if "ptv3_tokens" not in data_dict:
            return {
                "decision_logits": torch.zeros(2, 2),
                "ground_logits": torch.zeros(2, 4),
            }
        assert data_dict["ptv3_tokens"].shape == (2, 4, 768)
        return {
            "decision_logits": data_dict["ptv3_tokens"].mean(dim=1)[:, :2],
            "ground_logits": data_dict["ptv3_tokens"].mean(dim=-1),
        }


def test_ptv3_tokens_reach_mtu3d_grounding_and_decision_heads():
    point_encoder = PTV3TokenEncoder(
        _FakePTV3(), backbone_dim=6, hidden_size=768, num_tokens=4
    )
    system = MTU3DPTV3System(point_encoder, _FakeMTU3D())
    point_input = {
        "coord": torch.zeros(5, 3),
        "grid_coord": torch.zeros(5, 3, dtype=torch.int32),
        "feat": torch.arange(30, dtype=torch.float32).reshape(5, 6),
        "batch": torch.tensor([0, 0, 0, 1, 1]),
        "offset": torch.tensor([3, 5]),
        "confidence": torch.linspace(0.1, 0.9, 5),
        "agent_coord": torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10.0,
    }
    output = system({}, point_input)
    with torch.no_grad():
        point_cache = system.point_encoder.encode_frozen_backbone(point_input)
    baseline_output = system.navigation_model({})
    cached_output = system.forward_from_point_cache(
        {}, point_cache, baseline_output=baseline_output
    )
    assert output["decision_logits"].shape == (2, 2)
    assert output["ground_logits"].shape == (2, 4)
    assert output["ptv3_raw_decision_logits"].shape == (2, 2)
    assert output["ptv3_raw_ground_logits"].shape == (2, 4)
    assert output["ptv3_token_locs"].shape == (2, 4, 3)
    assert np.isclose(
        float(output["ptv3_fusion_scale"].detach()), 0.01, atol=1e-6
    )
    assert output["ptv3_gate_mode"] == "baseline_fused_logit_interpolation"
    assert output["ground_logits"].abs().max() < 0.1
    assert output["ptv3_raw_ground_logits"].abs().max() > output[
        "ground_logits"
    ].abs().max()
    assert torch.allclose(
        cached_output["decision_logits"], output["decision_logits"]
    )
    assert torch.allclose(cached_output["ground_logits"], output["ground_logits"])
    assert torch.allclose(cached_output["ptv3_tokens"], output["ptv3_tokens"])


def test_ground_only_point_fusion_preserves_frozen_decision_logits_exactly():
    point_encoder = PTV3TokenEncoder(
        _FakePTV3(), backbone_dim=6, hidden_size=768, num_tokens=4
    )
    system = MTU3DPTV3System(
        point_encoder,
        _FakeMTU3D(),
        point_decision_residual_enabled=False,
    )
    point_input = {
        "coord": torch.zeros(5, 3),
        "grid_coord": torch.zeros(5, 3, dtype=torch.int32),
        "feat": torch.arange(30, dtype=torch.float32).reshape(5, 6),
        "batch": torch.tensor([0, 0, 0, 1, 1]),
        "offset": torch.tensor([3, 5]),
        "confidence": torch.linspace(0.1, 0.9, 5),
        "agent_coord": torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10.0,
    }
    baseline = system.navigation_model({})
    output = system({}, point_input, baseline_output=baseline)
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.equal(
        output["ptv3_raw_decision_logits"], baseline["decision_logits"]
    )
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert output["ptv3_point_decision_residual_enabled"] is False


def test_candidate_local_residual_only_does_not_change_mtu3d_memory():
    class ResidualOnlyMTU3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.point_memory_seen = []

        def forward(self, data_dict):
            self.point_memory_seen.append("ptv3_tokens" in data_dict)
            batch, candidates = data_dict["query_locs"].shape[:2]
            return {
                "decision_logits": torch.zeros(batch, 2),
                "ground_logits": torch.zeros(batch, candidates),
                "mtu3d_query_features": torch.ones(batch, candidates, 768),
            }

    navigation = ResidualOnlyMTU3D()
    system = MTU3DPTV3System(
        PTV3TokenEncoder(
            _FakePTV3(),
            backbone_dim=6,
            hidden_size=768,
            num_tokens=4,
            spatial_residual_num_tokens=8,
        ),
        navigation,
        enable_spatial_residual=True,
        append_point_tokens=False,
    )
    point_input = {
        "coord": torch.zeros(5, 3),
        "grid_coord": torch.zeros(5, 3, dtype=torch.int32),
        "feat": torch.arange(30, dtype=torch.float32).reshape(5, 6),
        "batch": torch.zeros(5, dtype=torch.long),
        "offset": torch.tensor([5]),
        "confidence": torch.linspace(0.1, 0.9, 5),
        "agent_coord": torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10.0,
    }
    batch = {
        "query_locs": torch.zeros(1, 3, 6),
        "query_pad_masks": torch.ones(1, 3, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False]]),
    }
    output = system(batch, point_input)
    assert navigation.point_memory_seen == [False]
    assert output["ptv3_point_memory_append_enabled"] is False
    assert torch.equal(output["ground_logits"], torch.zeros_like(output["ground_logits"]))
    assert torch.equal(
        output["decision_logits"], torch.zeros_like(output["decision_logits"])
    )


def test_global_semantic_decision_can_be_disabled_independently():
    class ResidualOnlyMTU3D(nn.Module):
        def forward(self, data_dict):
            batch, candidates = data_dict["query_locs"].shape[:2]
            return {
                "decision_logits": torch.zeros(batch, 2),
                "ground_logits": torch.zeros(batch, candidates),
                "mtu3d_query_features": torch.ones(batch, candidates, 768),
            }

    system = MTU3DPTV3System(
        PTV3TokenEncoder(
            _FakePTV3(),
            backbone_dim=6,
            hidden_size=768,
            num_tokens=4,
            spatial_residual_num_tokens=8,
        ),
        ResidualOnlyMTU3D(),
        enable_spatial_residual=True,
        enable_global_semantic_residual=True,
        append_point_tokens=False,
        global_semantic_decision_residual_enabled=False,
        local_spatial_decision_only=True,
    )
    with torch.no_grad():
        system.global_semantic_residual.decision_head[-1].weight.fill_(0.1)
    point_input = {
        "coord": torch.zeros(5, 3),
        "grid_coord": torch.zeros(5, 3, dtype=torch.int32),
        "feat": torch.arange(30, dtype=torch.float32).reshape(5, 6),
        "batch": torch.zeros(5, dtype=torch.long),
        "offset": torch.tensor([5]),
        "confidence": torch.linspace(0.1, 0.9, 5),
        "agent_coord": torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10.0,
    }
    batch = {
        "query_locs": torch.zeros(1, 3, 6),
        "query_pad_masks": torch.ones(1, 3, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False]]),
    }
    output = system(batch, point_input)
    assert output["ptv3_semantic_decision_residual"].abs().sum().item() > 0.0
    assert torch.equal(
        output["decision_logits"], torch.zeros_like(output["decision_logits"])
    )
    assert output["ptv3_point_decision_residual_enabled"] is True
    assert output["ptv3_global_semantic_decision_residual_enabled"] is False


def test_spatial_adapter_uses_explicit_aligned_locations_without_mutating_mtu3d():
    class RecordingMTU3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_query_locs = None

        def forward(self, data_dict):
            self.seen_query_locs = data_dict["query_locs"].detach().clone()
            batch, candidates = data_dict["query_locs"].shape[:2]
            return {
                "decision_logits": torch.zeros(batch, 2),
                "ground_logits": torch.zeros(batch, candidates),
                "mtu3d_query_features": torch.ones(batch, candidates, 768),
            }

    navigation = RecordingMTU3D()
    system = MTU3DPTV3System(
        PTV3TokenEncoder(
            _FakePTV3(),
            backbone_dim=6,
            hidden_size=768,
            num_tokens=4,
            spatial_residual_num_tokens=8,
        ),
        navigation,
        enable_spatial_residual=True,
        append_point_tokens=False,
        require_aligned_spatial_query_locs=True,
    )
    with torch.no_grad():
        system.spatial_residual.ground_head[-1].weight.fill_(0.1)
    point_input = {
        "coord": torch.zeros(5, 3),
        "grid_coord": torch.zeros(5, 3, dtype=torch.int32),
        "feat": torch.arange(30, dtype=torch.float32).reshape(5, 6),
        "batch": torch.zeros(5, dtype=torch.long),
        "offset": torch.tensor([5]),
        "confidence": torch.linspace(0.1, 0.9, 5),
        "agent_coord": torch.zeros(5, 3),
    }
    official_query_locs = torch.tensor(
        [[[100.0, 200.0, 300.0, 1.0, 1.0, 1.0]]]
    )
    batch = {
        "query_locs": official_query_locs.clone(),
        "ptv3_query_locs": torch.zeros(1, 1, 6),
        "query_pad_masks": torch.ones(1, 1, dtype=torch.bool),
        "real_obj_pad_masks": torch.ones(1, 1, dtype=torch.bool),
    }
    output = system(batch, point_input)
    assert torch.equal(navigation.seen_query_locs, official_query_locs)
    assert output["ptv3_spatial_ground_residual"].abs().sum().item() > 0.0
    assert (
        output["ptv3_spatial_query_locs_source"]
        == "explicit_aligned_ptv3_query_locs"
    )

    missing_aligned = dict(batch)
    missing_aligned.pop("ptv3_query_locs")
    with pytest.raises(KeyError, match="ptv3_query_locs"):
        system(missing_aligned, point_input)


def test_point_memory_append_cannot_be_disabled_without_spatial_residual():
    with pytest.raises(ValueError, match="requires the spatial residual"):
        MTU3DPTV3System(
            PTV3TokenEncoder(
                _FakePTV3(), backbone_dim=6, hidden_size=768, num_tokens=4
            ),
            _FakeMTU3D(),
            append_point_tokens=False,
        )


def test_spatial_point_residual_starts_as_exact_zero_and_uses_token_locations():
    torch.manual_seed(7)
    adapter = SpatialPointResidualAdapter(hidden_size=8, bottleneck_size=4)
    inputs = {
        "point_tokens": torch.randn(1, 3, 8),
        "point_token_mask": torch.ones(1, 3, dtype=torch.bool),
        "point_token_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]
        ),
        "query_locs": torch.tensor(
            [[[0.1, 0.0, 0.0], [3.9, 0.0, 0.0]]]
        ),
        "query_valid": torch.ones(1, 2, dtype=torch.bool),
        "real_object_mask": torch.tensor([[True, False]]),
        "query_features": torch.randn(1, 2, 8),
        "baseline_ground_logits": torch.tensor([[0.3, -0.2]]),
        "baseline_decision_logits": torch.tensor([[0.1, 0.4]]),
    }
    initial_ground, initial_decision = adapter(**inputs)
    assert torch.equal(initial_ground, torch.zeros_like(initial_ground))
    assert torch.equal(initial_decision, torch.zeros_like(initial_decision))

    with torch.no_grad():
        adapter.ground_head[-1].weight.fill_(0.1)
        adapter.decision_head[-1].weight.fill_(0.1)
    located_ground, located_decision = adapter(**inputs)
    shuffled = dict(inputs)
    shuffled["point_token_locs"] = inputs["point_token_locs"].flip(1)
    shuffled_ground, shuffled_decision = adapter(**shuffled)
    assert not torch.allclose(located_ground, shuffled_ground)
    assert not torch.allclose(located_decision, shuffled_decision)

    adapter.zero_grad(set_to_none=True)
    with torch.no_grad():
        adapter.semantic_attention_scale.fill_(1.0)
    semantic_ground, semantic_decision = adapter(**inputs)
    (semantic_ground.sum() + semantic_decision.sum()).backward()
    assert adapter.semantic_attention_scale.grad is not None
    assert torch.isfinite(adapter.semantic_attention_scale.grad)
    assert adapter.semantic_attention_scale.grad.abs().item() > 0.0

    no_point = dict(inputs)
    no_point["point_tokens"] = torch.zeros_like(inputs["point_tokens"])
    no_point["point_token_mask"] = torch.zeros_like(inputs["point_token_mask"])
    no_point["point_token_locs"] = torch.zeros_like(inputs["point_token_locs"])
    no_point_ground, no_point_decision = adapter(**no_point)
    assert torch.equal(no_point_ground, torch.zeros_like(no_point_ground))
    assert torch.equal(no_point_decision, torch.zeros_like(no_point_decision))


def test_spatial_residual_sanitizes_padding_and_has_finite_zero_distance_gradients():
    torch.manual_seed(23)
    adapter = SpatialPointResidualAdapter(
        hidden_size=8, bottleneck_size=4, local_decision_only=True
    )
    with torch.no_grad():
        adapter.ground_head[-1].weight.fill_(0.1)
        adapter.decision_head[-1].weight.fill_(0.1)
    point_tokens = torch.randn(1, 3, 8, requires_grad=True)
    point_locs = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [float("nan")] * 3]],
        requires_grad=True,
    )
    ground, decision = adapter(
        point_tokens=point_tokens,
        point_token_mask=torch.tensor([[True, True, False]]),
        point_token_locs=point_locs,
        query_locs=torch.tensor(
            [[[0.0, 0.0, 0.0], [float("nan")] * 3]]
        ),
        query_valid=torch.tensor([[True, False]]),
        real_object_mask=torch.tensor([[True, False]]),
        query_features=torch.cat(
            (torch.randn(1, 1, 8), torch.full((1, 1, 8), float("nan"))),
            dim=1,
        ),
        baseline_ground_logits=torch.zeros(1, 2),
        baseline_decision_logits=torch.zeros(1, 2),
    )
    assert torch.isfinite(ground).all()
    assert torch.isfinite(decision).all()
    (ground.sum() + decision.sum()).backward()
    assert point_tokens.grad is not None and torch.isfinite(point_tokens.grad).all()
    assert point_locs.grad is not None and torch.isfinite(point_locs.grad).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in adapter.parameters()
    )


def test_global_point_semantic_adapter_is_zero_initialized_and_uses_tokens():
    torch.manual_seed(19)
    adapter = GlobalPointSemanticAdapter(
        hidden_size=8, bottleneck_size=4, initial_fusion_scale=0.35
    )
    inputs = {
        "point_tokens": torch.randn(1, 5, 8),
        "point_token_mask": torch.ones(1, 5, dtype=torch.bool),
        "query_features": torch.randn(1, 4, 8),
        "query_valid": torch.ones(1, 4, dtype=torch.bool),
        "real_object_mask": torch.tensor([[True, True, False, False]]),
        "baseline_ground_logits": torch.randn(1, 4),
        "baseline_decision_logits": torch.randn(1, 2),
    }
    initial_ground, initial_decision = adapter(**inputs)
    assert torch.equal(initial_ground, torch.zeros_like(initial_ground))
    assert torch.equal(initial_decision, torch.zeros_like(initial_decision))
    with torch.no_grad():
        adapter.ground_head[-1].weight.fill_(0.1)
        adapter.decision_head[-1].weight.fill_(0.1)
    point_ground, point_decision = adapter(**inputs)
    no_point = dict(inputs)
    no_point["point_token_mask"] = torch.zeros_like(inputs["point_token_mask"])
    empty_ground, empty_decision = adapter(**no_point)
    assert point_ground.abs().sum().item() > 0.0
    assert point_decision.abs().sum().item() > 0.0
    assert torch.equal(empty_ground, torch.zeros_like(empty_ground))
    assert torch.equal(empty_decision, torch.zeros_like(empty_decision))


def test_fixed_logit_calibrator_preserves_argmax_and_has_identity_default():
    calibrator = FixedLogitCalibrator()
    ground = torch.tensor([[1.2, -0.4, 0.8]])
    decision = torch.tensor([[-0.2, 0.5]])
    assert torch.equal(calibrator.ground(ground), ground)
    assert torch.equal(calibrator.decision(decision), decision)

    calibrator.configure(
        enabled=True,
        ground_temperature=2.0,
        ground_bias=-0.3,
        decision_temperature=1.5,
    )
    calibrated_ground = calibrator.ground(ground)
    calibrated_decision = calibrator.decision(decision)
    assert torch.allclose(calibrated_ground, (ground - 0.3) / 2.0)
    assert torch.allclose(calibrated_decision, decision / 1.5)
    assert torch.equal(calibrated_ground.argmax(-1), ground.argmax(-1))
    assert torch.equal(calibrated_decision.argmax(-1), decision.argmax(-1))
    assert calibrator.report()["argmax_preserving"] is True


def test_fixed_logit_calibrator_rejects_nonpositive_temperature():
    calibrator = FixedLogitCalibrator()
    with pytest.raises(ValueError, match="temperatures must be positive"):
        calibrator.configure(enabled=True, ground_temperature=0.0)


def test_spatial_point_residual_decays_to_baseline_without_local_coverage():
    torch.manual_seed(11)
    adapter = SpatialPointResidualAdapter(hidden_size=8, bottleneck_size=4)
    with torch.no_grad():
        adapter.ground_head[-1].weight.fill_(0.1)
    common = {
        "point_tokens": torch.randn(1, 1, 8),
        "point_token_mask": torch.ones(1, 1, dtype=torch.bool),
        "point_token_locs": torch.zeros(1, 1, 3),
        "query_valid": torch.ones(1, 1, dtype=torch.bool),
        "real_object_mask": torch.ones(1, 1, dtype=torch.bool),
        "query_features": torch.randn(1, 1, 8),
        "baseline_ground_logits": torch.zeros(1, 1),
        "baseline_decision_logits": torch.zeros(1, 2),
    }
    near, _ = adapter(
        **common, query_locs=torch.tensor([[[0.1, 0.0, 0.0]]])
    )
    far, _ = adapter(
        **common, query_locs=torch.tensor([[[10.0, 0.0, 0.0]]])
    )
    assert near.abs().item() > 0.0
    assert far.abs().item() < near.abs().item() * 1.0e-6


def test_strict_local_decision_residual_is_zero_without_candidate_coverage():
    torch.manual_seed(13)
    adapter = SpatialPointResidualAdapter(
        hidden_size=8, bottleneck_size=4, local_decision_only=True
    )
    with torch.no_grad():
        adapter.decision_head[-1].weight.fill_(0.1)
    _, decision = adapter(
        point_tokens=torch.randn(1, 4, 8),
        point_token_mask=torch.zeros(1, 4, dtype=torch.bool),
        point_token_locs=torch.zeros(1, 4, 3),
        query_locs=torch.zeros(1, 4, 3),
        query_valid=torch.ones(1, 4, dtype=torch.bool),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        query_features=torch.randn(1, 4, 8),
        baseline_ground_logits=torch.zeros(1, 4),
        baseline_decision_logits=torch.zeros(1, 2),
    )
    assert torch.equal(decision, torch.zeros_like(decision))


def test_spatial_point_residual_is_trainable_but_pretrained_models_stay_frozen():
    system = MTU3DPTV3System(
        PTV3TokenEncoder(
            _FakePTV3(), backbone_dim=6, hidden_size=768, num_tokens=4
        ),
        _FakeMTU3D(),
        enable_spatial_residual=True,
    )
    report = configure_frozen_adapter_training(system)
    assert system.spatial_residual is not None
    assert all(
        parameter.requires_grad
        for parameter in system.spatial_residual.parameters()
    )
    assert any(
        name.startswith("spatial_residual.")
        for name in report["trainable_names"]
    )


def test_frozen_adapter_policy_never_updates_pretrained_backbones():
    class ParameterizedBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(6, 6)

        def forward(self, point_dict):
            return SimpleNamespace(
                feat=self.linear(point_dict["feat"]),
                batch=point_dict["batch"],
            )

    class ParameterizedNavigation(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(768, 2)

        def forward(self, data_dict):
            batch = 2
            if "ptv3_tokens" in data_dict:
                decision = self.linear(data_dict["ptv3_tokens"].mean(dim=1))
            else:
                decision = self.linear.weight.new_zeros((batch, 2))
            return {
                "decision_logits": decision,
                "ground_logits": decision.new_zeros((batch, 4)),
            }

    system = MTU3DPTV3System(
        PTV3TokenEncoder(
            ParameterizedBackbone(), backbone_dim=6, hidden_size=768, num_tokens=4
        ),
        ParameterizedNavigation(),
    )
    report = configure_frozen_adapter_training(system)
    groups = adapter_optimizer_groups(system)
    assert report["trainable_parameter_count"] > 0
    assert all(
        not parameter.requires_grad for parameter in system.navigation_model.parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in system.point_encoder.backbone.parameters()
    )
    assert system.point_encoder.fusion_gate_logit.requires_grad
    assert [group["name"] for group in groups] == ["adapter", "fusion_gate"]


def test_sim3_recovers_reconstruction_to_habitat_camera_alignment():
    source = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        dtype=np.float32,
    )
    angle = np.deg2rad(30.0)
    rotation = np.asarray(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]],
        dtype=np.float32,
    )
    target = 1.7 * (source @ rotation.T) + np.asarray([3.0, -2.0, 4.0])
    result = estimate_sim3(source, target)
    assert np.isclose(result["scale"], 1.7, atol=1e-5)
    assert result["rmse_m"] < 1e-5
    assert np.allclose(apply_sim3(source, result["matrix"]), target, atol=1e-5)


def test_sim3_aligned_sonata_package_uses_fixed_habitat_reference_frame():
    package = {
        "point_cloud_world": np.asarray(
            [[0.0, 0.0, -1.0], [0.2, 0.0, -1.0], [0.0, 0.2, -1.2]],
            dtype=np.float32,
        ),
        "point_colors_uint8": np.full((3, 3), 128, dtype=np.uint8),
        "point_confidence": np.asarray([0.8, 0.9, 1.0], dtype=np.float32),
        "point_observation_count": np.asarray([1.0, 3.0, 7.0], dtype=np.float32),
        "point_age": np.asarray([2.0, 1.0, 0.0], dtype=np.float32),
    }
    result = prepare_sonata_from_sim3_aligned_navr1_package(
        package,
        sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
        reference_camera_c2w_opengl=np.eye(4, dtype=np.float32),
        config=_small_config(grid_size_m=0.02),
        normal_neighbors=3,
    )
    # OpenGL world z=-1 is one metre forward in the fixed reference camera.
    assert np.all(result["agent_coord"][:, 1] > 0.9)
    assert result["metadata"]["coordinate_frame"] == (
        "fixed_reference_agent_metric_x_right_y_forward_z_up"
    )
    source_indices = result["source_indices"]
    np.testing.assert_array_equal(
        result["observation_count"], package["point_observation_count"][source_indices]
    )
    np.testing.assert_array_equal(
        result["age"], package["point_age"][source_indices]
    )
    mtu3d_query = {
        # The same first point in MTU3D's official HM3D [x,z,y] order.
        "query_locs": torch.tensor([[[0.0, -1.0, 0.0]]])
    }
    transform_mtu3d_hm3d_locations_to_agent_frame(
        mtu3d_query, torch.eye(4), keys=("query_locs",)
    )
    distance = np.linalg.norm(
        result["agent_coord"]
        - mtu3d_query["query_locs"][0, 0].numpy()[None, :],
        axis=1,
    )
    assert float(distance.min()) < 0.03
