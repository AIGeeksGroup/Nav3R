from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nav3r.integration.ptv3_candidate_local import (
    attach_same_source_segment_semantics,
    bind_highres_ptv3_to_candidates,
)
from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder


class _IdentityPointBackbone(nn.Module):
    def forward(self, point_dict):
        return SimpleNamespace(
            feat=point_dict["feat"],
            batch=point_dict["batch"],
            coord=point_dict.get("coord"),
        )


def test_encoder_optionally_retains_aligned_high_resolution_features():
    encoder = PTV3TokenEncoder(
        _IdentityPointBackbone(),
        backbone_dim=3,
        hidden_size=4,
        num_tokens=2,
        retain_high_resolution_cache=True,
    )
    point_input = {
        "coord": torch.zeros(4, 3),
        "feat": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "batch": torch.tensor([0, 0, 1, 1]),
        "agent_coord": torch.tensor(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [4.0, 0.0, 0.0], [4.2, 0.0, 0.0]]
        ),
        "confidence": torch.tensor([0.1, 0.2, 0.8, 0.9]),
    }
    cache = encoder.encode_frozen_backbone(point_input)
    assert cache["highres_backbone_features"].dtype == torch.float16
    assert cache["highres_backbone_features"].shape == (4, 3)
    assert torch.equal(cache["highres_point_batch"], point_input["batch"])
    assert torch.equal(cache["highres_point_locs"], point_input["agent_coord"])
    assert cache["highres_confidence"].shape == (4, 1)

    compact = PTV3TokenEncoder(
        _IdentityPointBackbone(), backbone_dim=3, hidden_size=4, num_tokens=2
    ).encode_frozen_backbone(point_input)
    assert "highres_backbone_features" not in compact


def test_high_resolution_cache_requires_metric_agent_coordinates():
    encoder = PTV3TokenEncoder(
        _IdentityPointBackbone(),
        backbone_dim=3,
        hidden_size=4,
        num_tokens=2,
        retain_high_resolution_cache=True,
    )
    with pytest.raises(ValueError, match="requires agent_coord"):
        encoder.encode_frozen_backbone(
            {
                "coord": torch.zeros(2, 3),
                "feat": torch.zeros(2, 3),
                "batch": torch.zeros(2, dtype=torch.long),
            }
        )


def test_candidate_binding_uses_disjoint_metric_shells_and_padding_masks():
    cache = {
        "highres_backbone_features": torch.arange(15, dtype=torch.float16).reshape(5, 3),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": torch.tensor(
            [[0.1, 0.0, 0.0], [0.4, 0.0, 0.0], [0.75, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        ),
        "highres_confidence": torch.arange(5, dtype=torch.float32)[:, None],
        "highres_observation_count": torch.arange(10, 15)[:, None],
    }
    bound = bind_highres_ptv3_to_candidates(
        cache,
        query_locs=torch.tensor(
            [[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        query_valid=torch.tensor([[True, True, False]]),
        shells=((0.0, 0.5, 2), (0.5, 1.5, 1), (1.5, 3.0, 1)),
        query_chunk_size=1,
    )
    assert bound["local_point_mask"][0, 0].tolist() == [True, True, True, True]
    assert bound["local_shell_index"][0, 0].tolist() == [0, 0, 1, 2]
    assert torch.allclose(
        bound["local_point_distance"][0, 0], torch.tensor([0.1, 0.4, 0.75, 2.0])
    )
    assert bound["local_shell_counts"][0, 0].tolist() == [2, 1, 1]
    assert not bound["local_has_evidence"][0, 1]
    assert not bound["local_has_evidence"][0, 2]
    assert not bound["local_point_mask"][0, 1:].any()
    assert bound["local_observation_count"][0, 0, :, 0].tolist() == [10, 11, 12, 13]


def test_candidate_binding_never_reads_points_from_another_batch():
    cache = {
        "highres_backbone_features": torch.tensor(
            [[1.0, 0.0], [2.0, 0.0], [100.0, 0.0]], dtype=torch.float16
        ),
        "highres_point_batch": torch.tensor([0, 0, 1]),
        "highres_point_locs": torch.tensor(
            [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.05, 0.0, 0.0]]
        ),
    }
    bound = bind_highres_ptv3_to_candidates(
        cache,
        query_locs=torch.zeros(2, 1, 3),
        query_valid=torch.ones(2, 1, dtype=torch.bool),
        shells=((0.0, 0.5, 2),),
    )
    batch_zero = bound["local_backbone_features"][0, 0, :, 0]
    batch_one = bound["local_backbone_features"][1, 0, :, 0]
    assert sorted(batch_zero.tolist()) == [1.0, 2.0]
    assert batch_one.tolist() == [100.0, 0.0]
    assert bound["local_point_mask"][1, 0].tolist() == [True, False]


def test_same_source_segment_semantics_lift_only_to_nearby_valid_points():
    local = {
        "local_point_locs": torch.tensor(
            [[[[0.10, 0.0, 0.0], [1.85, 0.0, 0.0], [4.0, 0.0, 0.0]]]]
        ),
        "local_point_mask": torch.tensor([[[True, True, True]]]),
    }
    data = {
        "ptv3_segment_locs": torch.tensor(
            [[[0.0, 0.0, 0.0, 0.4, 0.4, 0.4], [2.0, 0.0, 0.0, 0.2, 0.2, 0.2]]]
        ),
        "ptv3_segment_semantic_features": torch.tensor(
            [[[1.0, 2.0], [7.0, 8.0]]]
        ),
        "ptv3_segment_valid": torch.tensor([[True, True]]),
    }
    result = attach_same_source_segment_semantics(
        local, data, maximum_center_distance_m=0.3, box_margin_m=0.0
    )
    assert result["local_semantic_mask"].tolist() == [[[True, True, False]]]
    assert result["local_semantic_features"][0, 0, 0].tolist() == [1.0, 2.0]
    assert result["local_semantic_features"][0, 0, 1].tolist() == [7.0, 8.0]
    assert result["local_semantic_features"][0, 0, 2].tolist() == [0.0, 0.0]
    assert torch.allclose(result["local_semantic_coverage"], torch.tensor([[2 / 3]]))


def test_same_source_segment_semantics_reject_incomplete_inputs():
    local = {
        "local_point_locs": torch.zeros(1, 1, 1, 3),
        "local_point_mask": torch.ones(1, 1, 1, dtype=torch.bool),
    }
    with pytest.raises(KeyError, match="incomplete same-source"):
        attach_same_source_segment_semantics(
            local,
            {"ptv3_segment_locs": torch.zeros(1, 1, 6)},
        )
