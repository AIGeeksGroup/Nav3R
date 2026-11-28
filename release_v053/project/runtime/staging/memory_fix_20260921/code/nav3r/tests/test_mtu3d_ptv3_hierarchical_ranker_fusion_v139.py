import torch

from nav3r.integration.mtu3d_ptv3_hierarchical_ranker_fusion_v139 import (
    HierarchicalPretrainedPTV3RankerQueryFusionV139,
    V139_EMBEDDED_RANKER_SCHEMA,
    embed_frozen_v107_ranker,
)
from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
    CandidateLocalPTV3MaxTypeRankerV107,
)


def test_v139_embeds_only_the_v107_hierarchical_ranker() -> None:
    ranker = CandidateLocalPTV3MaxTypeRankerV107(
        point_feature_dim=16,
        semantic_feature_dim=12,
        rank=8,
        num_heads=2,
    )
    payload = embed_frozen_v107_ranker(
        ranker, source_checkpoint_sha256="a" * 64
    )
    assert payload["schema"] == V139_EMBEDDED_RANKER_SCHEMA
    assert payload["ranker_variant"] == "v107_max_type_hierarchical"
    assert payload["model_audit"]["schema"].endswith("/v107")


def test_v139_zero_gate_and_zero_ptv3_are_exact_query_identity() -> None:
    ranker = CandidateLocalPTV3MaxTypeRankerV107(
        point_feature_dim=16,
        semantic_feature_dim=12,
        rank=8,
        num_heads=2,
    )
    fusion = HierarchicalPretrainedPTV3RankerQueryFusionV139(
        ranker,
        hidden_size=10,
        bridge_rank=4,
        layer_index=2,
        ranker_checkpoint_sha256="b" * 64,
    )
    query = torch.randn(1, 2, 10)
    memory = {
        "local_backbone_features": torch.zeros(1, 2, 3, 16),
        "local_point_locs": torch.randn(1, 2, 3, 3),
        "local_point_distance": torch.rand(1, 2, 3),
        "local_point_mask": torch.ones(1, 2, 3, dtype=torch.bool),
        "local_shell_index": torch.zeros(1, 2, 3, dtype=torch.long),
        "local_semantic_features": torch.randn(1, 2, 3, 12),
        "local_semantic_mask": torch.ones(1, 2, 3, dtype=torch.bool),
        "query_locs": torch.randn(1, 2, 3),
        "query_valid": torch.ones(1, 2, dtype=torch.bool),
        "candidate_is_object": torch.tensor([[False, True]]),
        "goal_category_index": torch.tensor([0]),
        "gate_mode": "public",
    }
    assert torch.equal(fusion(2, query, memory), query)
    memory["gate_mode"] = "raw"
    assert torch.equal(fusion(2, query, memory), query)
    audit = fusion.audit()
    assert audit["human_insertion_after_layer"] == 3
    assert audit["human_insertion_before_layer"] == 4
    assert audit["source_ranker_variant"] == "v107_max_type_hierarchical"
