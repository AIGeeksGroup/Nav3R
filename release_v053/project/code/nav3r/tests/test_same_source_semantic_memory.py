from __future__ import annotations

import numpy as np
import torch

from nav3r.integration.same_source_semantic_memory import (
    CausalSemanticVoxelMemory,
    instance_pool_and_broadcast_patch_features,
)


def test_instance_semantics_use_same_frame_group_pooling():
    patches = torch.tensor(
        [
            [[1.0, 3.0], [5.0, 7.0]],
            [[2.0, 4.0], [6.0, 8.0]],
        ]
    )
    groups = np.asarray([[0, 0], [1, 1]], dtype=np.int64)
    semantic = instance_pool_and_broadcast_patch_features(patches, groups)
    assert semantic.shape == (2, 2, 2)
    assert torch.equal(semantic[0, 0], semantic[0, 1])
    assert torch.equal(semantic[1, 0], semantic[1, 1])
    assert not torch.equal(semantic[0, 0], semantic[1, 0])


def test_semantic_lifting_resizes_to_zplusm_point_grid():
    patches = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    groups = np.zeros((4, 4), dtype=np.int64)
    semantic = instance_pool_and_broadcast_patch_features(
        patches, groups, output_size=(2, 3)
    )
    assert semantic.shape == (2, 3, 1)
    assert torch.equal(semantic, semantic[0, 0].expand_as(semantic))


def test_voxel_memory_keeps_best_geometry_but_averages_semantics_causally():
    memory = CausalSemanticVoxelMemory(
        voxel_m=0.1, maximum_points=10, semantic_dim=2
    )
    first = memory.merge(
        points=np.asarray([[0.01, 0.0, 0.0]], dtype=np.float32),
        colors=np.asarray([[10, 20, 30]], dtype=np.uint8),
        confidence=np.asarray([1.0], dtype=np.float32),
        semantic_features=np.asarray([[1.0, 0.0]], dtype=np.float32),
    )
    assert first.observation_count.tolist() == [1.0]
    second = memory.merge(
        points=np.asarray([[0.02, 0.0, 0.0]], dtype=np.float32),
        colors=np.asarray([[40, 50, 60]], dtype=np.uint8),
        confidence=np.asarray([3.0], dtype=np.float32),
        semantic_features=np.asarray([[0.0, 1.0]], dtype=np.float32),
    )
    assert len(second.points) == 1
    assert np.allclose(second.points[0], [0.02, 0.0, 0.0])
    assert second.observation_count.tolist() == [2.0]
    assert np.allclose(second.semantic_features[0], [0.25, 0.75], atol=1e-3)
    assert second.age.tolist() == [0.0]


def test_unobserved_voxel_age_increases_without_future_information():
    memory = CausalSemanticVoxelMemory(
        voxel_m=0.1, maximum_points=10, semantic_dim=1
    )
    memory.merge(
        points=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
        colors=np.asarray([[0, 0, 0]], dtype=np.uint8),
        confidence=np.asarray([1.0], dtype=np.float32),
        semantic_features=np.asarray([[2.0]], dtype=np.float32),
    )
    snapshot = memory.merge(
        points=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        colors=np.asarray([[0, 0, 0]], dtype=np.uint8),
        confidence=np.asarray([1.0], dtype=np.float32),
        semantic_features=np.asarray([[3.0]], dtype=np.float32),
    )
    assert sorted(snapshot.age.tolist()) == [0.0, 1.0]
