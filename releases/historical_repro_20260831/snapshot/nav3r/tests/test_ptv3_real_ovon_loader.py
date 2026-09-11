import json

import torch

from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
    apply_point_cache_ablation,
    balanced_limit_decisions,
    load_feature_memory,
    load_ovon_decisions,
)


def test_real_ovon_loader_matches_one_based_annotation_ids(tmp_path):
    feature_path = tmp_path / "00001-scene_00.pth"
    torch.save(
        {
            4: {
                "object_box": [torch.zeros(6)],
                "object_feat": [torch.zeros(768)],
                "object_open_vocab_feat": [torch.zeros(768)],
            }
        },
        feature_path,
    )
    memory = load_feature_memory([feature_path])
    annotation = {
        "0": [
            {
                "decision_list": [
                    {
                        "time_step": 3,
                        "object_list": [0, 5],
                        "frontier_list": [[1.0, 2.0, 3.0]],
                        "best_frontier_idx": 0,
                        "is_object_decision": True,
                        "best_object_idx": ["object_5"],
                        "sentence": "find the target",
                    }
                ]
            }
        ]
    }
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(annotation), encoding="utf-8")
    decisions = load_ovon_decisions(
        path, visible_feature_ids=set(memory), limit=8
    )
    assert len(decisions) == 1
    assert decisions[0]["object_ids"] == [4]
    assert decisions[0]["target_object_ids"] == [4]
    assert decisions[0]["frontiers_mtu3d_xzy"] == [[1.0, 3.0, 2.0]]


def test_balanced_decision_limit_keeps_both_decision_types():
    decisions = [
        {"is_object_decision": value}
        for value in (True, True, True, True, False, False)
    ]
    selected = balanced_limit_decisions(decisions, 4)
    assert len(selected) == 4
    assert sum(item["is_object_decision"] for item in selected) == 2


def test_point_cache_ablations_are_deterministic_and_non_destructive():
    cache = {
        "pooled_backbone_features": torch.arange(24).reshape(1, 4, 6).float(),
        "point_token_mask": torch.tensor([[True, True, True, False]]),
        "point_token_locs": torch.arange(12).reshape(1, 4, 3).float(),
        "pooled_agent_coord": torch.arange(12).reshape(1, 4, 3).float(),
        "pooled_confidence": torch.ones(1, 4, 1),
    }
    no_confidence = apply_point_cache_ablation(
        cache, mode="no_confidence", seed=7
    )
    shuffled_a = apply_point_cache_ablation(
        cache, mode="shuffled_positions", seed=7
    )
    shuffled_b = apply_point_cache_ablation(
        cache, mode="shuffled_positions", seed=7
    )
    assert "pooled_confidence" not in no_confidence
    assert "pooled_confidence" in cache
    assert torch.equal(shuffled_a["point_token_locs"], shuffled_b["point_token_locs"])
    assert torch.equal(
        shuffled_a["pooled_backbone_features"], cache["pooled_backbone_features"]
    )
    assert torch.equal(cache["point_token_locs"], torch.arange(12).reshape(1, 4, 3))
