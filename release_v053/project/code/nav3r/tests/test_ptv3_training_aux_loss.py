import pytest
import torch
import torch.nn.functional as F

from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
    apply_point_cache_ablation,
    checkpoint_improves,
    decision_class_counts,
    decision_identity,
    disjoint_balanced_decision_splits,
    point_cache_fingerprint,
    require_two_decision_classes,
    supervised_loss,
)


def test_loss_first_checkpoint_selection_uses_continuous_selection_loss():
    best = {
        "joint_accuracy": 0.52,
        "ground_accuracy": 0.54,
        "decision_accuracy": 0.83,
        "mean_loss": 0.46,
    }
    lower_loss = {
        "joint_accuracy": 0.51,
        "ground_accuracy": 0.53,
        "decision_accuracy": 0.82,
        "mean_loss": 0.44,
    }
    assert checkpoint_improves(
        lower_loss,
        best,
        objective="loss_then_accuracy",
        loss_margin=1.0e-4,
    )
    assert not checkpoint_improves(
        lower_loss,
        best,
        objective="accuracy_lexicographic",
        loss_margin=1.0e-4,
    )


def _batch():
    return {
        "tgt_object_id": torch.tensor([[1.0, 0.0]]),
        "decision_label": torch.tensor([1]),
    }


def test_balanced_training_selection_and_calibration_splits_are_disjoint():
    decisions = [
        {
            "episode_id": str(index // 4),
            "sub_episode_id": index % 4,
            "time_step": index,
            "is_object_decision": index % 2 == 0,
        }
        for index in range(24)
    ]
    training, selection, calibration = disjoint_balanced_decision_splits(
        decisions, (8, 6, 4)
    )
    assert [len(training), len(selection), len(calibration)] == [8, 6, 4]
    identities = [
        {decision_identity(sample) for sample in split}
        for split in (training, selection, calibration)
    ]
    assert identities[0].isdisjoint(identities[1])
    assert identities[0].isdisjoint(identities[2])
    assert identities[1].isdisjoint(identities[2])
    assert all(
        sum(sample["is_object_decision"] for sample in split) == len(split) // 2
        for split in (training, selection, calibration)
    )


def test_joint_stratification_does_not_exhaust_minority_before_later_split():
    decisions = [
        {
            "episode_id": str(index),
            "sub_episode_id": 0,
            "time_step": index,
            "is_object_decision": index < 10,
        }
        for index in range(40)
    ]
    prefix, reported = disjoint_balanced_decision_splits(decisions, (16, 8))
    assert [len(prefix), len(reported)] == [16, 8]
    assert sum(sample["is_object_decision"] for sample in prefix) == 7
    assert sum(sample["is_object_decision"] for sample in reported) == 3
    assert {decision_identity(sample) for sample in prefix}.isdisjoint(
        {decision_identity(sample) for sample in reported}
    )


def test_decision_class_audit_rejects_single_class_validation():
    samples = [{"is_object_decision": False} for _ in range(8)]
    assert decision_class_counts(samples) == {
        "object": 0,
        "frontier": 8,
        "total": 8,
    }
    with pytest.raises(RuntimeError, match="single-class"):
        require_two_decision_classes(samples, split_name="heldout")


def test_point_cache_fingerprint_binds_all_tensor_values():
    cache = {
        "pooled_backbone_features": torch.arange(12).reshape(1, 3, 4).float(),
        "point_token_mask": torch.tensor([[True, True, False]]),
        "point_token_locs": torch.arange(9).reshape(1, 3, 3).float(),
    }
    clone = {key: value.clone() for key, value in cache.items()}
    changed = {key: value.clone() for key, value in cache.items()}
    changed["point_token_locs"][0, 0, 0] += 1
    assert point_cache_fingerprint(cache) == point_cache_fingerprint(clone)
    assert point_cache_fingerprint(cache) != point_cache_fingerprint(changed)


def test_raw_fused_auxiliary_loss_is_directly_supervised():
    output = {
        "ground_logits": torch.tensor([[0.2, -0.1]], requires_grad=True),
        "decision_logits": torch.tensor([[0.1, 0.3]], requires_grad=True),
        "ptv3_raw_ground_logits": torch.tensor(
            [[0.8, -0.6]], requires_grad=True
        ),
        "ptv3_raw_decision_logits": torch.tensor(
            [[-0.2, 0.7]], requires_grad=True
        ),
    }
    batch = _batch()
    weight = 0.5
    expected = (
        F.binary_cross_entropy_with_logits(
            output["ground_logits"], batch["tgt_object_id"]
        )
        + F.cross_entropy(output["decision_logits"], batch["decision_label"])
        + weight
        * (
            F.binary_cross_entropy_with_logits(
                output["ptv3_raw_ground_logits"], batch["tgt_object_id"]
            )
            + F.cross_entropy(
                output["ptv3_raw_decision_logits"], batch["decision_label"]
            )
        )
    )
    actual = supervised_loss(output, batch, raw_fused_aux_weight=weight)
    assert torch.allclose(actual, expected)
    actual.backward()
    assert output["ptv3_raw_ground_logits"].grad is not None
    assert output["ptv3_raw_decision_logits"].grad is not None


def test_raw_fused_auxiliary_loss_requires_raw_logits():
    output = {
        "ground_logits": torch.zeros(1, 2),
        "decision_logits": torch.zeros(1, 2),
    }
    with pytest.raises(KeyError, match="Raw point-fused logits"):
        supervised_loss(output, _batch(), raw_fused_aux_weight=1.0)


def test_listwise_grounding_loss_optimizes_positive_probability_mass():
    output = {
        "ground_logits": torch.tensor(
            [[1.2, -0.3, 0.7]], requires_grad=True
        ),
        "decision_logits": torch.tensor([[0.1, 0.3]], requires_grad=True),
    }
    batch = {
        "tgt_object_id": torch.tensor([[1.0, 0.0, 1.0]]),
        "decision_label": torch.tensor([1]),
    }
    weight = 0.75
    base = F.binary_cross_entropy_with_logits(
        output["ground_logits"], batch["tgt_object_id"]
    ) + F.cross_entropy(output["decision_logits"], batch["decision_label"])
    log_probability = F.log_softmax(output["ground_logits"], dim=-1)
    expected_listwise = -torch.logsumexp(log_probability[:, [0, 2]], dim=-1).mean()
    actual = supervised_loss(
        output, batch, ground_listwise_weight=weight
    )
    assert torch.allclose(actual, base + weight * expected_listwise)
    actual.backward()
    assert output["ground_logits"].grad is not None


def test_listwise_grounding_loss_rejects_sample_without_positive_target():
    output = {
        "ground_logits": torch.zeros(1, 2),
        "decision_logits": torch.zeros(1, 2),
    }
    batch = {
        "tgt_object_id": torch.zeros(1, 2),
        "decision_label": torch.tensor([0]),
    }
    with pytest.raises(ValueError, match="positive target"):
        supervised_loss(output, batch, ground_listwise_weight=1.0)


def test_training_loss_can_replace_dense_ground_bce_with_listwise_objective():
    output = {
        "ground_logits": torch.tensor([[0.8, -0.2, 0.1]], requires_grad=True),
        "decision_logits": torch.tensor([[0.4, -0.3]], requires_grad=True),
    }
    batch = {
        "tgt_object_id": torch.tensor([[1.0, 0.0, 1.0]]),
        "decision_label": torch.tensor([0]),
    }
    log_probability = F.log_softmax(output["ground_logits"], dim=-1)
    expected = -torch.logsumexp(log_probability[:, [0, 2]], dim=-1).mean()
    actual = supervised_loss(
        output,
        batch,
        ground_bce_weight=0.0,
        ground_listwise_weight=1.0,
        decision_loss_weight=0.0,
    )
    assert torch.allclose(actual, expected)
    actual.backward()
    assert output["ground_logits"].grad is not None
    assert torch.equal(
        output["decision_logits"].grad,
        torch.zeros_like(output["decision_logits"]),
    )


def test_no_point_signal_ablation_removes_every_point_dependent_field():
    cache = {
        "pooled_backbone_features": torch.randn(1, 3, 4),
        "pooled_confidence": torch.randn(1, 3, 1),
        "pooled_agent_coord": torch.randn(1, 3, 3),
        "point_token_locs": torch.randn(1, 3, 3),
        "point_token_mask": torch.ones(1, 3, dtype=torch.bool),
        "spatial_pooled_backbone_features": torch.randn(1, 7, 4),
        "spatial_pooled_confidence": torch.randn(1, 7, 1),
        "spatial_pooled_agent_coord": torch.randn(1, 7, 3),
        "spatial_point_token_locs": torch.randn(1, 7, 3),
        "spatial_point_token_mask": torch.ones(1, 7, dtype=torch.bool),
        "metadata": "preserved",
    }
    ablated = apply_point_cache_ablation(
        cache, mode="no_point_signal", seed=42
    )
    assert "pooled_confidence" not in ablated
    assert "spatial_pooled_confidence" not in ablated
    assert not ablated["point_token_mask"].any()
    assert not ablated["spatial_point_token_mask"].any()
    for key in (
        "pooled_backbone_features",
        "pooled_agent_coord",
        "point_token_locs",
        "spatial_pooled_backbone_features",
        "spatial_pooled_agent_coord",
        "spatial_point_token_locs",
    ):
        assert torch.equal(ablated[key], torch.zeros_like(ablated[key]))
    assert ablated["metadata"] == "preserved"
    assert cache["point_token_mask"].all()


def test_geometry_only_ablation_preserves_locations_but_removes_semantics():
    cache = {
        "pooled_backbone_features": torch.randn(1, 3, 4),
        "pooled_confidence": torch.randn(1, 3, 1),
        "pooled_agent_coord": torch.randn(1, 3, 3),
        "point_token_locs": torch.randn(1, 3, 3),
        "point_token_mask": torch.ones(1, 3, dtype=torch.bool),
        "spatial_pooled_backbone_features": torch.randn(1, 7, 4),
        "spatial_pooled_confidence": torch.randn(1, 7, 1),
        "spatial_pooled_agent_coord": torch.randn(1, 7, 3),
        "spatial_point_token_locs": torch.randn(1, 7, 3),
        "spatial_point_token_mask": torch.ones(1, 7, dtype=torch.bool),
    }
    ablated = apply_point_cache_ablation(cache, mode="geometry_only", seed=7)
    assert not ablated["pooled_backbone_features"].any()
    assert not ablated["spatial_pooled_backbone_features"].any()
    assert "pooled_confidence" not in ablated
    assert "spatial_pooled_confidence" not in ablated
    for key in (
        "pooled_agent_coord",
        "point_token_locs",
        "point_token_mask",
        "spatial_pooled_agent_coord",
        "spatial_point_token_locs",
        "spatial_point_token_mask",
    ):
        assert torch.equal(ablated[key], cache[key])
