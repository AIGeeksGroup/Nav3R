from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn


SCRIPT = Path(__file__).parents[2] / "scripts" / "train_online_candidate_local_ptv3_mtu3d_v26.py"
SPEC = importlib.util.spec_from_file_location("train_online_candidate_local_v26", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def local_fixture(offset: float = 0.0):
    query = torch.tensor(
        [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    )
    features = torch.arange(1 * 3 * 64 * 4, dtype=torch.float32).reshape(1, 3, 64, 4)
    features = features + offset
    locations = query[:, :, None, :].expand(-1, -1, 64, -1).clone()
    locations[..., 0] += torch.linspace(0.01, 0.64, 64)
    mask = torch.zeros(1, 3, 64, dtype=torch.bool)
    mask[:, :2, :8] = True
    shell = torch.full((1, 3, 64), -1, dtype=torch.int8)
    shell[:, :2, :4] = 0
    shell[:, :2, 4:8] = 1
    semantic = torch.arange(
        1 * 3 * 64 * 6, dtype=torch.float32
    ).reshape(1, 3, 64, 6) + offset
    semantic_mask = mask.clone()
    return {
        "schema": "nav3r-candidate-local-ptv3/v25",
        "local_backbone_features": features,
        "local_point_locs": locations,
        "local_point_distance": torch.rand(1, 3, 64),
        "local_point_mask": mask,
        "local_shell_index": shell,
        "local_shell_counts": torch.tensor([[[4, 4, 0], [4, 4, 0], [0, 0, 0]]]),
        "local_has_evidence": torch.tensor([[True, True, False]]),
        "local_semantic_features": semantic,
        "local_semantic_mask": semantic_mask,
        "local_semantic_coverage": torch.tensor([[1.0, 1.0, 0.0]]),
        "local_semantic_nearest_segment_distance_m": torch.rand(1, 3, 64),
        "query_locs": query,
        "query_valid": torch.tensor([[True, True, False]]),
        "gate_mode": "public",
    }


def test_zero_control_is_exactly_empty() -> None:
    zero = MODULE.zero_local_memory(local_fixture())
    assert not bool(zero["local_point_mask"].any())
    assert not bool(zero["local_has_evidence"].any())
    assert torch.count_nonzero(zero["local_backbone_features"]) == 0
    assert torch.count_nonzero(zero["local_semantic_features"]) == 0
    assert not bool(zero["local_semantic_mask"].any())


def test_v30_factor_controls_change_only_the_declared_evidence() -> None:
    source = local_fixture()
    # Make the two candidates' relative geometry observably different. The
    # control must move a whole candidate's geometry, not merely rotate the
    # flattened point list by one adjacent position.
    source["local_point_locs"][0, 1, :, 1] += 0.25
    no_ptv3 = MODULE.zero_ptv3_backbone(source)
    assert torch.count_nonzero(no_ptv3["local_backbone_features"]) == 0
    assert torch.equal(no_ptv3["local_semantic_features"], source["local_semantic_features"])
    assert torch.equal(no_ptv3["local_point_mask"], source["local_point_mask"])

    no_semantics = MODULE.zero_semantics(source)
    assert torch.equal(no_semantics["local_backbone_features"], source["local_backbone_features"])
    assert torch.count_nonzero(no_semantics["local_semantic_features"]) == 0
    assert torch.equal(no_semantics["local_semantic_mask"], source["local_semantic_mask"])
    assert torch.equal(no_semantics["local_point_mask"], source["local_point_mask"])

    shuffled_xyz = MODULE.shuffle_coordinates(source)
    assert not torch.equal(shuffled_xyz["local_point_locs"], source["local_point_locs"])
    assert torch.equal(
        shuffled_xyz["local_backbone_features"], source["local_backbone_features"]
    )
    assert torch.equal(
        shuffled_xyz["local_semantic_features"], source["local_semantic_features"]
    )
    assert torch.equal(shuffled_xyz["local_point_mask"], source["local_point_mask"])
    shuffled_relative = (
        shuffled_xyz["local_point_locs"][0, 0, :8]
        - shuffled_xyz["query_locs"][0, 0, :3]
    )
    source_relative = (
        source["local_point_locs"][0, 1, :8]
        - source["query_locs"][0, 1, :3]
    )
    assert torch.allclose(shuffled_relative, torch.flip(source_relative, dims=(0,)))

    shuffled_semantics = MODULE.shuffle_semantics(source)
    assert torch.equal(
        shuffled_semantics["local_point_locs"], source["local_point_locs"]
    )
    assert torch.equal(
        shuffled_semantics["local_backbone_features"],
        source["local_backbone_features"],
    )
    assert not torch.equal(
        shuffled_semantics["local_semantic_features"],
        source["local_semantic_features"],
    )
    assert torch.equal(
        shuffled_semantics["local_semantic_mask"], source["local_semantic_mask"]
    )
    assert torch.equal(
        shuffled_semantics["local_semantic_features"][0, 0, :8],
        source["local_semantic_features"][0, 1, :8],
    )
    assert torch.equal(
        shuffled_semantics["local_semantic_features"][0, 1, :8],
        source["local_semantic_features"][0, 0, :8],
    )


def test_binding_shuffle_changes_candidate_content_but_keeps_query_frame() -> None:
    source = local_fixture()
    shuffled = MODULE.shuffled_local_memory(source, seed=17)
    assert torch.equal(shuffled["query_locs"], source["query_locs"])
    assert not torch.equal(
        shuffled["local_backbone_features"][0, 0],
        source["local_backbone_features"][0, 0],
    )
    relative = (
        shuffled["local_point_locs"][0, 0]
        - shuffled["query_locs"][0, 0, :3]
    )
    expected = source["local_point_locs"][0, 1] - source["query_locs"][0, 1, :3]
    assert torch.allclose(relative, expected)
    assert torch.equal(
        shuffled["local_semantic_features"][0, 0],
        source["local_semantic_features"][0, 1],
    )


def test_wrong_scene_transplant_preserves_target_queries() -> None:
    target = local_fixture()
    target["local_point_mask"][0, 0, -1] = False
    target["local_semantic_mask"][0, 1, -2:] = False
    wrong = local_fixture(offset=10_000.0)
    transplanted = MODULE.transplant_local_memory(target, wrong, seed=23)
    assert torch.equal(transplanted["query_locs"], target["query_locs"])
    assert float(transplanted["local_backbone_features"].max()) >= 10_000.0
    assert float(transplanted["local_semantic_features"].max()) >= 10_000.0
    assert bool(transplanted["local_has_evidence"][0, :2].all())
    assert torch.equal(
        transplanted["local_point_mask"].sum(dim=-1),
        target["local_point_mask"].sum(dim=-1),
    )
    assert torch.equal(
        (
            transplanted["local_point_mask"]
            & transplanted["local_semantic_mask"]
        ).sum(dim=-1),
        (target["local_point_mask"] & target["local_semantic_mask"]).sum(dim=-1),
    )


def test_three_wrong_scene_pairings_are_fixed_distinct_and_cross_scene() -> None:
    rows = [
        {
            "scene_id": f"scene{index}",
            "object_category": "chair" if index < 4 else "bed",
            "decision_index": index,
            "candidate_count": 20 + index,
            "candidate_with_point_evidence_count": 10 + index,
            "episode_identity_sha256": f"{index:064x}",
        }
        for index in range(8)
    ]
    mappings = [
        MODULE.build_wrong_mapping(rows, replica)
        for replica in (1, 2, 3)
    ]
    assert mappings == [
        MODULE.build_wrong_mapping(rows, replica)
        for replica in (1, 2, 3)
    ]
    for index, row in enumerate(rows):
        sources = [mapping[index] for mapping in mappings]
        assert len(set(sources)) == 3
        assert all(rows[source]["scene_id"] != row["scene_id"] for source in sources)
        assert all(
            rows[source]["object_category"] == row["object_category"]
            for source in sources
        )
    # The first replica for a chair row prefers the closest-stage chair from
    # another scene over a bed row, without using teacher labels or metrics.
    assert rows[mappings[0][0]]["object_category"] == "chair"


def test_scene_split_is_disjoint_and_keeps_both_classes() -> None:
    rows = []
    for scene_index in range(5):
        for decision_label in (0, 1):
            rows.append(
                {"scene_id": f"scene{scene_index}", "decision_label": decision_label}
            )
    training, selection = MODULE.choose_scene_split(rows, 2)
    assert {row["scene_id"] for row in training}.isdisjoint(
        {row["scene_id"] for row in selection}
    )
    assert MODULE.class_counts(training)["object"] > 0
    assert MODULE.class_counts(selection)["frontier"] > 0


def test_large_scene_split_is_scalable_deterministic_and_seed_independent() -> None:
    rows = []
    for scene_index in range(120):
        for decision_index in range(6):
            rows.append(
                {
                    "scene_id": f"scene{scene_index:03d}",
                    "decision_label": int(
                        (scene_index + decision_index) % 4 == 0
                    ),
                }
            )
    first_training, first_selection = MODULE.choose_scene_split(rows, 20)
    second_training, second_selection = MODULE.choose_scene_split(rows, 20)
    first_scenes = {row["scene_id"] for row in first_selection}
    assert first_scenes == {row["scene_id"] for row in second_selection}
    assert len(first_scenes) == 20
    assert first_scenes.isdisjoint(
        {row["scene_id"] for row in first_training}
    )
    for split in (first_training, first_selection):
        counts = MODULE.class_counts(split)
        assert counts["object"] > 0
        assert counts["frontier"] > 0


def test_five_fold_oof_split_has_disjoint_roles_and_covers_each_external_scene_once() -> None:
    rows = [
        {"scene_id": f"scene{scene_index:03d}", "decision_label": label}
        for scene_index in range(120)
        for label in (0, 1)
    ]
    external_scene_sets = []
    for fold_index in range(5):
        training, selection, external, protocol = MODULE.choose_scene_oof_split(
            rows, 5, fold_index
        )
        scene_sets = [
            {row["scene_id"] for row in split}
            for split in (training, selection, external)
        ]
        assert [len(value) for value in scene_sets] == [72, 24, 24]
        assert scene_sets[0].isdisjoint(scene_sets[1])
        assert scene_sets[0].isdisjoint(scene_sets[2])
        assert scene_sets[1].isdisjoint(scene_sets[2])
        assert protocol["external_fold"] == fold_index
        assert protocol["selection_fold"] == (fold_index + 1) % 5
        repeated = MODULE.choose_scene_oof_split(rows, 5, fold_index)
        assert [row["scene_id"] for row in repeated[2]] == [
            row["scene_id"] for row in external
        ]
        external_scene_sets.append(scene_sets[2])
    assert len(set().union(*external_scene_sets)) == 120
    assert sum(len(value) for value in external_scene_sets) == 120


def test_paired_effect_summary_uses_scene_clusters_and_positive_is_correct() -> None:
    correct = []
    control = []
    for index, scene in enumerate(("a", "a", "b", "b")):
        identity = f"id{index}"
        correct.append(
            {
                "identity": identity,
                "scene_id": scene,
                "loss": 1.0,
                "ground_prediction": 1,
                "ground_correct": 1,
                "decision_correct": 1,
                "joint_correct": 1,
            }
        )
        control.append(
            {
                "identity": identity,
                "scene_id": scene,
                "loss": 1.5,
                "ground_prediction": 0,
                "ground_correct": 0,
                "decision_correct": int(index % 2 == 0),
                "joint_correct": 0,
            }
        )
    report = MODULE.paired_effect_summary(
        correct, control, seed=7, bootstrap_samples=100
    )
    assert report["scene_count"] == 2
    assert report["loss_margin_positive_means_correct_better"] == 0.5
    assert report["loss_margin_scene_bootstrap_ci95"]["low"] == 0.5
    assert report["ground_accuracy_gain"] == 1.0
    assert report["joint_accuracy_gain"] == 1.0
    assert report["ground_prediction_change_rate"] == 1.0
    assert report["ground_net_correction_rate"] == 1.0


def test_frozen_module_hash_detects_any_parameter_change() -> None:
    module = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
    before = MODULE.frozen_module_state_sha256(module)
    assert before == MODULE.frozen_module_state_sha256(module)
    with torch.no_grad():
        module[0].weight[0, 0].add_(1.0)
    assert MODULE.frozen_module_state_sha256(module) != before


def test_logit_bitwise_equality_rejects_even_tiny_or_nondecision_drift() -> None:
    baseline = {
        "ground_logits": torch.tensor([[1.0, 2.0]]),
        "decision_logits": torch.tensor([[3.0, 4.0]]),
    }
    assert MODULE.logits_bitwise_equal(baseline, baseline)
    changed = {key: value.clone() for key, value in baseline.items()}
    changed["ground_logits"][0, 0] += 1.0e-6
    assert not MODULE.logits_bitwise_equal(changed, baseline)
    missing = {"ground_logits": baseline["ground_logits"]}
    assert not MODULE.logits_bitwise_equal(missing, baseline)


def test_hardest_negative_ranking_loss_targets_top1_margin() -> None:
    target = torch.tensor([1, 0])
    good = torch.tensor([[0.0, 1.0, -float("inf")], [2.0, 0.0, 1.0]])
    assert MODULE.hardest_negative_ranking_loss(
        good, target, margin=0.5
    ).item() == 0.0
    bad = torch.tensor([[1.0, 0.0, -float("inf")], [0.0, 2.0, 1.0]])
    loss = MODULE.hardest_negative_ranking_loss(
        bad, target, margin=0.5
    )
    assert loss.item() == 2.0


def test_v86_multi_positive_bce_and_ranking_supervise_every_positive() -> None:
    logits = torch.tensor([[1.0, 0.0, -1.0]])
    targets = {
        "ground": torch.tensor([0]),
        "ground_mask": torch.tensor([[True, True, False]]),
        "ground_multi_positive": torch.tensor([True]),
        "decision": torch.tensor([1]),
    }
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets["ground_mask"].float()
    )
    assert torch.equal(MODULE.ground_supervised_loss(logits, targets), expected)
    # The second (weaker) positive is compared against the strongest negative.
    assert MODULE.hardest_negative_ranking_loss(
        logits, targets["ground_mask"], margin=0.5
    ).item() == 0.0
    harder = torch.tensor([[1.0, -1.0, 0.0]])
    assert MODULE.hardest_negative_ranking_loss(
        harder, targets["ground_mask"], margin=0.5
    ).item() == 1.5


def test_v86_listwise_loss_rewards_mass_on_any_positive() -> None:
    targets = {"ground_mask": torch.tensor([[False, True, True, False]])}
    good = torch.tensor([[0.0, 3.0, 2.0, 0.0]])
    bad = torch.tensor([[3.0, 0.0, 0.0, 2.0]])
    assert MODULE.multi_positive_listwise_loss(
        good, targets
    ) < MODULE.multi_positive_listwise_loss(bad, targets)


def test_v86_max_listwise_optimizes_best_positive_within_candidate_class() -> None:
    targets = {
        "ground_mask": torch.tensor([[False, True, True, False, False]]),
        "ground_candidate_mask": torch.tensor(
            [[False, True, True, True, False]]
        ),
    }
    wrong = torch.tensor([[100.0, 1.0, 0.0, 2.0, 99.0]])
    right = torch.tensor([[100.0, 3.0, 0.0, 2.0, 99.0]])
    assert MODULE.multi_positive_max_listwise_loss(
        right, targets
    ) < MODULE.multi_positive_max_listwise_loss(wrong, targets)


def test_v86_top1_margin_ignores_weak_positive_and_wrong_class_logits() -> None:
    targets = {
        "ground_mask": torch.tensor([[False, True, True, False, False]]),
        "ground_candidate_mask": torch.tensor(
            [[False, True, True, True, False]]
        ),
    }
    good = torch.tensor([[100.0, 3.0, -10.0, 2.0, 99.0]])
    bad = torch.tensor([[100.0, 1.0, -10.0, 2.0, 99.0]])
    assert MODULE.multi_positive_top1_margin_loss(
        good, targets, margin=0.5
    ).item() == 0.0
    assert MODULE.multi_positive_top1_margin_loss(
        bad, targets, margin=0.5
    ).item() == 1.5
