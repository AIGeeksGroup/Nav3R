"""Unit tests for the 2026-09-19 v182b additions.

Covers ``--scene-split-file`` (explicit partition replaces the seeded shuffle),
``--teacher-class-loss-weights`` (parsing, class lookup, default identity) and
``scripts/make_v182b_scene_split.py`` (deterministic S2 generator).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import make_v182b_scene_split as splitter
from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
    V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS,
    V182B_EXPLICIT_SCENE_SPLIT_RULE,
    choose_seeded_scene_split_v182b,
    format_teacher_class_loss_weights_v182b,
    load_explicit_scene_split_file_v182b,
    parse_teacher_class_loss_weights_v182b,
    partition_rows_by_explicit_v182b_scene_split,
    teacher_class_name_v182b,
)

TRAINER = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
)
OBJECT_KIND = "object_within_fixed_goal_viewpoint_distance"
FRONTIER_KIND = "reachable_frontier_minimum_goal_geodesic"


def _rows(scene_classes: dict[str, list[int]]) -> list[dict]:
    rows = []
    for scene, labels in scene_classes.items():
        for index, label in enumerate(labels):
            rows.append(
                {
                    "scene_id": scene,
                    "decision_label": label,
                    "target_kind": OBJECT_KIND if label == 1 else FRONTIER_KIND,
                    "decision_index": index,
                    "episode_identity_sha256": f"{scene}-ep",
                }
            )
    return rows


SIX_SCENES = {
    "sA": [0, 1, 1],
    "sB": [1, 0],
    "sC": [0, 1],
    "sD": [1, 1, 0],
    "sE": [0, 1],
    "sF": [1, 0],
}


def _write_split(tmp_path: Path, **lists) -> Path:
    document = {
        "schema": "nav3r-v182b-explicit-scene-split/v1",
        "split_seed_note": "unit test",
        "training_scenes": lists.get("training", ["sA", "sB"]),
        "selection_scenes": lists.get("selection", ["sC", "sD"]),
        "confirmation_scenes": lists.get("confirmation", ["sE", "sF"]),
    }
    path = tmp_path / "split.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# teacher-class weights


def test_default_weights_parse_and_format_to_the_same_text():
    weights = parse_teacher_class_loss_weights_v182b(
        V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS
    )
    assert weights == {"object": 1.0, "frontier": 1.0}
    assert (
        format_teacher_class_loss_weights_v182b(weights)
        == V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS
    )


def test_recipe_r2_weights_parse_spelling_independently():
    for text in ("object=1,frontier=0", " frontier = 0.0 , object = 1.0 "):
        weights = parse_teacher_class_loss_weights_v182b(text)
        assert weights == {"object": 1.0, "frontier": 0.0}
        assert list(weights) == ["object", "frontier"]
        assert format_teacher_class_loss_weights_v182b(weights) == (
            "object=1.0,frontier=0.0"
        )


@pytest.mark.parametrize(
    "text",
    [
        "object=1.0",
        "frontier=1.0",
        "object=1,frontier=1,object=1",
        "object=-1,frontier=1",
        "object=0,frontier=0",
        "object=nan,frontier=1",
        "object=inf,frontier=1",
        "object=x,frontier=1",
        "wall=1,frontier=1",
        "object:1,frontier:1",
    ],
)
def test_invalid_weight_texts_are_rejected(text):
    with pytest.raises(ValueError):
        parse_teacher_class_loss_weights_v182b(text)


def test_teacher_class_comes_from_decision_label_and_target_kind_must_agree():
    assert teacher_class_name_v182b({"decision_label": 1, "target_kind": OBJECT_KIND}) == "object"
    assert teacher_class_name_v182b({"decision_label": 0, "target_kind": FRONTIER_KIND}) == "frontier"
    assert teacher_class_name_v182b({"decision_label": 1}) == "object"
    with pytest.raises(ValueError):
        teacher_class_name_v182b({"decision_label": 1, "target_kind": FRONTIER_KIND})
    with pytest.raises(ValueError):
        teacher_class_name_v182b({"decision_label": 0, "target_kind": "something_else"})
    with pytest.raises(ValueError):
        teacher_class_name_v182b({"decision_label": 2, "target_kind": OBJECT_KIND})


# --------------------------------------------------------------------------
# explicit scene split file


def test_explicit_split_file_loads_with_sha256_and_lists(tmp_path):
    path = _write_split(tmp_path)
    split = load_explicit_scene_split_file_v182b(path)
    assert split["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert split["schema"] == "nav3r-v182b-explicit-scene-split/v1"
    assert split["split_seed_note"] == "unit test"
    assert split["training_scenes"] == ["sA", "sB"]
    assert split["selection_scenes"] == ["sC", "sD"]
    assert split["confirmation_scenes"] == ["sE", "sF"]


def test_explicit_split_file_rejects_duplicates_overlap_and_bad_types(tmp_path):
    with pytest.raises(ValueError):
        load_explicit_scene_split_file_v182b(_write_split(tmp_path, training=["sA", "sA"]))
    with pytest.raises(ValueError):
        load_explicit_scene_split_file_v182b(
            _write_split(tmp_path, training=["sA", "sC"], selection=["sC", "sD"])
        )
    with pytest.raises(ValueError):
        load_explicit_scene_split_file_v182b(_write_split(tmp_path, confirmation="sE"))
    with pytest.raises(ValueError):
        load_explicit_scene_split_file_v182b(_write_split(tmp_path, selection=[]))
    with pytest.raises(ValueError):
        load_explicit_scene_split_file_v182b(_write_split(tmp_path, training=[7]))


def test_explicit_split_replaces_the_seeded_shuffle_and_echoes_the_protocol(tmp_path):
    rows = _rows(SIX_SCENES)
    path = _write_split(tmp_path)
    split = load_explicit_scene_split_file_v182b(path)
    training, selection, confirmation, protocol = (
        partition_rows_by_explicit_v182b_scene_split(
            rows,
            split=split,
            selection_scene_count=2,
            confirmation_scene_count=2,
            split_seed=20260918,
        )
    )
    assert {row["scene_id"] for row in training} == {"sA", "sB"}
    assert {row["scene_id"] for row in selection} == {"sC", "sD"}
    assert {row["scene_id"] for row in confirmation} == {"sE", "sF"}
    assert len(training) + len(selection) + len(confirmation) == len(rows)
    assert protocol["scene_partition_rule"] == V182B_EXPLICIT_SCENE_SPLIT_RULE
    assert protocol["split_seed"] == 20260918
    assert protocol["split_seed_informational_only"] is True
    assert protocol["scene_split_file"] == str(path)
    assert protocol["scene_split_file_sha256"] == split["sha256"]
    assert protocol["training_scenes"] == ["sA", "sB"]
    assert protocol["selection_scenes"] == ["sC", "sD"]
    assert protocol["confirmation_scenes"] == ["sE", "sF"]
    assert protocol["training_scene_count"] == 2
    assert protocol["selection_scene_count"] == 2
    assert protocol["confirmation_scene_count"] == 2
    assert protocol["external_split"] is None
    assert protocol["fold_count"] == 1 and protocol["fold_index"] == 0
    assert protocol["single_class_partition_permitted_for_smoke"] is False
    # The seeded shuffle for the same seed/counts yields a different partition,
    # i.e. the file genuinely replaced it.
    _, seeded_selection, _, seeded_protocol = choose_seeded_scene_split_v182b(
        rows, selection_scene_count=2, confirmation_scene_count=2, split_seed=20260918
    )
    assert seeded_protocol["scene_partition_rule"] != V182B_EXPLICIT_SCENE_SPLIT_RULE
    assert "scene_split_file_sha256" not in seeded_protocol


def test_explicit_split_must_cover_the_label_scenes_exactly(tmp_path):
    rows = _rows(SIX_SCENES)
    split = load_explicit_scene_split_file_v182b(
        _write_split(tmp_path, training=["sA", "sB", "sZ"])
    )
    with pytest.raises(RuntimeError, match="does not cover"):
        partition_rows_by_explicit_v182b_scene_split(
            rows, split=split, selection_scene_count=2, confirmation_scene_count=2, split_seed=1
        )
    split = load_explicit_scene_split_file_v182b(_write_split(tmp_path, training=["sA"]))
    with pytest.raises(RuntimeError, match="does not cover"):
        partition_rows_by_explicit_v182b_scene_split(
            rows, split=split, selection_scene_count=2, confirmation_scene_count=2, split_seed=1
        )


def test_explicit_split_counts_must_match_the_request(tmp_path):
    rows = _rows(SIX_SCENES)
    split = load_explicit_scene_split_file_v182b(_write_split(tmp_path))
    with pytest.raises(ValueError, match="counts differ"):
        partition_rows_by_explicit_v182b_scene_split(
            rows, split=split, selection_scene_count=3, confirmation_scene_count=1, split_seed=1
        )


def test_explicit_split_requires_both_classes_unless_smoke(tmp_path):
    scenes = dict(SIX_SCENES)
    scenes["sC"] = [0]
    scenes["sD"] = [0, 0]
    rows = _rows(scenes)
    split = load_explicit_scene_split_file_v182b(_write_split(tmp_path))
    with pytest.raises(RuntimeError):
        partition_rows_by_explicit_v182b_scene_split(
            rows, split=split, selection_scene_count=2, confirmation_scene_count=2, split_seed=1
        )
    _, selection, _, protocol = partition_rows_by_explicit_v182b_scene_split(
        rows,
        split=split,
        selection_scene_count=2,
        confirmation_scene_count=2,
        split_seed=1,
        allow_single_class_split=True,
    )
    assert {int(row["decision_label"]) for row in selection} == {0}
    assert protocol["single_class_partition_permitted_for_smoke"] is True


# --------------------------------------------------------------------------
# S2 generator


def test_split_generator_is_deterministic_disjoint_from_old_confirmation_and_covers():
    classes = {f"scene{index:03d}": {0, 1} for index in range(40)}
    old = {f"scene{index:03d}" for index in range(0, 40, 4)}  # 10 old confirmation scenes
    first = splitter.build_split(
        classes_by_scene=classes,
        old_confirmation=old,
        seed=20260919,
        confirmation_count=8,
        selection_count=6,
    )
    second = splitter.build_split(
        classes_by_scene=classes,
        old_confirmation=old,
        seed=20260919,
        confirmation_count=8,
        selection_count=6,
    )
    assert first == second
    checks = splitter.check_split(first, classes_by_scene=classes, old_confirmation=old)
    assert checks["coverage_scene_count"] == 40
    assert not (set(first["confirmation_scenes"]) & old)
    assert len(first["confirmation_scenes"]) == 8
    assert len(first["selection_scenes"]) == 6
    assert len(first["training_scenes"]) == 26
    assert first["training_scenes"] == sorted(first["training_scenes"])
    other = splitter.build_split(
        classes_by_scene=classes,
        old_confirmation=old,
        seed=20260920,
        confirmation_count=8,
        selection_count=6,
    )
    assert other != first


def test_split_generator_refuses_a_selection_scene_without_object_rows():
    classes = {f"scene{index:03d}": {0, 1} for index in range(12)}
    classes["scene011"] = {0}
    old = {"scene000"}
    split = {
        "training_scenes": [f"scene{index:03d}" for index in range(0, 8)],
        "selection_scenes": ["scene008", "scene011"],
        "confirmation_scenes": ["scene009", "scene010"],
    }
    with pytest.raises(AssertionError, match="object-class"):
        splitter.check_split(split, classes_by_scene=classes, old_confirmation=old)


def test_split_generator_refuses_old_new_confirmation_overlap():
    classes = {f"scene{index:03d}": {0, 1} for index in range(12)}
    split = {
        "training_scenes": [f"scene{index:03d}" for index in range(0, 8)],
        "selection_scenes": ["scene008", "scene009"],
        "confirmation_scenes": ["scene010", "scene011"],
    }
    with pytest.raises(AssertionError, match="old and new confirmation"):
        splitter.check_split(
            split, classes_by_scene=classes, old_confirmation={"scene010"}
        )


# --------------------------------------------------------------------------
# trainer surface


def test_trainer_help_lists_both_new_flags_and_they_are_v182b_only():
    help_text = subprocess.run(
        [sys.executable, str(TRAINER), "--help"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "--scene-split-file" in help_text
    assert "--teacher-class-loss-weights" in help_text
    source = TRAINER.read_text(encoding="utf-8")
    assert '"--scene-split-file": args.scene_split_file is not None,' in source
    assert '"--teacher-class-loss-weights": v182b_teacher_class_weighting_active,' in source


def test_trainer_weights_only_the_declared_terms():
    source = TRAINER.read_text(encoding="utf-8")
    assert "ranking = ranking * row_teacher_class_weight" in source
    assert "harmful_override = harmful_override * row_teacher_class_weight" in source
    assert "rescue_emphasis = rescue_emphasis * row_teacher_class_weight" in source
    assert "* (row_ground_loss * row_teacher_class_weight)" in source
    assert "row_decision_loss * row_teacher_class_weight" not in source
    assert "decision_preservation_kl * row_teacher_class_weight" not in source
    assert "gate_sparsity * row_teacher_class_weight" not in source
    # every scaling is guarded so 1.0 leaves the graph untouched:
    # ranking, Ground term of task_loss, harm + rescue (one shared guard)
    assert source.count("if row_teacher_class_weight != 1.0:") == 3
