import json
from pathlib import Path

import pytest

from nav3r.hm3d_split import (
    choose_scene_subset,
    filter_hm3d_cached_index,
    read_scene_list,
    scene_manifest_sha256,
    select_length_stratified_validation,
)


def test_scene_manifest_rejects_duplicates(tmp_path: Path) -> None:
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\nscene-b\nscene-a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate scenes"):
        read_scene_list(str(manifest))


def test_choose_scene_subset_preserves_source_order_and_checks_overlap() -> None:
    available = ["a", "b", "c", "d"]
    assert choose_scene_subset(available, include_scenes=["d", "b"]) == ["b", "d"]
    assert choose_scene_subset(available, exclude_scenes=["b", "d"]) == ["a", "c"]
    with pytest.raises(ValueError, match="both included and excluded"):
        choose_scene_subset(available, include_scenes=["b"], exclude_scenes=["b"])


def test_filter_cached_index_remaps_global_image_ids() -> None:
    result = filter_hm3d_cached_index(
        scenes=["a", "b", "c"],
        sceneids=[0, 0, 1, 1, 1, 2],
        images=["a0", "a1", "b0", "b1", "b2", "c0"],
        start_img_ids=[0, 2, 3, 5],
        scene_img_list=[[0, 1], [2, 3, 4], [5]],
        selected_scenes=["b", "a"],
    )
    scenes, sceneids, images, starts, per_scene = result
    assert scenes == ["b", "a"]
    assert sceneids == [0, 0, 0, 1, 1]
    assert images == ["b0", "b1", "b2", "a0", "a1"]
    assert starts == [0, 1, 3]
    assert per_scene == [[0, 1, 2], [3, 4]]


def test_length_stratified_split_is_deterministic_and_disjoint() -> None:
    counts = {f"scene-{idx:02d}": 10 + idx for idx in range(18)}
    train_a, val_a = select_length_stratified_validation(
        counts, val_count=3, seed="fixed-seed"
    )
    train_b, val_b = select_length_stratified_validation(
        dict(reversed(list(counts.items()))), val_count=3, seed="fixed-seed"
    )
    assert (train_a, val_a) == (train_b, val_b)
    assert len(val_a) == 3
    assert set(train_a).isdisjoint(val_a)
    assert set(train_a) | set(val_a) == set(counts)


def test_committed_hm3d_manifests_match_metadata_and_are_disjoint() -> None:
    split_dir = Path(__file__).resolve().parents[2] / "configs" / "data_splits"
    train = read_scene_list(str(split_dir / "hm3d_nav3r_v1_train.txt"))
    validation = read_scene_list(str(split_dir / "hm3d_nav3r_v1_val.txt"))
    official_test = read_scene_list(str(split_dir / "hm3d_nav3r_v1_test.txt"))
    pose_calibration = read_scene_list(
        str(split_dir / "hm3d_nav3r_v1_pose_calibration.txt")
    )
    metadata = json.loads(
        (split_dir / "hm3d_nav3r_v1.json").read_text(encoding="utf-8")
    )
    assert (
        train is not None
        and validation is not None
        and official_test is not None
        and pose_calibration is not None
    )
    assert len(train) == metadata["train_scenes"] == 51
    assert len(validation) == metadata["validation_scenes"] == 6
    assert len(official_test) == metadata["official_test_scenes"] == 6
    assert set(train).isdisjoint(validation)
    assert set(train).isdisjoint(official_test)
    assert set(validation).isdisjoint(official_test)
    assert scene_manifest_sha256(train) == metadata["train_manifest_sha256"]
    assert (
        scene_manifest_sha256(validation)
        == metadata["validation_manifest_sha256"]
    )
    assert (
        scene_manifest_sha256(official_test)
        == metadata["official_test_manifest_sha256"]
    )
    assert validation == metadata["validation_scene_names"]
    assert len(pose_calibration) == 12
    assert set(pose_calibration).issubset(train)
    assert set(pose_calibration).isdisjoint(validation)
