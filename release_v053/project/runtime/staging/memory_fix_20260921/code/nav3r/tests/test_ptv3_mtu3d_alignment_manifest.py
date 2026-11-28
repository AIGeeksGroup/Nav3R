from pathlib import Path

from scripts.build_ptv3_mtu3d_alignment_manifest import (
    annotation_scene_ids,
    normalize_scene_id,
    processed_scene_ids,
    reserved_benchmark_scene_ids,
    validate_validation_scene_ids,
)


def test_scene_id_normalization() -> None:
    assert normalize_scene_id("hm3d-wcojb4TFT35") == "wcojb4TFT35"
    assert normalize_scene_id("wcojb4TFT35.json.gz") == "wcojb4TFT35"
    assert normalize_scene_id("00135-HeSYRw7eMtG.json") == "HeSYRw7eMtG"


def test_alignment_sources_are_split_and_detected(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    for split, scene in (("scans_train", "ABCdef12345"), ("scans_test", "XYZdef12345")):
        root = processed / split / f"hm3d-{scene}"
        (root / "color").mkdir(parents=True)
        (root / "cam").mkdir()
    vle = tmp_path / "vle"
    (vle / "goat" / "train").mkdir(parents=True)
    (vle / "goat" / "val_seen").mkdir(parents=True)
    (vle / "goat" / "train" / "00135-ABCdef12345.json").write_text("{}")
    (vle / "goat" / "val_seen" / "XYZdef12345.json").write_text("{}")
    metadata = vle / "hm3d-refer" / "sceneverse-to-hm3d-raw-id-convert"
    metadata.mkdir(parents=True)
    (metadata / "00999-METAdef1234.json").write_text("{}")
    benchmark = tmp_path / "bench" / "goat" / "val_unseen" / "content"
    benchmark.mkdir(parents=True)
    (benchmark / "ABCdef12345.json.gz").write_bytes(b"")
    benchmark_train = tmp_path / "bench" / "goat" / "train" / "content"
    benchmark_train.mkdir(parents=True)
    (benchmark_train / "XYZdef12345.json.gz").write_bytes(b"")

    assert processed_scene_ids(processed)["scans_train"] == {"ABCdef12345"}
    assert annotation_scene_ids(vle, train_only=True) == {"ABCdef12345"}
    assert annotation_scene_ids(vle, train_only=False) == {"XYZdef12345"}
    assert reserved_benchmark_scene_ids(tmp_path / "bench") == {"ABCdef12345"}


def test_explicit_validation_panel_is_reserved_available_and_disjoint() -> None:
    result = validate_validation_scene_ids(
        ["hm3d-VALscene1234"],
        reserved={"VALscene1234"},
        available_processed={"VALscene1234"},
        selected_train={"TRAINscene12"},
    )
    assert result == ["VALscene1234"]


def test_explicit_validation_panel_rejects_training_overlap() -> None:
    try:
        validate_validation_scene_ids(
            ["SAMEscene123"],
            reserved={"SAMEscene123"},
            available_processed={"SAMEscene123"},
            selected_train={"SAMEscene123"},
        )
    except ValueError as error:
        assert "overlap" in str(error)
    else:
        raise AssertionError("Expected validation leakage to be rejected")
