#!/usr/bin/env python3
"""Build a leakage-safe scene manifest for the PTv3 adapter experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def normalize_scene_id(value: str) -> str:
    scene_id = value
    if scene_id.startswith("hm3d-"):
        scene_id = scene_id[5:]
    for suffix in (".json.gz", ".json", ".npz", ".pth"):
        if scene_id.endswith(suffix):
            scene_id = scene_id[: -len(suffix)]
    # MTU3D stores HM3D training records as ``00000-<11-char-id>.json``,
    # whereas processed_hm3d and Habitat benchmark content use the bare id.
    if len(scene_id) == 17 and scene_id[:5].isdigit() and scene_id[5] == "-":
        scene_id = scene_id[6:]
    return scene_id


def processed_scene_ids(root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for split in ("scans_train", "scans_test"):
        split_root = root / split
        result[split] = {
            normalize_scene_id(path.name)
            for path in split_root.glob("hm3d-*")
            if (path / "color").is_dir() and (path / "cam").is_dir()
        }
    return result


def annotation_scene_ids(root: Path, *, train_only: bool) -> set[str]:
    ids: set[str] = set()
    if not root.is_dir():
        return ids
    for path in root.rglob("*.json"):
        lowered_parts = {part.lower() for part in path.parts}
        is_train = "train" in lowered_parts
        is_heldout = bool(
            lowered_parts
            & {
                "val",
                "val_seen",
                "val_seen_synonyms",
                "val_unseen",
                "test",
                "test_seen",
                "test_unseen",
            }
        )
        # JSON files below hm3d-refer are ID conversion metadata, not an
        # evaluation split.  Classifying every non-train JSON as held out made
        # all official training scenes appear leaked.
        if train_only and not is_train:
            continue
        if not train_only and not is_heldout:
            continue
        candidate = normalize_scene_id(path.name)
        # HM3D ids are eleven alpha-numeric characters.  Filtering here avoids
        # treating files such as train.json and scanrefer.json as scene ids.
        if len(candidate) == 11 and candidate.isalnum():
            ids.add(candidate)
    return ids


def reserved_benchmark_scene_ids(root: Path) -> set[str]:
    ids: set[str] = set()
    if not root.is_dir():
        return ids
    for path in root.rglob("*.json.gz"):
        # The benchmark bundle also contains official training episodes.  They
        # are supervision, not held-out evaluation data, and must not be
        # mislabeled as reserved.  Every non-train content split remains held
        # out (val, val_seen, val_unseen, test, and future split names).
        relative_parts = {part.lower() for part in path.relative_to(root).parts}
        if "train" in relative_parts:
            continue
        candidate = normalize_scene_id(path.name)
        if len(candidate) == 11 and candidate.isalnum():
            ids.add(candidate)
    return ids


def validate_validation_scene_ids(
    requested: list[str],
    *,
    reserved: set[str],
    available_processed: set[str],
    selected_train: set[str],
) -> list[str]:
    """Validate an explicit, scene-disjoint offline validation panel."""

    validation = [normalize_scene_id(value) for value in requested]
    if len(validation) != len(set(validation)):
        raise ValueError("Validation scene IDs must be unique")
    not_reserved = sorted(set(validation) - reserved)
    if not_reserved:
        raise ValueError(
            f"Validation scenes are not in an official held-out split: {not_reserved}"
        )
    unavailable = sorted(set(validation) - available_processed)
    if unavailable:
        raise ValueError(
            f"Validation scenes lack processed RGB-D input: {unavailable}"
        )
    overlap = sorted(set(validation) & selected_train)
    if overlap:
        raise ValueError(f"Training/validation scene overlap: {overlap}")
    return validation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-hm3d", type=Path, default=Path("data/processed_hm3d")
    )
    parser.add_argument(
        "--embodied-vle",
        type=Path,
        default=Path("runtime/ptv3/data/extracted/embodied_scan_vle_data"),
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("runtime/ptv3/data/extracted/embodied_bench_data"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/ptv3/alignment_manifest.json"),
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--validation-processed-hm3d",
        type=Path,
        default=None,
        help="Optional processed RGB-D root used to validate held-out scenes.",
    )
    parser.add_argument(
        "--validation-scene-id",
        action="append",
        default=[],
        help="Explicit held-out scene ID; repeat for a multi-scene panel.",
    )
    args = parser.parse_args()

    processed = processed_scene_ids(args.processed_hm3d)
    vle_train = annotation_scene_ids(args.embodied_vle, train_only=True)
    vle_non_train = annotation_scene_ids(args.embodied_vle, train_only=False)
    reserved = reserved_benchmark_scene_ids(args.benchmark) | vle_non_train
    eligible = sorted((processed["scans_train"] & vle_train) - reserved)
    selected = eligible[: max(0, int(args.limit))]
    overlap = sorted(set(selected) & reserved)
    if overlap:
        raise RuntimeError(f"Training/benchmark scene leakage detected: {overlap}")
    validation = []
    if args.validation_scene_id:
        validation_root = args.validation_processed_hm3d or args.processed_hm3d
        validation_processed = processed_scene_ids(validation_root)
        validation = validate_validation_scene_ids(
            args.validation_scene_id,
            reserved=reserved,
            available_processed=(
                validation_processed["scans_train"]
                | validation_processed["scans_test"]
            ),
            selected_train=set(selected),
        )

    payload = {
        "schema": "nav3r-ptv3-mtu3d-alignment/v1",
        "training_policy": "processed_hm3d AND official_vle_train MINUS held-out val/test benchmark scenes",
        "counts": {
            "processed_train": len(processed["scans_train"]),
            "processed_test": len(processed["scans_test"]),
            "official_vle_train": len(vle_train),
            "reserved_heldout_validation_or_test": len(reserved),
            "eligible_train": len(eligible),
            "selected_train": len(selected),
        },
        "selected_train_scene_ids": selected,
        "validation_scene_ids": validation,
        "reserved_scene_ids": sorted(reserved),
        "leakage_check_passed": not overlap,
        "notes": [
            "Only these selected scenes may be used to fit the new PTv3 adapter.",
            "The wcojb4TFT35 smoke scene is benchmark-reserved and is never eligible.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not selected:
        raise SystemExit("No aligned leakage-safe training scenes were found")


if __name__ == "__main__":
    main()
