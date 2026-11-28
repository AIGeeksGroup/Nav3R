#!/usr/bin/env python3
"""Deterministic one-shot v182b scene split file (E3b/E4b "S2").

Inputs: the teacher label file (scene universe = every scene present in its
rows), one or more completed v182b training reports whose declared
``confirmation_scenes`` must be excluded from the NEW confirmation set, a seed
and the two held-out counts.

Rule (recorded in the file as ``partition_rule``):
  1. universe  = sorted(set(scene_id of every label row));
  2. eligible  = universe minus every old confirmation scene (from the given
     reports, union), i.e. only old training/selection scenes may become
     confirmation scenes;
  3. random.Random(seed).sample(sorted(eligible), confirmation_count) -> new
     confirmation scenes;
  4. random.Random(seed + 1).sample(sorted(universe - confirmation),
     selection_count) -> selection scenes (old confirmation scenes ARE eligible
     for selection/training);
  5. training = the rest.  Lists are written sorted.

Assertions: old confirmation ∩ new confirmation == ∅, the three lists are
pairwise disjoint and cover the universe exactly once, every list has both
teacher classes (decision_label 0/1) and every selection scene contains at
least one object-class row (so a frontier weight of 0 cannot empty a selection
scene).  The JSON is written with sorted keys and a trailing newline; a
``.sha256`` side file holds its digest.  Re-running with the same inputs
reproduces the same bytes.

The consumer is ``train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py
--scene-split-file`` (objectnav_v182b_* only); it re-validates disjointness
and coverage against the label rows itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

SCHEMA = "nav3r-v182b-explicit-scene-split/v1"
PARTITION_RULE = (
    "seeded_sample_confirmation_from_scenes_outside_old_confirmation_then_"
    "seeded_sample_selection_from_remainder_then_training_rest"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_label_scenes(path: Path) -> tuple[dict[str, set[int]], int]:
    classes_by_scene: dict[str, set[int]] = {}
    rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows += 1
            classes_by_scene.setdefault(str(row["scene_id"]), set()).add(
                int(row["decision_label"])
            )
    if not classes_by_scene:
        raise SystemExit(f"no label rows in {path}")
    return classes_by_scene, rows


def read_old_confirmation(paths: list[Path]) -> tuple[set[str], list[dict]]:
    old: set[str] = set()
    provenance = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        scenes = report.get("confirmation_scenes")
        if not isinstance(scenes, list) or not scenes:
            raise SystemExit(f"{path} has no non-empty confirmation_scenes")
        old |= {str(scene) for scene in scenes}
        provenance.append(
            {
                "report": str(path),
                "report_sha256": sha256_file(path),
                "confirmation_scene_count": len(scenes),
                "split_protocol": report.get("split_protocol"),
            }
        )
    return old, provenance


def build_split(
    *,
    classes_by_scene: dict[str, set[int]],
    old_confirmation: set[str],
    seed: int,
    confirmation_count: int,
    selection_count: int,
) -> dict[str, list[str]]:
    universe = sorted(classes_by_scene)
    missing_old = sorted(old_confirmation - set(universe))
    if missing_old:
        raise SystemExit(
            f"old confirmation scenes absent from the label file: {missing_old}"
        )
    eligible_confirmation = sorted(set(universe) - old_confirmation)
    if confirmation_count < 1 or confirmation_count > len(eligible_confirmation):
        raise SystemExit(
            f"confirmation_count {confirmation_count} not in 1..{len(eligible_confirmation)}"
        )
    confirmation = sorted(
        random.Random(int(seed)).sample(eligible_confirmation, confirmation_count)
    )
    remainder = sorted(set(universe) - set(confirmation))
    if selection_count < 1 or selection_count >= len(remainder):
        raise SystemExit(
            f"selection_count {selection_count} must leave >= 1 training scene"
        )
    selection = sorted(
        random.Random(int(seed) + 1).sample(remainder, selection_count)
    )
    training = sorted(set(remainder) - set(selection))
    return {
        "training_scenes": training,
        "selection_scenes": selection,
        "confirmation_scenes": confirmation,
    }


def check_split(
    split: dict[str, list[str]],
    *,
    classes_by_scene: dict[str, set[int]],
    old_confirmation: set[str],
) -> dict[str, object]:
    training = set(split["training_scenes"])
    selection = set(split["selection_scenes"])
    confirmation = set(split["confirmation_scenes"])
    universe = set(classes_by_scene)
    assert not (training & selection), "training/selection overlap"
    assert not (training & confirmation), "training/confirmation overlap"
    assert not (selection & confirmation), "selection/confirmation overlap"
    assert training | selection | confirmation == universe, "coverage differs"
    assert len(training) + len(selection) + len(confirmation) == len(universe)
    assert not (old_confirmation & confirmation), "old and new confirmation overlap"
    for name, part in (
        ("training", training),
        ("selection", selection),
        ("confirmation", confirmation),
    ):
        classes = set().union(*(classes_by_scene[scene] for scene in part))
        assert classes == {0, 1}, f"{name} lacks a teacher class: {sorted(classes)}"
    selection_without_object = sorted(
        scene for scene in selection if 1 not in classes_by_scene[scene]
    )
    assert not selection_without_object, (
        f"selection scenes without an object-class row: {selection_without_object}"
    )
    return {
        "old_confirmation_new_confirmation_overlap": 0,
        "coverage_scene_count": len(universe),
        "pairwise_disjoint": True,
        "every_partition_has_both_teacher_classes": True,
        "every_selection_scene_has_an_object_row": True,
        "old_confirmation_scenes_reassigned_to": {
            "training": len(old_confirmation & training),
            "selection": len(old_confirmation & selection),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument(
        "--old-confirmation-report",
        type=Path,
        action="append",
        required=True,
        help="completed v182b training_report.json (key confirmation_scenes); repeatable",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--confirmation-scene-count", type=int, required=True)
    parser.add_argument("--selection-scene-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-scene-count",
        type=int,
        default=None,
        help="assert the label universe has exactly this many scenes",
    )
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing output only when the bytes are identical",
    )
    args = parser.parse_args()

    classes_by_scene, row_count = read_label_scenes(args.label)
    if args.expected_scene_count is not None and (
        len(classes_by_scene) != args.expected_scene_count
    ):
        raise SystemExit(
            f"label universe has {len(classes_by_scene)} scenes, expected "
            f"{args.expected_scene_count}"
        )
    old_confirmation, provenance = read_old_confirmation(args.old_confirmation_report)
    split = build_split(
        classes_by_scene=classes_by_scene,
        old_confirmation=old_confirmation,
        seed=args.seed,
        confirmation_count=args.confirmation_scene_count,
        selection_count=args.selection_scene_count,
    )
    checks = check_split(
        split, classes_by_scene=classes_by_scene, old_confirmation=old_confirmation
    )
    document = {
        "schema": SCHEMA,
        "split_seed_note": (
            f"generated by make_v182b_scene_split.py with seed {args.seed} "
            f"(confirmation sample: Random({args.seed}); selection sample: "
            f"Random({args.seed + 1})); the trainer's --split-seed is informational "
            "only when this file is given"
        ) + (f"; {args.note}" if args.note else ""),
        "generator": "scripts/make_v182b_scene_split.py",
        "partition_rule": PARTITION_RULE,
        "seed": int(args.seed),
        "label_path": str(args.label),
        "label_sha256": sha256_file(args.label),
        "label_row_count": row_count,
        "scene_count": len(classes_by_scene),
        "old_confirmation_sources": provenance,
        "old_confirmation_scenes": sorted(old_confirmation),
        "counts": {
            "training": len(split["training_scenes"]),
            "selection": len(split["selection_scenes"]),
            "confirmation": len(split["confirmation_scenes"]),
        },
        "checks": checks,
        "training_scenes": split["training_scenes"],
        "selection_scenes": split["selection_scenes"],
        "confirmation_scenes": split["confirmation_scenes"],
    }
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = sha256_bytes(payload)
    if args.output.exists():
        existing = args.output.read_bytes()
        if existing != payload and not args.overwrite:
            raise SystemExit(f"{args.output} exists with different content; refusing")
        if existing != payload:
            raise SystemExit(
                f"{args.output} exists with different content; --overwrite only "
                "permits identical bytes"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    sha_path = args.output.with_suffix(args.output.suffix + ".sha256")
    sha_path.write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    summary = {
        "output": str(args.output),
        "sha256": digest,
        "scene_count": len(classes_by_scene),
        "counts": document["counts"],
        "old_confirmation_count": len(old_confirmation),
        "old_new_confirmation_overlap": len(
            old_confirmation & set(split["confirmation_scenes"])
        ),
        "checks": checks,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
