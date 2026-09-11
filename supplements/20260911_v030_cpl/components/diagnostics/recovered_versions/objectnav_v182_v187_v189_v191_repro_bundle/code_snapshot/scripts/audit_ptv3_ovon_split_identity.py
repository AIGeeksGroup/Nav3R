#!/usr/bin/env python3
"""Freeze and audit the real OVON decision identities before model evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
    decision_identity,
    decision_identity_sha256,
    disjoint_balanced_decision_splits,
    load_ovon_decisions,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_counts(samples: list[dict[str, Any]]) -> dict[str, int]:
    object_count = sum(bool(sample["is_object_decision"]) for sample in samples)
    return {
        "object": int(object_count),
        "frontier": int(len(samples) - object_count),
        "total": int(len(samples)),
    }


def assert_two_class(name: str, samples: list[dict[str, Any]]) -> None:
    counts = class_counts(samples)
    if counts["total"] >= 2 and (counts["object"] == 0 or counts["frontier"] == 0):
        raise RuntimeError(f"{name} is single-class: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alignment-manifest", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--vle-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--train-decisions", type=int, default=128)
    parser.add_argument("--selection-decisions", type=int, default=32)
    parser.add_argument("--validation-prefix", type=int, default=256)
    parser.add_argument("--validation-decisions", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.alignment_manifest.read_text(encoding="utf-8"))
    records = []
    global_identities: dict[str, set[tuple[str, int, int]]] = {}
    for split_name, scene_ids in (
        ("train", manifest["selected_train_scene_ids"]),
        ("validation", manifest["validation_scene_ids"]),
    ):
        for scene_id in scene_ids:
            if split_name == "train":
                conversion_path = (
                    args.processed_root
                    / "scans_train"
                    / f"hm3d-{scene_id}"
                    / "conversion_manifest.json"
                )
                conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
                official_id = str(conversion["source_official_scene_id"])
                annotation_split = "train"
            else:
                matches = sorted(args.feature_root.glob(f"*-{scene_id}_*.pth"))
                if not matches:
                    raise FileNotFoundError(f"No feature files for {scene_id}")
                official_id = matches[0].name.split("_")[0]
                conversion_path = None
                annotation_split = "val_seen"
            feature_paths = sorted(args.feature_root.glob(f"{official_id}_*.pth"))
            if not feature_paths:
                raise FileNotFoundError(f"No feature files for {official_id}")
            visible_ids: set[int] = set()
            feature_audit = []
            for feature_path in feature_paths:
                payload = torch.load(feature_path, map_location="cpu", weights_only=False)
                if not isinstance(payload, dict):
                    raise TypeError(f"Unexpected feature payload: {feature_path}")
                visible_ids.update(int(value) for value in payload)
                feature_audit.append(
                    {
                        "path": str(feature_path),
                        "sha256": sha256_file(feature_path),
                        "object_id_count": len(payload),
                    }
                )
            annotation_path = args.vle_root / annotation_split / f"{official_id}.json"
            all_samples = load_ovon_decisions(
                annotation_path,
                visible_feature_ids=visible_ids,
                limit=0,
            )
            if split_name == "train":
                reported, heldout = disjoint_balanced_decision_splits(
                    all_samples,
                    (args.train_decisions, args.selection_decisions),
                )
                split_samples = {"training": reported, "selection": heldout}
            else:
                prefix, reported = disjoint_balanced_decision_splits(
                    all_samples,
                    (args.validation_prefix, args.validation_decisions),
                )
                split_samples = {
                    "diagnostic_prefix": prefix,
                    "reported_validation": reported,
                }
            for sample_name, samples in split_samples.items():
                assert_two_class(f"{scene_id}:{sample_name}", samples)
            identity_sets = {
                name: {decision_identity(sample) for sample in samples}
                for name, samples in split_samples.items()
            }
            names = list(identity_sets)
            for left_index, left in enumerate(names):
                for right in names[left_index + 1 :]:
                    if not identity_sets[left].isdisjoint(identity_sets[right]):
                        raise RuntimeError(f"{scene_id}:{left}/{right} overlap")
            global_identities[f"{split_name}:{scene_id}"] = {
                decision_identity(sample) for sample in all_samples
            }
            records.append(
                {
                    "split": split_name,
                    "scene_id": scene_id,
                    "official_id": official_id,
                    "conversion_manifest": (
                        None
                        if conversion_path is None
                        else {
                            "path": str(conversion_path),
                            "sha256": sha256_file(conversion_path),
                        }
                    ),
                    "annotation": {
                        "path": str(annotation_path),
                        "sha256": sha256_file(annotation_path),
                    },
                    "features": feature_audit,
                    "visible_object_id_count": len(visible_ids),
                    "all_valid_decisions": class_counts(all_samples),
                    "splits": {
                        name: {
                            "counts": class_counts(samples),
                            "identity_sha256": decision_identity_sha256(samples),
                            "identities": [list(decision_identity(sample)) for sample in samples],
                        }
                        for name, samples in split_samples.items()
                    },
                }
            )

    train_scene_ids = {
        key.split(":", 1)[1]
        for key in global_identities
        if key.startswith("train:")
    }
    validation_scene_ids = {
        key.split(":", 1)[1]
        for key in global_identities
        if key.startswith("validation:")
    }
    if not train_scene_ids.isdisjoint(validation_scene_ids):
        raise RuntimeError("Training and validation scene IDs overlap")

    output = {
        "schema": "nav3r-ptv3-ovon-split-identity-audit/v1",
        "status": "passed",
        "alignment_manifest": {
            "path": str(args.alignment_manifest),
            "sha256": sha256_file(args.alignment_manifest),
        },
        "limits": {
            "train_decisions": args.train_decisions,
            "selection_decisions": args.selection_decisions,
            "validation_prefix": args.validation_prefix,
            "validation_decisions": args.validation_decisions,
        },
        "joint_stratification": True,
        "every_reported_split_has_both_classes": True,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen audit: {args.output}")
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
