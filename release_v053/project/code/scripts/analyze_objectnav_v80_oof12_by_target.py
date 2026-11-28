#!/usr/bin/env python3
"""Stratify frozen v80 OOF decisions by observable-object/frontier teacher type."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np


SEEDS = (42, 123, 777)
FOLDS = (1, 2, 3, 4)
CONDITIONS = (
    "baseline",
    "correct",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
)


def read_labels(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_identity: dict[str, dict[str, Any]] = {}
    per_scene: collections.Counter[str] = collections.Counter()
    for row in rows:
        identity = f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
        if identity in by_identity:
            raise RuntimeError("teacher labels contain a duplicate decision identity")
        by_identity[identity] = row
        per_scene[str(row["scene_id"])] += 1
    counts = np.asarray(list(per_scene.values()), dtype=np.int64)
    report = {
        "row_count": len(rows),
        "unique_identity_count": len(by_identity),
        "scene_count": len(per_scene),
        "object_teacher_count": sum(
            int(row["decision_label"]) == 1 for row in rows
        ),
        "frontier_teacher_count": sum(
            int(row["decision_label"]) == 0 for row in rows
        ),
        "rows_per_scene": {
            "minimum": int(counts.min()),
            "median": float(np.median(counts)),
            "maximum": int(counts.max()),
            "histogram": {
                str(value): int(count)
                for value, count in sorted(collections.Counter(counts.tolist()).items())
            },
        },
    }
    return by_identity, report


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_count": len(rows),
        "scene_count": len({str(row["scene"]) for row in rows}),
        "ground_accuracy": float(
            np.mean([float(row["ground_correct"]) for row in rows])
        ),
        "decision_accuracy": float(
            np.mean([float(row["decision_correct"]) for row in rows])
        ),
        "joint_accuracy": float(
            np.mean([float(row["joint_correct"]) for row in rows])
        ),
        "mean_loss": float(np.mean([float(row["loss"]) for row in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels, label_report = read_labels(args.labels)
    seeds: dict[str, Any] = {}
    identity_reference: set[str] | None = None
    for seed in SEEDS:
        records = {condition: [] for condition in CONDITIONS}
        for fold in FOLDS:
            path = (
                args.experiment_root
                / f"phase2_v80_seed{seed}_fold{fold}"
                / "final_causal_records.jsonl"
            )
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                records[str(row.pop("condition"))].append(row)
        current = {str(row["identity"]) for row in records["correct"]}
        if identity_reference is None:
            identity_reference = current
        elif current != identity_reference:
            raise RuntimeError("seeds do not use identical OOF decision identities")
        if not current.issubset(labels):
            raise RuntimeError("OOF decision lacks a teacher label")
        by_condition: dict[str, Any] = {}
        for condition, values in records.items():
            if {str(row["identity"]) for row in values} != current:
                raise RuntimeError(f"{condition} has a different identity set")
            by_condition[condition] = {
                name: summarize(
                    [
                        row
                        for row in values
                        if int(labels[str(row["identity"])]["decision_label"])
                        == label
                    ]
                )
                for label, name in ((0, "frontier_teacher"), (1, "object_teacher"))
            }
        seeds[str(seed)] = {"conditions": by_condition}
    output = {
        "schema": "nav3r-objectnav-v80-oof12-target-type-diagnostic/v82",
        "status": "complete",
        "role": "post-hoc diagnostic; not used for checkpoint or formal gate selection",
        "teacher_observability": {
            "frontier_teacher": (
                "exact minimum-goal-geodesic frontier uses hidden train-only goal "
                "coordinates and is not fully observable from current evidence"
            ),
            "object_teacher": (
                "teacher-positive object is inside the fixed observable viewpoint radius"
            ),
        },
        "label_inventory": label_report,
        "oof_identity_count": len(identity_reference or ()),
        "seeds": seeds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "output": str(args.output)}))


if __name__ == "__main__":
    main()
