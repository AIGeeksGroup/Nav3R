#!/usr/bin/env python3
"""Audit how the per-scene decision cap changes HM3D train supervision."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    choose_scene_oof_split,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
)


CAPS = (5, 10, 20, 32, 48, 64, 96, 1000000)


def class_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    objects = sum(int(row["decision_label"]) == 1 for row in rows)
    frontiers = len(rows) - objects
    decisions = np.asarray([int(row["decision_index"]) for row in rows])
    return {
        "rows": len(rows),
        "object": objects,
        "frontier": frontiers,
        "object_fraction": float(objects / len(rows)),
        "decision_index": {
            "minimum": int(decisions.min()),
            "median": float(np.median(decisions)),
            "p90": float(np.percentile(decisions, 90)),
            "maximum": int(decisions.max()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identities = {
        (str(row["episode_identity_sha256"]), int(row["decision_index"]))
        for row in rows
    }
    if len(identities) != len(rows):
        raise RuntimeError("training labels contain duplicate decision identities")
    missing_caches = [
        str(row["training_cache_path"])
        for row in rows
        if not Path(str(row["training_cache_path"])).is_file()
    ]
    per_scene_full = collections.Counter(str(row["scene_id"]) for row in rows)
    caps: dict[str, Any] = {}
    selected_identity_sets: dict[int, set[tuple[str, int]]] = {}
    for cap in CAPS:
        selected = cap_rows_per_scene_episode_balanced(rows, cap)
        selected_identity_sets[cap] = {
            (str(row["episode_identity_sha256"]), int(row["decision_index"]))
            for row in selected
        }
        per_scene = np.asarray(
            list(collections.Counter(str(row["scene_id"]) for row in selected).values())
        )
        folds = {}
        for fold in range(5):
            training, selection, external, protocol = choose_scene_oof_split(
                selected, 5, fold
            )
            folds[str(fold)] = {
                "protocol": protocol,
                "training": class_counts(training),
                "selection": class_counts(selection),
                "external": class_counts(external),
            }
        caps[str(cap)] = {
            "effective_name": "all" if cap >= 1000000 else str(cap),
            "selected": class_counts(selected),
            "retained_fraction": float(len(selected) / len(rows)),
            "rows_per_scene": {
                "minimum": int(per_scene.min()),
                "median": float(np.median(per_scene)),
                "maximum": int(per_scene.max()),
            },
            "folds": folds,
        }
    nested = {
        f"{left}_subset_of_{right}": selected_identity_sets[left].issubset(
            selected_identity_sets[right]
        )
        for left, right in zip(CAPS[:-1], CAPS[1:])
    }
    output = {
        "schema": "nav3r-objectnav-training-cap-distribution-audit/v83",
        "status": "pass" if not missing_caches else "fail",
        "labels": str(args.labels),
        "full": class_counts(rows),
        "scene_count": len(per_scene_full),
        "full_rows_per_scene": {
            "minimum": min(per_scene_full.values()),
            "median": float(np.median(list(per_scene_full.values()))),
            "maximum": max(per_scene_full.values()),
        },
        "all_training_caches_exist": not missing_caches,
        "missing_training_cache_count": len(missing_caches),
        "cap_selection_nested": nested,
        "caps": caps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
