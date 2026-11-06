#!/usr/bin/env python3
"""Profile which frozen-decision rows can contribute to ObjectNav joint accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    choose_scene_oof_split,
    read_labels,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
)


def profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = []
    for row in rows:
        payload = torch.load(
            Path(str(row["training_cache_path"])),
            map_location="cpu",
            weights_only=False,
        )
        batch = payload["batch"]
        decision_logits = payload["baseline_decision_logits"].float()
        ground_logits = payload["baseline_ground_logits"].float()
        decision_target = int(row["decision_label"])
        decision_prediction = int(decision_logits.argmax(-1).item())
        valid = batch["query_pad_masks"].bool()
        real = batch["real_obj_pad_masks"].bool()
        target_class = real if decision_target == 1 else ((~real) & valid)
        ground_prediction = int(
            ground_logits.masked_fill(~target_class, -torch.inf).argmax(-1).item()
        )
        positives = {
            int(value)
            for value in row.get(
                "target_candidate_indices", [row["target_candidate_index"]]
            )
        }
        ground_correct = int(ground_prediction in positives)
        decision_correct = int(decision_prediction == decision_target)
        records.append(
            {
                "scene": str(row["scene_id"]),
                "decision_target": decision_target,
                "decision_correct": decision_correct,
                "ground_correct": ground_correct,
                "joint_correct": decision_correct * ground_correct,
                "candidate_count": int(row["candidate_count"]),
            }
        )
    decision_correct_rows = [row for row in records if row["decision_correct"]]
    decision_wrong_rows = [row for row in records if not row["decision_correct"]]

    def mean(name: str, values: list[dict[str, Any]]) -> float | None:
        return (
            float(np.mean([row[name] for row in values])) if values else None
        )

    by_target = {}
    for target, label in ((0, "frontier"), (1, "object")):
        subset = [row for row in records if row["decision_target"] == target]
        correct_subset = [row for row in subset if row["decision_correct"]]
        by_target[label] = {
            "rows": len(subset),
            "decision_accuracy": mean("decision_correct", subset),
            "ground_accuracy": mean("ground_correct", subset),
            "joint_accuracy": mean("joint_correct", subset),
            "ground_accuracy_given_decision_correct": mean(
                "ground_correct", correct_subset
            ),
        }
    return {
        "rows": len(records),
        "scenes": len({row["scene"] for row in records}),
        "decision_correct_rows": len(decision_correct_rows),
        "decision_wrong_rows": len(decision_wrong_rows),
        "decision_wrong_share": len(decision_wrong_rows) / len(records),
        "decision_accuracy": mean("decision_correct", records),
        "ground_accuracy": mean("ground_correct", records),
        "joint_accuracy": mean("joint_correct", records),
        "ground_accuracy_given_decision_correct": mean(
            "ground_correct", decision_correct_rows
        ),
        "ground_accuracy_given_decision_wrong": mean(
            "ground_correct", decision_wrong_rows
        ),
        "candidate_count_mean": mean("candidate_count", records),
        "candidate_count_median": float(
            np.median([row["candidate_count"] for row in records])
        ),
        "by_teacher_target": by_target,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    args = parser.parse_args()

    rows = cap_rows_per_scene_episode_balanced(
        read_labels([args.label]), args.maximum_decisions_per_scene
    )
    training, selection, external, protocol = choose_scene_oof_split(
        rows, args.fold_count, args.fold_index
    )
    report = {
        "schema": "nav3r-objectnav-joint-trainability-audit/v101",
        "status": "pass",
        "grain": "one frozen-MTU3D online decision cache",
        "intended_use": (
            "quantify ground-loss rows that cannot affect joint accuracy when "
            "the decision branch is frozen"
        ),
        "split_protocol": protocol,
        "training": profile(training),
        "selection": profile(selection),
        "external": profile(external),
        "formal_hm3d_validation_touched": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
