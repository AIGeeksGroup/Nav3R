#!/usr/bin/env python3
"""Explain strict offline MTU3D ObjectNav grounding/joint accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    choose_scene_split,
    load_payload,
    read_labels,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    return {
        "count": len(rows),
        "ground_accuracy": float(np.mean([row["ground_correct"] for row in rows])),
        "decision_accuracy": float(
            np.mean([row["decision_correct"] for row in rows])
        ),
        "joint_accuracy": float(np.mean([row["joint_correct"] for row in rows])),
        "mean_class_random_any_positive_accuracy": float(
            np.mean([row["random_any_positive"] for row in rows])
        ),
        "mean_teacher_class_candidate_count": float(
            np.mean([row["teacher_class_candidates"] for row in rows])
        ),
        "median_teacher_class_candidate_count": float(
            np.median([row["teacher_class_candidates"] for row in rows])
        ),
        "p90_teacher_class_candidate_count": float(
            np.quantile([row["teacher_class_candidates"] for row in rows], 0.9)
        ),
        "mean_positive_count": float(
            np.mean([row["positive_count"] for row in rows])
        ),
        "median_best_positive_rank_within_teacher_class": float(
            np.median([row["best_positive_rank"] for row in rows])
        ),
        "p90_best_positive_rank_within_teacher_class": float(
            np.quantile([row["best_positive_rank"] for row in rows], 0.9)
        ),
    }


def main() -> None:
    args = parse_args()
    rows = cap_rows_per_scene_episode_balanced(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    _, selection = choose_scene_split(rows, args.selection_scene_count)
    records: list[dict[str, Any]] = []
    checkpoint_hashes = set()
    for row in selection:
        payload = load_payload(row)
        checkpoint_hashes.add(
            str(payload["frozen_checkpoint_sha256"]["mtu3d_stage2"])
        )
        batch = payload["batch"]
        valid = batch["query_pad_masks"].bool()
        real = batch["real_obj_pad_masks"].bool()
        teacher_decision = int(row["decision_label"])
        teacher_class = real if teacher_decision == 1 else ((~real) & valid)
        positive = torch.zeros_like(valid)
        positive[0, [int(value) for value in row["target_candidate_indices"]]] = True
        ground = payload["baseline_ground_logits"].float()
        decision = payload["baseline_decision_logits"].float()
        prediction = int(
            ground.masked_fill(~teacher_class, -torch.inf).argmax(-1).item()
        )
        decision_prediction = int(decision.argmax(-1).item())
        class_indices = torch.where(teacher_class[0])[0]
        class_scores = ground[0, class_indices]
        positive_scores = ground[positive]
        best_positive = positive_scores.max()
        best_positive_rank = int((class_scores > best_positive).sum().item()) + 1
        ground_correct = int(bool(positive[0, prediction]))
        decision_correct = int(decision_prediction == teacher_decision)
        class_count = int(teacher_class.sum().item())
        positive_count = int(positive.sum().item())
        records.append(
            {
                "scene": str(row["scene_id"]),
                "category": str(row["object_category"]),
                "teacher_decision": teacher_decision,
                "decision_prediction": decision_prediction,
                "ground_correct": ground_correct,
                "decision_correct": decision_correct,
                "joint_correct": ground_correct * decision_correct,
                "teacher_class_candidates": class_count,
                "positive_count": positive_count,
                "random_any_positive": positive_count / class_count,
                "best_positive_rank": best_positive_rank,
            }
        )
    overall = summarize(records)
    ground = overall["ground_accuracy"]
    decision = overall["decision_accuracy"]
    result = {
        "schema": "nav3r-objectnav-baseline-ground-joint-diagnostic/v121",
        "role": "strict_teacher_conditioned_offline_diagnostic_not_sr_spl",
        "record_count": len(records),
        "scene_count": len({row["scene"] for row in records}),
        "mtu3d_stage2_checkpoint_sha256": sorted(checkpoint_hashes),
        "overall": overall,
        "independence_product_ground_times_decision": ground * decision,
        "observed_joint_minus_independence_product": (
            overall["joint_accuracy"] - ground * decision
        ),
        "ground_given_decision_correct": float(
            np.mean(
                [row["ground_correct"] for row in records if row["decision_correct"]]
            )
        ),
        "ground_given_decision_wrong": float(
            np.mean(
                [
                    row["ground_correct"]
                    for row in records
                    if not row["decision_correct"]
                ]
            )
        ),
        "decision_confusion_teacher_rows_prediction_columns": [
            [
                sum(
                    row["teacher_decision"] == teacher
                    and row["decision_prediction"] == prediction
                    for row in records
                )
                for prediction in (0, 1)
            ]
            for teacher in (0, 1)
        ],
        "by_teacher_class": {
            "frontier": summarize(
                [row for row in records if row["teacher_decision"] == 0]
            ),
            "object": summarize(
                [row for row in records if row["teacher_decision"] == 1]
            ),
        },
        "by_goal_category": {
            category: summarize(
                [row for row in records if row["category"] == category]
            )
            for category in sorted({row["category"] for row in records})
        },
        "definitions": {
            "ground": (
                "argmax inside the teacher object/frontier class is any official "
                "geodesic-positive candidate"
            ),
            "decision": "object versus frontier matches the post-policy teacher",
            "joint": "ground and decision are both correct on the same decision row",
            "random": "positive candidate count divided by teacher-class candidates",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
