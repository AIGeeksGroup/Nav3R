#!/usr/bin/env python3
"""Audit strict Top-1 grounding separately from useful candidate retrieval.

The ObjectNav teacher assigns one candidate index per decision.  This script
reports the frozen MTU3D cached baseline at Top-k and also a coordinate-only
proxy that counts whether Top-1 lands near the teacher candidate.  The latter
is diagnostic only: it is not an ObjectNav success metric and does not use
goal coordinates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--maximum-decisions-per-scene",
        type=int,
        default=0,
        help="0 keeps all decisions; otherwise use the production balanced cap.",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return sorted(
        rows,
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        ),
    )


def balanced_cap(
    rows: list[dict[str, Any]], maximum: int
) -> list[dict[str, Any]]:
    if maximum == 0:
        return rows
    # Import the exact production implementation only when a cap is requested.
    from scripts.train_ptv3_candidate_token_ranker_v43 import (
        cap_rows_per_scene_episode_balanced,
    )

    return cap_rows_per_scene_episode_balanced(rows, maximum)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(records)
    if count == 0:
        raise ValueError("cannot summarize an empty baseline audit")
    return {
        "count": count,
        "scene_count": len({record["scene_id"] for record in records}),
        "candidate_count_mean": float(
            np.mean([record["candidate_count"] for record in records])
        ),
        "candidate_count_median": float(
            np.median([record["candidate_count"] for record in records])
        ),
        "random_uniform_top1_expectation": float(
            np.mean(
                [
                    record["positive_count"] / record["candidate_count"]
                    for record in records
                ]
            )
        ),
        "positive_count_mean": float(
            np.mean([record["positive_count"] for record in records])
        ),
        "ground_top1": float(np.mean([record["top1"] for record in records])),
        "ground_top3": float(np.mean([record["top3"] for record in records])),
        "ground_top5": float(np.mean([record["top5"] for record in records])),
        "ground_top10": float(np.mean([record["top10"] for record in records])),
        "mean_reciprocal_rank": float(
            np.mean([1.0 / record["target_rank"] for record in records])
        ),
        "target_rank_median": float(
            np.median([record["target_rank"] for record in records])
        ),
        "decision_accuracy": float(
            np.mean([record["decision_correct"] for record in records])
        ),
        "joint_top1": float(
            np.mean(
                [record["top1"] and record["decision_correct"] for record in records]
            )
        ),
        "joint_top3": float(
            np.mean(
                [record["top3"] and record["decision_correct"] for record in records]
            )
        ),
        "class_restricted_ground_top1": float(
            np.mean([record["class_top1"] for record in records])
        ),
        "class_restricted_ground_top3": float(
            np.mean([record["class_top3"] for record in records])
        ),
        "class_restricted_joint_top1": float(
            np.mean(
                [
                    record["class_top1"] and record["decision_correct"]
                    for record in records
                ]
            )
        ),
        "class_restricted_target_rank_median": float(
            np.median([record["class_target_rank"] for record in records])
        ),
        "top1_teacher_center_distance_median": float(
            np.median([record["top1_teacher_center_distance"] for record in records])
        ),
        "top1_within_teacher_center_0_25m": float(
            np.mean(
                [
                    record["top1_teacher_center_distance"] <= 0.25
                    for record in records
                ]
            )
        ),
        "top1_within_teacher_center_0_5m": float(
            np.mean(
                [
                    record["top1_teacher_center_distance"] <= 0.5
                    for record in records
                ]
            )
        ),
        "top1_within_teacher_center_1_0m": float(
            np.mean(
                [
                    record["top1_teacher_center_distance"] <= 1.0
                    for record in records
                ]
            )
        ),
    }


def main() -> None:
    args = parse_args()
    rows = balanced_cap(
        read_rows(args.labels.resolve()), args.maximum_decisions_per_scene
    )
    records: list[dict[str, Any]] = []
    for row in rows:
        cache = torch.load(
            row["training_cache_path"], map_location="cpu", weights_only=False
        )
        ground = cache["baseline_ground_logits"].float().reshape(-1)
        decision = cache["baseline_decision_logits"].float().reshape(-1)
        candidate_count = int(row["candidate_count"])
        if ground.numel() != candidate_count:
            raise RuntimeError("cached grounding logits do not match candidate count")
        target = int(row["target_candidate_index"])
        targets = [
            int(value)
            for value in row.get("target_candidate_indices", [target])
        ]
        if not targets or targets[0] != target or len(set(targets)) != len(targets):
            raise RuntimeError("invalid grounding positive indices")
        order = torch.argsort(ground, descending=True)
        positive = torch.zeros(candidate_count, dtype=torch.bool)
        positive[targets] = True
        target_rank = int(positive[order].nonzero(as_tuple=False)[0].item()) + 1
        prediction = int(order[0].item())
        query_locs = cache["batch"]["query_locs"].float().reshape(
            candidate_count, -1
        )
        if query_locs.shape[1] < 3:
            raise RuntimeError("candidate locations lack XYZ centers")
        center_distance = float(
            torch.linalg.vector_norm(
                query_locs[prediction, None, :3] - query_locs[targets, :3],
                dim=-1,
            ).min().item()
        )
        decision_target = int(row["decision_label"])
        real_mask = cache["batch"]["real_obj_pad_masks"].bool().reshape(-1)
        target_class_mask = real_mask if decision_target == 1 else ~real_mask
        if not bool(target_class_mask[targets].all()):
            raise RuntimeError("teacher positives leave their declared candidate class")
        class_indices = target_class_mask.nonzero(as_tuple=False).reshape(-1)
        class_order = class_indices[
            torch.argsort(ground[class_indices], descending=True)
        ]
        class_target_rank = int(
            positive[class_order].nonzero(as_tuple=False)[0].item()
        ) + 1
        records.append(
            {
                "scene_id": str(row["scene_id"]),
                "target_kind": (
                    "object" if decision_target == 1 else "frontier"
                ),
                "candidate_count": candidate_count,
                "positive_count": len(targets),
                "target_rank": target_rank,
                "top1": target_rank <= 1,
                "top3": target_rank <= min(3, candidate_count),
                "top5": target_rank <= min(5, candidate_count),
                "top10": target_rank <= min(10, candidate_count),
                "class_target_rank": class_target_rank,
                "class_top1": class_target_rank <= 1,
                "class_top3": class_target_rank <= min(3, class_indices.numel()),
                "decision_correct": int(decision.argmax().item())
                == decision_target,
                "top1_teacher_center_distance": center_distance,
            }
        )
    report = {
        "schema": "nav3r-objectnav-baseline-ground-topk-audit/v85",
        "labels": str(args.labels.resolve()),
        "maximum_decisions_per_scene": args.maximum_decisions_per_scene,
        "metric_scope": (
            "offline frozen-MTU3D candidate retrieval; not ObjectNav SR/SPL"
        ),
        "strict_top1_definition": (
            "argmax candidate must be in the train-only teacher positive set; "
            "legacy v26 labels contain one positive and v86 labels can contain many"
        ),
        "class_restricted_definition": (
            "rank objects only for object teachers and frontiers only for frontier "
            "teachers, matching MTU3D online selection order"
        ),
        "spatial_proxy_warning": (
            "candidate-center distance is diagnostic and does not establish "
            "goal equivalence or navigation success"
        ),
        "all": summarize(records),
        "by_target_kind": {
            kind: summarize(
                [record for record in records if record["target_kind"] == kind]
            )
            for kind in ("frontier", "object")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
