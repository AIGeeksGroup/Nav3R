#!/usr/bin/env python3
"""Separate observable object grounding from oracle-frontier prediction.

The official-train teacher uses goal coordinates only after the policy has
acted.  An object-positive label is observable from current scene evidence;
the exact best frontier toward an unseen goal is not.  This diagnostic never
changes a checkpoint or a gate.  It reports the two cases separately so an
overall top-1 number is not over-interpreted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


def binary_auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    pos = np.asarray(positive, dtype=np.float64)[:, None]
    neg = np.asarray(negative, dtype=np.float64)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"sample_count": 0}
    return {
        "sample_count": len(rows),
        "top1_all_candidates": float(np.mean([row["top1_all"] for row in rows])),
        "top1_within_candidate_type": float(
            np.mean([row["top1_within_type"] for row in rows])
        ),
        "mean_reciprocal_rank_all_candidates": float(
            np.mean([row["reciprocal_rank_all"] for row in rows])
        ),
        "median_target_rank_all_candidates": float(
            np.median([row["target_rank_all"] for row in rows])
        ),
        "mean_candidate_count": float(
            np.mean([row["candidate_count"] for row in rows])
        ),
        "mean_same_type_candidate_count": float(
            np.mean([row["same_type_candidate_count"] for row in rows])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    sys.path.insert(0, str(args.project_root.resolve()))
    from nav3r.integration.ptv3_candidate_token_ranker_v43 import (
        CandidateLocalPTV3TokenRankerV43,
    )
    from scripts.train_ptv3_candidate_token_ranker_v43 import (
        cap_rows_per_scene_episode_balanced,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        choose_scene_split,
        load_payload,
        nested_to,
        read_labels,
    )

    report = json.loads(args.training_report.read_text(encoding="utf-8"))
    checkpoint_path = Path(report["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CandidateLocalPTV3TokenRankerV43(
        categories=checkpoint["categories"],
        rank=int(checkpoint["rank"]),
        num_heads=int(checkpoint["heads"]),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    all_rows = cap_rows_per_scene_episode_balanced(
        read_labels([args.label.resolve()]), args.maximum_decisions_per_scene
    )
    _, selection_rows = choose_scene_split(
        all_rows, args.selection_scene_count
    )
    records = []
    object_presence_scores = {0: [], 1: []}
    with torch.no_grad():
        for row in selection_rows:
            payload = load_payload(row)
            local = nested_to(payload["local_memory"], device)
            category_index = torch.tensor(
                [model.category_to_index[str(row["object_category"])]],
                dtype=torch.long,
                device=device,
            )
            logits = model(local, category_index)[0]
            query_valid = local["query_valid"][0].bool()
            real = payload["batch"]["real_obj_pad_masks"][0].to(
                device=device, dtype=torch.bool
            ) & query_valid
            frontier = (~real) & query_valid
            target = int(row["target_candidate_index"])
            label = int(row["decision_label"])
            same_type = real if label == 1 else frontier
            valid_indices = torch.nonzero(query_valid).flatten()
            same_indices = torch.nonzero(same_type).flatten()
            ordered = valid_indices[
                torch.argsort(logits[valid_indices], descending=True)
            ]
            rank = int(torch.nonzero(ordered == target).item()) + 1
            same_prediction = int(
                same_indices[torch.argmax(logits[same_indices])].item()
            )
            if bool(real.any()):
                presence_score = float(logits[real].amax().cpu())
            else:
                presence_score = -1.0e9
            object_presence_scores[label].append(presence_score)
            records.append(
                {
                    "scene_id": str(row["scene_id"]),
                    "episode_identity_sha256": str(
                        row["episode_identity_sha256"]
                    ),
                    "decision_index": int(row["decision_index"]),
                    "decision_label": label,
                    "target_kind": str(row["target_kind"]),
                    "candidate_count": int(query_valid.sum().item()),
                    "same_type_candidate_count": int(same_type.sum().item()),
                    "top1_all": int(torch.argmax(logits).item() == target),
                    "top1_within_type": int(same_prediction == target),
                    "target_rank_all": rank,
                    "reciprocal_rank_all": 1.0 / rank,
                    "maximum_real_object_logit": presence_score,
                }
            )

    by_label = {
        "frontier_oracle_teacher": summarize(
            [row for row in records if row["decision_label"] == 0]
        ),
        "currently_observable_target_object": summarize(
            [row for row in records if row["decision_label"] == 1]
        ),
    }
    output = {
        "schema": "nav3r-ptv3-ranker-object-frontier-diagnostic/v51",
        "status": "complete",
        "role": "diagnostic_only_does_not_change_checkpoint_or_gate",
        "selection_scene_disjoint_from_training": True,
        "goal_coordinates_loaded_into_model": False,
        "frontier_teacher_observability": (
            "exact minimum-geodesic frontier depends on hidden official goal "
            "coordinates and is not fully observable from current point evidence"
        ),
        "object_teacher_observability": (
            "teacher-positive object is within the fixed official viewpoint "
            "radius and can be grounded from current candidate-local evidence"
        ),
        "record_count": len(records),
        "by_teacher_target_kind": by_label,
        "object_presence_auc_from_maximum_real_object_logit": binary_auc(
            object_presence_scores[1], object_presence_scores[0]
        ),
        "checkpoint": str(checkpoint_path.resolve()),
        "training_report": str(args.training_report.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
