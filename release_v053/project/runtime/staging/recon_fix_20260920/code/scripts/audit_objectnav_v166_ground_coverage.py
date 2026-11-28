#!/usr/bin/env python3
"""Audit finite positive grounding coverage in the immutable v166 cache."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {
        "baseline_nonfinite_positive": [],
        "positive_without_local_evidence": [],
        "positive_invalid_query": [],
    }
    scene_counts: dict[str, Counter[str]] = {}
    with args.label.open("r", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        payload = torch.load(
            Path(row["training_cache_path"]), map_location="cpu", weights_only=False
        )
        baseline = payload["baseline_ground_logits"][0]
        batch = payload["batch"]
        local = payload["local_memory"]
        valid = batch["query_pad_masks"][0].bool()
        evidence = local["local_point_mask"][0].bool().any(dim=-1)
        indices = [
            int(value)
            for value in row.get(
                "target_candidate_indices", [row["target_candidate_index"]]
            )
        ]
        identity = (
            f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
        )
        scene = str(row["scene_id"])
        per_scene = scene_counts.setdefault(scene, Counter())
        counts["rows"] += 1
        per_scene["rows"] += 1
        counts["positive_candidates"] += len(indices)
        for index in indices:
            finite = bool(torch.isfinite(baseline[index]))
            is_valid = bool(valid[index])
            has_evidence = bool(evidence[index])
            counts["finite_positive_candidates"] += int(finite)
            counts["valid_positive_candidates"] += int(is_valid)
            counts["positive_candidates_with_local_evidence"] += int(has_evidence)
            per_scene["nonfinite_positive_candidates"] += int(not finite)
            per_scene["positive_candidates_without_local_evidence"] += int(
                not has_evidence
            )
            common = {
                "identity": identity,
                "scene": scene,
                "candidate_index": index,
                "decision_label": int(row["decision_label"]),
                "baseline_logit": float(baseline[index]),
                "query_valid": is_valid,
                "local_point_evidence": has_evidence,
            }
            if not finite and len(examples["baseline_nonfinite_positive"]) < 32:
                examples["baseline_nonfinite_positive"].append(common)
            if not has_evidence and len(examples["positive_without_local_evidence"]) < 32:
                examples["positive_without_local_evidence"].append(common)
            if not is_valid and len(examples["positive_invalid_query"]) < 32:
                examples["positive_invalid_query"].append(common)
        row_finite = any(bool(torch.isfinite(baseline[index])) for index in indices)
        row_evidence = any(bool(evidence[index]) for index in indices)
        counts["rows_with_finite_positive"] += int(row_finite)
        counts["rows_with_positive_local_evidence"] += int(row_evidence)
        per_scene["rows_without_finite_positive"] += int(not row_finite)
        per_scene["rows_without_positive_local_evidence"] += int(not row_evidence)

    payload = {
        "schema": "nav3r-objectnav-v166-ground-coverage-audit/v1",
        "counts": dict(counts),
        "rates": {
            "rows_with_finite_positive": (
                counts["rows_with_finite_positive"] / counts["rows"]
            ),
            "rows_with_positive_local_evidence": (
                counts["rows_with_positive_local_evidence"] / counts["rows"]
            ),
            "positive_candidates_with_local_evidence": (
                counts["positive_candidates_with_local_evidence"]
                / counts["positive_candidates"]
            ),
        },
        "examples": examples,
        "affected_scenes": {
            scene: dict(value)
            for scene, value in sorted(scene_counts.items())
            if value["rows_without_finite_positive"]
            or value["rows_without_positive_local_evidence"]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), **payload["counts"], **payload["rates"]}))


if __name__ == "__main__":
    main()
