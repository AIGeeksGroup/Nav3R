#!/usr/bin/env python3
"""Audit exact/top-k/tolerant candidate metrics separately from ObjectNav SR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def summarize_condition(
    records: list[dict[str, Any]], labels: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    top = {1: 0, 3: 0, 5: 0}
    within = {0.25: 0, 0.5: 0, 1.0: 0, 2.0: 0}
    counts: list[int] = []
    distances: list[float] = []
    seen: set[str] = set()
    for record in records:
        identity = str(record["identity"])
        if identity in seen:
            raise RuntimeError(f"duplicate condition/decision identity: {identity}")
        seen.add(identity)
        label = labels[identity]
        cache = torch.load(
            label["training_cache_path"], map_location="cpu", weights_only=False
        )
        valid = cache["batch"]["query_pad_masks"][0].bool().nonzero().flatten()
        logits = torch.as_tensor(record["valid_ground_logits"]).float()
        if len(valid) != logits.numel():
            raise RuntimeError("record logits and cached candidate mask differ")
        target = int(label["target_candidate_index"])
        target_match = (valid == target).nonzero().flatten()
        if len(target_match) != 1:
            raise RuntimeError("teacher target is not one valid cached candidate")
        target_compact = int(target_match.item())
        order = logits.argsort(descending=True)
        for k in top:
            top[k] += int(bool((order[:k] == target_compact).any()))

        prediction = int(record["ground_prediction"])
        locs = cache["batch"]["ptv3_query_locs"][0].float()
        distance = float(
            torch.linalg.vector_norm(locs[prediction, :3] - locs[target, :3])
        )
        distances.append(distance)
        counts.append(len(valid))
        for threshold in within:
            within[threshold] += int(distance <= threshold)

    count = len(records)
    if count == 0:
        raise RuntimeError("condition has no records")
    return {
        "record_count": count,
        "candidate_count_mean": float(np.mean(counts)),
        "candidate_count_median": float(np.median(counts)),
        "uniform_top1_chance_mean": float(np.mean([1.0 / value for value in counts])),
        "exact_top1": top[1] / count,
        "top3": top[3] / count,
        "top5": top[5] / count,
        "predicted_to_teacher_candidate_euclidean_median_m": float(
            np.median(distances)
        ),
        "euclidean_tolerant_hit_rate": {
            f"le_{threshold:.2f}m": value / count
            for threshold, value in within.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--condition", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels_path = args.labels.resolve()
    records_path = args.records.resolve()
    output_path = args.output.resolve()
    labels = {
        f"{row['episode_identity_sha256']}:{int(row['decision_index'])}": row
        for row in read_jsonl(labels_path)
    }
    requested = list(dict.fromkeys(args.condition))
    grouped = {condition: [] for condition in requested}
    for row in read_jsonl(records_path):
        condition = str(row.get("condition"))
        if condition in grouped:
            grouped[condition].append(row)
    report = {
        "schema": "nav3r-objectnav-offline-candidate-metric-audit/v73",
        "status": "pass",
        "metric_role": (
            "offline exact/similar candidate ranking diagnostic; not Habitat "
            "ObjectNav SR, SPL, SoftSPL, or final DTG"
        ),
        "labels_sha256": sha256_file(labels_path),
        "records_sha256": sha256_file(records_path),
        "conditions": {
            condition: summarize_condition(grouped[condition], labels)
            for condition in requested
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "pass", "output": str(output_path)}))


if __name__ == "__main__":
    main()
