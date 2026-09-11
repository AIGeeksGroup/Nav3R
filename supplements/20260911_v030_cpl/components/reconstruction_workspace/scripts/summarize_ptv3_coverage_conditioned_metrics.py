#!/usr/bin/env python3
"""Summarize fixed-bin OVON metrics by label-independent point coverage.

This is a diagnostic slice, not a replacement headline metric. Decisions are
binned only by the fraction of *all* candidates within one metre of trusted
points; target identity and model outcomes never affect membership.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


BINS = (
    ("0_to_10pct", 0.0, 0.10),
    ("10_to_25pct", 0.10, 0.25),
    ("25_to_50pct", 0.25, 0.50),
    ("50_to_100pct", 0.50, 1.0000001),
)


def _metrics(records: list[dict[str, Any]], branch: str) -> dict[str, Any]:
    if not records:
        return {"sample_count": 0}
    values = [record[branch] for record in records]
    return {
        "sample_count": len(values),
        "mean_loss": float(np.mean([value["loss"] for value in values])),
        "ground_accuracy": float(
            np.mean([value["ground_correct"] for value in values])
        ),
        "decision_accuracy": float(
            np.mean([value["decision_correct"] for value in values])
        ),
        "joint_accuracy": float(
            np.mean([value["joint_correct"] for value in values])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--fusion-scale", default="0.5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    result = json.loads(args.result.read_text(encoding="utf-8"))
    evaluation = result["fusion_scale_sweep"][str(args.fusion_scale)]
    navigation_records = {
        (record["scene_id"], int(record["sample_index"])): record
        for record in evaluation["records"]
    }
    joined = []
    for scene in coverage["scenes"]:
        for audit in scene["decision_records"]:
            key = (scene["scene_id"], int(audit["sample_index"]))
            navigation = navigation_records[key]
            joined.append(
                {
                    **navigation,
                    "all_candidate_within_1m": audit["all_candidate_within_1m"],
                }
            )
    if len(joined) != len(navigation_records):
        raise RuntimeError(
            f"Coverage/evaluation join mismatch: {len(joined)} != {len(navigation_records)}"
        )

    bin_results = {}
    for name, lower, upper in BINS:
        records = [
            record
            for record in joined
            if lower <= record["all_candidate_within_1m"] < upper
        ]
        baseline = _metrics(records, "baseline")
        fused = _metrics(records, "fused")
        delta = {
            key: fused[key] - baseline[key]
            for key in ("mean_loss", "ground_accuracy", "decision_accuracy", "joint_accuracy")
            if key in baseline and key in fused
        }
        bin_results[name] = {
            "coverage_fraction_lower": lower,
            "coverage_fraction_upper_exclusive": upper,
            "baseline": baseline,
            "fused": fused,
            "fused_minus_baseline": delta,
        }

    result_payload = {
        "schema": "nav3r-ptv3-coverage-conditioned-metrics/v1",
        "status": "complete",
        "scope": "diagnostic_fixed_bins_not_headline_metric",
        "selection_is_label_and_outcome_independent": True,
        "fusion_scale": float(args.fusion_scale),
        "sample_count": len(joined),
        "bins": bin_results,
        "closed_loop_navigation_claim_allowed": False,
        "sr_spl_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result_payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
