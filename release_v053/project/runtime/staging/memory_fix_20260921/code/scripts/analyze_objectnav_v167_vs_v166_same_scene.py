#!/usr/bin/env python3
"""Paired same-scene comparison of conservative v167 and original v166."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_objectnav_v166_external_fold0_two_scene import (
    METRICS,
    SEEDS,
    read_condition,
    scene_cluster_bootstrap,
)


def _metrics(row: dict[str, Any]) -> dict[str, float]:
    return {metric: float(row[metric]) for metric in METRICS}


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {metric: mean(float(row[metric]) for row in rows) for metric in METRICS}


def _runtime_policy_ok(row: dict[str, Any], candidate: float, type_: float) -> bool:
    policy = row.get("v166_deployment_residual_policy") or {}
    return (
        policy.get("schema") == "nav3r-v166-conservative-deployment/v167"
        and float(policy.get("candidate_multiplier", -1.0)) == candidate
        and float(policy.get("type_multiplier", -1.0)) == type_
        and policy.get("selection_uses_online_navigation_outcomes") is False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v167-root", type=Path, required=True)
    parser.add_argument("--v166-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v167-conservative-next10-preregistration/v1":
        raise RuntimeError("unexpected preregistration schema")
    if prereg.get("formal_hm3d_dev_or_validation_touched") is not False:
        raise RuntimeError("comparison is not official-train external-fold only")
    expected = len(prereg.get("indices") or [])
    if expected < 1:
        raise RuntimeError("no preregistered episodes")

    all_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paired: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    reference_identities: set[str] | None = None
    for seed in SEEDS:
        baseline_rows = read_condition(args.v167_root, seed, "baseline", expected)
        v167_rows = read_condition(args.v167_root, seed, "correct", expected)
        v166_rows = read_condition(args.v166_root, seed, "correct", expected)
        maps = {
            "baseline": {str(row["identity_sha256"]): row for row in baseline_rows},
            "v166_original": {str(row["identity_sha256"]): row for row in v166_rows},
            "v167_conservative": {str(row["identity_sha256"]): row for row in v167_rows},
        }
        identities = set(maps["baseline"])
        if len(identities) != expected or any(set(rows) != identities for rows in maps.values()):
            raise RuntimeError(f"seed{seed}: identities do not pair")
        if reference_identities is None:
            reference_identities = identities
        elif reference_identities != identities:
            raise RuntimeError(f"seed{seed}: identities differ across seeds")
        for identity in sorted(identities):
            baseline = maps["baseline"][identity]
            v166 = maps["v166_original"][identity]
            v167 = maps["v167_conservative"][identity]
            if not _runtime_policy_ok(v166, 1.0, 1.0):
                raise RuntimeError(f"seed{seed}/{identity}: original v166 multiplier drift")
            if not _runtime_policy_ok(v167, 0.5, 0.0):
                raise RuntimeError(f"seed{seed}/{identity}: conservative v167 multiplier drift")
            for row in (v166, v167):
                acceptance = row.get("v166_runtime_acceptance") or {}
                if (
                    int(acceptance.get("external_fold", -1)) != int(prereg["external_fold"])
                    or not acceptance.get("heldout_fold_checks_passed")
                    or acceptance.get("formal_hm3d_validation_touched") is not False
                ):
                    raise RuntimeError(f"seed{seed}/{identity}: external-fold provenance failed")
            if (
                v166.get("point_adapter_checkpoint_sha256")
                != v167.get("point_adapter_checkpoint_sha256")
                or v166.get("shared_task_adapter_checkpoint_sha256")
                != v167.get("shared_task_adapter_checkpoint_sha256")
            ):
                raise RuntimeError(f"seed{seed}/{identity}: checkpoint stack differs")
            item = {
                "seed": seed,
                "identity_sha256": identity,
                "scene_id": v167["scene_id"],
                "episode_id": v167["episode_id"],
                "object_category": v167["object_category"],
                "metrics": {
                    "baseline": _metrics(baseline),
                    "v166_original": _metrics(v166),
                    "v167_conservative": _metrics(v167),
                },
            }
            paired.append(item)
        seed_rows = {
            "baseline": baseline_rows,
            "v166_original": v166_rows,
            "v167_conservative": v167_rows,
        }
        per_seed[str(seed)] = {
            arm: _aggregate(rows) for arm, rows in seed_rows.items()
        }
        for arm, rows in seed_rows.items():
            all_by_arm[arm].extend(rows)

    comparisons = {
        "v167_minus_baseline": ("v167_conservative", "baseline"),
        "v166_minus_baseline": ("v166_original", "baseline"),
        "v167_minus_v166": ("v167_conservative", "v166_original"),
    }
    aggregate = {arm: _aggregate(rows) for arm, rows in all_by_arm.items()}
    paired_differences = {
        name: {
            metric: aggregate[left][metric] - aggregate[right][metric]
            for metric in METRICS
        }
        for name, (left, right) in comparisons.items()
    }
    bootstrap = {
        name: {
            metric: scene_cluster_bootstrap(paired, left=left, right=right, metric=metric)
            for metric in METRICS
        }
        for name, (left, right) in comparisons.items()
    }
    rescue_harm: dict[str, Any] = {}
    for name, (left, right) in comparisons.items():
        rescue_harm[name] = {}
        for metric in ("success_010m", "success_025m"):
            rescue_harm[name][metric] = {
                "rescue": sum(
                    item["metrics"][left][metric] > item["metrics"][right][metric]
                    for item in paired
                ),
                "harm": sum(
                    item["metrics"][left][metric] < item["metrics"][right][metric]
                    for item in paired
                ),
            }

    report = {
        "schema": "nav3r-objectnav-v167-vs-v166-same-scene-analysis/v1",
        "status": "passed",
        "role": "fresh_official_train_external_fold_same_scene_mechanism_comparison",
        "formal_hm3d_dev_or_validation_touched": False,
        "formal_efficacy_claim_eligible": False,
        "episode_identity_count": len(reference_identities or ()),
        "seed_episode_pair_count": len(paired),
        "aggregate": aggregate,
        "paired_differences": paired_differences,
        "scene_cluster_bootstrap": bootstrap,
        "rescue_harm": rescue_harm,
        "per_seed": per_seed,
        "paired": paired,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "episode_identity_count": report["episode_identity_count"],
                "seed_episode_pair_count": report["seed_episode_pair_count"],
                "paired_differences": paired_differences,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
