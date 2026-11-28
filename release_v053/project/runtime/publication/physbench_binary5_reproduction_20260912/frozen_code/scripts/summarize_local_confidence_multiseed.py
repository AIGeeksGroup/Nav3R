from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.select_local_confidence_candidate import (
    RELIABILITY_METRICS,
    load_full_metrics,
    score_local_confidence_candidates,
    verify_metrics_weights,
)
from scripts.select_phase3_candidate import METRIC_ANCHORED_METRICS, METRIC_WEIGHTS
from scripts.summarize_phase3_multiseed import seed_artifact_provenance


def _seed_spec(value: str) -> tuple[str, Path, Path, Path]:
    parts = value.split("=", 3)
    if len(parts) != 4 or not all(parts):
        raise argparse.ArgumentTypeError(
            "Expected SEED=PARENT_METRICS=PARENT_WEIGHTS=CANDIDATE_METRICS"
        )
    return parts[0], Path(parts[1]), Path(parts[2]), Path(parts[3])


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "population_std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Require a selected local-confidence refinement to improve reliability "
            "without sacrificing strict reconstruction quality on every seed."
        )
    )
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--global-baseline", type=Path, required=True)
    parser.add_argument("--seed", type=_seed_spec, action="append", required=True)
    parser.add_argument("--required-seed", action="append", default=[])
    parser.add_argument("--minimum-correlation-improvement", type=float, default=0.02)
    parser.add_argument("--minimum-gap-improvement", type=float, default=0.005)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    expected_scenes = [
        line.strip()
        for line in args.scene_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not expected_scenes:
        raise ValueError(f"Scene manifest is empty: {args.scene_manifest}")
    specs = {seed: (parent, weights, candidate) for seed, parent, weights, candidate in args.seed}
    if len(specs) != len(args.seed):
        raise ValueError("Seed names must be unique")
    required_seeds = set(args.required_seed)
    if required_seeds and set(specs) != required_seeds:
        raise ValueError(
            f"Seed set must be {sorted(required_seeds)}, got {sorted(specs)}"
        )
    if len(specs) < 3:
        raise ValueError("At least three independent seeds are required")

    global_baseline = load_full_metrics(
        args.global_baseline, expected_scenes, require_reliability=False
    )
    records = []
    candidate_provenance = {}
    parent_provenance = {}
    candidate_metrics_by_seed = {}
    seed_metric_paths = {}
    parent_metric_paths = {}
    for seed, (parent_path, parent_weights, candidate_path) in sorted(specs.items()):
        parent = load_full_metrics(parent_path, expected_scenes)
        verify_metrics_weights(parent_path, parent_weights)
        candidate = load_full_metrics(candidate_path, expected_scenes)
        selected, scored = score_local_confidence_candidates(
            global_baseline,
            parent,
            {"candidate": candidate},
            minimum_correlation_improvement=args.minimum_correlation_improvement,
            minimum_gap_improvement=args.minimum_gap_improvement,
        )
        scored_record = scored[0]
        records.append(
            {
                "name": seed,
                "metrics": candidate,
                "parent_metrics": parent,
                "eligible": selected == "candidate" and scored_record["eligible"],
                "local_confidence_gate": scored_record,
            }
        )
        candidate_metrics_by_seed[seed] = candidate
        seed_metric_paths[seed] = str(candidate_path)
        parent_metric_paths[seed] = str(parent_path)
        candidate_provenance[seed] = seed_artifact_provenance(candidate_path)
        parent_provenance[seed] = seed_artifact_provenance(parent_path)

    candidate_weight_paths = {
        item["weights_path"] for item in candidate_provenance.values()
    }
    parent_weight_paths = {item["weights_path"] for item in parent_provenance.values()}
    if len(candidate_weight_paths) != len(specs):
        raise ValueError("Every local-confidence seed must use a distinct weights artifact")
    if len(parent_weight_paths) != len(specs):
        raise ValueError("Every local-confidence seed must use a distinct global parent")

    aggregate_keys = tuple(METRIC_WEIGHTS) + (
        "raw_nc",
        *METRIC_ANCHORED_METRICS,
        *RELIABILITY_METRICS,
    )
    aggregate = {
        key: _summary(
            [candidate_metrics_by_seed[seed][key] for seed in sorted(specs)]
        )
        for key in aggregate_keys
    }
    eligible_count = sum(bool(record["eligible"]) for record in records)
    output = {
        "selection_split": "HM3D scans_train held-out validation scenes",
        "scene_manifest": str(args.scene_manifest),
        "global_baseline": str(args.global_baseline),
        "seed_count": len(specs),
        "eligible_seed_count": eligible_count,
        "all_seeds_eligible": eligible_count == len(specs),
        "required_seeds": sorted(required_seeds),
        "seeds": records,
        "aggregate": aggregate,
        "seed_metric_paths": seed_metric_paths,
        "parent_metric_paths": parent_metric_paths,
        "seed_artifact_provenance": candidate_provenance,
        "parent_artifact_provenance": parent_provenance,
        "unique_weight_artifact_count": len(candidate_weight_paths),
        "unique_parent_weight_artifact_count": len(parent_weight_paths),
        "require_metric_anchored": True,
        "test_set_used_for_selection": False,
        "policy": {
            "minimum_correlation_improvement": args.minimum_correlation_improvement,
            "minimum_gap_improvement": args.minimum_gap_improvement,
            "all_seeds_must_pass_geometry_and_reliability": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_seeds_eligible": output["all_seeds_eligible"],
                "eligible_seed_count": eligible_count,
            }
        )
    )
    return 0 if output["all_seeds_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
