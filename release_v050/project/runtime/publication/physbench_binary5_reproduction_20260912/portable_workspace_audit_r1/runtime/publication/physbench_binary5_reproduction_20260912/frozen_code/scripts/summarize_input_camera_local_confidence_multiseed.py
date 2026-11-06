from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.select_input_camera_local_confidence import (
    RELIABILITY_METRICS,
    _read_scenes,
    load_input_camera_metrics,
    score_input_camera_local_confidence,
)
from scripts.summarize_input_camera_multiseed import _load


REQUIRED_SEEDS = {"42", "123", "777"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_path(value: str) -> tuple[str, Path]:
    seed, separator, raw_path = value.partition("=")
    if not separator or not seed or not raw_path:
        raise argparse.ArgumentTypeError("Expected SEED=PATH")
    return seed, Path(raw_path)


def _verify_hashed_path(record: dict[str, Any], path_key: str, hash_key: str) -> Path:
    path = Path(record[path_key])
    if not path.is_file() or _sha256(path) != record[hash_key]:
        raise ValueError(f"Frozen artifact mismatch: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-report", type=Path, required=True)
    parser.add_argument("--seed42-selection", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--candidate", type=_seed_path, action="append", required=True)
    parser.add_argument(
        "--calibration-target-aggregation",
        choices=("mean_pixel_reliability", "patch_mean_error"),
        default="mean_pixel_reliability",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = _read_scenes(args.scene_manifest)
    global_report = json.loads(args.global_report.read_text(encoding="utf-8"))
    if global_report.get("all_seeds_eligible") is not True:
        raise ValueError("Global input-camera report is not accepted")
    if set(map(str, global_report.get("required_seeds", []))) != REQUIRED_SEEDS:
        raise ValueError("Global report does not enforce seeds 42/123/777")
    if global_report.get("official_test_set_used") is not False:
        raise ValueError("Global report does not prove official-test isolation")
    camera_policy = global_report.get("camera_policy")
    if camera_policy not in {"input_extrinsics", "input_both"}:
        raise ValueError(f"Unsupported global camera policy: {camera_policy!r}")

    baseline_record = global_report["baseline_provenance"]
    baseline_path = _verify_hashed_path(
        baseline_record, "metrics_path", "metrics_sha256"
    )
    baseline, _ = _load(baseline_path, scenes, None)

    selection = json.loads(args.seed42_selection.read_text(encoding="utf-8"))
    selected_name = selection.get("selected")
    if not isinstance(selected_name, str) or not selected_name.startswith("step"):
        raise ValueError("Seed42 selected no local-confidence checkpoint")
    selected_record = next(
        (
            item
            for item in selection.get("candidates", [])
            if item.get("name") == selected_name
        ),
        None,
    )
    if selected_record is None or selected_record.get("eligible") is not True:
        raise ValueError("Seed42 selected checkpoint is not eligible")
    if selection.get("camera_policy") != camera_policy:
        raise ValueError("Seed42 selection camera policy differs from global report")
    if selection.get("official_test_set_used") is not False:
        raise ValueError("Seed42 selection does not prove official-test isolation")
    selection_target = selection.get(
        "calibration_target_aggregation", "mean_pixel_reliability"
    )
    if selection_target != args.calibration_target_aggregation:
        raise ValueError("Seed42 selection calibration target differs from runner")

    candidate_paths = dict(args.candidate)
    if len(candidate_paths) != len(args.candidate) or set(candidate_paths) != REQUIRED_SEEDS:
        raise ValueError("Candidates must be exactly seeds 42/123/777")

    records: dict[str, Any] = {}
    parent_provenance: dict[str, Any] = {}
    candidate_provenance: dict[str, Any] = {}
    candidate_metrics: dict[str, dict[str, float]] = {}
    global_seed_records = global_report.get("seed_artifact_provenance", {})
    for seed in sorted(REQUIRED_SEEDS, key=int):
        frozen_parent = global_seed_records[seed]
        parent_path = _verify_hashed_path(
            frozen_parent, "metrics_path", "metrics_sha256"
        )
        _verify_hashed_path(frozen_parent, "weights_path", "weights_sha256")
        parent, current_parent_provenance = load_input_camera_metrics(
            parent_path, scenes, camera_policy
        )
        if current_parent_provenance["metrics_sha256"] != frozen_parent["metrics_sha256"]:
            raise ValueError(f"Parent metrics changed for seed {seed}")

        candidate, current_candidate_provenance = load_input_camera_metrics(
            candidate_paths[seed], scenes, camera_policy
        )
        selected, scored = score_input_camera_local_confidence(
            baseline, parent, {selected_name: candidate}
        )
        records[seed] = {
            "eligible": selected == selected_name and scored[0]["eligible"],
            "selection": scored[0],
        }
        parent_provenance[seed] = current_parent_provenance
        candidate_provenance[seed] = current_candidate_provenance
        candidate_metrics[seed] = candidate

    seed42_frozen = selection.get("candidate_provenance", {}).get(selected_name, {})
    if seed42_frozen.get("metrics_sha256") != candidate_provenance["42"]["metrics_sha256"]:
        raise ValueError("Seed42 replicated candidate differs from selected artifact")

    candidate_weight_hashes = {
        record.get("weights_sha256") for record in candidate_provenance.values()
    }
    parent_weight_hashes = {
        record.get("weights_sha256") for record in parent_provenance.values()
    }
    if len(candidate_weight_hashes) != 3 or None in candidate_weight_hashes:
        raise ValueError("Each local-confidence seed must have distinct weights")
    if len(parent_weight_hashes) != 3 or None in parent_weight_hashes:
        raise ValueError("Each global parent seed must have distinct weights")

    aggregate_keys = (
        "raw_acc",
        "raw_comp",
        "raw_nc",
        "metric_acc",
        "metric_comp",
        "metric_nc",
        *RELIABILITY_METRICS,
    )
    aggregate = {
        key: {
            "mean": statistics.fmean(candidate_metrics[seed][key] for seed in REQUIRED_SEEDS),
            "population_std": statistics.pstdev(
                candidate_metrics[seed][key] for seed in REQUIRED_SEEDS
            ),
            "min": min(candidate_metrics[seed][key] for seed in REQUIRED_SEEDS),
            "max": max(candidate_metrics[seed][key] for seed in REQUIRED_SEEDS),
        }
        for key in aggregate_keys
    }
    eligible_count = sum(bool(record["eligible"]) for record in records.values())
    output = {
        "status": "complete",
        "camera_policy": camera_policy,
        "calibration_target_aggregation": args.calibration_target_aggregation,
        "selected_checkpoint": selected_name,
        "required_seeds": [42, 123, 777],
        "eligible_seed_count": eligible_count,
        "all_seeds_eligible": eligible_count == 3,
        "seeds": records,
        "aggregate": aggregate,
        "parent_artifact_provenance": parent_provenance,
        "seed_artifact_provenance": candidate_provenance,
        "seed_metric_paths": {
            seed: str(candidate_paths[seed]) for seed in sorted(REQUIRED_SEEDS, key=int)
        },
        "global_report": str(args.global_report),
        "global_report_sha256": _sha256(args.global_report),
        "seed42_selection": str(args.seed42_selection),
        "seed42_selection_sha256": _sha256(args.seed42_selection),
        "official_test_set_used": False,
        "policy": {
            "all_seeds_must_pass_geometry_and_reliability": True,
            "legacy_camera_head_trajectory_is_diagnostic_only": True,
            "actual_geometry_camera_is_gated": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"all_seeds_eligible": output["all_seeds_eligible"]}))
    return 0 if output["all_seeds_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
