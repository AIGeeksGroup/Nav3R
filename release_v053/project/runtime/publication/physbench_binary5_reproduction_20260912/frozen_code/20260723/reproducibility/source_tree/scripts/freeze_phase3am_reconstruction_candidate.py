from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_empirical_pose_robustness import (
    _scene_ids,
    _validate_noisy_result,
    _validate_weights,
)
from scripts.summarize_phase3ai_real_pose_robustness import (
    DISTANCE_METRICS,
    GEOMETRY_METRICS,
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    _metrics,
    _validate_pairing,
)

TRAINING_SEEDS = {42, 123, 777}
NOISE_SEEDS = {20260721, 20260722, 20260723}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def _verify_artifact(record: dict, path_key: str, hash_key: str) -> Path:
    path = Path(record.get(path_key, ""))
    expected = record.get(hash_key)
    if not path.is_file() or not expected or _sha256(path) != expected:
        raise ValueError(f"Frozen artifact is missing or changed: {path_key}={path}")
    return path


def _require_metric_match(
    expected: dict[str, object],
    observed: dict[str, float],
    *,
    source: str,
) -> None:
    missing = sorted(set(observed) - set(expected))
    if missing:
        raise ValueError(f"{source} is missing embedded metrics: {missing}")
    mismatched = [
        key
        for key, value in observed.items()
        if abs(float(expected[key]) - value) > 1e-12
    ]
    if mismatched:
        raise ValueError(f"{source} metrics changed: {mismatched}")


def _geometry_match(parent: dict[str, float], candidate: dict[str, float]) -> bool:
    return all(
        abs(candidate[key] - parent[key])
        <= max(1e-6, abs(parent[key]) * 1e-5)
        for key in GEOMETRY_METRICS
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--clean-metrics", type=Path, required=True)
    parser.add_argument("--global-report", type=Path, required=True)
    parser.add_argument("--real-pose-report", type=Path, required=True)
    parser.add_argument("--residual-bank", type=Path, required=True)
    parser.add_argument("--canonical-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for path in (
        args.weights,
        args.clean_metrics,
        args.global_report,
        args.real_pose_report,
        args.residual_bank,
    ):
        if not path.is_file():
            raise ValueError(f"Required artifact is missing: {path}")
    if args.canonical_seed != 42:
        raise ValueError("Phase3am freezes only the predeclared canonical seed42")

    global_report = _load(args.global_report)
    eligible_seed_count = global_report.get("eligible_seed_count")
    if (
        global_report.get("all_seeds_eligible") is not True
        or (
            eligible_seed_count is not None
            and int(eligible_seed_count) != 3
        )
        or set(map(int, global_report.get("required_seeds", [])))
        != TRAINING_SEEDS
        or global_report.get("camera_policy") != "input_both"
        or global_report.get("official_test_set_used") is not False
        or global_report.get(
            "aggregate_incremental_improvement_at_least_0_5_percent"
        )
        is not True
    ):
        raise ValueError("Phase3ah three-seed global reconstruction gate has not passed")

    parent_provenance = global_report.get("same_policy_phase1_provenance") or {}
    parent_weights = _verify_artifact(
        parent_provenance, "weights_path", "weights_sha256"
    )
    seed_provenance = global_report.get("seed_artifact_provenance") or {}
    if set(map(int, seed_provenance)) != TRAINING_SEEDS:
        raise ValueError("Phase3ah report lacks exact per-seed artifact provenance")
    candidate_weights: dict[int, Path] = {}
    clean_metrics_paths: dict[int, Path] = {}
    for seed in sorted(TRAINING_SEEDS):
        record = seed_provenance[str(seed)]
        clean_metrics_paths[seed] = _verify_artifact(
            record, "metrics_path", "metrics_sha256"
        )
        _verify_artifact(record, "run_config_path", "run_config_sha256")
        candidate_weights[seed] = _verify_artifact(
            record, "weights_path", "weights_sha256"
        )
    if len({path.resolve() for path in candidate_weights.values()}) != 3:
        raise ValueError("Phase3ah report does not prove three distinct seed weights")
    if not _same_path(candidate_weights[42], args.weights):
        raise ValueError("Supplied candidate is not canonical Phase3ah seed42")
    if not _same_path(clean_metrics_paths[42], args.clean_metrics):
        raise ValueError("Supplied clean metrics are not canonical Phase3ah seed42")

    clean_payload = _load(args.clean_metrics)
    clean_mean = _metrics(args.clean_metrics)
    clean_scene_ids = {
        str(item.get("scene_id")) for item in clean_payload.get("scenes", [])
    }
    if not clean_scene_ids:
        raise ValueError("Canonical clean metrics contain no validation scenes")
    clean_config_path = args.clean_metrics.with_name("run_config.json")
    clean_config = _load(clean_config_path)
    if (
        clean_config.get("split") != "train"
        or clean_config.get("geometry_camera_policy") != "input_both"
        or clean_config.get("pose_residual_bank") is not None
        or not _same_path(clean_config.get("weights", ""), args.weights)
    ):
        raise ValueError("Canonical clean result has invalid production configuration")
    seed42_record = (global_report.get("seeds") or {}).get("42") or {}
    if not (
        (seed42_record.get("same_policy_incremental_gate") or {}).get("passed")
        is True
        and (seed42_record.get("system_gate") or {}).get("passed") is True
    ):
        raise ValueError("Canonical Phase3ah seed42 did not pass both global gates")

    robust = _load(args.real_pose_report)
    if (
        robust.get("status") != "complete"
        or robust.get("accepted") is not True
        or set(map(int, robust.get("training_seeds", []))) != TRAINING_SEEDS
        or set(map(int, robust.get("noise_seeds", []))) != NOISE_SEEDS
        or int(robust.get("training_horizon", -1)) != 500
        or int(robust.get("checkpoint", -1)) != 400
        or robust.get("camera_policy") != "input_both"
        or robust.get("pose_residual_sampling") != "trajectory"
        or abs(float(robust.get("pose_residual_scale", -1.0)) - 0.1) > 1e-12
        or robust.get("raw_accuracy_and_completeness_are_primary") is not True
        or robust.get(
            "local_gate_reliability_is_diagnostic_not_a_selection_gate"
        )
        is not True
        or robust.get("official_test_set_used") is not False
        or robust.get("navigation_used") is not False
    ):
        raise ValueError("Phase3am real-pose Raw multi-seed gate has not passed")
    robust_global = (robust.get("artifacts") or {}).get("global_report") or {}
    if (
        not _same_path(robust_global.get("path", ""), args.global_report)
        or robust_global.get("sha256") != _sha256(args.global_report)
    ):
        raise ValueError("Phase3am report belongs to a different Phase3ah report")
    robust_candidate_weights = (
        (robust.get("artifacts") or {}).get("candidate_weights") or {}
    )
    for seed in TRAINING_SEEDS:
        record = robust_candidate_weights.get(str(seed)) or {}
        if (
            not _same_path(record.get("path", ""), candidate_weights[seed])
            or record.get("sha256") != _sha256(candidate_weights[seed])
        ):
            raise ValueError(f"Phase3am candidate seed{seed} provenance changed")

    expected_scenes = _scene_ids(Path(clean_config["scene_list_file"]))
    if set(expected_scenes) != clean_scene_ids:
        raise ValueError("Canonical clean scenes do not match its validation manifest")
    records = robust.get("records") or []
    expected_pairs = {
        (training_seed, noise_seed)
        for training_seed in TRAINING_SEEDS
        for noise_seed in NOISE_SEEDS
    }
    observed_pairs = {
        (int(record.get("training_seed")), int(record.get("noise_seed")))
        for record in records
    }
    if len(records) != 9 or observed_pairs != expected_pairs:
        raise ValueError("Phase3am report does not contain the exact 3x3 grid")

    source_paths: dict[str, str] = {}
    verified_records: list[dict[str, object]] = []
    per_seed_ratios: dict[int, dict[str, list[float]]] = {
        seed: {"raw_acc": [], "raw_comp": []} for seed in TRAINING_SEEDS
    }
    parent_paths_by_noise: dict[int, Path] = {}
    for record in sorted(
        records,
        key=lambda item: (int(item["training_seed"]), int(item["noise_seed"])),
    ):
        training_seed = int(record["training_seed"])
        noise_seed = int(record["noise_seed"])
        parent_path = Path(record.get("parent_path", ""))
        candidate_path = Path(record.get("candidate_path", ""))
        if not parent_path.is_file() or not candidate_path.is_file():
            raise ValueError("Phase3am record points to a missing metrics file")
        parent_config = _validate_noisy_result(
            parent_path,
            expected_scenes=expected_scenes,
            scale=0.1,
            seed=noise_seed,
        )
        candidate_config = _validate_noisy_result(
            candidate_path,
            expected_scenes=expected_scenes,
            scale=0.1,
            seed=noise_seed,
        )
        _validate_weights(
            parent_config, metrics_path=parent_path, expected=parent_weights
        )
        _validate_weights(
            candidate_config,
            metrics_path=candidate_path,
            expected=candidate_weights[training_seed],
        )
        _validate_pairing(
            parent_config, candidate_config, comparison_mode="global_candidate"
        )
        if not _same_path(parent_config.get("pose_residual_bank", ""), args.residual_bank):
            raise ValueError("Phase3am record uses a different residual bank")

        # Native Phase1 has no local gate; only the six-channel candidate is
        # expected to expose local confidence diagnostics.
        parent_metrics = _metrics(parent_path, require_reliability=False)
        candidate_metrics = _metrics(candidate_path)
        _require_metric_match(
            record.get("parent_metrics") or {},
            parent_metrics,
            source=f"Phase3am parent seed{training_seed}/noise{noise_seed}",
        )
        _require_metric_match(
            record.get("candidate_metrics") or {},
            candidate_metrics,
            source=f"Phase3am candidate seed{training_seed}/noise{noise_seed}",
        )
        ratios = {
            key: candidate_metrics[key] / max(parent_metrics[key], 1e-12)
            for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
        }
        _require_metric_match(
            record.get("candidate_over_parent_ratios") or {},
            ratios,
            source=f"Phase3am ratios seed{training_seed}/noise{noise_seed}",
        )
        distance_gate = all(ratios[key] <= 1.005 for key in DISTANCE_METRICS)
        geometry_match = _geometry_match(parent_metrics, candidate_metrics)
        if (
            not distance_gate
            or not geometry_match
            or record.get("distance_metric_guardrail") is not True
            or record.get("geometry_match") is not True
            or record.get("passed_pair_gate") is not True
        ):
            raise ValueError(
                f"Phase3am pair seed{training_seed}/noise{noise_seed} did not pass"
            )
        existing_parent = parent_paths_by_noise.setdefault(noise_seed, parent_path)
        if not _same_path(existing_parent, parent_path):
            raise ValueError("Phase3am did not reuse one fixed parent per noise seed")
        per_seed_ratios[training_seed]["raw_acc"].append(ratios["raw_acc"])
        per_seed_ratios[training_seed]["raw_comp"].append(ratios["raw_comp"])
        source_paths[
            f"pose_candidate_seed{training_seed}_noise{noise_seed}_metrics"
        ] = str(candidate_path)
        source_paths[
            f"pose_candidate_seed{training_seed}_noise{noise_seed}_config"
        ] = str(candidate_path.with_name("run_config.json"))
        verified_records.append(
            {
                "training_seed": training_seed,
                "noise_seed": noise_seed,
                "parent_metrics_sha256": _sha256(parent_path),
                "candidate_metrics_sha256": _sha256(candidate_path),
                "candidate_config_sha256": _sha256(
                    candidate_path.with_name("run_config.json")
                ),
            }
        )
    for noise_seed, path in parent_paths_by_noise.items():
        source_paths[f"pose_parent_noise{noise_seed}_metrics"] = str(path)
        source_paths[f"pose_parent_noise{noise_seed}_config"] = str(
            path.with_name("run_config.json")
        )

    recomputed_per_seed: dict[str, dict[str, float]] = {}
    for seed in sorted(TRAINING_SEEDS):
        improvements = {
            key: 1.0 - statistics.fmean(per_seed_ratios[seed][key])
            for key in ("raw_acc", "raw_comp")
        }
        reported = (robust.get("per_training_seed") or {}).get(str(seed)) or {}
        if (
            reported.get("passed") is not True
            or any(
                abs(
                    float((reported.get("raw_improvements") or {}).get(key, -1.0))
                    - improvements[key]
                )
                > 1e-12
                for key in improvements
            )
            or improvements["raw_acc"] < 0.005
            or improvements["raw_comp"] < 0.005
        ):
            raise ValueError(f"Phase3am seed{seed} aggregate Raw gate did not pass")
        recomputed_per_seed[str(seed)] = improvements
    overall = {
        key: statistics.fmean(
            recomputed_per_seed[str(seed)][key] for seed in TRAINING_SEEDS
        )
        for key in ("raw_acc", "raw_comp")
    }
    reported_overall = robust.get("overall_raw_improvements") or {}
    if (
        any(abs(float(reported_overall.get(key, -1.0)) - overall[key]) > 1e-12 for key in overall)
        or overall["raw_acc"] < 0.005
        or overall["raw_comp"] < 0.005
    ):
        raise ValueError("Phase3am overall Raw gate did not pass")

    bank = _load(args.residual_bank)
    source_manifest = Path(bank.get("source_scene_list_file", ""))
    if not source_manifest.is_file():
        raise ValueError("Residual bank source manifest is missing")
    source_scene_ids = set(_scene_ids(source_manifest))
    bank_scene_ids = {str(item) for item in bank.get("scene_ids", [])}
    residuals = bank.get("residuals") or []
    if (
        bank.get("source_split") != "train"
        or not source_scene_ids
        or bank_scene_ids != source_scene_ids
        or int(bank.get("residual_count", -1)) != len(residuals)
        or not residuals
        or not _same_path(bank.get("weights", ""), parent_weights)
        or source_scene_ids & clean_scene_ids
    ):
        raise ValueError("Residual-bank provenance or validation isolation failed")

    sources = {
        "weights": str(args.weights),
        "clean_metrics": str(args.clean_metrics),
        "clean_run_config": str(clean_config_path),
        "global_multiseed_report": str(args.global_report),
        "real_pose_multiseed_report": str(args.real_pose_report),
        "residual_bank": str(args.residual_bank),
        "pose_calibration_scene_manifest": str(source_manifest),
        "reconstruction_evaluator": "nav3r/eval/in_domain.py",
        "consistency_metrics": "nav3r/consistency.py",
        "empirical_pose_perturbation": "nav3r/bridge/empirical_pose.py",
        "confidence_fusion": "nav3r/confidence.py",
        "stream_aggregator": "stream3r/models/components/aggregator/streamaggregator.py",
        "stream3r_model": "stream3r/models/stream3r.py",
        "multiview_model": "stream3r/models/multiview_dust3r_module.py",
        "phase3am_runner": "scripts/run_phase3am_real_pose_raw_multiseed.sh",
        "phase3am_summary": "scripts/summarize_phase3am_real_pose_raw_multiseed.py",
        "candidate_freezer": "scripts/freeze_phase3am_reconstruction_candidate.py",
        "final_test_runner": "scripts/run_frozen_reconstruction_final_test.sh",
        "final_test_summary": "scripts/summarize_final_reconstruction_test.py",
        "validation_scene_manifest": "configs/data_splits/hm3d_nav3r_v1_val.txt",
        "test_scene_manifest": "configs/data_splits/hm3d_nav3r_v1_test.txt",
        **source_paths,
    }
    missing_sources = [path for path in sources.values() if not Path(path).is_file()]
    if missing_sources:
        raise ValueError(f"Freeze source is missing: {missing_sources}")
    hashes = {name: _sha256(Path(path)) for name, path in sources.items()}
    output = {
        "label": args.label,
        "status": "frozen_reconstruction_candidate",
        "freeze_schema": "phase3am_raw_multiseed",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "sha256": hashes,
        "clean_validation_mean": clean_mean,
        "real_pose_verified_records": verified_records,
        "real_pose_per_training_seed_raw_improvements": recomputed_per_seed,
        "real_pose_overall_raw_improvements": overall,
        "gates": {
            "metric_anchored_required": True,
            "geometry_camera_policy": "input_both",
            "pose_residual_sampling": "trajectory",
            "multiseed_all_passed": True,
            "real_pose_all_nine_pairs_passed": True,
            "raw_accuracy_and_completeness_are_primary": True,
            "local_gate_reliability_structural_limitation_recorded": True,
            "official_test_set_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": output["status"], "label": args.label}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
