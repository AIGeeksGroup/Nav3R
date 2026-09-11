from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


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


def _require_matching_metrics(
    expected: dict,
    observed: dict,
    keys: set[str],
    *,
    source: str,
) -> None:
    missing = sorted(keys - set(observed))
    if missing:
        raise ValueError(f"{source} is missing clean metrics: {missing}")
    mismatched = [
        key
        for key in sorted(keys)
        if abs(float(expected[key]) - float(observed[key])) > 1e-12
    ]
    if mismatched:
        raise ValueError(f"{source} does not match the supplied clean metrics: {mismatched}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--clean-metrics", type=Path, required=True)
    parser.add_argument("--multiseed-report", type=Path, required=True)
    parser.add_argument("--robustness-report", type=Path, required=True)
    parser.add_argument("--canonical-seed", default="42")
    parser.add_argument("--minimum-accepted-residual-scale", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for path in (
        args.weights,
        args.clean_metrics,
        args.multiseed_report,
        args.robustness_report,
    ):
        if not path.is_file():
            raise ValueError(f"Required artifact is missing: {path}")

    multiseed = _load(args.multiseed_report)
    if (
        multiseed.get("all_seeds_eligible") is not True
        or int(multiseed.get("eligible_seed_count", 0)) != 3
    ):
        raise ValueError("Multi-seed reconstruction gate has not passed")
    if multiseed.get("official_test_set_used") is not False:
        raise ValueError("Multi-seed report does not prove test-set isolation")
    if multiseed.get("camera_policy") != "input_both":
        raise ValueError("Multi-seed report did not use the production input_both camera policy")
    required_seeds = {"42", "123", "777"}
    if set(map(str, multiseed.get("required_seeds", []))) != required_seeds:
        raise ValueError("Multi-seed report does not enforce seeds 42/123/777")
    seed_provenance = multiseed.get("seed_artifact_provenance", {})
    if set(map(str, seed_provenance)) != required_seeds:
        raise ValueError("Multi-seed report lacks per-seed artifact provenance")
    seed_metric_paths = dict(multiseed.get("seed_metric_paths", {}))
    verified_weight_paths = set()
    for seed in sorted(required_seeds):
        record = seed_provenance[seed]
        for path_key, sha_key in (
            ("metrics_path", "metrics_sha256"),
            ("run_config_path", "run_config_sha256"),
            ("weights_path", "weights_sha256"),
        ):
            path = Path(record.get(path_key, ""))
            expected_sha = record.get(sha_key)
            if not path.is_file() or not expected_sha or _sha256(path) != expected_sha:
                raise ValueError(
                    f"Multi-seed {seed} {path_key} provenance is missing or changed"
                )
        if not _same_path(record["metrics_path"], seed_metric_paths.get(seed, "")):
            if seed not in seed_metric_paths:
                # Phase3ah predates the convenience map but already pins the exact
                # per-seed metrics in seed_artifact_provenance.
                seed_metric_paths[seed] = record["metrics_path"]
            else:
                raise ValueError(
                    f"Multi-seed {seed} metrics provenance path is inconsistent"
                )
        verified_weight_paths.add(str(Path(record["weights_path"]).resolve()))
    if len(verified_weight_paths) != 3:
        raise ValueError("Multi-seed report does not prove three distinct weights artifacts")

    robustness = _load(args.robustness_report)
    comparison_mode = robustness.get("comparison_mode", "local_refinement")
    if comparison_mode not in {"local_refinement", "global_candidate"}:
        raise ValueError(f"Unknown robustness comparison mode: {comparison_mode}")
    if comparison_mode == "local_refinement":
        if (
            (multiseed.get("policy") or {}).get(
                "all_seeds_must_pass_geometry_and_reliability"
            )
            is not True
        ):
            raise ValueError(
                "Final multi-seed report does not prove local-confidence reliability"
            )
    elif multiseed.get("aggregate_incremental_improvement_at_least_0_5_percent") is not True:
        raise ValueError("Global candidate multi-seed report lacks material Raw improvement")
    if robustness.get("accepted") is not True:
        raise ValueError("Empirical-pose robustness gate has not passed")
    policy = robustness.get("policy", {})
    if policy.get("all_acceptance_pairs_must_pass") is not True:
        raise ValueError("Robustness report lacks the all-seed acceptance invariant")
    if robustness.get("official_test_set_used") is not False:
        raise ValueError("Robustness report does not prove official-test isolation")
    if robustness.get("camera_policy") != "input_both":
        raise ValueError("Robustness report uses the wrong geometry camera policy")
    if robustness.get("pose_residual_sampling") != "trajectory":
        raise ValueError("Robustness report did not preserve residual trajectories")
    robustness_local_report = (
        (robustness.get("artifacts") or {}).get("local_confidence_report") or {}
    )
    if not _same_path(
        robustness_local_report.get("path", ""), args.multiseed_report
    ):
        raise ValueError("Robustness report belongs to a different multi-seed report")
    if robustness_local_report.get("sha256") != _sha256(args.multiseed_report):
        raise ValueError("Robustness multi-seed report hash no longer matches")
    expected_robustness_scales = {0.1, 0.25, 1.0}
    expected_robustness_seeds = {20260721, 20260722, 20260723}
    declared_scales = {float(item) for item in policy.get("required_scales", [])}
    declared_seeds = {
        int(item) for item in policy.get("required_noise_seeds_per_scale", [])
    }
    if declared_scales != expected_robustness_scales:
        raise ValueError("Robustness report does not enforce scales 0.1/0.25/1.0")
    if declared_seeds != expected_robustness_seeds:
        raise ValueError("Robustness report does not enforce all three pose-noise seeds")
    if policy.get("scale_noise_seed_pairs_must_be_unique") is not True:
        raise ValueError("Robustness report does not enforce unique scale/seed pairs")
    observed_scales = set()
    observed_pairs = set()
    for scale_key, scale_payload in (robustness.get("scales") or {}).items():
        scale = float(scale_key)
        observed_scales.add(scale)
        records = scale_payload.get("records", [])
        observed_seeds = {int(record.get("noise_seed")) for record in records}
        if observed_seeds != expected_robustness_seeds:
            raise ValueError(f"Robustness scale {scale} has an incomplete seed set")
        for record in records:
            pair = (scale, int(record["noise_seed"]))
            if pair in observed_pairs:
                raise ValueError("Robustness report contains a duplicate scale/seed pair")
            observed_pairs.add(pair)
            if abs(scale - float((robustness.get("acceptance") or {}).get("scale", -1.0))) < 1e-12:
                if record.get("passed_pair_gate") is not True:
                    raise ValueError("A robustness acceptance-scale seed did not pass")
    if observed_scales != expected_robustness_scales:
        raise ValueError("Robustness report does not contain the complete scale grid")
    acceptance = robustness.get("acceptance") or {}
    if float(acceptance.get("scale", -1.0)) < args.minimum_accepted_residual_scale:
        raise ValueError("Empirical-pose acceptance scale is below the freeze requirement")
    if acceptance.get("material_raw_gain") is not True:
        raise ValueError("Robustness report lacks material Raw gain")
    if acceptance.get("reliability_gate") is not True:
        raise ValueError("Robustness report did not pass its declared reliability gate")
    if comparison_mode == "local_refinement":
        if acceptance.get("material_reliability_gain") is not True:
            raise ValueError("Local-refinement robustness lacks material reliability gain")
    elif acceptance.get("candidate_clean_absolute_reliability") is not True:
        raise ValueError("Global candidate lacks absolute local-confidence reliability")
    robust_candidate_weights = (robustness.get("artifacts") or {}).get("candidate_weights") or {}
    if not _same_path(robust_candidate_weights.get("path", ""), args.weights):
        raise ValueError("Robustness report belongs to different candidate weights")
    if robust_candidate_weights.get("sha256") != _sha256(args.weights):
        raise ValueError("Robustness candidate-weight hash no longer matches")

    metrics_payload = _load(args.clean_metrics)
    clean_mean = metrics_payload.get("mean", {})
    clean_scene_ids = {
        str(record.get("scene_id")) for record in metrics_payload.get("scenes", [])
    }
    if not clean_scene_ids:
        raise ValueError("Clean metrics do not contain validation scene records")
    required_metrics = {
        "raw_acc",
        "raw_comp",
        "raw_nc",
        "metric_acc",
        "metric_comp",
        "metric_nc",
        "geometry_trajectory_ate_sim3",
        "geometry_trajectory_rpe_translation",
        "geometry_trajectory_rpe_rotation_deg",
        "geometry_trajectory_log_scale_drift",
        "geometry_trajectory_global_log_scale_error",
        "depth_scale_consistency",
        "depth_global_log_scale_error",
        "local_gate_confidence_error_correlation",
        "local_gate_high_minus_low_error",
        "local_gate_high_confidence_error",
        "local_gate_count",
    }
    missing = sorted(required_metrics - set(clean_mean))
    if missing:
        raise ValueError(f"Clean metrics are incomplete: {missing}")
    run_config_path = args.clean_metrics.with_name("run_config.json")
    if not run_config_path.is_file():
        raise ValueError(f"Missing clean run configuration: {run_config_path}")
    run_config = _load(run_config_path)
    if run_config.get("split") != "train":
        raise ValueError("Frozen candidate must come from the held-out training validation split")
    if run_config.get("geometry_camera_policy") != "input_both":
        raise ValueError("Frozen candidate clean metrics must use input_both")
    if run_config.get("pose_residual_bank") is not None:
        raise ValueError("Frozen candidate clean metrics cannot contain pose residuals")
    recorded_weights = run_config.get("weights")
    if not recorded_weights or not _same_path(recorded_weights, args.weights):
        raise ValueError("Clean metrics do not belong to the supplied candidate weights")

    canonical_metrics_path = seed_metric_paths.get(str(args.canonical_seed))
    if not canonical_metrics_path or not _same_path(canonical_metrics_path, args.clean_metrics):
        raise ValueError("Clean metrics are not the canonical seed in the multi-seed report")
    canonical_provenance = seed_provenance[str(args.canonical_seed)]
    if not _same_path(canonical_provenance["weights_path"], args.weights):
        raise ValueError("Canonical multi-seed record belongs to different weights")
    seed_record = (multiseed.get("seeds") or {}).get(str(args.canonical_seed))
    if not isinstance(seed_record, dict):
        raise ValueError("Multi-seed report is missing the canonical seed record")
    if comparison_mode == "local_refinement":
        if seed_record.get("eligible") is not True:
            raise ValueError("Multi-seed canonical local-refinement seed is not eligible")
        _require_matching_metrics(
            clean_mean,
            (seed_record.get("selection") or {}).get("metrics", {}),
            required_metrics,
            source="Multi-seed canonical record",
        )
    elif not (
        (seed_record.get("same_policy_incremental_gate") or {}).get("passed") is True
        and (seed_record.get("system_gate") or {}).get("passed") is True
    ):
        raise ValueError("Multi-seed canonical global candidate did not pass both gates")
    _require_matching_metrics(
        clean_mean,
        robustness.get("candidate_clean", {}),
        required_metrics,
        source="Empirical-pose robustness report",
    )

    residual_bank = robustness.get("residual_bank") or {}
    residual_bank_path_value = residual_bank.get("path")
    residual_bank_sha256 = residual_bank.get("sha256")
    if not residual_bank_path_value or not residual_bank_sha256:
        raise ValueError("Robustness report lacks residual-bank provenance")
    residual_bank_path = Path(residual_bank_path_value)
    if not residual_bank_path.is_file():
        raise ValueError(f"Residual bank recorded by robustness report is missing: {residual_bank_path}")
    if _sha256(residual_bank_path) != residual_bank_sha256:
        raise ValueError("Residual-bank hash no longer matches the robustness report")
    if residual_bank.get("source_split") != "train":
        raise ValueError("Robustness report does not prove a training-only residual bank")
    if residual_bank.get("disjoint_from_evaluation_scenes") is not True:
        raise ValueError("Robustness report does not prove residual/evaluation disjointness")
    source_manifest_value = residual_bank.get("source_scene_manifest")
    source_manifest_sha256 = residual_bank.get("source_scene_manifest_sha256")
    source_manifest = Path(source_manifest_value or "")
    if (
        not source_manifest_value
        or not source_manifest.is_file()
        or not source_manifest_sha256
        or _sha256(source_manifest) != source_manifest_sha256
    ):
        raise ValueError("Residual-bank source-manifest provenance is missing or changed")
    source_scene_ids = {
        line.strip()
        for line in source_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    bank_payload = _load(residual_bank_path)
    bank_scene_ids = {str(item) for item in bank_payload.get("scene_ids", [])}
    bank_residuals = bank_payload.get("residuals", [])
    if (
        bank_payload.get("source_split") != "train"
        or not _same_path(bank_payload.get("source_scene_list_file", ""), source_manifest)
        or bank_scene_ids != source_scene_ids
        or not bank_residuals
        or int(bank_payload.get("residual_count", -1)) != len(bank_residuals)
        or int(residual_bank.get("source_scene_count", -1)) != len(source_scene_ids)
        or int(residual_bank.get("residual_count", -1)) != len(bank_residuals)
    ):
        raise ValueError("Residual-bank contents do not match declared provenance")
    if source_scene_ids & clean_scene_ids:
        raise ValueError("Residual-bank calibration scenes overlap clean validation scenes")
    robust_baseline_weights = (
        (robustness.get("artifacts") or {}).get("residual_source_weights") or {}
    )
    bank_source_weights = bank_payload.get("weights")
    robust_baseline_path_value = robust_baseline_weights.get("path")
    robust_baseline_path = Path(robust_baseline_path_value or "")
    if (
        not bank_source_weights
        or not robust_baseline_path_value
        or not robust_baseline_path.is_file()
        or not _same_path(bank_source_weights, robust_baseline_path)
        or residual_bank.get("source_weights") is None
        or not _same_path(residual_bank["source_weights"], robust_baseline_path)
        or robust_baseline_weights.get("sha256")
        != _sha256(robust_baseline_path)
    ):
        raise ValueError("Residual bank does not belong to the declared baseline weights")

    sources = {
        "weights": str(args.weights),
        "clean_metrics": str(args.clean_metrics),
        "clean_run_config": str(run_config_path),
        "multiseed_report": str(args.multiseed_report),
        "robustness_report": str(args.robustness_report),
        "residual_bank": str(residual_bank_path),
        "pose_calibration_scene_manifest": str(source_manifest),
        "reconstruction_evaluator": "nav3r/eval/in_domain.py",
        "consistency_metrics": "nav3r/consistency.py",
        "empirical_pose_perturbation": "nav3r/bridge/empirical_pose.py",
        "confidence_fusion": "nav3r/confidence.py",
        "stream_aggregator": "stream3r/models/components/aggregator/streamaggregator.py",
        "stream3r_model": "stream3r/models/stream3r.py",
        "multiview_model": "stream3r/models/multiview_dust3r_module.py",
        "empirical_pose_runner": "scripts/run_phase3ai_real_pose_robustness.sh",
        "empirical_pose_immutable_runner": "scripts/immutable/run_phase3ai_real_pose_robustness_c6e9bb15.sh",
        "empirical_pose_summary": "scripts/summarize_phase3ai_real_pose_robustness.py",
        "candidate_freezer": "scripts/freeze_reconstruction_candidate.py",
        "final_test_runner": "scripts/run_frozen_reconstruction_final_test.sh",
        "final_test_summary": "scripts/summarize_final_reconstruction_test.py",
        "validation_scene_manifest": "configs/data_splits/hm3d_nav3r_v1_val.txt",
        "test_scene_manifest": "configs/data_splits/hm3d_nav3r_v1_test.txt",
    }
    missing_protocol_sources = [
        path for path in sources.values() if not Path(path).is_file()
    ]
    if missing_protocol_sources:
        raise ValueError(f"Freeze protocol source is missing: {missing_protocol_sources}")
    hashes = {name: _sha256(Path(path)) for name, path in sources.items()}
    output = {
        "label": args.label,
        "status": "frozen_reconstruction_candidate",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "sha256": hashes,
        "clean_validation_mean": {key: float(clean_mean[key]) for key in sorted(required_metrics)},
        "gates": {
            "metric_anchored_required": True,
            "geometry_camera_policy": "input_both",
            "pose_residual_sampling": "trajectory",
            "multiseed_all_passed": True,
            "empirical_pose_all_acceptance_seeds_passed": True,
            "official_test_set_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "label": args.label}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
