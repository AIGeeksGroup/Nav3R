from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


LOWER = (
    "raw_acc",
    "raw_comp",
    "metric_acc",
    "metric_comp",
    "geometry_trajectory_ate_sim3",
    "geometry_trajectory_rpe_translation",
    "geometry_trajectory_rpe_rotation_deg",
    "geometry_trajectory_log_scale_drift",
    "geometry_trajectory_global_log_scale_error",
    "depth_scale_consistency",
    "depth_global_log_scale_error",
)
HIGHER = ("raw_nc", "metric_nc")
CONSISTENCY = LOWER[4:]
PAIRING_CONFIG_KEYS = (
    "split",
    "data_root",
    "scene_list_file",
    "kf_every",
    "max_views",
    "prior_source",
    "mvsplat_near",
    "mvsplat_far",
    "point_outlier_quantile",
    "mvsplat_adaptive_depth",
    "geometry_camera_policy",
)
MODEL_CONFIG_KEYS = (
    "in_chans",
    "hint_confidence_mode",
    "local_hint_fusion",
    "local_hint_hidden_dim",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def _validate_paired_config(baseline: dict, candidate: dict) -> None:
    for key in PAIRING_CONFIG_KEYS:
        if key not in baseline or key not in candidate:
            raise ValueError(f"Final-test run config is missing paired key: {key}")
        if baseline[key] != candidate[key]:
            raise ValueError(
                f"Final-test paired config mismatch for {key}: "
                f"{baseline[key]!r} != {candidate[key]!r}"
            )
    expected_models = {
        "baseline": {
            "in_chans": 5,
            "hint_confidence_mode": "binary",
            "local_hint_fusion": False,
            "local_hint_hidden_dim": 64,
        },
        "candidate": {
            "in_chans": 6,
            "hint_confidence_mode": "mask_confidence",
            "local_hint_fusion": True,
            "local_hint_hidden_dim": 64,
        },
    }
    for role, config in (("baseline", baseline), ("candidate", candidate)):
        for key in MODEL_CONFIG_KEYS:
            if config.get(key) != expected_models[role][key]:
                raise ValueError(
                    f"Invalid final-test {role} model config {key}: "
                    f"{config.get(key)!r}"
                )
        if config.get("pose_residual_bank") is not None:
            raise ValueError(f"Final-test {role} unexpectedly uses pose residuals")
        # The evaluator records its inert CLI default ("iid") even when no
        # residual bank is supplied. This does not sample or perturb a pose.
        if config.get("pose_residual_sampling") not in {None, "iid"}:
            raise ValueError(
                f"Final-test {role} has an invalid residual sampling mode"
            )
        if float(config.get("pose_noise_translation_std", 0.0)) != 0.0:
            raise ValueError(f"Final-test {role} uses translation pose noise")
        if float(config.get("pose_noise_rotation_deg_std", 0.0)) != 0.0:
            raise ValueError(f"Final-test {role} uses rotation pose noise")


def _load_result(path: Path, expected_scenes: list[str]) -> tuple[dict, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = [str(item["scene_id"]) for item in payload.get("scenes", [])]
    if scenes != expected_scenes and set(scenes) != set(expected_scenes):
        raise ValueError(f"Official-test scene mismatch: {path}")
    config_path = path.with_name("run_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split") != "test":
        raise ValueError(f"Final reconstruction result must use split=test: {path}")
    values = payload.get("mean", {})
    missing = sorted((set(LOWER) | set(HIGHER)) - set(values))
    if missing:
        raise ValueError(f"Missing final-test metrics {missing}: {path}")
    return {key: float(values[key]) for key in (*LOWER, *HIGHER)}, config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-weights", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frozen = json.loads(args.frozen_manifest.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen_reconstruction_candidate":
        raise ValueError("Candidate is not frozen")
    if frozen.get("gates", {}).get("official_test_set_used") is not False:
        raise ValueError("Frozen manifest does not prove that the test set was untouched")
    expected_scenes = [
        line.strip()
        for line in args.scene_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    baseline, baseline_config = _load_result(args.baseline, expected_scenes)
    candidate, candidate_config = _load_result(args.candidate, expected_scenes)
    _validate_paired_config(baseline_config, candidate_config)
    if baseline_config.get("geometry_camera_policy") != "input_both":
        raise ValueError("Final test must use the frozen input_both camera policy")
    if not args.baseline_weights.is_file() or not _same_path(
        baseline_config.get("weights", ""), args.baseline_weights
    ):
        raise ValueError("Final-test baseline result belongs to different weights")
    frozen_sources = frozen.get("sources", {})
    frozen_hashes = frozen.get("sha256", {})
    candidate_weights = Path(frozen_sources.get("weights", ""))
    if not candidate_weights.is_file():
        raise ValueError("Frozen candidate weights are missing")
    if not _same_path(candidate_config.get("weights", ""), candidate_weights):
        raise ValueError("Final-test candidate result belongs to different weights")
    if frozen_hashes.get("weights") != _sha256(candidate_weights):
        raise ValueError("Frozen candidate weight hash changed before final summary")
    ratios = {key: candidate[key] / max(baseline[key], 1e-12) for key in (*LOWER, *HIGHER)}
    consistency_average_ratio = mean(ratios[key] for key in CONSISTENCY)
    best_raw_improvement = max(1.0 - ratios["raw_acc"], 1.0 - ratios["raw_comp"])
    passed = (
        all(ratios[key] <= 1.005 for key in LOWER[:4])
        and all(ratios[key] >= 0.99 for key in HIGHER)
        and all(ratios[key] <= 1.05 for key in CONSISTENCY)
        and consistency_average_ratio <= 1.0
        and best_raw_improvement >= 0.02
    )
    output = {
        "protocol": {
            "dataset": "HM3D scans_test",
            "scene_manifest": str(args.scene_manifest),
            "scene_count": len(expected_scenes),
            "paired_configuration": True,
            "configuration_frozen_before_test": True,
            "test_used_for_tuning": False,
            "metric_anchored_required": True,
        },
        "frozen_candidate": frozen,
        "baseline": baseline,
        "candidate": candidate,
        "candidate_over_baseline_ratios": ratios,
        "candidate_relative_change_percent": {
            key: (ratios[key] - 1.0) * 100.0 for key in ratios
        },
        "consistency_average_ratio": consistency_average_ratio,
        "best_raw_improvement": best_raw_improvement,
        "passed_final_test_gate": passed,
        "promotion_decision": (
            "promote_reconstruction_candidate" if passed else "keep_as_research_candidate"
        ),
        "baseline_run_config": baseline_config,
        "candidate_run_config": candidate_config,
        "weights": {
            "baseline": {
                "path": str(args.baseline_weights.resolve()),
                "sha256": _sha256(args.baseline_weights),
            },
            "candidate": {
                "path": str(candidate_weights.resolve()),
                "sha256": _sha256(candidate_weights),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed_final_test_gate": passed, "promotion_decision": output["promotion_decision"]}))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
