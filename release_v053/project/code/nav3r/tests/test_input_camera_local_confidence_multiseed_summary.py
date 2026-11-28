import hashlib
import json
import sys
from pathlib import Path

from scripts.summarize_input_camera_local_confidence_multiseed import main


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(*, parent: bool = False, candidate: bool = False) -> dict[str, float]:
    values = {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "raw_nc": 0.6,
        "metric_acc": 1.0,
        "metric_comp": 1.0,
        "metric_nc": 0.6,
        "depth_scale_consistency": 1.0,
        "depth_global_log_scale_error": 1.0,
        "geometry_trajectory_ate_sim3": 0.0,
        "geometry_trajectory_rpe_translation": 0.0,
        "geometry_trajectory_rpe_rotation_deg": 0.0,
        "geometry_trajectory_log_scale_drift": 0.0,
        "geometry_trajectory_global_log_scale_error": 0.0,
        "local_gate_confidence_error_correlation": 0.20,
        "local_gate_high_minus_low_error": 0.20,
        "local_gate_high_confidence_error": 0.50,
        "local_gate_count": 100.0,
    }
    if parent or candidate:
        values.update(raw_acc=0.98, metric_acc=0.99, depth_scale_consistency=0.90)
    if candidate:
        values.update(
            raw_acc=0.97,
            metric_acc=0.985,
            depth_scale_consistency=0.89,
            local_gate_confidence_error_correlation=0.17,
            local_gate_high_minus_low_error=0.19,
            local_gate_high_confidence_error=0.49,
        )
    return values


def _write_metrics(
    root: Path,
    name: str,
    weights: Path,
    *,
    mean: dict[str, float],
    camera_policy: str | None,
) -> Path:
    directory = root / name / "HM3D"
    directory.mkdir(parents=True)
    metrics = directory / "metrics.json"
    payload = {"mean": mean, "scenes": [{"scene_id": "scene-a"}]}
    if camera_policy is not None:
        payload["geometry_camera_source"] = camera_policy
    metrics.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    config = {"split": "train", "weights": str(weights.resolve())}
    if camera_policy is not None:
        config.update(
            geometry_camera_policy=camera_policy,
            pose_residual_bank=None,
            pose_noise_translation_std=0.0,
            pose_noise_rotation_deg_std=0.0,
        )
    (directory / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    return metrics


def test_multiseed_summary_accepts_three_distinct_reproductions(
    tmp_path: Path, monkeypatch
) -> None:
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\n", encoding="utf-8")
    baseline_weights = tmp_path / "baseline.bin"
    baseline_weights.write_bytes(b"baseline")
    baseline = _write_metrics(
        tmp_path,
        "baseline",
        baseline_weights,
        mean=_mean(),
        camera_policy=None,
    )

    parent_records = {}
    candidate_paths = {}
    for seed in (42, 123, 777):
        parent_weights = tmp_path / f"parent-{seed}.bin"
        candidate_weights = tmp_path / f"candidate-{seed}.bin"
        parent_weights.write_bytes(f"parent-{seed}".encode())
        candidate_weights.write_bytes(f"candidate-{seed}".encode())
        parent = _write_metrics(
            tmp_path,
            f"parent-{seed}",
            parent_weights,
            mean=_mean(parent=True),
            camera_policy="input_both",
        )
        candidate = _write_metrics(
            tmp_path,
            f"candidate-{seed}",
            candidate_weights,
            mean=_mean(candidate=True),
            camera_policy="input_both",
        )
        candidate_paths[str(seed)] = candidate
        parent_records[str(seed)] = {
            "metrics_path": str(parent),
            "metrics_sha256": _sha(parent),
            "weights_path": str(parent_weights.resolve()),
            "weights_sha256": _sha(parent_weights),
        }

    global_report_path = tmp_path / "global.json"
    global_report_path.write_text(
        json.dumps(
            {
                "all_seeds_eligible": True,
                "required_seeds": [42, 123, 777],
                "official_test_set_used": False,
                "camera_policy": "input_both",
                "baseline_provenance": {
                    "metrics_path": str(baseline),
                    "metrics_sha256": _sha(baseline),
                },
                "seed_artifact_provenance": parent_records,
            }
        ),
        encoding="utf-8",
    )
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        json.dumps(
            {
                "selected": "step25",
                "camera_policy": "input_both",
                "calibration_target_aggregation": "patch_mean_error",
                "official_test_set_used": False,
                "candidates": [{"name": "step25", "eligible": True}],
                "candidate_provenance": {
                    "step25": {
                        "metrics_sha256": _sha(candidate_paths["42"]),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "summary.json"
    argv = [
        "summary",
        "--global-report",
        str(global_report_path),
        "--seed42-selection",
        str(selection_path),
        "--scene-manifest",
        str(manifest),
        "--calibration-target-aggregation",
        "patch_mean_error",
        "--output",
        str(output),
    ]
    for seed in (42, 123, 777):
        argv.extend(["--candidate", f"{seed}={candidate_paths[str(seed)]}"])
    monkeypatch.setattr(sys, "argv", argv)

    assert main() == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["all_seeds_eligible"]
    assert payload["eligible_seed_count"] == 3
    assert payload["selected_checkpoint"] == "step25"
    assert payload["calibration_target_aggregation"] == "patch_mean_error"
