import json
import hashlib
from pathlib import Path
import subprocess
import sys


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


def test_final_runner_is_single_claim_and_resumable_for_the_same_frozen_candidate() -> None:
    source = Path("scripts/run_frozen_reconstruction_final_test.sh").read_text(
        encoding="utf-8"
    )
    assert 'trap cleanup EXIT' in source
    assert "trap 'exit 130' INT" in source
    assert "trap 'exit 143' TERM" in source
    assert 'exit 75' in source
    assert 'if [[ ! -f "${baseline_output}/HM3D/metrics.json" ]]' in source
    assert 'if [[ ! -f "${candidate_output}/HM3D/metrics.json" ]]' in source
    assert '"${summary_status}" -ne 0 && "${summary_status}" -ne 2' in source
    assert 'FINAL_TEST_COMPLETE' in source
    assert "--geometry_camera_policy input_both" in source
    assert 'baseline_output="${OUTPUT_ROOT}/phase1_fixed_binary_input_both"' in source
    assert "--no-local_hint_fusion" in source


def test_phase3ak_continuation_freezes_before_the_only_official_test() -> None:
    source = Path("scripts/run_phase3ak_freeze_and_final_test.sh").read_text(
        encoding="utf-8"
    )
    assert source.startswith("#!/usr/bin/env bash\nset -euo pipefail")
    assert "phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors" in source
    assert 'ROBUSTNESS_REPORT="reports/phase3ak_phase3ah_real_pose_robustness_seed42.json"' in source
    freeze_call = source.index("scripts/freeze_reconstruction_candidate.py")
    test_call = source.index("scripts/run_frozen_reconstruction_final_test.sh")
    assert freeze_call < test_call
    assert "--minimum-accepted-residual-scale 0.1" in source


def _result(path: Path, *, lower: float, nc: float, weights: Path) -> None:
    path.parent.mkdir(parents=True)
    values = {key: lower for key in LOWER}
    values.update(raw_nc=nc, metric_nc=nc)
    path.write_text(
        json.dumps({"mean": values, "scenes": [{"scene_id": "test-scene"}]}),
        encoding="utf-8",
    )
    path.with_name("run_config.json").write_text(
        json.dumps(
            {
                "split": "test",
                "data_root": "data",
                "scene_list_file": "test-scenes.txt",
                "kf_every": 1,
                "max_views": 8,
                "prior_source": "mvsplat",
                "mvsplat_near": 0.5,
                "mvsplat_far": 20.0,
                "point_outlier_quantile": 0.99,
                "mvsplat_adaptive_depth": False,
                "geometry_camera_policy": "input_both",
                "weights": str(weights),
                "in_chans": 5 if "baseline" in path.parent.name else 6,
                "hint_confidence_mode": (
                    "binary" if "baseline" in path.parent.name else "mask_confidence"
                ),
                "local_hint_fusion": "baseline" not in path.parent.name,
                "local_hint_hidden_dim": 64,
                "pose_residual_bank": None,
                "pose_residual_sampling": "iid",
                "pose_noise_translation_std": 0.0,
                "pose_noise_rotation_deg_std": 0.0,
            }
        ),
        encoding="utf-8",
    )


def _weights_and_frozen(tmp_path: Path) -> tuple[Path, Path, dict]:
    baseline_weights = tmp_path / "baseline.safetensors"
    candidate_weights = tmp_path / "candidate.safetensors"
    baseline_weights.write_bytes(b"baseline")
    candidate_weights.write_bytes(b"candidate")
    frozen = {
        "status": "frozen_reconstruction_candidate",
        "gates": {"official_test_set_used": False},
        "sources": {"weights": str(candidate_weights)},
        "sha256": {
            "weights": hashlib.sha256(candidate_weights.read_bytes()).hexdigest()
        },
    }
    return baseline_weights, candidate_weights, frozen


def test_final_summary_promotes_only_a_frozen_generalizing_candidate(tmp_path: Path) -> None:
    baseline_weights, candidate_weights, frozen_payload = _weights_and_frozen(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("test-scene\n", encoding="utf-8")
    baseline = tmp_path / "baseline" / "metrics.json"
    candidate = tmp_path / "candidate" / "metrics.json"
    _result(baseline, lower=1.0, nc=1.0, weights=baseline_weights)
    _result(candidate, lower=0.97, nc=1.01, weights=candidate_weights)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(
        json.dumps(frozen_payload),
        encoding="utf-8",
    )
    output = tmp_path / "final.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_final_reconstruction_test.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--baseline-weights",
            str(baseline_weights),
            "--frozen-manifest",
            str(frozen),
            "--scene-manifest",
            str(manifest),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["passed_final_test_gate"]
    assert payload["promotion_decision"] == "promote_reconstruction_candidate"


def test_final_summary_rejects_a_test_regression(tmp_path: Path) -> None:
    baseline_weights, candidate_weights, frozen_payload = _weights_and_frozen(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("test-scene\n", encoding="utf-8")
    baseline = tmp_path / "baseline" / "metrics.json"
    candidate = tmp_path / "candidate" / "metrics.json"
    _result(baseline, lower=1.0, nc=1.0, weights=baseline_weights)
    _result(candidate, lower=1.01, nc=0.98, weights=candidate_weights)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(
        json.dumps(frozen_payload),
        encoding="utf-8",
    )
    output = tmp_path / "final.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_final_reconstruction_test.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--baseline-weights",
            str(baseline_weights),
            "--frozen-manifest",
            str(frozen),
            "--scene-manifest",
            str(manifest),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert not json.loads(output.read_text(encoding="utf-8"))["passed_final_test_gate"]


def test_final_summary_rejects_candidate_metrics_from_other_weights(tmp_path: Path) -> None:
    baseline_weights, candidate_weights, frozen_payload = _weights_and_frozen(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("test-scene\n", encoding="utf-8")
    baseline = tmp_path / "baseline" / "metrics.json"
    candidate = tmp_path / "candidate" / "metrics.json"
    _result(baseline, lower=1.0, nc=1.0, weights=baseline_weights)
    _result(candidate, lower=0.97, nc=1.01, weights=baseline_weights)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_final_reconstruction_test.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--baseline-weights",
            str(baseline_weights),
            "--frozen-manifest",
            str(frozen),
            "--scene-manifest",
            str(manifest),
            "--output",
            str(tmp_path / "final.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "candidate result belongs to different weights" in result.stderr


def test_final_summary_rejects_unpaired_evaluation_config(tmp_path: Path) -> None:
    baseline_weights, candidate_weights, frozen_payload = _weights_and_frozen(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("test-scene\n", encoding="utf-8")
    baseline = tmp_path / "baseline" / "metrics.json"
    candidate = tmp_path / "candidate" / "metrics.json"
    _result(baseline, lower=1.0, nc=1.0, weights=baseline_weights)
    _result(candidate, lower=0.97, nc=1.01, weights=candidate_weights)
    candidate_config = candidate.with_name("run_config.json")
    payload = json.loads(candidate_config.read_text(encoding="utf-8"))
    payload["max_views"] = 7
    candidate_config.write_text(json.dumps(payload), encoding="utf-8")
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_final_reconstruction_test.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--baseline-weights",
            str(baseline_weights),
            "--frozen-manifest",
            str(frozen),
            "--scene-manifest",
            str(manifest),
            "--output",
            str(tmp_path / "final.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "paired config mismatch for max_views" in result.stderr


def test_final_summary_rejects_wrong_native_candidate_model_config(tmp_path: Path) -> None:
    baseline_weights, candidate_weights, frozen_payload = _weights_and_frozen(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("test-scene\n", encoding="utf-8")
    baseline = tmp_path / "baseline" / "metrics.json"
    candidate = tmp_path / "candidate" / "metrics.json"
    _result(baseline, lower=1.0, nc=1.0, weights=baseline_weights)
    _result(candidate, lower=0.97, nc=1.01, weights=candidate_weights)
    candidate_config = candidate.with_name("run_config.json")
    payload = json.loads(candidate_config.read_text(encoding="utf-8"))
    payload["in_chans"] = 5
    candidate_config.write_text(json.dumps(payload), encoding="utf-8")
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_final_reconstruction_test.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--baseline-weights",
            str(baseline_weights),
            "--frozen-manifest",
            str(frozen),
            "--scene-manifest",
            str(manifest),
            "--output",
            str(tmp_path / "final.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "candidate model config in_chans" in result.stderr


def test_final_summary_allows_inert_iid_default_but_rejects_pose_noise(
    tmp_path: Path,
) -> None:
    baseline_weights, candidate_weights, frozen_payload = _weights_and_frozen(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("test-scene\n", encoding="utf-8")
    baseline = tmp_path / "baseline" / "metrics.json"
    candidate = tmp_path / "candidate" / "metrics.json"
    _result(baseline, lower=1.0, nc=1.0, weights=baseline_weights)
    _result(candidate, lower=0.97, nc=1.01, weights=candidate_weights)
    candidate_config = candidate.with_name("run_config.json")
    payload = json.loads(candidate_config.read_text(encoding="utf-8"))
    assert payload["pose_residual_bank"] is None
    assert payload["pose_residual_sampling"] == "iid"
    payload["pose_noise_translation_std"] = 0.01
    candidate_config.write_text(json.dumps(payload), encoding="utf-8")
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_final_reconstruction_test.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--baseline-weights",
            str(baseline_weights),
            "--frozen-manifest",
            str(frozen),
            "--scene-manifest",
            str(manifest),
            "--output",
            str(tmp_path / "final.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "translation pose noise" in result.stderr
