import json
import sys
from pathlib import Path

from scripts.select_input_camera_global_checkpoint import main


def _mean(raw_acc: float) -> dict[str, float]:
    return {
        "raw_acc": raw_acc,
        "raw_comp": 0.8,
        "raw_nc": 0.64,
        "metric_acc": 0.43,
        "metric_comp": 0.89,
        "metric_nc": 0.66,
        "depth_scale_consistency": 0.065,
        "depth_global_log_scale_error": 0.80,
        "geometry_trajectory_ate_sim3": 0.0008,
        "geometry_trajectory_rpe_translation": 0.001,
        "geometry_trajectory_rpe_rotation_deg": 0.004,
        "geometry_trajectory_log_scale_drift": 0.0007,
        "geometry_trajectory_global_log_scale_error": 0.0006,
    }


def _write(
    root: Path,
    name: str,
    mean: dict[str, float],
    *,
    camera_policy: str | None,
) -> Path:
    directory = root / name / "HM3D"
    directory.mkdir(parents=True)
    weights = root / f"{name}.bin"
    weights.write_bytes(name.encode())
    payload = {"mean": mean, "scenes": [{"scene_id": "scene-a"}]}
    config = {"split": "train", "weights": str(weights.resolve())}
    if camera_policy is not None:
        payload["geometry_camera_source"] = camera_policy
        config.update(
            geometry_camera_policy=camera_policy,
            pose_residual_bank=None,
            pose_noise_translation_std=0.0,
            pose_noise_rotation_deg_std=0.0,
        )
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload), encoding="utf-8")
    (directory / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    return metrics


def _run(tmp_path: Path, monkeypatch, candidate_raw_acc: float) -> tuple[int, dict]:
    scenes = tmp_path / "scenes.txt"
    scenes.write_text("scene-a\n", encoding="utf-8")
    baseline_mean = _mean(1.5)
    baseline_mean.update(raw_comp=1.2, metric_acc=0.54, metric_comp=2.3, raw_nc=0.56, metric_nc=0.58)
    baseline = _write(tmp_path, "baseline", baseline_mean, camera_policy=None)
    phase1 = _write(tmp_path, "phase1", _mean(0.54), camera_policy="input_both")
    candidate = _write(
        tmp_path,
        "candidate",
        _mean(candidate_raw_acc),
        camera_policy="input_both",
    )
    output = tmp_path / "selection.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select",
            "--scene-manifest",
            str(scenes),
            "--camera-policy",
            "input_both",
            "--baseline",
            str(baseline),
            "--same-policy-phase1",
            str(phase1),
            "--candidate",
            str(candidate),
            "--checkpoint",
            "step400",
            "--output",
            str(output),
        ],
    )
    status = main()
    return status, json.loads(output.read_text(encoding="utf-8"))


def test_checkpoint_selector_accepts_material_raw_gain(tmp_path: Path, monkeypatch) -> None:
    status, report = _run(tmp_path, monkeypatch, candidate_raw_acc=0.53)

    assert status == 0
    assert report["eligible"]
    assert report["material_raw_gain_at_least_0_5_percent"]


def test_checkpoint_selector_rejects_flat_candidate(tmp_path: Path, monkeypatch) -> None:
    status, report = _run(tmp_path, monkeypatch, candidate_raw_acc=0.539)

    assert status == 2
    assert not report["eligible"]
    assert not report["material_raw_gain_at_least_0_5_percent"]
