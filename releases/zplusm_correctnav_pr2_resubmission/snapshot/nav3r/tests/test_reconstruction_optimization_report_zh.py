from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_reconstruction_optimization_report_zh.py"


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _artifacts(tmp_path: Path) -> tuple[list[str], Path]:
    protocol = tmp_path / "protocol.json"
    multiseed = tmp_path / "multiseed.json"
    robustness = tmp_path / "robustness.json"
    final = tmp_path / "final.json"
    output = tmp_path / "report.md"
    _write(protocol, {"phase3y": {"status": "passed"}})
    seed_metrics = {"raw_acc": 0.9, "raw_comp": 0.99, "raw_nc": 0.81}
    _write(
        multiseed,
        {
            "all_seeds_eligible": True,
            "required_seeds": ["42", "123", "777"],
            "test_set_used_for_selection": False,
            "policy": {
                "minimum_correlation_improvement": 0.02,
                "minimum_gap_improvement": 0.005,
            },
            "seeds": [
                {"name": seed, "metrics": seed_metrics, "eligible": True}
                for seed in ("42", "123", "777")
            ],
        },
    )
    _write(
        robustness,
        {
            "accepted": True,
            "policy": {"acceptance_scale": 0.1},
            "scales": {
                scale: {
                    "records": [
                        {"seed": seed, "passed_pair_gate": True}
                        for seed in (20260721, 20260722, 20260723)
                    ]
                }
                for scale in ("0.1", "0.25", "1.0")
            },
        },
    )
    lower = {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "metric_acc": 1.0,
        "metric_comp": 1.0,
        "trajectory_ate_sim3": 1.0,
        "trajectory_rpe_translation": 1.0,
        "trajectory_rpe_rotation_deg": 1.0,
        "trajectory_log_scale_drift": 1.0,
        "trajectory_global_log_scale_error": 1.0,
        "depth_scale_consistency": 1.0,
        "depth_global_log_scale_error": 1.0,
    }
    baseline = {**lower, "raw_nc": 0.8, "metric_nc": 0.8}
    candidate = {**lower, "raw_acc": 0.9, "raw_comp": 0.99, "raw_nc": 0.81, "metric_nc": 0.81}
    changes = {key: (candidate[key] / baseline[key] - 1.0) * 100.0 for key in baseline}
    _write(
        final,
        {
            "passed_final_test_gate": True,
            "promotion_decision": "promote_reconstruction_candidate",
            "protocol": {
                "configuration_frozen_before_test": True,
                "test_used_for_tuning": False,
                "scene_count": 6,
            },
            "frozen_candidate": {
                "label": "candidate",
                "sources": {
                    "weights": "weights.safetensors",
                    "multiseed_report": str(multiseed),
                    "robustness_report": str(robustness),
                },
            },
            "baseline": baseline,
            "candidate": candidate,
            "candidate_relative_change_percent": changes,
            "best_raw_improvement": 0.1,
        },
    )
    command = [
        sys.executable,
        str(SCRIPT),
        "--phase-protocol",
        str(protocol),
        "--multiseed-report",
        str(multiseed),
        "--robustness-report",
        str(robustness),
        "--final-test",
        str(final),
        "--output",
        str(output),
    ]
    return command, output


def test_writes_chinese_report_only_for_verified_success(tmp_path: Path) -> None:
    command, output = _artifacts(tmp_path)
    result = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = output.read_text(encoding="utf-8")
    assert "# Nav3R 重建模块优化报告" in report
    assert "Raw Accuracy" in report
    assert "多种子长程训练" in report
    assert "真实位姿误差鲁棒性" in report
    assert "promote_reconstruction_candidate" in report


def test_rejects_unpassed_final_gate(tmp_path: Path) -> None:
    command, output = _artifacts(tmp_path)
    final_path = Path(command[command.index("--final-test") + 1])
    payload = json.loads(final_path.read_text(encoding="utf-8"))
    payload["passed_final_test_gate"] = False
    _write(final_path, payload)
    result = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode != 0
    assert not output.exists()
