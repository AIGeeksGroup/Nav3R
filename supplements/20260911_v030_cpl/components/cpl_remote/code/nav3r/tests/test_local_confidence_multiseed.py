import json
from pathlib import Path
import subprocess
import sys

from scripts.select_phase3_candidate import METRIC_WEIGHTS


def _metrics(
    *, correlation: float, gap: float, high_error: float, accuracy: float = 0.97
) -> dict:
    values = {key: 1.0 for key in METRIC_WEIGHTS}
    values.update(
        raw_acc=accuracy,
        raw_comp=1.0,
        raw_nc=1.0,
        metric_acc=accuracy,
        metric_comp=1.0,
        metric_nc=1.0,
        local_gate_confidence_error_correlation=correlation,
        local_gate_high_minus_low_error=gap,
        local_gate_high_confidence_error=high_error,
        local_gate_count=10.0,
    )
    return values


def _write_result(
    root: Path,
    *,
    weights: Path,
    correlation: float,
    gap: float,
    high_error: float,
    accuracy: float = 0.97,
) -> Path:
    root.mkdir(parents=True)
    metrics = root / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "mean": _metrics(
                    correlation=correlation,
                    gap=gap,
                    high_error=high_error,
                    accuracy=accuracy,
                ),
                "scenes": [{"scene_id": "scene-a"}],
            }
        ),
        encoding="utf-8",
    )
    metrics.with_name("run_config.json").write_text(
        json.dumps({"split": "train", "weights": str(weights)}),
        encoding="utf-8",
    )
    return metrics


def _run(tmp_path: Path, *, failing_seed: str | None = None) -> tuple[int, dict]:
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\n", encoding="utf-8")
    baseline_dir = tmp_path / "baseline"
    baseline_weights = tmp_path / "baseline.safetensors"
    baseline_weights.write_bytes(b"baseline")
    global_baseline = _write_result(
        baseline_dir,
        weights=baseline_weights,
        correlation=0.0,
        gap=0.0,
        high_error=1.0,
        accuracy=1.0,
    )
    args = []
    for seed in ("42", "123", "777"):
        parent_weights = tmp_path / f"parent-{seed}.safetensors"
        candidate_weights = tmp_path / f"candidate-{seed}.safetensors"
        parent_weights.write_bytes(f"parent-{seed}".encode())
        candidate_weights.write_bytes(f"candidate-{seed}".encode())
        parent = _write_result(
            tmp_path / f"parent-{seed}",
            weights=parent_weights,
            correlation=0.0,
            gap=0.0,
            high_error=1.0,
        )
        improved = seed != failing_seed
        candidate = _write_result(
            tmp_path / f"candidate-{seed}",
            weights=candidate_weights,
            correlation=-0.03 if improved else -0.005,
            gap=-0.006 if improved else -0.001,
            high_error=0.9,
        )
        args.extend(
            ["--seed", f"{seed}={parent}={parent_weights}={candidate}"]
        )
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_local_confidence_multiseed.py",
            "--scene-manifest",
            str(manifest),
            "--global-baseline",
            str(global_baseline),
            "--required-seed",
            "42",
            "--required-seed",
            "123",
            "--required-seed",
            "777",
            *args,
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if not output.is_file():
        raise AssertionError(result.stderr)
    return result.returncode, json.loads(output.read_text(encoding="utf-8"))


def test_local_confidence_multiseed_requires_all_three_reliability_gates(
    tmp_path: Path,
) -> None:
    returncode, payload = _run(tmp_path)

    assert returncode == 0
    assert payload["all_seeds_eligible"]
    assert payload["eligible_seed_count"] == 3
    assert payload["unique_weight_artifact_count"] == 3
    assert set(payload["seed_artifact_provenance"]) == {"42", "123", "777"}


def test_local_confidence_multiseed_rejects_one_unreliable_seed(
    tmp_path: Path,
) -> None:
    returncode, payload = _run(tmp_path, failing_seed="777")

    assert returncode == 2
    assert not payload["all_seeds_eligible"]
    assert payload["eligible_seed_count"] == 2
