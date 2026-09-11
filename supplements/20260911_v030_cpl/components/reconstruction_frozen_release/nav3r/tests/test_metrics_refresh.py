import json
from pathlib import Path

import pytest

from scripts.verify_metrics_refresh import verify_metrics_refresh


def _result(
    root: Path,
    *,
    weights: Path,
    value: float,
    runtime: float,
    extra: bool = False,
) -> Path:
    root.mkdir()
    mean = {"raw_acc": value, "runtime_seconds": runtime}
    scene = {"scene_id": "scene-a", "raw_acc": value, "runtime_seconds": runtime}
    if extra:
        mean["local_gate_confidence_error_correlation"] = -0.2
        scene["local_gate_confidence_error_correlation"] = -0.2
    path = root / "metrics.json"
    path.write_text(json.dumps({"mean": mean, "scenes": [scene]}), encoding="utf-8")
    path.with_name("run_config.json").write_text(
        json.dumps({"weights": str(weights)}), encoding="utf-8"
    )
    return path


def test_metrics_refresh_allows_new_diagnostics_and_runtime_change(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    authoritative = _result(
        tmp_path / "old", weights=weights, value=1.0, runtime=10.0
    )
    refreshed = _result(
        tmp_path / "new", weights=weights, value=1.0, runtime=20.0, extra=True
    )

    assert verify_metrics_refresh(authoritative, refreshed, weights) == 0.0


def test_metrics_refresh_rejects_scientific_change(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    authoritative = _result(
        tmp_path / "old", weights=weights, value=1.0, runtime=10.0
    )
    refreshed = _result(
        tmp_path / "new", weights=weights, value=1.01, runtime=10.0, extra=True
    )

    with pytest.raises(ValueError, match="scientific metrics changed"):
        verify_metrics_refresh(authoritative, refreshed, weights)
