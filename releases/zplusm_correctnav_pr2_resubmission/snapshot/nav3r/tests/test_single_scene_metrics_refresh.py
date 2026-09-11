import json
from pathlib import Path

from scripts.verify_single_scene_metrics_refresh import verify


def _write(path: Path, weights: Path, scenes: list[dict], *, policy: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scenes": scenes}
    if policy is not None:
        payload["geometry_camera_source"] = policy
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.with_name("run_config.json").write_text(
        json.dumps({"weights": str(weights), "geometry_camera_policy": policy}),
        encoding="utf-8",
    )


def test_single_scene_refresh_allows_new_metrics_but_preserves_old_values(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    authoritative = tmp_path / "old" / "metrics.json"
    refreshed = tmp_path / "new" / "metrics.json"
    _write(
        authoritative,
        weights,
        [{"scene_id": "a", "raw_acc": 1.0, "runtime_seconds": 9.0}, {"scene_id": "b", "raw_acc": 2.0}],
        policy=None,
    )
    _write(
        refreshed,
        weights,
        [{"scene_id": "a", "raw_acc": 1.0, "runtime_seconds": 2.0, "geometry_trajectory_ate_sim3": 3.0}],
        policy="predicted",
    )
    assert verify(authoritative, refreshed, weights, "a", tolerance=0.0) == 0.0
