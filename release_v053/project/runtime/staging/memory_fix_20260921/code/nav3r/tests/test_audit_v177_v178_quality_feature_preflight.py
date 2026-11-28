from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch


def _cache_payload(variant: int):
    points = torch.ones((1, 3, 4), dtype=torch.bool)
    candidate = torch.tensor([[[0.2], [0.5], [0.8]]], dtype=torch.float32)
    # Production caches preserve the scalar channel dimension as [B,C,K,1].
    confidence = (
        candidate.expand(-1, -1, 4) + variant * 0.005
    ).unsqueeze(-1)
    return {
        "goal_coordinates_used": False,
        "local_memory": {
            "local_point_mask": points,
            "query_valid": torch.ones((1, 3), dtype=torch.bool),
            "local_confidence": confidence.clamp_max(1.0),
            "local_observation_count": torch.tensor(
                [[[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]],
                dtype=torch.float32,
            ),
            "local_age": torch.tensor(
                [[[4, 3, 2, 1], [3, 2, 1, 0], [2, 1, 0, 0]]],
                dtype=torch.float32,
            ),
            "local_point_distance": torch.tensor(
                [[[0.2, 0.3, 0.4, 0.5], [0.8, 0.9, 1.0, 1.1], [1.8, 2.0, 2.2, 2.4]]],
                dtype=torch.float32,
            ),
            "local_semantic_mask": torch.tensor(
                [[[1, 0, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1]]],
                dtype=torch.bool,
            ),
            "local_shell_index": torch.tensor(
                [[[0, 0, 0, 1], [1, 1, 1, 2], [2, 2, 2, 2]]],
                dtype=torch.long,
            ),
        },
        "reconstruction_quality": {
            "schema": "nav3r-zplusm-reconstruction-quality-snapshot/v1",
            "attempted_updates": 10,
            "accepted_updates": 5 + variant,
            "rejected_updates": 5 - variant,
            "acceptance_rate": (5 + variant) / 10,
            "last_attempt": {"zplusm_update_accepted": True},
            "last_accepted": {
                "zplusm_update_accepted": True,
                "metric_depth_error_median_m": 0.01 * (variant + 1),
                "metric_depth_error_p90_m": 0.02 * (variant + 1),
                "ptv3_trusted_voxels": 1000 * (variant + 1),
                "cumulative_points": 2000 * (variant + 1),
                "scale_match_count": 500 * (variant + 1),
            },
            "goal_coordinates_used": False,
        },
    }


def test_quality_feature_preflight_accepts_non_degenerate_causal_caches(tmp_path: Path):
    caches = []
    for variant in range(5):
        path = tmp_path / f"cache_{variant}.pt"
        torch.save(_cache_payload(variant), path)
        caches.append(path)
    label = tmp_path / "labels.jsonl"
    rows = [
        {
            "episode_identity_sha256": f"episode-{index:03d}",
            "decision_index": index,
            "training_cache_path": str(caches[index % len(caches)].resolve()),
            "collector_point_adapter_sha256": "frozen-source",
        }
        for index in range(100)
    ]
    label.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    output = tmp_path / "audit.json"
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "audit_v177_v178_quality_feature_preflight.py"
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--label",
            str(label),
            "--maximum-records",
            "100",
            "--output",
            str(output),
        ],
        check=True,
        cwd=script.parents[1],
        capture_output=True,
        text=True,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "passed"
    assert result["candidate_relative_variation_rate"] == 1.0
    assert result["unique_reconstruction_quality_vector_count"] == 5
    assert all(result["checks"].values())
