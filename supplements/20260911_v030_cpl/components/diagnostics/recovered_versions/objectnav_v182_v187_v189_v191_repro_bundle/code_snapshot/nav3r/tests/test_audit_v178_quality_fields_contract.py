from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import torch


def test_real_cache_quality_contract_accepts_causal_varying_fields(tmp_path: Path) -> None:
    rows = []
    for index in range(2):
        cache = tmp_path / f"cache_{index}.pt"
        mask = torch.ones(1, 2, 3, dtype=torch.bool)
        torch.save(
            {
                "goal_coordinates_in_artifact": False,
                "captured_before_policy_decision": True,
                "collector_point_adapter_sha256": "frozen-source",
                "reconstruction_quality": {"goal_coordinates_used": False},
                "local_memory": {
                    "local_point_mask": mask,
                    "local_confidence": torch.tensor(
                        [[[0.2, 0.4, 0.6], [0.5, 0.7, 0.9]]]
                    ),
                    "local_observation_count": torch.tensor(
                        [[[1.0, 2.0, 3.0], [1.0, 4.0, 2.0]]]
                    ),
                    "local_age": torch.tensor(
                        [[[0.0, 1.0, float(index)], [2.0, 0.0, 1.0]]]
                    ),
                },
            },
            cache,
        )
        rows.append(
            {
                "episode_identity_sha256": f"episode-{index}",
                "decision_index": index,
                "training_cache_path": str(cache.resolve()),
            }
        )
    label = tmp_path / "labels.jsonl"
    label.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    output = tmp_path / "audit.json"
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "audit_v178_quality_fields_contract.py"
    )
    environment = dict(os.environ)
    environment["MKL_THREADING_LAYER"] = "GNU"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--label",
            str(label),
            "--output",
            str(output),
        ],
        check=True,
        cwd=script.parents[1],
        env=environment,
        capture_output=True,
        text=True,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["ranges"]["observation_count"] == [1.0, 4.0]
    assert report["ranges"]["age"] == [0.0, 2.0]
