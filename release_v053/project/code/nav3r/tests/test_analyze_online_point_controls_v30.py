from __future__ import annotations

import json
from pathlib import Path
import sys

from scripts.analyze_online_point_controls_v30 import CONTROL_MODES, main


IDENTITY = "e" * 64


def record(*, policy: str, control: str, adapter: str | None) -> dict:
    return {
        "identity_sha256": IDENTITY,
        "task": "objectnav",
        "status": "complete",
        "policy": policy,
        "candidate_local_control_mode": control,
        "scene_id": "scene",
        "episode_id": "episode",
        "success_010m": 1.0,
        "spl_010m": 0.8,
        "success_025m": 1.0,
        "spl_025m": 0.8,
        "soft_spl": 0.7,
        "final_dtg_m": 0.1,
        "steps": 10,
        "collisions": 0,
        "point_adapter_checkpoint_sha256": adapter,
        "shared_task_adapter_checkpoint_sha256": None,
        "mtu3d_stage2_coordinate_frame": "official_world",
        "mtu3d_stage1_checkpoint_sha256": "1" * 64,
        "mtu3d_stage2_checkpoint_sha256": "2" * 64,
        "point_encoder_checkpoint_sha256": "3" * 64,
        "fastsam_checkpoint_sha256": "4" * 64,
        "zplusm_checkpoint_sha256": "5" * 64,
        "mvsplat_checkpoint_sha256": "6" * 64,
        "mvsplat_config_sha256": "7" * 64,
    }


def write(root: Path, name: str, row: dict) -> Path:
    directory = root / name
    directory.mkdir()
    (directory / "records_test.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )
    return directory


def test_single_seed_formal_control_analysis_audits_shared_frozen_stack(
    tmp_path: Path, monkeypatch
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_sha256": "s" * 64,
                "episodes": [
                    {
                        "identity_sha256": IDENTITY,
                        "scene_id": "scene",
                        "episode_id": "episode",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    adapter = "a" * 64
    baseline = write(
        tmp_path,
        "baseline",
        record(policy="mtu3d_baseline", control="none", adapter=None),
    )
    correct = write(
        tmp_path,
        "correct",
        record(policy="nav3r_zplusm_mtu3d", control="none", adapter=adapter),
    )
    controls = {
        mode: write(
            tmp_path,
            mode,
            record(policy="nav3r_zplusm_mtu3d", control=mode, adapter=adapter),
        )
        for mode in CONTROL_MODES
    }
    output = tmp_path / "analysis.json"
    argv = [
        "analyze",
        "--task",
        "objectnav",
        "--selection",
        str(selection),
        "--baseline",
        str(baseline),
        "--correct",
        f"42={correct}",
        "--expected-seed-count",
        "1",
        "--indices",
        "0",
        "--bootstrap-samples",
        "10",
        "--output",
        str(output),
    ]
    for mode, directory in controls.items():
        argv.extend(("--control", f"{mode}:42={directory}"))
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["seed_names"] == ["42"]
    assert report["expected_seed_count"] == 1
    assert report["all_baseline_correct_and_control_arms_share_frozen_stack"] is True
    assert report["point_adapter_sha256_by_seed"] == {"42": adapter}
