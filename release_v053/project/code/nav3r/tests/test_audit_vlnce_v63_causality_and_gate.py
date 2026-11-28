from __future__ import annotations

import json
from pathlib import Path
import sys

from scripts.audit_vlnce_v63_causality_and_gate import (
    CONTROL_NAMES,
    SEEDS,
    main,
)


IDENTITY = "a" * 64


def details(logits: list[float], *, wrong: bool = False) -> dict:
    return {
        "ground_logits": logits,
        "decision_logits": logits,
        "candidate_locs_mtu3d_xzy": [[0, 0, 0], [1, 0, 0]],
        "candidate_real_object_mask": [False, True],
        "nav3r_point_branch_active": True,
        "wrong_scene_control": ({"same_scene": False} if wrong else None),
    }


def record(
    *,
    policy: str,
    control: str,
    adapter_hash: str | None,
    logits: list[float],
    wrong: bool = False,
    success: float = 1.0,
    spl: float = 0.5,
    soft_spl: float = 0.6,
    ndtw: float = 0.7,
    sdtw: float = 0.7,
    final_dtg_m: float = 1.0,
) -> dict:
    point = policy == "nav3r_zplusm_mtu3d"
    return {
        "identity_sha256": IDENTITY,
        "task": "vlnce",
        "status": "complete",
        "policy": policy,
        "candidate_local_control_mode": control,
        "point_adapter_kind": "candidate_local_v60" if point else None,
        "point_adapter_checkpoint_sha256": adapter_hash,
        "shared_task_adapter_checkpoint_sha256": "t" * 64,
        "mtu3d_stage2_coordinate_frame": "official_world",
        "mtu3d_stage1_checkpoint_sha256": "1" * 64,
        "mtu3d_stage2_checkpoint_sha256": "2" * 64,
        "point_encoder_checkpoint_sha256": "3" * 64,
        "fastsam_checkpoint_sha256": "4" * 64,
        "zplusm_checkpoint_sha256": "5" * 64,
        "mvsplat_checkpoint_sha256": "6" * 64,
        "mvsplat_config_sha256": "7" * 64,
        "point_adapter_architecture": {
            "ranker_audit": {
                "second_language_model_used": False,
                "global_scene_pool_used": False,
                "ptv3_backbone_zero_exact_zero_valid_logits": True,
            }
        },
        "decision_trace": [{"details": details(logits, wrong=wrong)}],
        "action_trace": [{"action": "TURN_LEFT"}],
        "success": success,
        "spl": spl,
        "soft_spl": soft_spl,
        "ndtw": ndtw,
        "sdtw": sdtw,
        "final_dtg_m": final_dtg_m,
        "collision_per_action_rate": 0.0,
        "path_length_m": 2.0,
        "steps": 1,
        "collisions": 0,
        "stop_called": True,
    }


def write_group(root: Path, name: str, value: dict) -> Path:
    path = root / name
    path.mkdir()
    (path / "records_test.jsonl").write_text(
        json.dumps(value) + "\n", encoding="utf-8"
    )
    return path


def test_v63_pilot_requires_exact_zero_and_causal_wrong_clouds(
    tmp_path: Path, monkeypatch
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "identity_sha256": IDENTITY,
                        "scene_id": "scene",
                        "episode_id": "episode",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    groups = {
        "baseline": write_group(
            tmp_path,
            "baseline",
            record(
                policy="mtu3d_baseline",
                control="none",
                adapter_hash=None,
                logits=[1.0, 0.0],
            ),
        )
    }
    for seed in SEEDS:
        adapter_hash = str(seed).zfill(64)
        groups[f"correct_{seed}"] = write_group(
            tmp_path,
            f"correct_{seed}",
            record(
                policy="nav3r_zplusm_mtu3d",
                control="none",
                adapter_hash=adapter_hash,
                logits=[0.0, 1.0],
            ),
        )
        for control in CONTROL_NAMES:
            logits = (
                [1.0, 0.0]
                if control in {"ptv3_backbone_zero", "zero_point_evidence"}
                else [0.2, 0.8]
            )
            groups[f"{control}_{seed}"] = write_group(
                tmp_path,
                f"{control}_{seed}",
                record(
                    policy="nav3r_zplusm_mtu3d",
                    control=control,
                    adapter_hash=adapter_hash,
                    logits=logits,
                    wrong=control.startswith("wrong_scene_"),
                ),
            )
    output = tmp_path / "audit.json"
    argv = [
        "audit",
        "--selection",
        str(selection),
        "--indices",
        "0",
        "--role",
        "pilot2",
        "--output",
        str(output),
    ]
    for name, path in groups.items():
        argv.extend(("--group", f"{name}={path}"))
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "pass"
    assert report["causal_gates"][
        "ptv3_zero_exact_shared_baseline_actions_logits_metrics"
    ] is True
    assert report["causal_gates"][
        "every_wrong_cloud_source_is_different_scene"
    ] is True


def test_v63_formal_requires_seed42_control_panel_and_navigation_gain(
    tmp_path: Path, monkeypatch
) -> None:
    selection = tmp_path / "formal_selection.json"
    selection.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "identity_sha256": IDENTITY,
                        "scene_id": "formal-scene",
                        "episode_id": "formal-episode",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    baseline_metrics = dict(
        success=0.0,
        spl=0.0,
        soft_spl=0.2,
        ndtw=0.5,
        sdtw=0.0,
        final_dtg_m=2.0,
    )
    correct_metrics = dict(
        success=1.0,
        spl=0.5,
        soft_spl=0.7,
        ndtw=0.8,
        sdtw=0.8,
        final_dtg_m=1.0,
    )
    control_metrics = dict(
        success=0.0,
        spl=0.0,
        soft_spl=0.4,
        ndtw=0.6,
        sdtw=0.0,
        final_dtg_m=1.3,
    )
    groups = {
        "baseline": write_group(
            tmp_path,
            "formal_baseline",
            record(
                policy="mtu3d_baseline",
                control="none",
                adapter_hash=None,
                logits=[1.0, 0.0],
                **baseline_metrics,
            ),
        )
    }
    for seed in SEEDS:
        adapter_hash = str(seed).zfill(64)
        groups[f"correct_{seed}"] = write_group(
            tmp_path,
            f"formal_correct_{seed}",
            record(
                policy="nav3r_zplusm_mtu3d",
                control="none",
                adapter_hash=adapter_hash,
                logits=[0.0, 1.0],
                **correct_metrics,
            ),
        )
    for control in CONTROL_NAMES:
        exact = control in {"ptv3_backbone_zero", "zero_point_evidence"}
        groups[f"{control}_42"] = write_group(
            tmp_path,
            f"formal_{control}_42",
            record(
                policy="nav3r_zplusm_mtu3d",
                control=control,
                adapter_hash=str(42).zfill(64),
                logits=[1.0, 0.0] if exact else [0.2, 0.8],
                wrong=control.startswith("wrong_scene_"),
                **(baseline_metrics if exact else control_metrics),
            ),
        )
    output = tmp_path / "formal_audit.json"
    argv = [
        "audit",
        "--selection",
        str(selection),
        "--indices",
        "0",
        "--role",
        "formal",
        "--formal-control-seed",
        "42",
        "--output",
        str(output),
    ]
    for name, path in groups.items():
        argv.extend(("--group", f"{name}={path}"))
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "pass"
    assert report["control_seeds"] == [42]
    assert report["formal_control_paired_analysis"]["raw_rgbd_ptv3"][
        "ndtw"
    ]["correct_evidence_benefit"] > 0
