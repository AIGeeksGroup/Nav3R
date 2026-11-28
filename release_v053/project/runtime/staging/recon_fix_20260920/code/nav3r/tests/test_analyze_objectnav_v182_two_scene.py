from __future__ import annotations

import json
import sys

from scripts.analyze_objectnav_v182_two_scene import main


def _metric_row(identity: str, video: str, *, correct: bool):
    row = {
        "identity_sha256": identity,
        "status": "complete",
        "video": video,
        "success_010m": 0.0,
        "success_025m": 1.0 if correct else 0.0,
        "spl_010m": 0.0,
        "spl_025m": 0.5 if correct else 0.0,
        "soft_spl": 0.3 if correct else 0.2,
        "final_dtg_m": 0.2 if correct else 0.4,
        "collision_per_action_rate": 0.01,
    }
    if correct:
        row.update({
            "point_adapter_kind": "candidate_local_v182",
            "v182_runtime_acceptance": {
                "paired_objectnav_baseline_correct_eligible": True,
                "single_insertion_after_layer3_before_layer4": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "post_logit_residual_absent": True,
                "seed": 123,
            },
            "decision_trace": [{
                "details": {
                    "nav3r_point_branch_active": True,
                    "v182_layer34_quality_gate_audit": {
                        "schema": (
                            "nav3r-mtu3d-ptv3-layer34-quality-gate-adapter/v182"
                        ),
                        "human_insertion_after_layer": 3,
                        "human_insertion_before_layer": 4,
                        "insertion_count_per_forward": 1,
                        "gate_audit": {
                            "gate_mode": "public",
                            "active_candidate_count": 4,
                            "nonzero_candidate_count": 3,
                            "max_abs_public_delta": 0.2,
                            "mean_abs_gate": 0.1,
                        },
                    },
                },
            }],
        })
    return row


def _run_v182_two_scene_analyzer(
    tmp_path, monkeypatch, recover_acceptance=False
):
    root = tmp_path / "pilot"
    baseline = root / "baseline"
    correct = root / "seed123_correct"
    baseline.mkdir(parents=True)
    correct.mkdir(parents=True)
    baseline_rows = []
    correct_rows = []
    for index in range(2):
        bvideo = tmp_path / f"baseline-{index}.mp4"
        cvideo = tmp_path / f"correct-{index}.mp4"
        bvideo.write_bytes(b"b" * 2000)
        cvideo.write_bytes(b"c" * 2000)
        identity = f"id-{index}"
        baseline_rows.append(_metric_row(identity, str(bvideo), correct=False))
        correct_rows.append(_metric_row(identity, str(cvideo), correct=True))
    recovery = tmp_path / "recovery.json"
    if recover_acceptance:
        for row in correct_rows:
            row["point_adapter_checkpoint_sha256"] = "adapter"
            row["point_adapter_training_report"] = {"sha256": "report"}
            row.pop("v182_runtime_acceptance")
        recovery.write_text(json.dumps({
            "schema": "nav3r-v182-runtime-acceptance-recovery/v1",
            "created_after_outcomes": True,
            "metric_or_trajectory_fields_modified": False,
            "selected_seed": 123,
            "adapter_checkpoint_sha256": "adapter",
            "training_report_sha256": "report",
            "training_aggregate_sha256": "aggregate",
            "runtime_acceptance": {
                "paired_objectnav_baseline_correct_eligible": True,
                "single_insertion_after_layer3_before_layer4": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "post_logit_residual_absent": True,
                "seed": 123,
            },
        }), encoding="utf-8")
    (baseline / "records_0.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in baseline_rows),
        encoding="utf-8",
    )
    (correct / "records_0.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in correct_rows),
        encoding="utf-8",
    )
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps({
        "schema": "nav3r-objectnav-v182-two-scene-preregistration/v1",
        "created_before_objectnav_outcomes": True,
        "conditions": ["baseline", "correct"],
        "indices": [200, 203],
        "selected_seed": 123,
        "training_aggregate_sha256": "aggregate",
    }), encoding="utf-8")
    output = tmp_path / "analysis.json"
    argv = [
        "analyze", "--root", str(root), "--preregistration", str(prereg),
        "--output", str(output),
    ]
    if recover_acceptance:
        argv.extend(["--runtime-acceptance-recovery", str(recovery)])
    monkeypatch.setattr(sys, "argv", argv)
    main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["expand_gate"]["passed"] is True
    assert result["active_point_decision_count"] == 2
    assert result["video_count"] == 4
    return result


def test_v182_two_scene_analyzer_audits_live_gate_and_videos(
    tmp_path, monkeypatch
):
    result = _run_v182_two_scene_analyzer(
        tmp_path, monkeypatch, recover_acceptance=False
    )
    assert result["runtime_acceptance_recovered_from_sidecar"] is False


def test_v182_two_scene_analyzer_recovers_only_provenance_not_metrics(
    tmp_path, monkeypatch
):
    result = _run_v182_two_scene_analyzer(
        tmp_path, monkeypatch, recover_acceptance=True
    )
    assert result["runtime_acceptance_recovered_from_sidecar"] is True
