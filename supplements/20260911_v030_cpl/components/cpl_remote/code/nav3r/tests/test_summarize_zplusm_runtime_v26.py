from __future__ import annotations

from scripts.summarize_zplusm_runtime_v26 import (
    grouped_acceptance,
    record_paths,
    reconstruction_motion_bin,
    runtimes,
)


def test_runtime_summary_preserves_phase_and_action() -> None:
    record = {
        "action_trace": [
            {
                "phase": "initial_scan",
                "action": "TURN_LEFT",
                "step": 0,
                "scan_update": {
                    "zplusm_runtime": {"zplusm_update_accepted": True}
                },
            },
            {
                "phase": "navigation",
                "action": "MOVE_FORWARD",
                "step": 1,
                "navigation_point_update": {
                    "zplusm_runtime": {"zplusm_update_accepted": False}
                },
            },
        ]
    }
    rows = runtimes(record)
    assert rows[0]["_phase"] == "initial_scan"
    assert rows[0]["_action"] == "TURN_LEFT"
    assert rows[0]["_observation_preceding_action"] == "episode_start"
    assert rows[1]["_observation_preceding_action"] == "TURN_LEFT"
    assert grouped_acceptance(rows, "_phase")["navigation"] == {
        "accepted": 0,
        "rejected": 1,
        "attempted": 1,
        "acceptance_rate": 0.0,
    }


def test_record_paths_recurses_and_deduplicates(tmp_path) -> None:
    shard = tmp_path / "shard0"
    shard.mkdir()
    record = shard / "records_test.jsonl"
    record.write_text("{}\n", encoding="utf-8")
    assert record_paths([tmp_path, record]) == [record.resolve()]


def test_reconstruction_motion_bins_translation_before_rotation() -> None:
    assert reconstruction_motion_bin(
        {
            "reconstruction_input_translation_m": 0.25,
            "reconstruction_input_rotation_deg": 90.0,
        }
    ) == "translated_ge_0.05m"
    assert reconstruction_motion_bin(
        {
            "reconstruction_input_translation_m": 0.0,
            "reconstruction_input_rotation_deg": 60.0,
        }
    ) == "rotation_30_to_60deg"
