from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

from scripts.gate_objectnav_v56_dev12 import main


MODES = (
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
    "raw_rgbd_ptv3",
    "coordinate_shuffle",
    "semantic_shuffle",
    "semantic_zero",
    "candidate_binding_shuffle",
)


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def navigation() -> dict:
    paired = {
        name: {
            "improvement": 0.10,
            "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci": [
                0.01,
                0.20,
            ],
        }
        for name in ("success_025m", "soft_spl", "final_dtg_m")
    }
    return {
        "selection": {"episode_count": 12},
        "paired_episode_analysis": paired,
        "baseline": {"success_025m": 0.10, "success_count_025m": 1},
        "seeds": {
            "42": {"success_025m": 0.20},
            "123": {"success_025m": 0.20},
            "777": {"success_025m": 0.20},
        },
    }


def controls() -> dict:
    return {
        "episode_count": 12,
        "scene_count": 12,
        "analysis": {
            mode: {
                metric: {
                    "correct_evidence_benefit": 0.10,
                    "scene_cluster_bootstrap_benefit_95_percent_ci": [
                        0.01,
                        0.20,
                    ],
                }
                for metric in ("soft_spl", "final_dtg_m")
            }
            for mode in MODES
        },
    }


def invoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: dict) -> dict:
    output = tmp_path / "gate.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--navigation-analysis",
            str(write(tmp_path / "navigation.json", navigation())),
            "--control-analysis",
            str(write(tmp_path / "controls.json", control)),
            "--causality-audit",
            str(write(tmp_path / "causality.json", {"status": "pass"})),
            "--partition-audit",
            str(
                write(
                    tmp_path / "partition.json",
                    {
                        "status": "pass",
                        "scene_overlap_count": 0,
                        "episode_identity_overlap_count": 0,
                    },
                )
            ),
            "--output",
            str(output),
        ],
    )
    main()
    return json.loads(output.read_text(encoding="utf-8"))


def test_dev_gate_accepts_complete_point_source_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = invoke(tmp_path, monkeypatch, controls())
    assert report["status"] == "pass"


def test_dev_gate_rejects_raw_rgbd_noninferiority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = copy.deepcopy(controls())
    value["analysis"]["raw_rgbd_ptv3"]["final_dtg_m"][
        "correct_evidence_benefit"
    ] = 0.0
    with pytest.raises(SystemExit) as error:
        invoke(tmp_path, monkeypatch, value)
    assert error.value.code == 3
    report = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    assert report["gates"]["correct_better_than_raw_rgbd_ptv3"] is False
