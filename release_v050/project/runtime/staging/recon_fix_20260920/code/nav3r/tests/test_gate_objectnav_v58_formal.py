from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

from scripts.gate_objectnav_v58_formal import main


CONTROL_MODES = (
    "zero_point_evidence",
    "candidate_binding_shuffle",
    "ptv3_backbone_zero",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "raw_rgbd_ptv3",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def analysis() -> dict:
    metrics = {
        name: {
            "improvement": 0.05,
            "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci": [
                0.01,
                0.09,
            ],
        }
        for name in (
            "success_010m",
            "spl_010m",
            "success_025m",
            "spl_025m",
            "soft_spl",
            "final_dtg_m",
        )
    }
    return {
        "selection": {
            "episode_count": 360,
            "internal_selection_sha256": "f" * 64,
        },
        "paired_episode_analysis": metrics,
        "baseline": {"success_025m": 0.10, "success_count_025m": 39},
        "seeds": {
            "42": {"success_025m": 0.15},
            "123": {"success_025m": 0.14},
            "777": {"success_025m": 0.13},
        },
    }


def control_analysis() -> dict:
    return {
        "status": "pass",
        "episode_count": 360,
        "seed_names": ["42"],
        "all_baseline_correct_and_control_arms_share_frozen_stack": True,
        "analysis": {
            mode: {
                "soft_spl": {
                    "correct_evidence_benefit": 0.04,
                    "scene_cluster_bootstrap_benefit_95_percent_ci": [0.01, 0.07],
                },
                "final_dtg_m": {
                    "correct_evidence_benefit": 0.20,
                    "scene_cluster_bootstrap_benefit_95_percent_ci": [0.05, 0.35],
                },
            }
            for mode in CONTROL_MODES
        },
    }


def invoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, controls: dict) -> dict:
    paths = {
        "analysis": write(tmp_path / "analysis.json", analysis()),
        "controls": write(tmp_path / "controls.json", controls),
        "causality": write(tmp_path / "causality.json", {"status": "pass"}),
        "development": write(tmp_path / "development.json", {"status": "pass"}),
        "partition": write(
            tmp_path / "partition.json",
            {
                "status": "pass",
                "scene_overlap_count": 0,
                "episode_identity_overlap_count": 0,
                "formal_selection_sha256": "f" * 64,
                "formal_historical_identity_overlap_count": 0,
                "formal_is_exact_episode_pristine_across_the_full_research_history": True,
                "all_public_val_scenes_historically_touched": True,
                "formal_is_scene_pristine_across_the_full_research_history": False,
                "hidden_habitat_test_submission_required_for_scene_pristine_claim": True,
                "claim_scope": "fresh_episode_not_hidden_test",
            },
        ),
    }
    output = tmp_path / "gate.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--analysis",
            str(paths["analysis"]),
            "--control-analysis",
            str(paths["controls"]),
            "--causality-audit",
            str(paths["causality"]),
            "--development-gate",
            str(paths["development"]),
            "--partition-audit",
            str(paths["partition"]),
            "--output",
            str(output),
        ],
    )
    main()
    return json.loads(output.read_text(encoding="utf-8"))


def test_formal_gate_accepts_full_causal_and_navigation_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = invoke(tmp_path, monkeypatch, control_analysis())
    assert report["status"] == "pass"
    assert all(report["gates"].values())


def test_formal_gate_rejects_raw_rgbd_beating_correct_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controls = copy.deepcopy(control_analysis())
    controls["analysis"]["raw_rgbd_ptv3"]["soft_spl"][
        "correct_evidence_benefit"
    ] = -0.01
    with pytest.raises(SystemExit) as error:
        invoke(tmp_path, monkeypatch, controls)
    assert error.value.code == 3
    report = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    assert report["status"] == "fail"
    assert report["gates"][
        "seed42_correct_better_than_raw_rgbd_dtg_and_softspl"
    ] is False
