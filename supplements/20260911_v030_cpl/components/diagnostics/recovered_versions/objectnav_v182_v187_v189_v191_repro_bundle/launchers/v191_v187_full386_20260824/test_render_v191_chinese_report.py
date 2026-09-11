from __future__ import annotations

import importlib.util
from pathlib import Path


PATH = Path(__file__).with_name("render_v191_chinese_report.py")
SPEC = importlib.util.spec_from_file_location("render_v191", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def comparison() -> dict:
    return {
        "benefit_point_estimate": {metric: 0.01 for metric in MODULE.METRICS},
        "scene_cluster_bootstrap_ci95": {
            metric: [-0.01, 0.03] for metric in MODULE.METRICS
        },
        "episode_direction": {
            metric: {"positive": 2, "negative": 1, "ties": 1}
            for metric in MODULE.METRICS
        },
    }


def test_report_requires_complete_audits_and_renders_scope() -> None:
    summaries = {
        condition: {metric: 0.2 for metric in MODULE.METRICS}
        for condition in MODULE.CONDITIONS
    }
    audits = {
        condition: {
            "chain": {"passed": True, "episode_count": 320},
            "video": {"passed": True, "video_count": 320},
        }
        for condition in MODULE.CONDITIONS
    }
    payload = {
        "schema": MODULE.SCHEMA,
        "status": "passed",
        "gates": {"example": True},
        "scope": {
            "primary_identity_fresh_episode_count": 320,
            "reused_frozen_episode_count": 66,
            "combined_full_episode_count": 386,
        },
        "primary_fresh320": {
            "summaries": summaries,
            "comparisons": {
                "correct_vs_baseline": comparison(),
                "correct_vs_raw_rgbd": comparison(),
            },
        },
        "combined_full386": {
            "summaries": summaries,
            "comparisons": {
                "correct_vs_baseline": comparison(),
                "correct_vs_raw_rgbd": comparison(),
            },
        },
        "fresh320_audits": audits,
    }
    report = MODULE.render(payload, "a" * 64)
    assert "fresh320主要结果" in report
    assert "full386描述性合并" in report
    assert "320条链路、320个视频" in report
    assert "不得只依据" in report
