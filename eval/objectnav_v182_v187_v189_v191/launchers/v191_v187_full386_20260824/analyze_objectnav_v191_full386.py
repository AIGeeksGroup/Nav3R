#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = (
    "success_010m",
    "spl_010m",
    "success_025m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)
LOWER_IS_BETTER = {"final_dtg_m", "collision_per_action_rate"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row.get("identity_sha256", ""))
            if not identity or identity in rows:
                raise RuntimeError(f"invalid/duplicate identity in {root}: {identity}")
            rows[identity] = row
    if not rows:
        raise RuntimeError(f"no records found under {root}")
    return rows


def exact_identity_set(rows: dict[str, Any], expected: set[str], label: str) -> None:
    actual = set(rows)
    if actual != expected:
        raise RuntimeError(
            f"{label} identity mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}"
        )


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, float]:
    return {metric: mean(float(row[metric]) for row in rows.values()) for metric in METRICS}


def benefit_delta(treatment: float, control: float, metric: str) -> float:
    delta = treatment - control
    return -delta if metric in LOWER_IS_BETTER else delta


def paired_direction(
    treatment: dict[str, dict[str, Any]], control: dict[str, dict[str, Any]], metric: str
) -> dict[str, int]:
    positive = negative = ties = 0
    for identity, row in treatment.items():
        delta = benefit_delta(float(row[metric]), float(control[identity][metric]), metric)
        if delta > 1.0e-12:
            positive += 1
        elif delta < -1.0e-12:
            negative += 1
        else:
            ties += 1
    return {"positive": positive, "negative": negative, "ties": ties}


def scene_cluster_ci(
    treatment: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    metric: str,
    *,
    seed: int,
    samples: int = 100_000,
) -> list[float]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for identity, row in treatment.items():
        by_scene[str(row["scene_id"])].append(
            benefit_delta(float(row[metric]), float(control[identity][metric]), metric)
        )
    scene_values = np.asarray(
        [mean(values) for _, values in sorted(by_scene.items())], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(scene_values), size=(samples, len(scene_values)))
    return [float(x) for x in np.quantile(scene_values[choices].mean(axis=1), [0.025, 0.975])]


def compare(
    treatment: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    t = summarize(treatment)
    c = summarize(control)
    return {
        "benefit_point_estimate": {
            metric: benefit_delta(t[metric], c[metric], metric) for metric in METRICS
        },
        "scene_cluster_bootstrap_ci95": {
            metric: scene_cluster_ci(treatment, control, metric, seed=seed + index)
            for index, metric in enumerate(METRICS)
        },
        "episode_direction": {
            metric: paired_direction(treatment, control, metric) for metric in METRICS
        },
    }


def merge_disjoint(*parts: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for part in parts:
        overlap = set(output).intersection(part)
        if overlap:
            raise RuntimeError(f"record merge overlap: {len(overlap)}")
        output.update(part)
    return output


def audit_file(path: Path, *, expected_episode_count: int, video: bool) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    count_key = "video_count" if video else "episode_count"
    passed = payload.get("status") == "passed" and int(payload.get(count_key, -1)) == expected_episode_count
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "status": payload.get("status"),
        count_key: payload.get(count_key),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--fresh-selection", type=Path, required=True)
    parser.add_argument("--full-selection", type=Path, required=True)
    parser.add_argument("--prior-selection", type=Path, required=True)
    parser.add_argument("--prior-main-root", type=Path, required=True)
    parser.add_argument("--prior-control-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fresh = json.loads(args.fresh_selection.read_text(encoding="utf-8"))
    full = json.loads(args.full_selection.read_text(encoding="utf-8"))
    prior = json.loads(args.prior_selection.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        fresh.get("schema") == "nav3r-hm3d-objectnav-selection/v191-fresh320-of-full386"
        and int(fresh.get("episode_count", -1)) == 320
        and int(full.get("episode_count", -1)) == 386
        and int(prior.get("episode_count", -1)) == 66
        and prereg.get("schema") == "nav3r-objectnav-v191-full386-preregistration/v1"
        and prereg.get("created_before_fresh320_outcomes") is True
        and prereg.get("fresh_selection_internal_sha256") == fresh.get("selection_sha256")
    ):
        raise RuntimeError("selection/preregistration contract mismatch")

    fresh_ids = {str(row["identity_sha256"]) for row in fresh["episodes"]}
    prior_ids = {str(row["identity_sha256"]) for row in prior["episodes"]}
    full_ids = {str(row["identity_sha256"]) for row in full["episodes"]}
    if fresh_ids & prior_ids or fresh_ids | prior_ids != full_ids:
        raise RuntimeError("fresh/prior identity partition does not reconstruct full386")

    new = {label: read_rows(args.new_root / label) for label in ("baseline", "correct", "raw_rgbd")}
    for label, rows in new.items():
        exact_identity_set(rows, fresh_ids, f"fresh320/{label}")

    old = {
        "baseline": read_rows(args.prior_main_root / "baseline"),
        "correct": read_rows(args.prior_main_root / "correct"),
        "raw_rgbd": read_rows(args.prior_control_root / "raw_rgbd"),
    }
    for label, rows in old.items():
        exact_identity_set(rows, prior_ids, f"prior66/{label}")

    full_rows = {label: merge_disjoint(old[label], new[label]) for label in new}
    for label, rows in full_rows.items():
        exact_identity_set(rows, full_ids, f"full386/{label}")

    audit = {}
    for label in new:
        audit[label] = {
            "chain": audit_file(
                args.new_root / f"{label}_chain_audit.json",
                expected_episode_count=320,
                video=False,
            ),
            "video": audit_file(
                args.new_root / f"{label}_video_audit.json",
                expected_episode_count=320,
                video=True,
            ),
        }
    audit_passed = all(
        arm[kind]["passed"] for arm in audit.values() for kind in ("chain", "video")
    )

    primary_comparisons = {
        "correct_vs_baseline": compare(new["correct"], new["baseline"], seed=2026082401),
        "correct_vs_raw_rgbd": compare(new["correct"], new["raw_rgbd"], seed=2026082411),
    }
    full_comparisons = {
        "correct_vs_baseline": compare(full_rows["correct"], full_rows["baseline"], seed=2026082421),
        "correct_vs_raw_rgbd": compare(full_rows["correct"], full_rows["raw_rgbd"], seed=2026082431),
    }
    gates = {
        "all_fresh320_chain_and_video_audits_passed": audit_passed,
        "fresh320_correct_above_baseline_sr025_and_spl025": all(
            primary_comparisons["correct_vs_baseline"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
        "fresh320_correct_above_raw_rgbd_sr025_and_spl025": all(
            primary_comparisons["correct_vs_raw_rgbd"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
    }
    output = {
        "schema": "nav3r-objectnav-v191-full386-analysis/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "gates": gates,
        "scope": {
            "primary_identity_fresh_episode_count": len(fresh_ids),
            "reused_frozen_episode_count": len(prior_ids),
            "combined_full_episode_count": len(full_ids),
            "scene_count": len({str(row["scene_id"]) for row in full["episodes"]}),
            "same_scenes_as_v187": True,
        },
        "primary_fresh320": {
            "summaries": {label: summarize(rows) for label, rows in new.items()},
            "comparisons": primary_comparisons,
        },
        "combined_full386": {
            "summaries": {label: summarize(rows) for label, rows in full_rows.items()},
            "comparisons": full_comparisons,
            "interpretation": "descriptive union of immutable prior66 and identity-fresh320",
        },
        "fresh320_audits": audit,
        "input_sha256": {
            "fresh_selection": sha256_file(args.fresh_selection),
            "full_selection": sha256_file(args.full_selection),
            "prior_selection": sha256_file(args.prior_selection),
            "preregistration": sha256_file(args.preregistration),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "gates": gates}, sort_keys=True))


if __name__ == "__main__":
    main()
