#!/usr/bin/env python3
"""Paired three-seed analysis of correct online point evidence versus controls."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_objectnav_v44_pilot_causality import frozen_stack_manifest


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
METRICS = {
    "objectnav": {
        "success_010m": True,
        "spl_010m": True,
        "success_025m": True,
        "spl_025m": True,
        "soft_spl": True,
        "final_dtg_m": False,
        "collision_per_action_rate": False,
    },
    "vlnce": {
        "success": True,
        "spl": True,
        "soft_spl": True,
        "oracle_success": True,
        "ndtw": True,
        "sdtw": True,
        "final_dtg_m": False,
        "collision_per_action_rate": False,
    },
}


def named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw = text.split("=", 1)
    if not name or not raw:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(raw)


def controlled_path(text: str) -> tuple[str, str, Path]:
    if "=" not in text or ":" not in text.split("=", 1)[0]:
        raise argparse.ArgumentTypeError("expected MODE:SEED=PATH")
    left, raw = text.split("=", 1)
    mode, seed = left.split(":", 1)
    if mode not in CONTROL_MODES or not seed or not raw:
        raise argparse.ArgumentTypeError("invalid MODE:SEED=PATH")
    return mode, seed, Path(raw)


def metric(record: dict[str, Any], name: str) -> float:
    if name == "collision_per_action_rate":
        return float(record["collisions"]) / max(int(record["steps"]), 1)
    value = float(record[name])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {name}")
    return value


def load_records(
    directory: Path,
    *,
    task: str,
    expected_control: str,
    expected_policy: str = "nav3r_zplusm_mtu3d",
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    files = sorted(directory.rglob("records_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no records in {directory}")
    for path in files:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("task") != task or row.get("status") != "complete":
                    raise ValueError(f"task/status drift at {path}:{line_number}")
                if row.get("policy") != expected_policy:
                    raise ValueError(f"policy drift at {path}:{line_number}")
                if row.get("candidate_local_control_mode", "none") != expected_control:
                    raise ValueError(f"control drift at {path}:{line_number}")
                identity = str(row.get("identity_sha256", ""))
                if len(identity) != 64:
                    raise ValueError(f"invalid identity at {path}:{line_number}")
                grouped[identity].append(row)
    output: dict[str, dict[str, Any]] = {}
    for identity, rows in grouped.items():
        reference = rows[0]
        for row in rows[1:]:
            fields = (
                "scene_id",
                "episode_id",
                "success",
                "spl",
                "success_010m",
                "spl_010m",
                "success_025m",
                "spl_025m",
                "final_dtg_m",
                "steps",
                "collisions",
            )
            if any(row.get(field) != reference.get(field) for field in fields):
                raise ValueError(f"conflicting duplicate identity {identity}")
        output[identity] = reference
    return output


def paired_scene_cluster(
    correct: np.ndarray,
    control: np.ndarray,
    scene_ids: list[str],
    *,
    larger_is_better: bool,
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> dict[str, Any]:
    raw = correct - control
    benefit = raw if larger_is_better else -raw
    scenes = sorted(set(scene_ids))
    scene_values = np.asarray(
        [
            benefit[np.asarray([scene == value for value in scene_ids])].mean()
            for scene in scenes
        ],
        dtype=np.float64,
    )
    sampled = rng.integers(0, len(scenes), size=(bootstrap_samples, len(scenes)))
    bootstrap = scene_values[sampled].mean(axis=1)
    positive = int(np.count_nonzero(scene_values > 1.0e-12))
    negative = int(np.count_nonzero(scene_values < -1.0e-12))
    return {
        "larger_is_better": larger_is_better,
        "correct_mean": float(correct.mean()),
        "control_mean": float(control.mean()),
        "correct_minus_control": float(raw.mean()),
        "correct_evidence_benefit": float(benefit.mean()),
        "scene_count": len(scenes),
        "scene_macro_benefit": float(scene_values.mean()),
        "scene_cluster_bootstrap_benefit_95_percent_ci": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "scene_direction": {
            "positive": positive,
            "ties": len(scenes) - positive - negative,
            "negative": negative,
        },
        "per_scene_benefit": {
            scene: float(value) for scene, value in zip(scenes, scene_values)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("objectnav", "vlnce"), required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--correct", type=named_path, action="append", required=True)
    parser.add_argument("--control", type=controlled_path, action="append", required=True)
    parser.add_argument("--expected-seed-count", type=int, default=3)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        raise ValueError("bootstrap samples must be positive")
    correct_paths = dict(args.correct)
    if args.expected_seed_count < 1:
        raise ValueError("expected seed count must be positive")
    if (
        len(correct_paths) != args.expected_seed_count
        or len(correct_paths) != len(args.correct)
    ):
        raise ValueError(
            f"exactly {args.expected_seed_count} unique correct-evidence seeds are required"
        )
    controls: dict[str, dict[str, Path]] = defaultdict(dict)
    for mode, seed, path in args.control:
        if seed in controls[mode]:
            raise ValueError(f"duplicate control {mode}:{seed}")
        controls[mode][seed] = path
    if set(controls) != set(CONTROL_MODES):
        raise ValueError("all preregistered online control modes are required")
    for mode, paths in controls.items():
        if set(paths) != set(correct_paths):
            raise ValueError(f"{mode}: seed set differs from correct evidence")

    payload = json.loads(args.selection.read_text(encoding="utf-8"))
    selection = list(payload["episodes"])
    if "-" in args.indices and "," not in args.indices:
        start, end = [int(value) for value in args.indices.split("-", 1)]
        indices = list(range(start, end + 1))
    else:
        indices = [int(value) for value in args.indices.split(",") if value]
    chosen = [selection[index] for index in indices]
    identities = [str(row["identity_sha256"]) for row in chosen]
    scene_ids = [str(row["scene_id"]) for row in chosen]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate selected identities")

    correct_maps = {
        seed: load_records(path, task=args.task, expected_control="none")
        for seed, path in correct_paths.items()
    }
    control_maps = {
        mode: {
            seed: load_records(path, task=args.task, expected_control=mode)
            for seed, path in paths.items()
        }
        for mode, paths in controls.items()
    }
    for label, rows in [
        *[(f"correct:{seed}", rows) for seed, rows in correct_maps.items()],
        *[
            (f"{mode}:{seed}", rows)
            for mode, seeds in control_maps.items()
            for seed, rows in seeds.items()
        ],
    ]:
        missing = set(identities) - set(rows)
        if missing:
            raise ValueError(f"{label} lacks {len(missing)} selected identities")

    baseline_map = (
        load_records(
            args.baseline,
            task=args.task,
            expected_control="none",
            expected_policy="mtu3d_baseline",
        )
        if args.baseline is not None
        else None
    )
    if baseline_map is not None:
        missing = set(identities) - set(baseline_map)
        if missing:
            raise ValueError(f"baseline lacks {len(missing)} selected identities")
        reference_manifest = frozen_stack_manifest(baseline_map[identities[0]])
        arm_rows = [
            *baseline_map.values(),
            *(row for rows in correct_maps.values() for row in rows.values()),
            *(
                row
                for modes in control_maps.values()
                for rows in modes.values()
                for row in rows.values()
            ),
        ]
        if any(frozen_stack_manifest(row) != reference_manifest for row in arm_rows):
            raise RuntimeError(
                "baseline/correct/control arms do not share one frozen model stack"
            )
    else:
        reference_manifest = None

    correct_adapter_hashes: dict[str, str] = {}
    for seed, rows in correct_maps.items():
        hashes = {
            str(rows[identity].get("point_adapter_checkpoint_sha256", ""))
            for identity in identities
        }
        if len(hashes) != 1 or len(next(iter(hashes))) != 64:
            raise RuntimeError(f"correct seed {seed} adapter identity drift")
        correct_adapter_hashes[seed] = next(iter(hashes))
    for mode, seed_maps in control_maps.items():
        for seed, rows in seed_maps.items():
            hashes = {
                str(rows[identity].get("point_adapter_checkpoint_sha256", ""))
                for identity in identities
            }
            if hashes != {correct_adapter_hashes[seed]}:
                raise RuntimeError(
                    f"{mode}:{seed} did not use the matching correct adapter"
                )

    rng = np.random.default_rng(args.bootstrap_seed)
    analysis: dict[str, Any] = {}
    for mode, seed_maps in control_maps.items():
        mode_metrics: dict[str, Any] = {}
        for metric_name, larger_is_better in METRICS[args.task].items():
            correct = np.asarray(
                [
                    np.mean(
                        [metric(rows[identity], metric_name) for rows in correct_maps.values()]
                    )
                    for identity in identities
                ],
                dtype=np.float64,
            )
            control = np.asarray(
                [
                    np.mean(
                        [metric(rows[identity], metric_name) for rows in seed_maps.values()]
                    )
                    for identity in identities
                ],
                dtype=np.float64,
            )
            mode_metrics[metric_name] = paired_scene_cluster(
                correct,
                control,
                scene_ids,
                larger_is_better=larger_is_better,
                rng=rng,
                bootstrap_samples=args.bootstrap_samples,
            )
        analysis[mode] = mode_metrics
    report = {
        "schema": "nav3r-online-point-control-analysis/v30",
        "status": "pass",
        "task": args.task,
        "episode_count": len(identities),
        "scene_count": len(set(scene_ids)),
        "indices": indices,
        "selection_sha256": payload.get("selection_sha256"),
        "seed_names": sorted(correct_paths),
        "expected_seed_count": args.expected_seed_count,
        "point_adapter_sha256_by_seed": correct_adapter_hashes,
        "baseline_included_for_frozen_stack_audit": baseline_map is not None,
        "shared_frozen_stack_sha256": reference_manifest,
        "all_baseline_correct_and_control_arms_share_frozen_stack": (
            True if baseline_map is not None else None
        ),
        "seed_average_is_within_episode_before_paired_inference": True,
        "resampling_unit": "scene",
        "control_modes": list(CONTROL_MODES),
        "analysis": analysis,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
