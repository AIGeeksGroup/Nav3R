#!/usr/bin/env python3
"""Paired causal and metric gate for v60 VLN-CE navigation rollouts."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_objectnav_v44_pilot_causality import frozen_stack_manifest


SEEDS = (42, 123, 777)
METRICS = (
    "success",
    "spl",
    "soft_spl",
    "ndtw",
    "sdtw",
    "final_dtg_m",
    "collision_per_action_rate",
)
CONTROL_NAMES = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
    "zero_point_evidence",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "raw_rgbd_ptv3",
)


def named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def selection_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("episodes", "selected", "selection"):
        if isinstance(payload.get(key), list):
            return list(payload[key])
    raise ValueError("selection has no episode rows")


def parse_indices(value: str, total: int) -> list[int]:
    if not value:
        return list(range(total))
    if "-" in value and "," not in value:
        first, last = (int(item) for item in value.split("-", 1))
        result = list(range(first, last + 1))
    else:
        result = [int(item) for item in value.split(",") if item]
    if len(result) != len(set(result)) or not all(0 <= item < total for item in result):
        raise ValueError("invalid selection indices")
    return result


def load_group(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    paths = [path] if path.is_file() else sorted(path.rglob("records_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no result records under {path}")
    for source in paths:
        for line_number, line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task") != "vlnce" or row.get("status") != "complete":
                raise ValueError(f"invalid VLN record {source}:{line_number}")
            identity = str(row.get("identity_sha256", ""))
            if identity in records:
                raise ValueError(f"duplicate VLN identity {identity} in {path}")
            records[identity] = row
    return records


def metric(row: dict[str, Any], name: str) -> float:
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {name}")
    return value


def mean_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        name: float(np.mean([metric(row, name) for row in rows]))
        for name in METRICS
    }


def actions(row: dict[str, Any]) -> list[str]:
    return [str(item["action"]) for item in row["action_trace"]]


def decision_payloads(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(item["details"]) for item in row["decision_trace"]]


def exact_navigation(first: dict[str, Any], second: dict[str, Any]) -> bool:
    if actions(first) != actions(second):
        return False
    if len(first["decision_trace"]) != len(second["decision_trace"]):
        return False
    for left, right in zip(decision_payloads(first), decision_payloads(second)):
        for key in ("ground_logits", "decision_logits"):
            if left.get(key) != right.get(key):
                return False
    keys = (
        "success",
        "spl",
        "soft_spl",
        "ndtw",
        "sdtw",
        "final_dtg_m",
        "path_length_m",
        "steps",
        "collisions",
        "stop_called",
    )
    return all(first.get(key) == second.get(key) for key in keys)


def first_decision_delta(
    first: dict[str, Any], second: dict[str, Any]
) -> tuple[float, bool]:
    left = decision_payloads(first)[0]
    right = decision_payloads(second)[0]
    for key in ("candidate_locs_mtu3d_xzy", "candidate_real_object_mask"):
        if left.get(key) != right.get(key):
            raise RuntimeError("paired first-decision candidate topology drift")
    first_logits = np.asarray(left["ground_logits"], dtype=np.float64)
    second_logits = np.asarray(right["ground_logits"], dtype=np.float64)
    decision_first = np.asarray(left["decision_logits"], dtype=np.float64)
    decision_second = np.asarray(right["decision_logits"], dtype=np.float64)
    if first_logits.shape != second_logits.shape:
        raise RuntimeError("paired first-decision ground-logit shape drift")
    delta = max(
        float(np.max(np.abs(first_logits - second_logits))),
        float(np.max(np.abs(decision_first - decision_second))),
    )
    changed = bool(
        int(np.argmax(first_logits)) != int(np.argmax(second_logits))
        or int(np.argmax(decision_first)) != int(np.argmax(decision_second))
    )
    return delta, changed


def scene_interval(
    improvements: dict[str, list[float]], *, seed: int
) -> list[float]:
    scene_values = np.asarray(
        [np.mean(improvements[name]) for name in sorted(improvements)],
        dtype=np.float64,
    )
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(scene_values), size=(10_000, len(scene_values)))
    samples = scene_values[indices].mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--indices", default="")
    parser.add_argument("--group", type=named_path, action="append", required=True)
    parser.add_argument("--role", choices=("pilot2", "dev12", "formal"), required=True)
    parser.add_argument("--formal-control-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selected_all = selection_rows(json.loads(args.selection.read_text(encoding="utf-8")))
    indices = parse_indices(args.indices, len(selected_all))
    selected = [selected_all[index] for index in indices]
    identities = [str(row["identity_sha256"]) for row in selected]
    scenes = {identity: str(row["scene_id"]) for identity, row in zip(identities, selected)}
    groups = {name: load_group(path) for name, path in args.group}
    required = {"baseline", *(f"correct_{seed}" for seed in SEEDS)}
    if args.formal_control_seed not in SEEDS:
        raise ValueError("formal control seed must be one of the three fixed seeds")
    control_seeds = (
        SEEDS if args.role != "formal" else (args.formal_control_seed,)
    )
    required.update(
        f"{control}_{seed}" for control in CONTROL_NAMES for seed in control_seeds
    )
    missing_groups = sorted(required.difference(groups))
    if missing_groups:
        raise ValueError(f"missing v63 groups: {missing_groups}")
    expected_set = set(identities)
    for name in required:
        if set(groups[name]) != expected_set:
            raise ValueError(f"{name} identity set does not match selection")

    baseline = [groups["baseline"][identity] for identity in identities]
    baseline_frozen_manifests = [frozen_stack_manifest(row) for row in baseline]
    if len({json.dumps(value, sort_keys=True) for value in baseline_frozen_manifests}) != 1:
        raise RuntimeError("VLN baseline episodes loaded different frozen model stacks")
    shared_frozen_stack = baseline_frozen_manifests[0]
    for name in required:
        for identity in identities:
            if frozen_stack_manifest(groups[name][identity]) != shared_frozen_stack:
                raise RuntimeError(
                    f"{name}:{identity}: frozen MTU3D/PTv3/reconstruction stack "
                    "differs from VLN baseline"
                )
    baseline_task_hashes = {
        row.get("shared_task_adapter_checkpoint_sha256") for row in baseline
    }
    if len(baseline_task_hashes) != 1 or None in baseline_task_hashes:
        raise RuntimeError("baseline lacks one frozen shared task-adapter identity")
    if any(
        row.get("policy") != "mtu3d_baseline"
        or row.get("candidate_local_control_mode") != "none"
        or row.get("point_adapter_kind") is not None
        for row in baseline
    ):
        raise RuntimeError("baseline rollout unexpectedly used the point adapter")
    adapter_hashes: dict[int, str] = {}
    architecture_pass = True
    active_decisions = 0
    total_correct_decisions = 0
    first_correct_delta: dict[str, list[float]] = {}
    first_correct_prediction_change: dict[str, list[bool]] = {}
    for seed in SEEDS:
        rows = [groups[f"correct_{seed}"][identity] for identity in identities]
        hashes = {str(row.get("point_adapter_checkpoint_sha256")) for row in rows}
        if len(hashes) != 1 or "None" in hashes:
            raise RuntimeError(f"seed {seed} adapter identity drift")
        adapter_hashes[seed] = next(iter(hashes))
        if seed in control_seeds:
            for control in CONTROL_NAMES:
                for row in groups[f"{control}_{seed}"].values():
                    if (
                        row.get("point_adapter_kind") != "candidate_local_v60"
                        or str(row.get("point_adapter_checkpoint_sha256"))
                        != adapter_hashes[seed]
                        or row.get("shared_task_adapter_checkpoint_sha256")
                        not in baseline_task_hashes
                        or row.get("candidate_local_control_mode") != control
                    ):
                        raise RuntimeError(
                            f"{control} seed {seed} runtime identity/control drift"
                        )
        for identity, row, base in zip(identities, rows, baseline):
            if row.get("point_adapter_kind") != "candidate_local_v60":
                raise RuntimeError("correct VLN rollout did not use v60")
            if (
                row.get("policy") != "nav3r_zplusm_mtu3d"
                or row.get("candidate_local_control_mode") != "none"
            ):
                raise RuntimeError("correct VLN rollout policy/control drift")
            if row.get("shared_task_adapter_checkpoint_sha256") not in baseline_task_hashes:
                raise RuntimeError("baseline/correct task-adapter identity drift")
            audit = (row.get("point_adapter_architecture") or {}).get("ranker_audit") or {}
            architecture_pass &= bool(
                audit.get("second_language_model_used") is False
                and audit.get("global_scene_pool_used") is False
                and audit.get("ptv3_backbone_zero_exact_zero_valid_logits") is True
            )
            active_decisions += sum(
                int(bool(item["details"].get("nav3r_point_branch_active")))
                for item in row["decision_trace"]
            )
            total_correct_decisions += len(row["decision_trace"])
            delta, changed = first_decision_delta(row, base)
            first_correct_delta.setdefault(str(seed), []).append(delta)
            first_correct_prediction_change.setdefault(str(seed), []).append(changed)
    distinct_seed_hashes = len(set(adapter_hashes.values())) == 3

    zero_exact = True
    wrong_different_scene = True
    wrong_control_count = 0
    wrong_first_deltas: dict[str, list[float]] = defaultdict(list)
    for seed in control_seeds:
            for identity, base in zip(identities, baseline):
                for zero_mode in ("ptv3_backbone_zero", "zero_point_evidence"):
                    zero = groups[f"{zero_mode}_{seed}"][identity]
                    zero_exact &= exact_navigation(base, zero)
                for replica in (1, 2, 3):
                    wrong = groups[f"wrong_scene_{replica}_{seed}"][identity]
                    delta, _ = first_decision_delta(
                        groups[f"correct_{seed}"][identity], wrong
                    )
                    wrong_first_deltas[f"wrong_scene_{replica}_{seed}"].append(delta)
                    for decision in wrong["decision_trace"]:
                        control = decision["details"].get("wrong_scene_control")
                        if control is not None:
                            wrong_control_count += 1
                            wrong_different_scene &= control.get("same_scene") is False

    summaries = {
        name: mean_metrics([groups[name][identity] for identity in identities])
        for name in sorted(required)
    }
    correct_mean = {
        metric_name: float(
            np.mean([summaries[f"correct_{seed}"][metric_name] for seed in SEEDS])
        )
        for metric_name in METRICS
    }
    baseline_mean = summaries["baseline"]
    paired = {}
    for offset, (metric_name, larger) in enumerate(
        (
            ("success", True),
            ("spl", True),
            ("soft_spl", True),
            ("ndtw", True),
            ("sdtw", True),
            ("final_dtg_m", False),
        )
    ):
        by_scene: dict[str, list[float]] = defaultdict(list)
        for identity, base in zip(identities, baseline):
            candidate = float(
                np.mean(
                    [metric(groups[f"correct_{seed}"][identity], metric_name) for seed in SEEDS]
                )
            )
            improvement = candidate - metric(base, metric_name)
            by_scene[scenes[identity]].append(improvement if larger else -improvement)
        values = [item for rows in by_scene.values() for item in rows]
        paired[metric_name] = {
            "improvement": float(np.mean(values)),
            "scene_bootstrap_ci95": scene_interval(by_scene, seed=2026081700 + offset),
        }

    causal_gates = {
        "three_distinct_seed_adapter_hashes": distinct_seed_hashes,
        "frozen_v59_v60_architecture_audit": architecture_pass,
        "point_branch_active_every_correct_decision": (
            total_correct_decisions > 0
            and active_decisions == total_correct_decisions
        ),
        "correct_changes_every_first_decision_logits": all(
            all(value > 1.0e-8 for value in first_correct_delta[str(seed)])
            for seed in SEEDS
        ),
    }
    causal_gates.update(
        {
            "ptv3_zero_and_zero_point_exact_shared_baseline_actions_logits_metrics": zero_exact,
            # Retain the older key for report consumers while strengthening it
            # to cover both exact-zero interventions.
            "ptv3_zero_exact_shared_baseline_actions_logits_metrics": zero_exact,
            "every_wrong_cloud_source_is_different_scene": (
                wrong_control_count > 0 and wrong_different_scene
            ),
            "wrong_clouds_change_at_least_80pct_first_decision_logits": all(
                float(np.mean(np.asarray(values) > 1.0e-8)) >= 0.80
                for values in wrong_first_deltas.values()
            ),
        }
    )

    metric_gates: dict[str, bool] = {}
    if args.role == "dev12":
        wrong_summary = {
            replica: {
                metric_name: float(
                    np.mean(
                        [
                            summaries[f"wrong_scene_{replica}_{seed}"][metric_name]
                            for seed in SEEDS
                        ]
                    )
                )
                for metric_name in METRICS
            }
            for replica in (1, 2, 3)
        }
        averaged_control_summary = {
            control: {
                metric_name: float(
                    np.mean(
                        [
                            summaries[f"{control}_{seed}"][metric_name]
                            for seed in SEEDS
                        ]
                    )
                )
                for metric_name in METRICS
            }
            for control in CONTROL_NAMES
        }
        metric_gates = {
            "success_gain_at_least_5pp": correct_mean["success"] - baseline_mean["success"] >= 0.05,
            "spl_gain_at_least_2pp": correct_mean["spl"] - baseline_mean["spl"] >= 0.02,
            "ndtw_gain_at_least_2pp": correct_mean["ndtw"] - baseline_mean["ndtw"] >= 0.02,
            "sdtw_gain_at_least_2pp": correct_mean["sdtw"] - baseline_mean["sdtw"] >= 0.02,
            "final_dtg_improves_at_least_0p25m": baseline_mean["final_dtg_m"] - correct_mean["final_dtg_m"] >= 0.25,
            "correct_ndtw_beats_each_wrong_cloud_by_1pp": all(
                correct_mean["ndtw"] - wrong_summary[index]["ndtw"] >= 0.01
                for index in (1, 2, 3)
            ),
            "correct_dtg_beats_each_wrong_cloud_by_0p10m": all(
                wrong_summary[index]["final_dtg_m"] - correct_mean["final_dtg_m"] >= 0.10
                for index in (1, 2, 3)
            ),
            "at_least_two_seeds_improve_ndtw": sum(
                summaries[f"correct_{seed}"]["ndtw"] > baseline_mean["ndtw"]
                for seed in SEEDS
            ) >= 2,
            "correct_beats_raw_rgbd_in_ndtw_and_dtg": (
                correct_mean["ndtw"]
                > averaged_control_summary["raw_rgbd_ptv3"]["ndtw"]
                and correct_mean["final_dtg_m"]
                < averaged_control_summary["raw_rgbd_ptv3"]["final_dtg_m"]
            ),
            "correct_beats_ptv3_zero_in_ndtw_and_dtg": (
                correct_mean["ndtw"]
                > averaged_control_summary["ptv3_backbone_zero"]["ndtw"]
                and correct_mean["final_dtg_m"]
                < averaged_control_summary["ptv3_backbone_zero"]["final_dtg_m"]
            ),
            "correct_ndtw_beats_structure_semantic_and_binding_controls": all(
                correct_mean["ndtw"] > averaged_control_summary[name]["ndtw"]
                for name in (
                    "candidate_binding_shuffle",
                    "coordinate_shuffle",
                    "semantic_shuffle",
                    "semantic_zero",
                )
            ),
        }
    elif args.role == "formal":
        control_seed = args.formal_control_seed
        control_summary = {
            control: summaries[f"{control}_{control_seed}"]
            for control in CONTROL_NAMES
        }
        correct_control = summaries[f"correct_{control_seed}"]
        formal_control_paired: dict[str, dict[str, Any]] = {}
        for offset, control in enumerate(CONTROL_NAMES):
            formal_control_paired[control] = {}
            for metric_name, larger in (("ndtw", True), ("final_dtg_m", False)):
                by_scene: dict[str, list[float]] = defaultdict(list)
                for identity in identities:
                    correct_value = metric(
                        groups[f"correct_{control_seed}"][identity], metric_name
                    )
                    control_value = metric(
                        groups[f"{control}_{control_seed}"][identity], metric_name
                    )
                    benefit = (
                        correct_value - control_value
                        if larger
                        else control_value - correct_value
                    )
                    by_scene[scenes[identity]].append(benefit)
                values = [value for rows in by_scene.values() for value in rows]
                formal_control_paired[control][metric_name] = {
                    "correct_evidence_benefit": float(np.mean(values)),
                    "scene_bootstrap_ci95": scene_interval(
                        by_scene,
                        seed=2026081900 + 10 * offset + int(not larger),
                    ),
                }
        wrong_controls = ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
        metric_gates = {
            "success_gain_at_least_2pp": correct_mean["success"] - baseline_mean["success"] >= 0.02,
            "spl_gain_at_least_1pp": correct_mean["spl"] - baseline_mean["spl"] >= 0.01,
            "ndtw_gain_at_least_1pp": correct_mean["ndtw"] - baseline_mean["ndtw"] >= 0.01,
            "sdtw_gain_at_least_1pp": correct_mean["sdtw"] - baseline_mean["sdtw"] >= 0.01,
            "final_dtg_improves_at_least_0p15m": baseline_mean["final_dtg_m"] - correct_mean["final_dtg_m"] >= 0.15,
            "ndtw_scene_ci_low_above_zero": paired["ndtw"]["scene_bootstrap_ci95"][0] > 0.0,
            "dtg_scene_ci_low_above_zero": paired["final_dtg_m"]["scene_bootstrap_ci95"][0] > 0.0,
            "formal_seed42_correct_ndtw_beats_each_wrong_cloud_by_half_pp": all(
                correct_control["ndtw"] - control_summary[name]["ndtw"] >= 0.005
                for name in wrong_controls
            ),
            "formal_seed42_correct_dtg_beats_each_wrong_cloud_by_0p05m": all(
                control_summary[name]["final_dtg_m"]
                - correct_control["final_dtg_m"]
                >= 0.05
                for name in wrong_controls
            ),
            "at_least_two_wrong_cloud_dtg_scene_ci_lows_above_zero": sum(
                formal_control_paired[name]["final_dtg_m"]["scene_bootstrap_ci95"][0]
                > 0.0
                for name in wrong_controls
            )
            >= 2,
            "formal_seed42_correct_beats_raw_rgbd_in_ndtw_and_dtg": (
                formal_control_paired["raw_rgbd_ptv3"]["ndtw"][
                    "correct_evidence_benefit"
                ]
                > 0.0
                and formal_control_paired["raw_rgbd_ptv3"]["final_dtg_m"][
                    "correct_evidence_benefit"
                ]
                > 0.0
            ),
            "raw_rgbd_ndtw_or_dtg_scene_ci_low_above_zero": (
                formal_control_paired["raw_rgbd_ptv3"]["ndtw"][
                    "scene_bootstrap_ci95"
                ][0]
                > 0.0
                or formal_control_paired["raw_rgbd_ptv3"]["final_dtg_m"][
                    "scene_bootstrap_ci95"
                ][0]
                > 0.0
            ),
            "formal_seed42_correct_ndtw_beats_zero_and_structure_controls": all(
                formal_control_paired[name]["ndtw"]["correct_evidence_benefit"]
                > 0.0
                for name in (
                    "ptv3_backbone_zero",
                    "zero_point_evidence",
                    "candidate_binding_shuffle",
                    "coordinate_shuffle",
                    "semantic_shuffle",
                    "semantic_zero",
                )
            ),
        }
    else:
        formal_control_paired = {}

    gates = {**causal_gates, **metric_gates}
    output = {
        "schema": "nav3r-vlnce-v60-causality-and-navigation-gate/v63",
        "status": "pass" if all(gates.values()) else "fail",
        "role": args.role,
        "episode_count": len(identities),
        "scene_count": len(set(scenes.values())),
        "adapter_hashes": {str(key): value for key, value in adapter_hashes.items()},
        "shared_task_adapter_sha256": next(iter(baseline_task_hashes)),
        "shared_frozen_stack_sha256": shared_frozen_stack,
        "all_baseline_correct_and_control_arms_share_frozen_stack": True,
        "summaries": summaries,
        "three_seed_correct_mean": correct_mean,
        "baseline_mean": baseline_mean,
        "paired_scene_analysis": paired,
        "first_correct_logit_deltas": first_correct_delta,
        "first_correct_prediction_changes": first_correct_prediction_change,
        "wrong_first_logit_deltas": dict(wrong_first_deltas),
        "control_seeds": list(control_seeds),
        "formal_control_paired_analysis": (
            formal_control_paired if args.role == "formal" else None
        ),
        "causal_gates": causal_gates,
        "metric_gates": metric_gates,
        "gates": gates,
        "predeclared_thresholds": {
            "dev12": {
                "success_pp": 5,
                "spl_pp": 2,
                "ndtw_pp": 2,
                "sdtw_pp": 2,
                "final_dtg_m": 0.25,
            },
            "formal": {
                "success_pp": 2,
                "spl_pp": 1,
                "ndtw_pp": 1,
                "sdtw_pp": 1,
                "final_dtg_m": 0.15,
                "scene_ci_low": 0.0,
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
