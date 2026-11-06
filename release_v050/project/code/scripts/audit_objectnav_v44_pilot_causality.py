#!/usr/bin/env python3
"""Fail-closed causal audit for the two-scene ObjectNav v44 pilot.

The pilot is a chain/anomaly check, not an efficacy estimate.  Its strongest
negative control is PTv3-zero: because the v44 residual is constructed to be
exactly zero without frozen PTv3 values, it must reproduce the frozen MTU3D
baseline at every decision and action.  Conversely, correct and corrupted
point memories must measurably change logits from the same first-decision
state, otherwise the point branch is observationally inert.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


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
EXACT_BASELINE_CONTROLS = ("zero_point_evidence", "ptv3_backbone_zero")
BASELINE_REPLAY_LOCATION_ATOL = 1.0e-5
BASELINE_REPLAY_LOGIT_ATOL = 5.0e-4
BASELINE_REPLAY_METRIC_ATOL = 1.0e-7
CAUSAL_CHANGE_CONTROLS = (
    "candidate_binding_shuffle",
    "ptv3_backbone_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)
FROZEN_STACK_HASH_FIELDS = (
    "mtu3d_stage1_checkpoint_sha256",
    "mtu3d_stage2_checkpoint_sha256",
    "point_encoder_checkpoint_sha256",
    "fastsam_checkpoint_sha256",
    "zplusm_checkpoint_sha256",
    "mvsplat_checkpoint_sha256",
    "mvsplat_config_sha256",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def audit_candidate_adapter_architecture(
    *, adapter_kind: str, architecture: dict[str, Any], label: str
) -> None:
    """Validate shared candidate-local invariants across adapter versions."""

    require(architecture.get("ranker_frozen") is True, f"{label}: ranker not frozen")
    if adapter_kind in {"candidate_local_v105", "candidate_local_v108"}:
        ranker = architecture.get("ranker_audit") or {}
        require(
            ranker.get("candidate_local_token_attention") is True,
            f"{label}: local PTv3 token attention bypassed",
        )
        require(
            ranker.get("global_scene_pool_used") is False,
            f"{label}: global scene pooling reintroduced",
        )
        require(
            architecture.get("ptv3_zero_exact_frozen_mtu3d_baseline") is True,
            f"{label}: PTv3-zero identity invariant missing",
        )
    else:
        require(
            architecture.get("candidate_local_token_context_used") is True,
            f"{label}: local tokens bypassed",
        )
        require(
            architecture.get("global_scene_pool_used") is False,
            f"{label}: global pool reintroduced",
        )


def frozen_stack_manifest(row: dict[str, Any]) -> dict[str, str | None]:
    """Return the point-independent and reconstruction checkpoint identity.

    Keeping this audit in the rollout artifact prevents a lower loss or a
    navigation gain from being attributed to points when one arm silently
    loaded a different MTU3D, PTv3, semantic, or reconstruction checkpoint.
    The optional task adapter must also be byte-identical (including None).
    """

    require(
        row.get("mtu3d_stage2_coordinate_frame") == "official_world",
        "MTU3D stage-2 coordinate frame is not the official world frame",
    )
    manifest: dict[str, str | None] = {}
    for field in FROZEN_STACK_HASH_FIELDS:
        value = str(row.get(field, ""))
        require(len(value) == 64, f"missing or malformed frozen hash: {field}")
        manifest[field] = value
    task_adapter = row.get("shared_task_adapter_checkpoint_sha256")
    require(
        task_adapter is None or len(str(task_adapter)) == 64,
        "shared task adapter hash is malformed",
    )
    manifest["shared_task_adapter_checkpoint_sha256"] = (
        None if task_adapter is None else str(task_adapter)
    )
    return manifest


def named_path(text: str) -> tuple[str, Path]:
    name, separator, raw = text.partition("=")
    if not separator or not name or not raw:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(raw)


def controlled_path(text: str) -> tuple[str, str, Path]:
    left, separator, raw = text.partition("=")
    if not separator or ":" not in left or not raw:
        raise argparse.ArgumentTypeError("expected MODE:SEED=PATH")
    mode, seed = left.split(":", 1)
    if mode not in CONTROL_MODES or not seed:
        raise argparse.ArgumentTypeError("invalid MODE:SEED=PATH")
    return mode, seed, Path(raw)


def parse_indices(text: str) -> list[int]:
    if "-" in text and "," not in text:
        first, last = (int(value) for value in text.split("-", 1))
        return list(range(first, last + 1))
    return [int(value) for value in text.split(",") if value.strip()]


def record_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.rglob("records_*.jsonl"))


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    files = record_files(path)
    require(bool(files), f"no rollout records under {path}")
    output: dict[str, dict[str, Any]] = {}
    for file in files:
        with file.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = str(row.get("identity_sha256", ""))
                require(len(identity) == 64, f"bad identity at {file}:{line_number}")
                require(identity not in output, f"duplicate identity {identity} under {path}")
                require(row.get("status") == "complete", f"incomplete {identity}")
                require(row.get("task") == "objectnav", f"task drift for {identity}")
                output[identity] = row
    return output


def details(decision: dict[str, Any]) -> dict[str, Any]:
    value = decision.get("details") or {}
    require(isinstance(value, dict), "decision details are not a mapping")
    return value


def array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)


def same_array_close(left: Any, right: Any, *, atol: float) -> bool:
    first = array(left)
    second = array(right)
    return (
        first.shape == second.shape
        and np.allclose(first, second, atol=atol, rtol=0.0)
    )


def max_logit_delta(left: dict[str, Any], right: dict[str, Any]) -> float:
    values = []
    for key in ("ground_logits", "decision_logits"):
        first = array(details(left).get(key, []))
        second = array(details(right).get(key, []))
        require(first.shape == second.shape and first.size > 0, f"{key} topology drift")
        values.append(float(np.max(np.abs(first - second))))
    return max(values)


def decision_topology_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    first = details(left)
    second = details(right)
    scalar_keys = ("object_candidate_count", "frontier_candidate_count")
    if any(first.get(key) != second.get(key) for key in scalar_keys):
        return False
    location_keys = ("candidate_locs_mtu3d_xzy", "candidate_locs_world_xyz")
    for key in location_keys:
        if key in first or key in second:
            one = array(first.get(key, []))
            two = array(second.get(key, []))
            if one.shape != two.shape or not np.allclose(
                one, two, atol=BASELINE_REPLAY_LOCATION_ATOL, rtol=0.0
            ):
                return False
    return True


def action_signature(row: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            action.get("step"),
            action.get("phase"),
            action.get("action"),
            action.get("collision"),
        )
        for action in row.get("action_trace", [])
    ]


def exact_baseline_rollout(baseline: dict[str, Any], control: dict[str, Any]) -> None:
    identity = str(baseline["identity_sha256"])
    require(
        action_signature(baseline) == action_signature(control),
        f"{identity}: zero-evidence action trace differs from MTU3D baseline",
    )
    for key in (
        "steps",
        "collisions",
        "stop_called",
        "success_010m",
        "spl_010m",
        "success_025m",
        "spl_025m",
        "final_dtg_m",
        "path_length_m",
    ):
        left, right = baseline.get(key), control.get(key)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            require(
                math.isclose(
                    float(left),
                    float(right),
                    abs_tol=BASELINE_REPLAY_METRIC_ATOL,
                    rel_tol=0.0,
                ),
                f"{identity}: zero-evidence {key} differs from baseline",
            )
        else:
            require(left == right, f"{identity}: zero-evidence {key} differs from baseline")
    baseline_decisions = list(baseline.get("decision_trace", []))
    control_decisions = list(control.get("decision_trace", []))
    require(
        len(baseline_decisions) == len(control_decisions) > 0,
        f"{identity}: zero-evidence decision count differs from baseline",
    )
    for index, (left, right) in enumerate(zip(baseline_decisions, control_decisions)):
        require(left.get("step") == right.get("step"), f"{identity}:{index}: decision step drift")
        require(decision_topology_equal(left, right), f"{identity}:{index}: candidate topology drift")
        controlled_details = details(right)
        for key in (
            "nav3r_ground_max_abs_delta",
            "nav3r_decision_max_abs_delta",
        ):
            require(
                controlled_details.get(key) == 0.0,
                f"{identity}:{index}: exact-zero control has nonzero in-process {key}",
            )
        for key in ("ground_logits", "decision_logits"):
            require(
                same_array_close(
                    details(left).get(key, []),
                    controlled_details.get(key, []),
                    atol=BASELINE_REPLAY_LOGIT_ATOL,
                ),
                f"{identity}:{index}: zero-evidence {key} exceeds replay tolerance",
            )
        require(
            same_array_close(
                left.get("target_world", []),
                right.get("target_world", []),
                atol=BASELINE_REPLAY_LOCATION_ATOL,
            )
            and left.get("is_object_target") == right.get("is_object_target"),
            f"{identity}:{index}: zero-evidence selected target differs from baseline",
        )


def metric_summary(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    values = list(rows)
    return {
        "episode_count": len(values),
        "sr_010m": float(np.mean([float(row["success_010m"]) for row in values])),
        "spl_010m": float(np.mean([float(row["spl_010m"]) for row in values])),
        "sr_025m": float(np.mean([float(row["success_025m"]) for row in values])),
        "spl_025m": float(np.mean([float(row["spl_025m"]) for row in values])),
        "soft_spl": float(np.mean([float(row["soft_spl"]) for row in values])),
        "final_dtg_m": float(np.mean([float(row["final_dtg_m"]) for row in values])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--correct", type=named_path, action="append", required=True)
    parser.add_argument("--control", type=controlled_path, action="append", required=True)
    parser.add_argument("--indices", default="0,1")
    parser.add_argument("--expected-episode-count", type=int, default=2)
    parser.add_argument("--expected-seed-count", type=int, default=3)
    parser.add_argument("--expected-adapter-kind", default="candidate_local_v44")
    parser.add_argument(
        "--required-control-modes",
        default=",".join(CONTROL_MODES),
        help="comma-separated preregistered subset; default is the full panel",
    )
    parser.add_argument("--minimum-changed-pair-rate", type=float, default=0.50)
    parser.add_argument("--minimum-logit-delta", type=float, default=1.0e-7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    required_control_modes = tuple(
        value.strip() for value in args.required_control_modes.split(",") if value.strip()
    )
    require(bool(required_control_modes), "at least one control mode is required")
    require(
        len(set(required_control_modes)) == len(required_control_modes)
        and set(required_control_modes).issubset(CONTROL_MODES),
        "required control-mode subset is invalid",
    )

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    indices = parse_indices(args.indices)
    require(
        len(indices) == args.expected_episode_count,
        "v44 causality audit episode count differs from the preregistered stage",
    )
    chosen = [selection["episodes"][index] for index in indices]
    identities = [str(row["identity_sha256"]) for row in chosen]
    require(
        len(set(identities)) == args.expected_episode_count,
        "causality-audit identities are not unique",
    )
    require(
        len({str(row["scene_id"]) for row in chosen}) == args.expected_episode_count,
        "causality audit requires one episode per scene",
    )

    correct_paths = dict(args.correct)
    require(args.expected_seed_count > 0, "expected seed count must be positive")
    require(
        len(correct_paths) == args.expected_seed_count
        and len(correct_paths) == len(args.correct),
        f"exactly {args.expected_seed_count} unique correct-evidence seeds are required",
    )
    controls: dict[str, dict[str, Path]] = defaultdict(dict)
    for mode, seed, path in args.control:
        require(seed not in controls[mode], f"duplicate {mode}:{seed}")
        controls[mode][seed] = path
    require(
        set(controls) == set(required_control_modes),
        "preregistered control subset is incomplete or contains extras",
    )
    for mode in required_control_modes:
        require(set(controls[mode]) == set(correct_paths), f"{mode}: seed set drift")

    baseline = load_records(args.baseline)
    correct = {seed: load_records(path) for seed, path in correct_paths.items()}
    control_rows = {
        mode: {seed: load_records(path) for seed, path in paths.items()}
        for mode, paths in controls.items()
    }
    all_maps = [baseline, *correct.values()]
    all_maps.extend(rows for modes in control_rows.values() for rows in modes.values())
    for rows in all_maps:
        require(set(rows) == set(identities), "pilot rollout identity set is not exact")

    for identity in identities:
        require(baseline[identity].get("policy") == "mtu3d_baseline", "baseline policy drift")
        require(
            baseline[identity].get("candidate_local_control_mode", "none") == "none",
            "baseline control mode drift",
        )

    frozen_stack_by_identity = {
        identity: frozen_stack_manifest(baseline[identity]) for identity in identities
    }
    require(
        len({json.dumps(value, sort_keys=True) for value in frozen_stack_by_identity.values()}) == 1,
        "baseline episodes loaded different frozen model stacks",
    )
    expected_frozen_stack = next(iter(frozen_stack_by_identity.values()))
    for label, rows in (
        *((f"correct:{seed}", values) for seed, values in correct.items()),
        *(
            (f"{mode}:{seed}", values)
            for mode, modes in control_rows.items()
            for seed, values in modes.items()
        ),
    ):
        for identity in identities:
            require(
                frozen_stack_manifest(rows[identity]) == expected_frozen_stack,
                f"{label}:{identity}: frozen MTU3D/PTv3/reconstruction stack differs from baseline",
            )

    adapter_hashes: dict[str, str] = {}
    for seed, rows in correct.items():
        hashes = {str(rows[identity].get("point_adapter_checkpoint_sha256", "")) for identity in identities}
        require(len(hashes) == 1 and len(next(iter(hashes))) == 64, f"seed {seed}: adapter hash drift")
        adapter_hashes[seed] = next(iter(hashes))
        for identity in identities:
            row = rows[identity]
            require(row.get("policy") == "nav3r_zplusm_mtu3d", f"seed {seed}: policy drift")
            require(row.get("candidate_local_control_mode") == "none", f"seed {seed}: correct mode drift")
            require(
                row.get("point_adapter_kind") == args.expected_adapter_kind,
                f"seed {seed}: adapter kind drift",
            )
            architecture = row.get("point_adapter_architecture") or {}
            audit_candidate_adapter_architecture(
                adapter_kind=args.expected_adapter_kind,
                architecture=architecture,
                label=f"seed {seed}",
            )
            decisions = list(row.get("decision_trace", []))
            require(bool(decisions), f"seed {seed}:{identity}: no decisions")
            first = details(decisions[0])
            require(first.get("nav3r_point_branch_active") is True, f"seed {seed}:{identity}: point branch inactive")
            require(
                first.get("nav3r_adapter_kind") == args.expected_adapter_kind,
                f"seed {seed}:{identity}: runtime kind drift",
            )
            point_delta = max(
                abs(float(first.get("nav3r_ground_max_abs_delta", 0.0))),
                abs(float(first.get("nav3r_decision_max_abs_delta", 0.0))),
            )
            require(
                point_delta > args.minimum_logit_delta,
                f"seed {seed}:{identity}: correct point branch is logit-inert",
            )

    require(
        len(set(adapter_hashes.values())) == args.expected_seed_count,
        "expected seed checkpoints are byte-identical",
    )

    exact_baseline_pairs = 0
    for mode in set(EXACT_BASELINE_CONTROLS) & set(required_control_modes):
        for seed in correct_paths:
            for identity in identities:
                exact_baseline_rollout(baseline[identity], control_rows[mode][seed][identity])
                exact_baseline_pairs += 1

    change_audit: dict[str, Any] = {}
    total_pair_count = len(correct_paths) * len(identities)
    for mode in required_control_modes:
        deltas = []
        argmax_changes = 0
        for seed in correct_paths:
            expected_hash = adapter_hashes[seed]
            for identity in identities:
                correct_row = correct[seed][identity]
                controlled = control_rows[mode][seed][identity]
                require(controlled.get("candidate_local_control_mode") == mode, f"{mode}:{seed}: mode drift")
                require(
                    controlled.get("point_adapter_kind") == args.expected_adapter_kind,
                    f"{mode}:{seed}: adapter kind drift",
                )
                require(
                    controlled.get("point_adapter_checkpoint_sha256") == expected_hash,
                    f"{mode}:{seed}: adapter checkpoint differs from correct run",
                )
                correct_first = correct_row["decision_trace"][0]
                control_first = controlled["decision_trace"][0]
                require(
                    correct_first.get("step") == control_first.get("step")
                    and decision_topology_equal(correct_first, control_first),
                    f"{mode}:{seed}:{identity}: first-decision state/topology drift",
                )
                delta = max_logit_delta(correct_first, control_first)
                deltas.append(delta)
                correct_ground = array(details(correct_first)["ground_logits"])
                control_ground = array(details(control_first)["ground_logits"])
                argmax_changes += int(int(correct_ground.argmax()) != int(control_ground.argmax()))
        changed = sum(value > args.minimum_logit_delta for value in deltas)
        change_audit[mode] = {
            "pair_count": total_pair_count,
            "changed_logit_pair_count": changed,
            "changed_logit_pair_rate": changed / total_pair_count,
            "first_decision_ground_argmax_change_rate": argmax_changes / total_pair_count,
            "minimum_max_abs_logit_delta": float(min(deltas)),
            "median_max_abs_logit_delta": float(np.median(deltas)),
            "maximum_max_abs_logit_delta": float(max(deltas)),
        }
        if mode in CAUSAL_CHANGE_CONTROLS:
            require(
                changed / total_pair_count >= args.minimum_changed_pair_rate,
                f"{mode}: point intervention changed too few same-state logits",
            )

    available_wrong_modes = tuple(
        mode
        for mode in ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
        if mode in required_control_modes
    )
    for seed in correct_paths:
        for identity in identities:
            sources = []
            for mode in available_wrong_modes:
                first = control_rows[mode][seed][identity]["decision_trace"][0]
                control = details(first).get("wrong_scene_control") or {}
                require(control.get("same_scene") is False, f"{mode}:{seed}: source is not wrong")
                require(
                    control.get("same_object_category") is True,
                    f"{mode}:{seed}: wrong cloud is not matched to the official target category",
                )
                sources.append(str(control.get("source_scene_id", "")))
            require(
                len(set(sources)) == len(available_wrong_modes) and all(sources),
                f"seed {seed}:{identity}: wrong replicas are not scene-distinct",
            )

    report = {
        "schema": "nav3r-objectnav-v44-online-causality-audit/v2",
        "status": "pass",
        "role": (
            "two_scene_chain_and_anomaly_gate_not_efficacy_estimate"
            if args.expected_episode_count == 2
            else "scene_disjoint_development_causal_gate"
            if args.expected_episode_count == 12
            else "untouched_formal_causal_gate"
        ),
        "selection_sha256": selection.get("selection_sha256"),
        "indices": indices,
        "episode_count": len(identities),
        "scene_count": len({str(row["scene_id"]) for row in chosen}),
        "seeds": sorted(correct_paths),
        "expected_seed_count": args.expected_seed_count,
        "expected_adapter_kind": args.expected_adapter_kind,
        "required_control_modes": list(required_control_modes),
        "adapter_sha256_by_seed": adapter_hashes,
        "shared_frozen_stack_sha256": expected_frozen_stack,
        "all_baseline_correct_and_control_arms_share_frozen_stack": True,
        "exact_baseline_control_modes": sorted(
            set(EXACT_BASELINE_CONTROLS) & set(required_control_modes)
        ),
        "exact_baseline_rollout_pair_count": exact_baseline_pairs,
        "exact_zero_control_audit": {
            "in_process_point_residual_required_exact_zero": True,
            "cross_process_action_trace_required_exact": True,
            "cross_process_metric_atol": BASELINE_REPLAY_METRIC_ATOL,
            "cross_process_candidate_location_atol_m": BASELINE_REPLAY_LOCATION_ATOL,
            "cross_process_logit_atol": BASELINE_REPLAY_LOGIT_ATOL,
            "reason": "bounded_float32_cross_gpu_replay_tolerance",
        },
        "minimum_changed_pair_rate": float(args.minimum_changed_pair_rate),
        "minimum_logit_delta": float(args.minimum_logit_delta),
        "causal_change_audit": change_audit,
        "navigation_metrics_descriptive_only": {
            "baseline": metric_summary(baseline.values()),
            "correct_by_seed": {
                seed: metric_summary(rows.values()) for seed, rows in correct.items()
            },
            "control_by_mode_and_seed": {
                mode: {
                    seed: metric_summary(rows.values()) for seed, rows in modes.items()
                }
                for mode, modes in control_rows.items()
            },
        },
        "claims_allowed": [
            f"{args.expected_adapter_kind} checkpoint identity is fixed in every rollout record",
            "exact-zero controls have bit-exact zero in-process residuals and reproduce frozen MTU3D actions",
            "point-content interventions causally change same-state logits",
        ],
        "claims_forbidden": (
            [
                "two scenes establish navigation efficacy",
                "pilot SR or SPL is statistically conclusive",
            ]
            if args.expected_episode_count == 2
            else ["development results substitute for untouched formal evaluation"]
            if args.expected_episode_count == 12
            else ["formal causal response alone substitutes for navigation efficacy"]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
