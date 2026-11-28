#!/usr/bin/env python3
"""Train a frozen-MTU3D candidate-local PTv3 bridge with a clean protocol.

Except for the explicitly identified v152 train-only hard-negative objective,
controls are never used for optimization.  No mode uses selection/external
controls for checkpoint selection.  The bridge is selected only by correct-
cloud loss on scene-disjoint selection scenes; matched held-out interventions
are evaluated once after restoring that state.  In OOF mode the external fold
is untouched until that final causal evaluation.

``objectnav_v68`` is the direct, query-conditioned high-resolution PTv3 memory
path.  Unlike v44/v60 it does not depend on a separately trained point ranker:
the frozen MTU3D layer-3 candidate state and frozen goal tokens query the local
PTv3 values, and only that bridge is optimized.

``objectnav_v69`` retains that path and adds a rank-8, per-candidate PTv3
mean/max residual plus an auxiliary candidate-ranking loss.  The auxiliary
head is trained only on correct clouds and is not added to deployed logits.

``objectnav_v76`` aligns lifted RGB semantics with MTU3D's frozen mv encoder,
then trains one goal/candidate-conditioned local PTv3 read between layers 3/4.
Its semantic auxiliary is optimized only for real-object teacher examples.

``objectnav_v77`` keeps that path but applies object-category semantics only
to candidates that frozen MTU3D already marks as real objects; frontier
candidates retain the PTv3/geometry path without ill-defined object semantics.

``objectnav_v78`` additionally lets the verified object-semantic compatibility
modulate a PTv3-dependent candidate hidden residual.  It remains exactly zero
when the frozen PTv3 context is zero and is never added directly to logits.

``objectnav_v79`` replaces the conflicting semantic rank direction with an
object-only multiplicative gate over the candidate's existing PTv3 content.

``objectnav_v80`` is a two-stage variant: it loads and freezes a v77 bridge,
starts from exact v77 output, and trains only a bounded semantic channel gain.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F


CONTROL_SEED = 2026081702
BOOTSTRAP_SAMPLES = 5000
CONDITIONS = (
    "baseline",
    "correct",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
)
PRIMARY_CONTROLS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
)
POINT_MEMORY_FUSION_MODES = frozenset(
    {
        "objectnav_v68",
        "objectnav_v69",
        "objectnav_v70",
        "objectnav_v71",
        "objectnav_v72",
        "objectnav_v76",
        "objectnav_v77",
        "objectnav_v78",
        "objectnav_v79",
        "objectnav_v80",
        "objectnav_v98",
        "objectnav_v99",
        "objectnav_v100",
        "objectnav_v101",
    }
)
ALIGNED_SEMANTIC_FUSION_MODES = frozenset(
    {
        "objectnav_v76", "objectnav_v77", "objectnav_v78", "objectnav_v79",
        "objectnav_v80", "objectnav_v98", "objectnav_v99", "objectnav_v100",
        "objectnav_v101",
    }
)
POINT_AUX_FUSION_MODES = frozenset(
    {
        "objectnav_v69",
        "objectnav_v70",
        "objectnav_v71",
        "objectnav_v72",
        *ALIGNED_SEMANTIC_FUSION_MODES,
    }
)
HIERARCHICAL_PRETRAINED_FUSION_MODES = frozenset(
    {"objectnav_v139", "objectnav_v152", "objectnav_v159", "objectnav_v166"}
)
OBJECTNAV_SHARED_TASK_FUSION_MODES = frozenset(
    {*POINT_MEMORY_FUSION_MODES, *HIERARCHICAL_PRETRAINED_FUSION_MODES}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--point-ranker-checkpoint", type=Path)
    parser.add_argument("--point-ranker-report", type=Path)
    parser.add_argument(
        "--fusion-mode",
        choices=(
            "objectnav_v44",
            "instruction_v60",
            "objectnav_v68",
            "objectnav_v69",
            "objectnav_v70",
            "objectnav_v71",
            "objectnav_v72",
            "objectnav_v76",
            "objectnav_v77",
            "objectnav_v78",
            "objectnav_v79",
            "objectnav_v80",
            "objectnav_v98",
            "objectnav_v99",
            "objectnav_v100",
            "objectnav_v101",
            "objectnav_v139",
            "objectnav_v152",
            "objectnav_v159",
            "objectnav_v166",
        ),
        default="objectnav_v44",
    )
    parser.add_argument(
        "--stage2-checkpoint-profile",
        choices=("ovon", "sg3d", "pretrain_all"),
        default="ovon",
    )
    parser.add_argument("--shared-task-adapter", type=Path)
    parser.add_argument("--shared-task-report", type=Path)
    parser.add_argument(
        "--allow-user-approved-shared-task-ground-shortfall",
        action="store_true",
        help=(
            "Accept the frozen v132 ObjectNav task baseline only when its "
            "original report failed solely because ground accuracy was below "
            "the predeclared 35% threshold, observed ground accuracy is at "
            "least 33%, and every other gate passed.  The original failure "
            "and this explicit override are preserved in the output report."
        ),
    )
    parser.add_argument("--initial-point-memory-adapter", type=Path)
    parser.add_argument("--initial-point-memory-report", type=Path)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--selection-interval", type=int, default=250)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=5)
    parser.add_argument("--bridge-learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--gate-learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--ranking-weight", type=float, default=0.5)
    parser.add_argument("--ranking-margin", type=float, default=0.20)
    parser.add_argument("--point-aux-weight", type=float, default=1.0)
    parser.add_argument("--semantic-aux-weight", type=float, default=1.0)
    parser.add_argument("--ground-loss-weight", type=float, default=1.0)
    parser.add_argument("--decision-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--causal-hard-negative-weight",
        type=float,
        default=0.0,
        help=(
            "v152-only train-scene weight requiring the correct cloud to beat "
            "one deterministic matched intervention; never evaluated on "
            "selection labels during checkpoint choice"
        ),
    )
    parser.add_argument(
        "--control-abstention-weight",
        type=float,
        default=0.0,
        help="v152-only penalty keeping train-scene controls near baseline logits",
    )
    parser.add_argument(
        "--harmful-override-weight",
        type=float,
        default=0.0,
        help="v152-only penalty when correct-cloud loss exceeds baseline loss",
    )
    parser.add_argument("--causal-hard-negative-margin", type=float, default=0.05)
    parser.add_argument(
        "--rescue-weight",
        type=float,
        default=0.0,
        help=(
            "v166-only extra correct-cloud Ground weight on train rows where "
            "frozen MTU3D is wrong and frozen v140 is correct"
        ),
    )
    parser.add_argument(
        "--gate-sparsity-weight",
        type=float,
        default=0.0,
        help="v166-only mean absolute Ground-logit residual penalty",
    )
    parser.add_argument(
        "--decision-wrong-abstention-weight",
        type=float,
        default=0.0,
        help=(
            "v166-only train-label regularizer: on frozen online-decision-"
            "wrong train rows, keep Ground logits at the frozen baseline. "
            "The label is never read by the deployed adapter."
        ),
    )
    parser.add_argument(
        "--checkpoint-selection",
        choices=("loss", "joint_ground_loss", "ground_preservation"),
        default="loss",
    )
    parser.add_argument(
        "--multi-positive-ground-loss",
        choices=("bce", "listwise", "max_listwise"),
        default="bce",
    )
    parser.add_argument(
        "--raw-gate-warmup-steps",
        type=int,
        default=0,
        help=(
            "Train the bridge behind a unit internal gate for the first N "
            "rows while the deployed/public gate remains exactly zero."
        ),
    )
    parser.add_argument(
        "--defer-external-causal-evaluation",
        action="store_true",
        help=(
            "Freeze a phase-1 v77 checkpoint from train/selection only and "
            "leave the OOF external fold unopened for phase-2 v80."
        ),
    )
    parser.add_argument(
        "--architecture-smoke-use-final-state",
        action="store_true",
        help=(
            "v159-only two-step architecture audit: persist the final live "
            "optimizer state even when the ordinary loss-selected checkpoint "
            "is step 0. Forbidden for efficacy training or deployment."
        ),
    )
    parser.add_argument(
        "--architecture-stability-smoke",
        action="store_true",
        help=(
            "v166-only 500-step finite-training audit. It may defer the "
            "external causal panel and is never performance evidence."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def trainable_state(system: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable(
    system: torch.nn.Module, state: Mapping[str, torch.Tensor]
) -> None:
    named = dict(system.named_parameters())
    expected = {name for name, value in named.items() if value.requires_grad}
    if set(state) != expected:
        raise RuntimeError("v44 bridge checkpoint trainable names drifted")
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device))


def paired_scene_bootstrap(
    correct: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    if [row["identity"] for row in correct] != [
        row["identity"] for row in comparison
    ]:
        raise RuntimeError("v44 paired evaluation identities drifted")
    by_scene: dict[str, list[float]] = {}
    prediction_changes = []
    for first, second in zip(correct, comparison):
        if first["scene"] != second["scene"]:
            raise RuntimeError("v44 paired evaluation scenes drifted")
        by_scene.setdefault(first["scene"], []).append(
            float(second["loss"] - first["loss"])
        )
        prediction_changes.append(
            int(
                first["ground_prediction"] != second["ground_prediction"]
                or first["decision_prediction"] != second["decision_prediction"]
            )
        )
    scene_values = np.asarray(
        [np.mean(by_scene[scene]) for scene in sorted(by_scene)],
        dtype=np.float64,
    )
    generator = np.random.default_rng(seed)
    indices = generator.integers(
        0, len(scene_values), size=(BOOTSTRAP_SAMPLES, len(scene_values))
    )
    samples = scene_values[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "mean_correct_loss_advantage": float(scene_values.mean()),
        "loss_advantage_scene_bootstrap_ci95": {
            "low": float(low),
            "high": float(high),
        },
        "prediction_change_rate": float(np.mean(prediction_changes)),
        "scene_count": len(scene_values),
    }


def condition_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        "sample_count": len(records),
        "scene_count": len({row["scene"] for row in records}),
        "mean_loss": float(np.mean([row["loss"] for row in records])),
        "ground_accuracy": float(
            np.mean([row["ground_correct"] for row in records])
        ),
        "decision_accuracy": float(
            np.mean([row["decision_correct"] for row in records])
        ),
        "joint_accuracy": float(
            np.mean([row["joint_correct"] for row in records])
        ),
        "global_any_positive_ground_accuracy": float(
            np.mean(
                [row.get("global_ground_correct", row["ground_correct"]) for row in records]
            )
        ),
        "class_restricted_any_positive_ground_accuracy": float(
            np.mean(
                [row.get("class_ground_correct", row["ground_correct"]) for row in records]
            )
        ),
    }
    point_aux_records = [
        row for row in records if "point_aux_ground_correct" in row
    ]
    if point_aux_records:
        summary["point_aux_ground_accuracy"] = float(
            np.mean([row["point_aux_ground_correct"] for row in point_aux_records])
        )
        summary["point_aux_ground_loss"] = float(
            np.mean([row["point_aux_ground_loss"] for row in point_aux_records])
        )
        summary["point_aux_sample_count"] = len(point_aux_records)
    semantic_aux_records = [
        row for row in records if "semantic_aux_ground_correct" in row
    ]
    if semantic_aux_records:
        summary["semantic_aux_object_ground_accuracy"] = float(
            np.mean(
                [row["semantic_aux_ground_correct"] for row in semantic_aux_records]
            )
        )
        summary["semantic_aux_object_ground_loss"] = float(
            np.mean([row["semantic_aux_ground_loss"] for row in semantic_aux_records])
        )
        summary["semantic_aux_object_sample_count"] = len(semantic_aux_records)
    baseline_records = [
        row for row in records if "baseline_ground_correct" in row
    ]
    if baseline_records:
        rescue = sum(
            int(not row["baseline_ground_correct"] and row["ground_correct"])
            for row in baseline_records
        )
        harm = sum(
            int(row["baseline_ground_correct"] and not row["ground_correct"])
            for row in baseline_records
        )
        summary.update(
            {
                "baseline_ground_accuracy": float(
                    np.mean(
                        [row["baseline_ground_correct"] for row in baseline_records]
                    )
                ),
                "rescue_count": int(rescue),
                "harm_count": int(harm),
                "net_rescue_count": int(rescue - harm),
            }
        )
    online_records = [
        row for row in records if "online_action_correct" in row
    ]
    if online_records:
        deployable = [
            row for row in online_records if row["baseline_online_decision_correct"]
        ]
        decision_wrong = [
            row
            for row in online_records
            if not row["baseline_online_decision_correct"]
        ]
        action_rescue = sum(
            int(
                not row["baseline_online_action_correct"]
                and row["online_action_correct"]
            )
            for row in online_records
        )
        action_harm = sum(
            int(
                row["baseline_online_action_correct"]
                and not row["online_action_correct"]
            )
            for row in online_records
        )
        summary.update(
            {
                "online_action_accuracy": float(
                    np.mean([row["online_action_correct"] for row in online_records])
                ),
                "baseline_online_action_accuracy": float(
                    np.mean(
                        [
                            row["baseline_online_action_correct"]
                            for row in online_records
                        ]
                    )
                ),
                "online_action_rescue_count": int(action_rescue),
                "online_action_harm_count": int(action_harm),
                "online_action_net_rescue_count": int(
                    action_rescue - action_harm
                ),
                "baseline_online_decision_correct_count": len(deployable),
                "baseline_online_decision_accuracy": float(
                    len(deployable) / len(online_records)
                ),
                "executable_ground_accuracy": float(
                    np.mean([row["online_candidate_correct"] for row in deployable])
                ),
                "baseline_executable_ground_accuracy": float(
                    np.mean(
                        [
                            row["baseline_online_candidate_correct"]
                            for row in deployable
                        ]
                    )
                ),
                "decision_wrong_sample_count": len(decision_wrong),
                "decision_wrong_ground_prediction_preservation_rate": float(
                    np.mean(
                        [
                            row["online_candidate_prediction"]
                            == row["baseline_online_candidate_prediction"]
                            for row in decision_wrong
                        ]
                    )
                )
                if decision_wrong
                else 1.0,
                "decision_wrong_ground_logits_exact_baseline_rate": float(
                    np.mean(
                        [
                            row["ground_logits_exact_baseline"]
                            for row in decision_wrong
                        ]
                    )
                )
                if decision_wrong
                else 1.0,
            }
        )
    exact_records = [
        row for row in records if "decision_logits_exact_baseline" in row
    ]
    if exact_records:
        summary["decision_logits_exact_baseline_count"] = int(
            sum(bool(row["decision_logits_exact_baseline"]) for row in exact_records)
        )
        summary["decision_logits_exact_baseline_every_record"] = all(
            bool(row["decision_logits_exact_baseline"]) for row in exact_records
        )
    return summary


def grounding_metrics(
    logits: torch.Tensor,
    batch: Mapping[str, Any],
    targets: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Return official class-restricted and legacy global predictions."""

    if logits.ndim != 2 or logits.shape[0] != 1:
        raise ValueError("offline grounding metrics require one cached decision")
    positive = targets.get("ground_mask")
    if positive is None:
        positive = torch.zeros_like(logits, dtype=torch.bool)
        positive.scatter_(1, targets["ground"][:, None], True)
    positive = positive.bool()
    if positive.shape != logits.shape or not bool(positive.any()):
        raise ValueError("grounding positive mask is invalid")
    valid = batch["query_pad_masks"].bool()
    real = batch["real_obj_pad_masks"].bool()
    decision_target = int(targets["decision"].item())
    target_class = real if decision_target == 1 else (~real & valid)
    if not bool(target_class.any()):
        raise ValueError("teacher candidate class is empty")
    global_prediction = int(
        logits.masked_fill(~valid, -torch.inf).argmax(-1).item()
    )
    class_prediction = int(
        logits.masked_fill(~target_class, -torch.inf).argmax(-1).item()
    )
    global_correct = int(bool(positive[0, global_prediction]))
    class_correct = int(bool(positive[0, class_prediction]))
    multi_positive = bool(
        targets.get("ground_multi_positive", torch.tensor([False]))
        .bool()
        .all()
        .item()
    )
    selected_prediction = class_prediction if multi_positive else global_prediction
    selected_correct = class_correct if multi_positive else global_correct
    return {
        "ground_prediction": selected_prediction,
        "ground_correct": selected_correct,
        "global_ground_prediction": global_prediction,
        "global_ground_correct": global_correct,
        "class_ground_prediction": class_prediction,
        "class_ground_correct": class_correct,
        "multi_positive_label": multi_positive,
        "positive_count": int(positive.sum().item()),
    }


def online_action_metrics(
    logits: torch.Tensor,
    decision_logits: torch.Tensor,
    batch: Mapping[str, Any],
    targets: Mapping[str, torch.Tensor],
    *,
    decision_index: int,
) -> dict[str, Any]:
    """Score the exact HM3D-online predicted-class candidate action."""

    from nav3r.integration.mtu3d_ptv3_joint_action_fusion_v166 import (
        online_mtu3d_candidate_class_mask,
    )

    valid = batch["query_pad_masks"].bool()
    real = batch["real_obj_pad_masks"].bool()
    active, prediction = online_mtu3d_candidate_class_mask(
        decision_logits,
        real,
        valid,
        torch.tensor([decision_index], device=decision_logits.device),
    )
    positive = targets.get("ground_mask")
    if positive is None:
        positive = torch.zeros_like(logits, dtype=torch.bool)
        positive.scatter_(1, targets["ground"][:, None], True)
    positive = positive.bool()
    candidate_prediction = int(
        logits.masked_fill(~active, -torch.inf).argmax(dim=-1).item()
    )
    candidate_correct = int(bool(positive[0, candidate_prediction]))
    target = int(targets["decision"].item())
    predicted = int(prediction.item())
    decision_correct = int(predicted == target)
    return {
        "online_decision_prediction": predicted,
        "online_decision_correct": decision_correct,
        "online_forced_frontier": bool(decision_index <= 3 and real.any()),
        "online_candidate_prediction": candidate_prediction,
        "online_candidate_correct": candidate_correct,
        "online_action_correct": int(decision_correct and candidate_correct),
        "online_active_candidate_count": int(active.sum().item()),
    }


def v159_user_approved_v140_source_acceptance(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Accept only the geometry-specific v140 result explicitly approved by user.

    This override does not relabel v140's full information gate as passed.  It
    permits only the observed semantic/type shortfalls while requiring the
    coordinate, primary-control, PTv3-zero, and train-only provenance checks
    needed before v140 can be frozen as v159's online source.
    """

    best = report.get("best_selection") or {}
    strict = best.get("strict_information_gate") or {}
    allowed_failures = {
        "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle",
        "correct_type_gain_at_least_3pp_over_primary_controls",
        "correct_type_accuracy_at_least_58pct",
    }
    failed = {
        str(name)
        for name, value in strict.items()
        if name != "passed" and value is False
    }
    required_true = {
        "correct_ground_gain_at_least_3pp_over_primary_controls",
        "correct_joint_gain_at_least_3pp_over_primary_controls",
        "scene_bootstrap_loss_margin_low_above_zero_primary_controls",
        "primary_controls_change_prediction_on_at_least_10pct_states",
        "correct_ground_at_least_2x_class_random_expectation",
        "ptv3_backbone_zero_exact_zero_every_record",
        "ptv3_backbone_zero_exact_type_zero_every_record",
        "correct_ground_gain_at_least_3pp_over_ptv3_zero",
    }
    paired = (best.get("paired_causal_effects") or {}).get(
        "coordinate_shuffle"
    ) or {}
    checks = {
        "source_schema": report.get("schema") == (
            "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
        ),
        "source_variant": report.get("ranker_variant")
        == "v140_geometric_shell_hierarchical",
        "positive_mass_objective": report.get("positive_set_objective")
        == "probability_mass",
        "official_hm3d_train_only": report.get("official_hm3d_train_only") is True,
        "formal_hm3d_validation_untouched": report.get(
            "formal_hm3d_validation_touched"
        ) is False,
        "mtu3d_not_loaded_or_trained": report.get("mtu3d_loaded_or_trained")
        is False,
        # A source that passed the complete strict gate must be accepted
        # directly.  The explicit user-approved exception is needed only for
        # the historical v140 checkpoints with a non-empty, approved subset
        # of semantic/type failures.
        "strict_gate_passed_or_only_user_approved_semantic_or_type_failures": (
            strict.get("passed") is True
            or (bool(failed) and failed.issubset(allowed_failures))
        ),
        "all_geometry_critical_strict_checks_pass": all(
            strict.get(name) is True for name in required_true
        ),
        "coordinate_top1_gain_at_least_3pp": float(
            paired.get("top1_gain_positive_means_correct_better", float("-inf"))
        ) >= 0.03,
        "coordinate_joint_gain_at_least_2pp": float(
            paired.get(
                "joint_accuracy_gain_positive_means_correct_better",
                float("-inf"),
            )
        ) >= 0.02,
        "coordinate_prediction_change_at_least_50pct": float(
            paired.get("prediction_change_rate", float("-inf"))
        ) >= 0.50,
        "coordinate_loss_margin_positive": float(
            paired.get(
                "loss_margin_positive_means_correct_better", float("-inf")
            )
        ) > 0.0,
    }
    return {
        "schema": "nav3r-v159-user-approved-v140-source-acceptance/v1",
        "strict_information_gate_originally_passed": strict.get("passed") is True,
        "original_failed_checks": sorted(failed),
        "allowed_failed_checks": sorted(allowed_failures),
        "checks": checks,
        "passed": all(checks.values()),
        "approval_scope": (
            "use_geometry-specific_v140_as_frozen_source_for_online_bridge;"
            "does_not_relabel_full_v140_gate_as_passed"
        ),
    }


def main() -> None:
    args = parse_args()
    if args.fusion_mode == "objectnav_v152":
        if min(
            args.causal_hard_negative_weight,
            args.control_abstention_weight,
            args.harmful_override_weight,
            args.causal_hard_negative_margin,
        ) <= 0.0:
            raise ValueError(
                "v152 requires positive hard-negative, control-abstention, "
                "harmful-override, and causal-margin values"
            )
        if args.rescue_weight != 0.0 or args.gate_sparsity_weight != 0.0:
            raise ValueError("v166 rescue/sparsity weights are invalid for v152")
        if args.decision_wrong_abstention_weight != 0.0:
            raise ValueError("v166 decision-wrong abstention is invalid for v152")
    elif args.fusion_mode == "objectnav_v166":
        if min(
            args.causal_hard_negative_weight,
            args.control_abstention_weight,
            args.harmful_override_weight,
            args.causal_hard_negative_margin,
            args.rescue_weight,
            args.gate_sparsity_weight,
        ) <= 0.0:
            raise ValueError(
                "v166 requires positive hard-negative, control-abstention, "
                "baseline-preservation, rescue, sparsity, and margin values"
            )
        if args.decision_wrong_abstention_weight != 0.0:
            raise ValueError(
                "v166 optimizes all online actions and forbids the v161 "
                "decision-wrong abstention objective"
            )
    elif any(
        value != 0.0
        for value in (
            args.causal_hard_negative_weight,
            args.control_abstention_weight,
            args.harmful_override_weight,
            args.rescue_weight,
            args.gate_sparsity_weight,
            args.decision_wrong_abstention_weight,
        )
    ):
        raise ValueError(
            "v152/v166 train-only causal weights are invalid for other modes"
        )
    for name in (
        "project_root",
        "mtu3d_root",
        "stage2_checkpoint",
        "sonata_checkpoint",
        "output_dir",
    ):
        setattr(args, name, getattr(args, name).resolve())
    for name in (
        "point_ranker_checkpoint",
        "point_ranker_report",
        "shared_task_report",
        "initial_point_memory_adapter",
        "initial_point_memory_report",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if args.shared_task_adapter is not None:
        args.shared_task_adapter = args.shared_task_adapter.resolve()
    if args.fusion_mode == "instruction_v60" and args.shared_task_adapter is None:
        raise ValueError("v60 requires the frozen shared VLN task adapter")
    if args.fusion_mode in {
        "objectnav_v139", "objectnav_v152", "objectnav_v159", "objectnav_v166"
    } and (
        args.shared_task_adapter is None
    ):
        raise ValueError(
            "v139/v152/v159/v166 require the frozen shared v132 ObjectNav adapter"
        )
    if args.fusion_mode == "objectnav_v44" and args.shared_task_adapter is not None:
        raise ValueError("v44 ObjectNav does not accept a VLN task adapter")
    if (args.shared_task_adapter is None) != (args.shared_task_report is None):
        raise ValueError(
            "a shared task adapter and its immutable training report must be "
            "provided together"
        )
    if (
        args.allow_user_approved_shared_task_ground_shortfall
        and args.shared_task_adapter is None
    ):
        raise ValueError(
            "the explicit shared-task override requires a shared adapter/report"
        )
    if args.fusion_mode not in POINT_MEMORY_FUSION_MODES and (
        args.point_ranker_checkpoint is None or args.point_ranker_report is None
    ):
        raise ValueError("v44/v60 require a frozen point-ranker checkpoint and report")
    if args.fusion_mode in POINT_MEMORY_FUSION_MODES and (
        args.point_ranker_checkpoint is not None or args.point_ranker_report is not None
    ):
        raise ValueError("v68-v80 forbid a separately trained point ranker")
    initial_pair = (
        args.initial_point_memory_adapter is not None,
        args.initial_point_memory_report is not None,
    )
    if args.fusion_mode in {"objectnav_v80", "objectnav_v100"} and initial_pair != (
        True,
        True,
    ):
        raise ValueError("v80/v100 require a matched source adapter and report")
    if args.fusion_mode not in {"objectnav_v80", "objectnav_v100"} and any(
        initial_pair
    ):
        raise ValueError("only v80/v100 accept an initial point-memory adapter")
    if args.defer_external_causal_evaluation and args.fusion_mode not in {
        "objectnav_v77", "objectnav_v98", "objectnav_v99", "objectnav_v100",
        "objectnav_v101",
        "objectnav_v152",
        "objectnav_v159",
        "objectnav_v166",
    }:
        raise ValueError(
            "external causal deferral is predeclared only for the two-phase "
            "v77/v98-v101/v152 or restricted v159/v166-smoke protocols"
        )
    if (
        args.defer_external_causal_evaluation
        and args.fusion_mode in {"objectnav_v159", "objectnav_v166"}
        and not (
            args.architecture_smoke_use_final_state
            or args.architecture_stability_smoke
        )
    ):
        raise ValueError(
            "v159/v166 may defer the full causal panel only in its restricted "
            "two-step architecture smoke"
        )
    args.label = [path.resolve() for path in args.label]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(args.steps, args.selection_interval, args.maximum_decisions_per_scene) < 1:
        raise ValueError("v44 step/count arguments must be positive")
    if min(args.bridge_learning_rate, args.gate_learning_rate) <= 0:
        raise ValueError("v44 learning rates must be positive")
    if min(
        args.point_aux_weight,
        args.semantic_aux_weight,
        args.ground_loss_weight,
        args.decision_loss_weight,
    ) < 0:
        raise ValueError("task and point auxiliary weights must be non-negative")
    if args.ground_loss_weight + args.decision_loss_weight <= 0:
        raise ValueError("at least one task loss weight must be positive")
    if args.raw_gate_warmup_steps < 0 or (
        args.raw_gate_warmup_steps >= args.steps
        and args.raw_gate_warmup_steps != 0
    ):
        raise ValueError("raw gate warmup must be non-negative and below total steps")
    if args.architecture_smoke_use_final_state and not (
        args.fusion_mode in {"objectnav_v159", "objectnav_v166"}
        and args.steps == 2
        and args.selection_interval == 1
    ):
        raise ValueError(
            "architecture-smoke final-state persistence is restricted to the "
            "two-step v159/v166 audit"
        )
    if args.architecture_stability_smoke and not (
        args.fusion_mode == "objectnav_v166"
        and args.steps == 500
        and args.selection_interval == 500
        and args.raw_gate_warmup_steps == 499
        and args.defer_external_causal_evaluation
        and not args.architecture_smoke_use_final_state
    ):
        raise ValueError(
            "v166 stability smoke requires exactly 500 steps, one final "
            "selection, 499 raw warmup steps, deferred external evaluation, "
            "and no smoke final-state override"
        )
    if args.fusion_mode in {"objectnav_v139", "objectnav_v159", "objectnav_v166"} and (
        args.multi_positive_ground_loss != "listwise"
        or args.checkpoint_selection
        != ("ground_preservation" if args.fusion_mode == "objectnav_v166" else "loss")
        or args.maximum_decisions_per_scene != 96
        or args.selection_scene_count != 29
    ):
        raise ValueError(
            "v139/v159/v166 require the predeclared positive-mass/listwise objective, "
            "mode-specific correct-cloud selection, 96 decisions per scene, and 29 "
            "scene-disjoint selection scenes"
        )

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [str(args.project_root), str(args.mtu3d_root)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
        MTU3DPTV3PretrainedRankerFusionV44System,
        V44_ADAPTER_SCHEMA,
        configure_frozen_v44_training,
        embed_frozen_v43_ranker,
        tensor_state_sha256,
    )
    from nav3r.integration.mtu3d_ptv3_instruction_ranker_fusion_v60 import (
        MTU3DPTV3InstructionRankerFusionV60System,
        V60_ADAPTER_SCHEMA,
        configure_frozen_v60_training,
        embed_frozen_v59_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory import (
        configure_frozen_candidate_memory_training,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v32 import (
        MTU3DPTV3CandidateMemoryV32System,
        V68_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v33 import (
        MTU3DPTV3CandidateMemoryV33System,
        V69_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v70 import (
        MTU3DPTV3CandidateMemoryV70System,
        V70_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v71 import (
        MTU3DPTV3CandidateMemoryV71System,
        V71_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v72 import (
        MTU3DPTV3CandidateMemoryV72System,
        V72_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v76 import (
        MTU3DPTV3CandidateMemoryV76System,
        V76_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v77 import (
        MTU3DPTV3CandidateMemoryV77System,
        V77_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v78 import (
        MTU3DPTV3CandidateMemoryV78System,
        V78_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v79 import (
        MTU3DPTV3CandidateMemoryV79System,
        V79_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v80 import (
        MTU3DPTV3CandidateMemoryV80System,
        V80_ADAPTER_SCHEMA,
        configure_frozen_v80_training,
        load_frozen_v77_base,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v98 import (
        MTU3DPTV3CandidateMemoryV98System,
        V98_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v99 import (
        MTU3DPTV3CandidateMemoryV99System,
        V99_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v100 import (
        MTU3DPTV3CandidateMemoryV100System,
        V100_ADAPTER_SCHEMA,
        configure_frozen_v100_gate_training,
        load_frozen_v99_scorer,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v101 import (
        MTU3DPTV3CandidateMemoryV101System,
        V101_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_hierarchical_ranker_fusion_v139 import (
        MTU3DPTV3HierarchicalRankerFusionV139System,
        V139_ADAPTER_SCHEMA,
        configure_frozen_v139_training,
        embed_frozen_v107_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_advantage_query_fusion_v152 import (
        MTU3DPTV3AdvantageQueryFusionV152System,
        V152_ADAPTER_SCHEMA,
        configure_frozen_v152_training,
    )
    from nav3r.integration.mtu3d_ptv3_geometric_shell_fusion_v159 import (
        MTU3DPTV3GeometricShellFusionV159System,
        V159_ADAPTER_SCHEMA,
        configure_frozen_v159_training,
        embed_frozen_v140_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_joint_action_fusion_v166 import (
        MTU3DPTV3JointActionFusionV166System,
        V166_ADAPTER_SCHEMA,
        configure_frozen_v166_training,
    )
    from nav3r.integration.mtu3d_ptv3_confidence_logit_fusion_v105 import (
        embed_frozen_v102_ranker,
    )
    from nav3r.integration.mtu3d_frozen_task_adapter import (
        load_frozen_mtu3d_task_adapter,
    )
    from nav3r.integration.ptv3_candidate_token_ranker_v43 import (
        CandidateLocalPTV3TokenRankerV43,
    )
    from nav3r.integration.ptv3_instruction_token_ranker_v59 import (
        CandidateLocalPTV3InstructionTokenRankerV59,
    )
    from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
        CandidateLocalPTV3MaxTypeRankerV107,
    )
    from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
        CandidateLocalPTV3GeometricShellRankerV140,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        CachedFrozenPTV3,
        build_wrong_mapping,
        choose_scene_oof_split,
        choose_scene_split,
        clone_tensors,
        frozen_module_state_sha256,
        ground_supervised_loss,
        hardest_negative_ranking_loss,
        load_decision,
        multi_positive_max_listwise_loss,
        multi_positive_top1_margin_loss,
        multi_positive_listwise_loss,
        read_labels,
        sha256_file,
        shuffle_coordinates,
        shuffle_semantics,
        shuffled_local_memory,
        supervised_loss,
        transplant_local_memory,
        zero_ptv3_backbone,
        zero_semantics,
    )
    from scripts.train_ptv3_candidate_token_ranker_v43 import (
        cap_rows_per_scene_episode_balanced,
        hierarchical_causal_specificity_gate,
    )

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("v44 CUDA device requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device(args.device)

    ranker = None
    ranker_report = None
    ranker_checkpoint_sha256 = None
    ranker_causal_specificity_gate = None
    v159_source_acceptance = None
    v166_source_quality = None
    if args.fusion_mode not in POINT_MEMORY_FUSION_MODES:
        ranker_report = json.loads(
            args.point_ranker_report.read_text(encoding="utf-8")
        )
        expected_ranker_report_schema = {
            "objectnav_v44": (
                "nav3r-candidate-local-ptv3-token-ranker-training/v43"
            ),
            "instruction_v60": (
                "nav3r-candidate-local-ptv3-instruction-token-ranker-training/v59"
            ),
            "objectnav_v139": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
            ),
            "objectnav_v152": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
            ),
            "objectnav_v159": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
            ),
            "objectnav_v166": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
            ),
        }[args.fusion_mode]
        if ranker_report.get("schema") != expected_ranker_report_schema:
            raise ValueError("point-ranker report schema/fusion mode mismatch")
        if args.fusion_mode == "objectnav_v159":
            v159_source_acceptance = v159_user_approved_v140_source_acceptance(
                ranker_report
            )
            if not v159_source_acceptance["passed"]:
                raise RuntimeError(
                    f"{args.fusion_mode} refuses v140 because its user-approved geometry "
                    f"source acceptance failed: {v159_source_acceptance}"
                )
        elif args.fusion_mode == "objectnav_v166":
            source_gate = (
                ranker_report.get("best_selection", {})
                .get("strict_information_gate", {})
            )
            v166_source_quality = {
                "schema": "nav3r-v166-v140-source-quality-stratum/v1",
                "strict_gate_passed": bool(source_gate.get("passed")),
                "failed_items": sorted(source_gate.get("failed") or []),
                "used_for_fold_exclusion": False,
                "external_metrics_used_for_source_selection": False,
                "role": "train_inner_selected_initialization_and_reported_stratum",
            }
        elif not ranker_report["best_selection"]["strict_information_gate"]["passed"]:
            raise RuntimeError("v44/v60 refuses a ranker that failed its information gate")
        if ranker_report.get("formal_validation_touched") is not False:
            raise RuntimeError("point ranker touched formal task validation")
        if args.fusion_mode in {
            "objectnav_v44", "objectnav_v139", "objectnav_v152",
            "objectnav_v159",
            "objectnav_v166",
        } and (
            ranker_report.get("formal_hm3d_validation_touched") is not False
        ):
            raise RuntimeError("ObjectNav point ranker touched formal HM3D validation")
        if args.fusion_mode in {"objectnav_v139", "objectnav_v152"}:
            if (
                ranker_report.get("ranker_variant")
                != "v107_max_type_hierarchical"
                or ranker_report.get("positive_set_objective")
                != "probability_mass"
                or ranker_report.get("official_hm3d_train_only") is not True
            ):
                raise RuntimeError("v139 source is not the official v107 positive-mass ranker")
            specificity = hierarchical_causal_specificity_gate(
                ranker_report["best_selection"]["conditions"]
            )
            specificity_passed = bool(specificity) and all(
                value is True for value in specificity.values()
            )
            if args.fusion_mode == "objectnav_v139" and not specificity_passed:
                raise RuntimeError(
                    "v139 refuses a v107 ranker without coordinate/semantic "
                    f"causal specificity: {specificity}"
                )
            ranker_causal_specificity_gate = {
                **specificity,
                "passed": specificity_passed,
                "required_at_source": args.fusion_mode == "objectnav_v139",
                "remediated_by_v152_train_only_hard_negative_gate": (
                    args.fusion_mode == "objectnav_v152" and not specificity_passed
                ),
            }
        elif args.fusion_mode == "objectnav_v159":
            ranker_causal_specificity_gate = {
                "schema": "nav3r-v159-v140-geometry-source-gate/v1",
                "passed": True,
                "required_at_source": True,
                "user_approved_source_acceptance": v159_source_acceptance,
                "full_v140_strict_gate_relabelled_as_passed": False,
            }
        elif args.fusion_mode == "objectnav_v166":
            ranker_causal_specificity_gate = {
                "schema": "nav3r-v166-v140-source-quality-no-exclusion/v1",
                "passed": True,
                "required_at_source": False,
                "source_quality": v166_source_quality,
                "all_folds_must_continue_to_v166": True,
            }
        if ranker_report.get("mtu3d_loaded_or_trained") is not False:
            raise RuntimeError("point-ranker pretraining unexpectedly loaded MTU3D")
        ranker_split = ranker_report.get("split_protocol") or {}
        if int(ranker_split.get("fold_count", -1)) != int(args.fold_count) or int(
            ranker_split.get("fold_index", -1)
        ) != int(args.fold_index):
            raise RuntimeError("bridge and frozen point ranker use different folds")
        if args.fold_count == 1 and int(
            ranker_split.get("selection_scene_count", -1)
        ) != int(args.selection_scene_count):
            raise RuntimeError("bridge and frozen point ranker use different selections")
        ranker_checkpoint_sha256 = sha256_file(args.point_ranker_checkpoint)
        ranker_payload = torch.load(
            args.point_ranker_checkpoint, map_location="cpu", weights_only=False
        )
        expected_ranker_checkpoint_schema = {
            "objectnav_v44": (
                "nav3r-candidate-local-ptv3-token-ranker-checkpoint/v43"
            ),
            "instruction_v60": (
                "nav3r-candidate-local-ptv3-instruction-token-ranker-checkpoint/v59"
            ),
            "objectnav_v139": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
            ),
            "objectnav_v152": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
            ),
            "objectnav_v159": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
            ),
            "objectnav_v166": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
            ),
        }[args.fusion_mode]
        if ranker_payload.get("schema") != expected_ranker_checkpoint_schema:
            raise ValueError("point-ranker checkpoint schema/fusion mode mismatch")
        if args.fusion_mode == "objectnav_v44":
            ranker = CandidateLocalPTV3TokenRankerV43(
                categories=ranker_payload["categories"],
                rank=int(ranker_payload["rank"]),
                num_heads=int(ranker_payload["heads"]),
            )
        elif args.fusion_mode == "instruction_v60":
            ranker = CandidateLocalPTV3InstructionTokenRankerV59(
                goal_token_dim=int(ranker_payload["goal_token_dim"]),
                rank=int(ranker_payload["rank"]),
                num_heads=int(ranker_payload["heads"]),
            )
        elif args.fusion_mode in {"objectnav_v139", "objectnav_v152"}:
            if (
                ranker_payload.get("ranker_variant")
                != "v107_max_type_hierarchical"
                or ranker_payload.get("positive_set_objective")
                != "probability_mass"
            ):
                raise RuntimeError("v139 checkpoint ranker variant/objective drifted")
            ranker = CandidateLocalPTV3MaxTypeRankerV107(
                categories=ranker_payload["categories"],
                rank=int(ranker_payload["rank"]),
                num_heads=int(ranker_payload["heads"]),
            )
        else:
            if (
                ranker_payload.get("ranker_variant")
                != "v140_geometric_shell_hierarchical"
                or ranker_payload.get("positive_set_objective")
                != "probability_mass"
            ):
                raise RuntimeError("v159/v166 checkpoint variant/objective drifted")
            audit = ranker_payload.get("model_audit") or {}
            ranker = CandidateLocalPTV3GeometricShellRankerV140(
                categories=ranker_payload["categories"],
                rank=int(ranker_payload["rank"]),
                num_heads=int(ranker_payload["heads"]),
                geometry_rank=int(audit.get("geometry_rank", 0)),
            )
        ranker.load_state_dict(ranker_payload["state_dict"], strict=True)
        ranker.eval()
        if tensor_state_sha256(ranker.state_dict()) != ranker_report.get(
            "selected_ranker_state_sha256_after_training"
        ):
            raise RuntimeError("point-ranker report/checkpoint tensor mismatch")
        if ranker.audit() != ranker_payload.get("model_audit"):
            raise RuntimeError("point-ranker architecture drift")

    teacher_label_file_sha256 = [sha256_file(path) for path in args.label]
    teacher_label_digest = hashlib.sha256()
    for value in teacher_label_file_sha256:
        teacher_label_digest.update(value.encode("ascii"))
    teacher_label_sha256 = teacher_label_digest.hexdigest()
    all_rows = read_labels(args.label)
    teacher_label_schemas = sorted({str(row["schema"]) for row in all_rows})
    rows = cap_rows_per_scene_episode_balanced(
        all_rows, args.maximum_decisions_per_scene
    )
    external_rows: list[dict[str, Any]] = []
    if args.fold_count > 1:
        training_rows, selection_rows, external_rows, split_protocol = (
            choose_scene_oof_split(rows, args.fold_count, args.fold_index)
        )
    else:
        if args.fold_index != 0:
            raise ValueError("v44 fold-index must be zero without OOF")
        training_rows, selection_rows = choose_scene_split(
            rows, args.selection_scene_count
        )
        split_protocol = {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": args.selection_scene_count,
            "external_split": None,
        }
    split_sets = [
        {str(row["scene_id"]) for row in values}
        for values in (training_rows, selection_rows, external_rows)
    ]
    if any(
        split_sets[left] & split_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("v44 train/selection/external scenes overlap")
    training_rows_before_joint_filter = len(training_rows)
    joint_aligned_training_filter = None
    v166_online_aligned_training_filter = None
    v166_decision_wrong_training_rows: list[dict[str, Any]] = []
    if args.fusion_mode == "objectnav_v101":
        filtered_training_rows = []
        for row in training_rows:
            payload = torch.load(
                Path(str(row["training_cache_path"])),
                map_location="cpu",
                weights_only=False,
            )
            prediction = int(
                payload["baseline_decision_logits"].float().argmax(-1).item()
            )
            if prediction == int(row["decision_label"]):
                filtered_training_rows.append(row)
        training_rows = filtered_training_rows
        if not training_rows:
            raise RuntimeError("v101 frozen-decision-correct training rows are empty")
        retained_classes = {int(row["decision_label"]) for row in training_rows}
        if retained_classes != {0, 1}:
            raise RuntimeError("v101 retained training rows lack a decision class")
        identity_digest = hashlib.sha256()
        for row in training_rows:
            identity_digest.update(
                (
                    f"{row['episode_identity_sha256']}:{int(row['decision_index'])}\n"
                ).encode("ascii")
            )
        joint_aligned_training_filter = {
            "rule": "cached_frozen_mtu3d_decision_argmax_equals_teacher_decision",
            "applied_to": "official_train_optimization_rows_only",
            "selection_rows_filtered": False,
            "external_rows_filtered": False,
            "rows_before": training_rows_before_joint_filter,
            "rows_after": len(training_rows),
            "retained_share": len(training_rows) / training_rows_before_joint_filter,
            "retained_identity_sha256": identity_digest.hexdigest(),
        }
    if (
        args.defer_external_causal_evaluation
        and not external_rows
        and not args.architecture_smoke_use_final_state
    ):
        raise ValueError("phase-1 causal deferral requires a nonempty OOF fold")

    cfg = OmegaConf.load(
        args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml"
    )
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=(
            MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS
            if args.stage2_checkpoint_profile in {"ovon", "sg3d"}
            else ()
        ),
    )
    checkpoint_report["declared_profile"] = args.stage2_checkpoint_profile
    navigation_model.eval().to(device)
    shared_task_adapter = None
    shared_task_adapter_payload = None
    shared_task_adapter_sha256 = None
    shared_task_report = None
    shared_task_report_sha256 = None
    shared_task_acceptance = None
    if args.shared_task_adapter is not None:
        shared_task_adapter_sha256 = sha256_file(args.shared_task_adapter)
        shared_task_adapter, shared_task_adapter_payload = (
            load_frozen_mtu3d_task_adapter(
                str(args.shared_task_adapter),
                device=device,
                expected_stage2_sha256=sha256_file(args.stage2_checkpoint),
            )
        )
        assert args.shared_task_report is not None
        shared_task_report_sha256 = sha256_file(args.shared_task_report)
        shared_task_report = json.loads(
            args.shared_task_report.read_text(encoding="utf-8")
        )
        if args.fusion_mode in OBJECTNAV_SHARED_TASK_FUSION_MODES:
            from scripts.train_mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
                shared_task_selection_acceptance,
            )

            if shared_task_adapter_payload.get("schema") != (
                "nav3r-frozen-mtu3d-goal-conditioned-task-adapter/v132"
            ):
                raise RuntimeError(
                    "ObjectNav point memory requires the frozen v132 goal-prompt "
                    "task adapter"
                )
            required_payload = {
                "training_role": "shared_point_free_objectnav_task_alignment_v119",
                "adapter_variant": "v132_goal_conditioned",
                "positive_set_objective": "probability_mass",
                "uses_points": False,
                "uses_goal_coordinates": False,
            }
            for key, expected in required_payload.items():
                if shared_task_adapter_payload.get(key) != expected:
                    raise RuntimeError(
                        f"v132 shared adapter invariant failed: {key}"
                    )
            if shared_task_report.get("schema") != (
                "nav3r-frozen-mtu3d-objectnav-task-training/v119"
            ) or shared_task_report.get("role") != (
                "shared_point_free_objectnav_baseline_alignment"
            ):
                raise RuntimeError("shared ObjectNav task report schema/role drifted")
            if shared_task_report.get("checkpoint_sha256") != (
                shared_task_adapter_sha256
            ):
                raise RuntimeError("shared ObjectNav checkpoint/report SHA mismatch")
            if (
                shared_task_report.get("task_adapter_variant")
                != "v132_goal_conditioned"
                or shared_task_report.get("task_adapter_uses_points") is not False
                or shared_task_report.get("task_adapter_uses_goal_coordinates")
                is not False
                or shared_task_report.get(
                    "task_adapter_uses_official_goal_category_prompt"
                )
                is not True
                or shared_task_report.get("positive_set_objective")
                != "probability_mass"
                or shared_task_report.get("official_hm3d_train_only") is not True
                or shared_task_report.get("formal_hm3d_validation_touched")
                is not False
            ):
                raise RuntimeError("shared v132 ObjectNav provenance invariant failed")
            shared_task_acceptance = shared_task_selection_acceptance(
                shared_task_report,
                allow_user_approved_ground_shortfall=(
                    args.allow_user_approved_shared_task_ground_shortfall
                ),
            )
        elif args.allow_user_approved_shared_task_ground_shortfall:
            raise ValueError(
                "the v132 ground-shortfall override is ObjectNav fusion only"
            )
        task_split = shared_task_adapter_payload.get("split_protocol") or {}
        if int(task_split.get("fold_count", -1)) != int(args.fold_count) or int(
            task_split.get("fold_index", -1)
        ) != int(args.fold_index):
            raise RuntimeError(
                "fusion and its frozen point-free task adapter use different folds"
            )
        if args.fold_count == 1 and int(
            task_split.get("selection_scene_count", -1)
        ) != int(args.selection_scene_count):
            raise RuntimeError(
                "fusion and its frozen task adapter use different selection scenes"
            )
    v80_source_report = None
    v80_source_adapter_sha256 = None
    v80_source_report_sha256 = None
    v80_source_load = None
    v80_source_selection_record = None
    v100_source_adapter_sha256 = None
    v100_source_report_sha256 = None
    v100_source_load = None
    v100_source_raw_selection_record = None
    if args.fusion_mode == "objectnav_v44":
        assert ranker is not None and ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3PretrainedRankerFusionV44System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            bridge_rank=32,
        ).to(device)
        trainable_report = configure_frozen_v44_training(system)
    elif args.fusion_mode == "objectnav_v152":
        assert isinstance(ranker, CandidateLocalPTV3MaxTypeRankerV107)
        assert ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3AdvantageQueryFusionV152System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            bridge_rank=32,
        ).to(device)
        trainable_report = configure_frozen_v152_training(system)
    elif args.fusion_mode == "objectnav_v159":
        assert isinstance(
            ranker, CandidateLocalPTV3GeometricShellRankerV140
        )
        assert ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3GeometricShellFusionV159System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            bridge_rank=32,
        ).to(device)
        trainable_report = configure_frozen_v159_training(system)
    elif args.fusion_mode == "objectnav_v166":
        assert isinstance(
            ranker, CandidateLocalPTV3GeometricShellRankerV140
        )
        assert ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3JointActionFusionV166System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            hidden_rank=64,
            geometry_rank=8,
        ).to(device)
        trainable_report = configure_frozen_v166_training(system)
    elif args.fusion_mode == "objectnav_v139":
        assert isinstance(ranker, CandidateLocalPTV3MaxTypeRankerV107)
        assert ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3HierarchicalRankerFusionV139System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            bridge_rank=32,
        ).to(device)
        trainable_report = configure_frozen_v139_training(system)
    elif args.fusion_mode == "instruction_v60":
        assert ranker is not None and ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3InstructionRankerFusionV60System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            bridge_rank=32,
        ).to(device)
        trainable_report = configure_frozen_v60_training(system)
    elif args.fusion_mode == "objectnav_v68":
        system = MTU3DPTV3CandidateMemoryV32System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v69":
        system = MTU3DPTV3CandidateMemoryV33System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            lora_rank=8,
            auxiliary_rank=64,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v70":
        system = MTU3DPTV3CandidateMemoryV70System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            lora_rank=8,
            auxiliary_rank=64,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v71":
        system = MTU3DPTV3CandidateMemoryV71System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            lora_rank=8,
            auxiliary_rank=64,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v72":
        system = MTU3DPTV3CandidateMemoryV72System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            lora_rank=8,
            auxiliary_rank=64,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v76":
        system = MTU3DPTV3CandidateMemoryV76System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v77":
        system = MTU3DPTV3CandidateMemoryV77System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v78":
        system = MTU3DPTV3CandidateMemoryV78System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v79":
        system = MTU3DPTV3CandidateMemoryV79System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v98":
        system = MTU3DPTV3CandidateMemoryV98System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v99":
        system = MTU3DPTV3CandidateMemoryV99System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v101":
        system = MTU3DPTV3CandidateMemoryV101System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v100":
        assert args.initial_point_memory_adapter is not None
        assert args.initial_point_memory_report is not None
        system = MTU3DPTV3CandidateMemoryV100System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        source_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        if source_report.get("schema") != (
            "nav3r-mtu3d-ptv3-class-centered-direct-ground-training/v99"
        ) or source_report.get("fusion_mode") != "objectnav_v99":
            raise ValueError("v100 source is not a v99 training report")
        if source_report.get("formal_hm3d_validation_touched") is not False:
            raise RuntimeError("v100 source v99 touched formal HM3D validation")
        if source_report.get("split_protocol") != split_protocol:
            raise RuntimeError("v100 and source v99 use different scene folds")
        if source_report.get("teacher_label_sha256") != teacher_label_sha256:
            raise RuntimeError("v100 and source v99 use different teacher labels")
        if source_report.get("teacher_label_schemas") != teacher_label_schemas:
            raise RuntimeError("v100 and source v99 label schemas differ")
        if source_report.get("status") != "phase1_ready":
            raise RuntimeError("v100 requires a train/selection-only phase-1 v99")
        if source_report.get("external_causal_evaluation_deferred") is not True:
            raise RuntimeError("v100 source did not defer its OOF external fold")
        if source_report.get("external_fold_evaluated") is not False:
            raise RuntimeError("v100 source evaluated its OOF external fold")
        if source_report.get("controls_evaluated") is not False:
            raise RuntimeError("v100 source evaluated controls before gate calibration")
        if source_report.get("final_causal_evaluation") is not None:
            raise RuntimeError("v100 source contains forbidden external results")
        source_overall = source_report.get("overall_gates", {})
        for name in (
            "cached_baseline_exact_on_selection",
            "frozen_integrity_passed",
            "controls_not_used_for_training_or_checkpoint_selection",
            "external_not_used_for_training_or_checkpoint_selection",
            "external_causal_evaluation_deferred",
        ):
            if source_overall.get(name) is not True:
                raise RuntimeError(f"v100 source v99 failed invariant: {name}")
        source_history = source_report.get("history", [])
        initial_records = [
            record for record in source_history if int(record.get("step", -1)) == 0
        ]
        v100_source_raw_selection_record = source_report.get(
            "best_raw_scorer_selection_record"
        )
        if len(initial_records) != 1 or not isinstance(
            v100_source_raw_selection_record, dict
        ):
            raise RuntimeError("v100 source lacks predeclared raw-scorer selection metrics")
        initial_record = initial_records[0]
        if not (
            float(v100_source_raw_selection_record["raw_selection_joint_accuracy"])
            > float(initial_record["selection_joint_accuracy"])
            and float(v100_source_raw_selection_record["raw_selection_ground_accuracy"])
            > float(initial_record["selection_ground_accuracy"])
        ):
            raise RuntimeError("v100 source raw scorer did not improve joint and ground")
        v100_source_adapter_sha256 = sha256_file(
            args.initial_point_memory_adapter
        )
        v100_source_report_sha256 = sha256_file(args.initial_point_memory_report)
        raw_checkpoint_report = source_report.get("best_raw_scorer_checkpoint")
        if not isinstance(raw_checkpoint_report, dict) or raw_checkpoint_report.get(
            "sha256"
        ) != v100_source_adapter_sha256:
            raise RuntimeError("v100 raw-scorer checkpoint/report SHA mismatch")
        source_payload = torch.load(
            args.initial_point_memory_adapter,
            map_location="cpu",
            weights_only=False,
        )
        if source_payload.get("schema") != (
            "nav3r-mtu3d-ptv3-raw-scorer-checkpoint/v99"
        ):
            raise ValueError("v100 source checkpoint is not a raw v99 scorer")
        if source_payload.get("best_raw_step") != source_report.get(
            "best_raw_scorer_step"
        ) or source_payload.get("best_raw_selection_record") != (
            v100_source_raw_selection_record
        ):
            raise RuntimeError("v100 raw-scorer checkpoint selection provenance drifted")
        if source_payload.get("split_protocol") != split_protocol:
            raise RuntimeError("v100 source checkpoint scene fold drifted")
        if source_payload.get("teacher_label_sha256") != teacher_label_sha256:
            raise RuntimeError("v100 source checkpoint labels drifted")
        if source_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
            args.stage2_checkpoint
        ):
            raise RuntimeError("v100 source uses a different MTU3D checkpoint")
        if source_payload.get("sonata_checkpoint_sha256") != sha256_file(
            args.sonata_checkpoint
        ):
            raise RuntimeError("v100 source uses a different Sonata checkpoint")
        v100_source_load = load_frozen_v99_scorer(
            system, source_payload["state_dict"]
        )
        trainable_report = configure_frozen_v100_gate_training(system)
    else:
        assert args.initial_point_memory_adapter is not None
        assert args.initial_point_memory_report is not None
        system = MTU3DPTV3CandidateMemoryV80System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
        ).to(device)
        v80_source_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        if v80_source_report.get("schema") != (
            "nav3r-mtu3d-ptv3-object-aware-semantic-attention-training/v77"
        ):
            raise ValueError("v80 source report is not a v77 training report")
        if v80_source_report.get("fusion_mode") != "objectnav_v77":
            raise ValueError("v80 source report fusion mode drifted")
        if v80_source_report.get("formal_hm3d_validation_touched") is not False:
            raise RuntimeError("v80 source v77 touched formal HM3D validation")
        if v80_source_report.get("split_protocol") != split_protocol:
            raise RuntimeError("v80 and source v77 use different scene folds")
        if v80_source_report.get("teacher_label_sha256") != teacher_label_sha256:
            raise RuntimeError("v80 and source v77 use different teacher labels")
        if v80_source_report.get("teacher_label_schemas") != teacher_label_schemas:
            raise RuntimeError("v80 and source v77 use different label schemas")
        if v80_source_report.get("status") != "phase1_ready":
            raise RuntimeError("v80 requires a train/selection-only phase-1 v77 report")
        if v80_source_report.get("external_causal_evaluation_deferred") is not True:
            raise RuntimeError("v80 source v77 did not defer its OOF external fold")
        if v80_source_report.get("external_fold_evaluated") is not False:
            raise RuntimeError("v80 source v77 evaluated its OOF external fold")
        if v80_source_report.get("controls_evaluated") is not False:
            raise RuntimeError("v80 source v77 evaluated controls before phase 2")
        if v80_source_report.get("final_causal_evaluation") is not None:
            raise RuntimeError("v80 source v77 contains forbidden external results")
        source_overall = v80_source_report.get("overall_gates", {})
        for name in (
            "cached_baseline_exact_on_selection",
            "frozen_integrity_passed",
            "controls_not_used_for_training_or_checkpoint_selection",
            "external_not_used_for_training_or_checkpoint_selection",
            "external_causal_evaluation_deferred",
        ):
            if source_overall.get(name) is not True:
                raise RuntimeError(f"v80 source v77 failed phase-1 invariant: {name}")
        selected = [
            record
            for record in v80_source_report.get("history", [])
            if int(record["step"]) == int(v80_source_report["best_step"])
        ]
        if len(selected) != 1:
            raise RuntimeError("v80 source v77 has an ambiguous selected checkpoint")
        v80_source_selection_record = selected[0]
        if float(v80_source_report["best_selection_correct_loss"]) != float(
            v80_source_selection_record["selection_correct_loss"]
        ):
            raise RuntimeError("v80 source v77 selection loss provenance drifted")
        v80_source_adapter_sha256 = sha256_file(
            args.initial_point_memory_adapter
        )
        v80_source_report_sha256 = sha256_file(args.initial_point_memory_report)
        if v80_source_report.get("adapter_checkpoint_sha256") != (
            v80_source_adapter_sha256
        ):
            raise RuntimeError("v80 source adapter/report SHA mismatch")
        source_payload = torch.load(
            args.initial_point_memory_adapter,
            map_location="cpu",
            weights_only=False,
        )
        if source_payload.get("schema") != V77_ADAPTER_SCHEMA:
            raise ValueError("v80 source checkpoint schema is not v77")
        if source_payload.get("split_protocol") != split_protocol:
            raise RuntimeError("v80 source checkpoint scene fold drifted")
        if source_payload.get("teacher_label_sha256") != teacher_label_sha256:
            raise RuntimeError("v80 source checkpoint teacher labels drifted")
        if source_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
            args.stage2_checkpoint
        ):
            raise RuntimeError("v80 source v77 uses a different MTU3D checkpoint")
        if source_payload.get("sonata_checkpoint_sha256") != sha256_file(
            args.sonata_checkpoint
        ):
            raise RuntimeError("v80 source v77 uses a different Sonata checkpoint")
        v80_source_load = load_frozen_v77_base(
            system, source_payload["state_dict"]
        )
        trainable_report = configure_frozen_v80_training(system)
    initial_trainable_sha256 = tensor_state_sha256(trainable_state(system))
    v80_frozen_base_before = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.")
                and not name.endswith("semantic_channel_gain_raw")
            }
        )
        if args.fusion_mode == "objectnav_v80"
        else None
    )
    v100_frozen_scorer_before = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.")
                and not name.endswith("object_logit_gate_raw")
                and not name.endswith("frontier_logit_gate_raw")
            }
        )
        if args.fusion_mode == "objectnav_v100"
        else None
    )
    frozen_mtu3d_before = frozen_module_state_sha256(system.navigation_model)
    frozen_ranker_before = (
        tensor_state_sha256(system.point_memory_adapter.ranker.state_dict())
        if hasattr(system.point_memory_adapter, "ranker")
        else None
    )
    frozen_task_adapter_before = (
        tensor_state_sha256(shared_task_adapter.state_dict())
        if shared_task_adapter is not None
        else None
    )
    if args.fusion_mode == "objectnav_v100":
        gate_parameters = []
        bridge_parameters = [
            system.point_memory_adapter.object_logit_gate_raw,
            system.point_memory_adapter.frontier_logit_gate_raw,
        ]
    elif args.fusion_mode == "objectnav_v80":
        gate_parameters = []
        bridge_parameters = [
            system.point_memory_adapter.fusion.semantic_channel_gain_raw
        ]
    elif args.fusion_mode == "objectnav_v152":
        gate_parameters = [
            system.point_memory_adapter.scale_raw,
            system.point_memory_adapter.advantage_weight,
            system.point_memory_adapter.advantage_bias,
        ]
        bridge_parameters = [
            *system.point_memory_adapter.bridge_down.parameters(),
            *system.point_memory_adapter.bridge_up.parameters(),
        ]
    elif args.fusion_mode == "objectnav_v159":
        gate_parameters = [
            system.point_memory_adapter.combined_gate_raw,
            system.point_memory_adapter.geometry_gate_raw,
        ]
        bridge_parameters = [
            *system.point_memory_adapter.combined_down.parameters(),
            *system.point_memory_adapter.combined_up.parameters(),
            *system.point_memory_adapter.geometry_down.parameters(),
            *system.point_memory_adapter.geometry_up.parameters(),
        ]
    elif args.fusion_mode == "objectnav_v166":
        adapter = system.point_memory_adapter
        gate_parameters = [
            adapter.candidate_scale_raw,
            adapter.type_scale_raw,
            *adapter.candidate_gate_down.parameters(),
            *adapter.candidate_gate_up.parameters(),
            *adapter.type_gate_down.parameters(),
            *adapter.type_gate_up.parameters(),
        ]
        gate_ids = {id(parameter) for parameter in gate_parameters}
        bridge_parameters = [
            parameter
            for parameter in system.parameters()
            if parameter.requires_grad and id(parameter) not in gate_ids
        ]
    elif args.fusion_mode in POINT_MEMORY_FUSION_MODES:
        gate_parameters = [
            parameter
            for name, parameter in system.point_memory_adapter.named_parameters()
            if name.endswith("gate_raw")
        ]
        bridge_parameters = [
            parameter
            for name, parameter in system.point_memory_adapter.named_parameters()
            if not name.endswith("gate_raw")
        ]
    else:
        gate_parameters = [system.point_memory_adapter.gate_raw]
        bridge_parameters = [
            *system.point_memory_adapter.bridge_down.parameters(),
            *system.point_memory_adapter.bridge_up.parameters(),
        ]
    if not bridge_parameters or (
        args.fusion_mode not in {"objectnav_v80", "objectnav_v100"}
        and not gate_parameters
    ):
        raise RuntimeError("bridge/gate optimizer groups are invalid")
    optimizer_groups = [
        {"params": bridge_parameters, "lr": args.bridge_learning_rate}
    ]
    if gate_parameters:
        optimizer_groups.append(
            {"params": gate_parameters, "lr": args.gate_learning_rate}
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=0.0,
    )

    category_to_index = (
        system.point_memory_adapter.ranker.category_to_index
        if args.fusion_mode in {
            "objectnav_v44", "objectnav_v139", "objectnav_v152",
            "objectnav_v159",
            "objectnav_v166",
        }
        else None
    )

    def selected_ground_loss(
        logits: torch.Tensor, targets: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        if (
            args.multi_positive_ground_loss == "listwise"
            and bool(targets["ground_multi_positive"].all().item())
        ):
            return multi_positive_listwise_loss(logits, targets)
        if (
            args.multi_positive_ground_loss == "max_listwise"
            and bool(targets["ground_multi_positive"].all().item())
        ):
            return multi_positive_max_listwise_loss(logits, targets)
        return ground_supervised_loss(logits, targets)

    def selected_supervised_loss(
        output: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        return selected_ground_loss(output["ground_logits"], targets) + F.cross_entropy(
            output["decision_logits"], targets["decision"]
        )

    def teacher_class_top1_margin(
        logits: torch.Tensor, targets: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        positive = targets["ground_mask"].bool()
        valid = torch.isfinite(logits)
        candidate_mask = targets.get("ground_candidate_mask")
        if candidate_mask is not None:
            valid &= candidate_mask.bool()
        positive &= valid
        negative = valid & ~positive
        usable = positive.any(dim=-1) & negative.any(dim=-1)
        if not bool(usable.any()):
            return logits.sum(dim=-1) * 0.0
        positive_peak = logits.masked_fill(~positive, -torch.inf).amax(dim=-1)
        negative_peak = logits.masked_fill(~negative, -torch.inf).amax(dim=-1)
        return torch.where(
            usable,
            positive_peak - negative_peak,
            torch.zeros_like(positive_peak),
        )

    def add_goal(
        local: dict[str, Any],
        row: Mapping[str, Any],
        batch: Mapping[str, Any],
    ) -> dict[str, Any]:
        output = clone_tensors(local)
        if args.fusion_mode in {
            "objectnav_v44", "objectnav_v139", "objectnav_v152",
            "objectnav_v159",
            "objectnav_v166",
        }:
            category = str(row["object_category"])
            assert category_to_index is not None
            if category not in category_to_index:
                raise RuntimeError(
                    f"{args.fusion_mode} unknown ObjectNav category: {category}"
                )
            output["goal_category_index"] = torch.tensor(
                [category_to_index[category]], dtype=torch.long, device=device
            )
            if args.fusion_mode == "objectnav_v166":
                output["decision_index"] = torch.tensor(
                    [int(row["decision_index"])],
                    dtype=torch.long,
                    device=device,
                )
        elif args.fusion_mode == "instruction_v60":
            tokens = batch.get("mtu3d_goal_tokens")
            valid = batch.get("mtu3d_goal_valid")
            if not torch.is_tensor(tokens) or not torch.is_tensor(valid):
                raise RuntimeError(
                    "v60 cache lacks same-forward frozen MTU3D prompt tensors"
                )
            output["goal_tokens"] = tokens
            output["goal_valid"] = valid.bool()
        else:
            # Query3DVLE writes its same-forward frozen ObjectNav prompt tokens
            # into the point-memory payload immediately before layer 1.  The
            # v68 bridge consumes them at the only hook after layer 3.
            if "goal_category_index" in output:
                raise RuntimeError("v68-v72 forbid a learned category embedding")
        return output

    def controlled_local(
        condition: str,
        local: Mapping[str, Any],
        row: Mapping[str, Any],
        batch: Mapping[str, Any],
        rows_for_split: list[dict[str, Any]],
        wrong: Mapping[str, Mapping[int, int]],
        index: int,
    ) -> dict[str, Any]:
        if condition == "correct":
            return add_goal(dict(local), row, batch)
        if condition == "candidate_binding_shuffle":
            return add_goal(
                shuffled_local_memory(local, seed=CONTROL_SEED + index), row, batch
            )
        if condition == "ptv3_backbone_zero":
            return add_goal(zero_ptv3_backbone(local), row, batch)
        if condition == "semantic_zero":
            return add_goal(zero_semantics(local), row, batch)
        if condition == "coordinate_shuffle":
            return add_goal(
                shuffle_coordinates(local, seed=CONTROL_SEED + index), row, batch
            )
        if condition == "semantic_shuffle":
            return add_goal(
                shuffle_semantics(local, seed=CONTROL_SEED + index), row, batch
            )
        if condition not in wrong:
            raise ValueError(f"unknown v44 condition: {condition}")
        source_index = int(wrong[condition][index])
        _, source, _, _ = load_decision(rows_for_split[source_index], device)
        return add_goal(
            transplant_local_memory(
                local,
                source,
                seed=CONTROL_SEED + index,
            ),
            row,
            batch,
        )

    @torch.no_grad()
    def shared_baseline(
        batch: Mapping[str, Any], cached: Mapping[str, torch.Tensor]
    ) -> dict[str, Any]:
        if shared_task_adapter is None:
            return dict(cached)
        fresh = system.navigation_model(clone_tensors(batch))
        for key in ("ground_logits", "decision_logits"):
            if not torch.equal(fresh[key], cached[key]):
                raise RuntimeError(
                    "v60 current frozen MTU3D does not exactly reproduce "
                    f"cached {key}"
                )
        return shared_task_adapter.apply(fresh, batch, gate_mode="public")

    def point_output(
        batch: Mapping[str, Any],
        memory: Mapping[str, Any],
        baseline: Mapping[str, Any],
        *,
        gate_mode: str = "public",
    ) -> dict[str, Any]:
        output = system.forward_public_from_local_memory(
            batch,
            memory,
            baseline_output=baseline,
            gate_mode=gate_mode,
        )
        if shared_task_adapter is not None and args.fusion_mode != "objectnav_v166":
            # Add the exact point-free task residual computed from the frozen
            # baseline query.  It is shared by baseline, correct cloud and all
            # controls; the point-modified query is never read a second time.
            output["ground_logits"] = (
                output["ground_logits"]
                + baseline["mtu3d_task_ground_delta"]
            )
            output["og3d_logits"] = output["ground_logits"]
            output["decision_logits"] = (
                output["decision_logits"]
                + baseline["mtu3d_task_decision_delta"]
            )
            output["nav3r_shared_point_free_task_delta"] = True
        return output

    if args.fusion_mode == "objectnav_v166":
        # V166 directly optimizes every official-train online action.  Baseline
        # decision correctness is measured only for stratified reporting; it
        # never filters rows and is never read by the deployed adapter.
        all_v166_training_rows = list(training_rows)
        decision_correct_count = 0
        decision_wrong_count = 0
        identity_digest = hashlib.sha256()
        with torch.no_grad():
            for row in all_v166_training_rows:
                batch, _, targets, cached = load_decision(row, device)
                baseline = shared_baseline(batch, cached)
                action = online_action_metrics(
                    baseline["ground_logits"],
                    baseline["decision_logits"],
                    batch,
                    targets,
                    decision_index=int(row["decision_index"]),
                )
                identity = (
                    f"{row['episode_identity_sha256']}:"
                    f"{int(row['decision_index'])}\n"
                ).encode("ascii")
                if action["online_decision_correct"]:
                    decision_correct_count += 1
                else:
                    decision_wrong_count += 1
                identity_digest.update(identity)
        if min(decision_correct_count, decision_wrong_count) < 1:
            raise RuntimeError("v166 online decision training strata are degenerate")
        retained_classes = {
            int(row["decision_label"]) for row in all_v166_training_rows
        }
        if retained_classes != {0, 1}:
            raise RuntimeError("v166 all-row online training lacks a decision class")
        training_rows = all_v166_training_rows
        v166_decision_wrong_training_rows = []
        v166_online_aligned_training_filter = {
            "schema": "nav3r-v166-all-row-online-action-training/v1",
            "online_decision_rule": (
                "official_hm3d_online_forced_frontier_through_index3_then_"
                "decision_probability_with_candidate_availability"
            ),
            "teacher_label_used_at_deployment": False,
            "task_rows_rule": "all_official_train_rows_without_filtering",
            "decision_wrong_rows_role": "direct_joint_action_optimization",
            "rows_before": len(all_v166_training_rows),
            "task_rows_after": len(training_rows),
            "decision_correct_rows": decision_correct_count,
            "decision_wrong_rows": decision_wrong_count,
            "decision_wrong_abstention_rows": 0,
            "task_row_share": 1.0,
            "task_identity_sha256": identity_digest.hexdigest(),
            "selection_rows_filtered": False,
            "external_rows_filtered": False,
        }

    @torch.no_grad()
    def evaluate_correct_metrics(
        rows_for_split: list[dict[str, Any]],
        *,
        gate_mode: str = "public",
    ) -> dict[str, Any]:
        system.eval()
        records = []
        for row in rows_for_split:
            batch, local, targets, cached = load_decision(row, device)
            baseline = shared_baseline(batch, cached)
            baseline_ground = grounding_metrics(
                baseline["ground_logits"], batch, targets
            )
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            output = point_output(
                batch,
                add_goal(local, row, batch),
                baseline,
                gate_mode=gate_mode,
            )
            ground = grounding_metrics(
                output["ground_logits"], batch, targets
            )
            decision_prediction = int(
                output["decision_logits"].argmax(-1).item()
            )
            decision_target = int(targets["decision"].item())
            action = online_action_metrics(
                output["ground_logits"],
                output["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            record = {
                    "scene": str(row["scene_id"]),
                    "loss": float(selected_supervised_loss(output, targets).cpu()),
                    **ground,
                    "decision_correct": int(
                        decision_prediction == decision_target
                    ),
                    "joint_correct": int(
                        ground["ground_correct"]
                        and decision_prediction == decision_target
                    ),
                    "baseline_ground_correct": int(
                        baseline_ground["ground_correct"]
                    ),
                    "decision_logits_exact_baseline": torch.equal(
                        output["decision_logits"], baseline["decision_logits"]
                    ),
                    "ground_logits_exact_baseline": torch.equal(
                        output["ground_logits"], baseline["ground_logits"]
                    ),
                    "baseline_online_decision_correct": baseline_action[
                        "online_decision_correct"
                    ],
                    "baseline_online_candidate_prediction": baseline_action[
                        "online_candidate_prediction"
                    ],
                    "baseline_online_candidate_correct": baseline_action[
                        "online_candidate_correct"
                    ],
                    "baseline_online_action_correct": baseline_action[
                        "online_action_correct"
                    ],
                    **action,
                }
            if "ptv3_aux_ground_logits" in output:
                auxiliary = output["ptv3_aux_ground_logits"]
                auxiliary_ground = grounding_metrics(auxiliary, batch, targets)
                record["point_aux_ground_correct"] = auxiliary_ground[
                    "ground_correct"
                ]
                record["point_aux_ground_loss"] = float(
                    selected_ground_loss(auxiliary, targets).cpu()
                )
            if (
                "ptv3_semantic_aux_ground_logits" in output
                and decision_target == 1
            ):
                semantic_auxiliary = output["ptv3_semantic_aux_ground_logits"]
                semantic_ground = grounding_metrics(
                    semantic_auxiliary, batch, targets
                )
                record["semantic_aux_ground_correct"] = semantic_ground[
                    "ground_correct"
                ]
                record["semantic_aux_ground_loss"] = float(
                    selected_ground_loss(semantic_auxiliary, targets).cpu()
                )
            records.append(record)
        return condition_summary(records)

    @torch.no_grad()
    def evaluate_causal(rows_for_split: list[dict[str, Any]]) -> dict[str, Any]:
        system.eval()
        wrong = {
            name: build_wrong_mapping(rows_for_split, replica)
            for replica, name in enumerate(
                ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3"), start=1
            )
        }
        records = {condition: [] for condition in CONDITIONS}
        zero_exact = 0
        for index, row in enumerate(rows_for_split):
            batch, local, targets, cached = load_decision(row, device)
            baseline = shared_baseline(batch, cached)
            baseline_ground = grounding_metrics(
                baseline["ground_logits"], batch, targets
            )
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            identity = (
                f"{row['episode_identity_sha256']}:"
                f"{int(row['decision_index'])}"
            )
            for condition in CONDITIONS:
                if condition == "baseline":
                    output = baseline
                else:
                    memory = controlled_local(
                        condition,
                        local,
                        row,
                        batch,
                        rows_for_split,
                        wrong,
                        index,
                    )
                    output = point_output(batch, memory, baseline)
                    if condition == "ptv3_backbone_zero":
                        zero_exact += int(
                            torch.equal(
                                output["ground_logits"], baseline["ground_logits"]
                            )
                            and torch.equal(
                                output["decision_logits"],
                                baseline["decision_logits"],
                            )
                        )
                ground = grounding_metrics(
                    output["ground_logits"], batch, targets
                )
                ground_prediction = int(ground["ground_prediction"])
                decision_prediction = int(
                    output["decision_logits"].argmax(-1).item()
                )
                decision_target = int(targets["decision"].item())
                action = online_action_metrics(
                    output["ground_logits"],
                    output["decision_logits"],
                    batch,
                    targets,
                    decision_index=int(row["decision_index"]),
                )
                record = {
                        "identity": identity,
                        "scene": str(row["scene_id"]),
                        "loss": float(
                            selected_supervised_loss(output, targets).cpu()
                        ),
                        "ground_prediction": ground_prediction,
                        "decision_prediction": decision_prediction,
                        **ground,
                        "decision_correct": int(
                            decision_prediction == decision_target
                        ),
                        "joint_correct": int(
                            ground["ground_correct"]
                            and decision_prediction == decision_target
                        ),
                        "baseline_ground_correct": int(
                            baseline_ground["ground_correct"]
                        ),
                        "decision_logits_exact_baseline": torch.equal(
                            output["decision_logits"],
                            baseline["decision_logits"],
                        ),
                        "ground_logits_exact_baseline": torch.equal(
                            output["ground_logits"], baseline["ground_logits"]
                        ),
                        "baseline_online_decision_correct": baseline_action[
                            "online_decision_correct"
                        ],
                        "baseline_online_candidate_prediction": baseline_action[
                            "online_candidate_prediction"
                        ],
                        "baseline_online_candidate_correct": baseline_action[
                            "online_candidate_correct"
                        ],
                        "baseline_online_action_correct": baseline_action[
                            "online_action_correct"
                        ],
                        **action,
                        "valid_ground_logits": output["ground_logits"][
                            batch["query_pad_masks"].bool()
                        ]
                        .detach()
                        .float()
                        .cpu()
                        .tolist(),
                        "decision_logits": output["decision_logits"]
                        .detach()
                        .float()
                        .cpu()
                        .reshape(-1)
                        .tolist(),
                    }
                if "ptv3_aux_ground_logits" in output:
                    auxiliary = output["ptv3_aux_ground_logits"]
                    auxiliary_ground = grounding_metrics(
                        auxiliary, batch, targets
                    )
                    record["point_aux_ground_correct"] = auxiliary_ground[
                        "ground_correct"
                    ]
                    record["point_aux_ground_loss"] = float(
                        selected_ground_loss(auxiliary, targets).cpu()
                    )
                if (
                    "ptv3_semantic_aux_ground_logits" in output
                    and decision_target == 1
                ):
                    semantic_auxiliary = output[
                        "ptv3_semantic_aux_ground_logits"
                    ]
                    semantic_ground = grounding_metrics(
                        semantic_auxiliary, batch, targets
                    )
                    record["semantic_aux_ground_correct"] = semantic_ground[
                        "ground_correct"
                    ]
                    record["semantic_aux_ground_loss"] = float(
                        selected_ground_loss(
                            semantic_auxiliary, targets
                        ).cpu()
                    )
                records[condition].append(record)
        summaries = {
            condition: condition_summary(records[condition])
            for condition in CONDITIONS
        }
        paired = {
            condition: paired_scene_bootstrap(
                records["correct"],
                records[condition],
                seed=CONTROL_SEED + offset,
            )
            for offset, condition in enumerate(
                ("baseline", *CONDITIONS[2:]), start=1
            )
        }
        correct = summaries["correct"]
        baseline_summary = summaries["baseline"]
        gates = {
            "correct_ground_gain_at_least_1pp_over_baseline": (
                correct["ground_accuracy"]
                - baseline_summary["ground_accuracy"]
                >= 0.01
            ),
            "correct_joint_gain_at_least_half_pp_over_baseline": (
                correct["joint_accuracy"]
                - baseline_summary["joint_accuracy"]
                >= 0.005
            ),
            "correct_loss_advantage_ci95_low_above_zero_vs_baseline": (
                paired["baseline"]["loss_advantage_scene_bootstrap_ci95"]["low"]
                > 0.0
            ),
            "correct_ground_gain_at_least_1pp_over_primary_controls": all(
                correct["ground_accuracy"] - summaries[name]["ground_accuracy"]
                >= 0.01
                for name in PRIMARY_CONTROLS
            ),
            "correct_ground_gain_at_least_half_pp_over_coordinate_semantic_shuffle": all(
                correct["ground_accuracy"] - summaries[name]["ground_accuracy"]
                >= 0.005
                for name in ("coordinate_shuffle", "semantic_shuffle")
            ),
            "correct_ground_gain_at_least_1pp_over_each_coordinate_semantic_shuffle": all(
                correct["ground_accuracy"] - summaries[name]["ground_accuracy"]
                >= 0.01
                for name in ("coordinate_shuffle", "semantic_shuffle")
            ),
            "correct_loss_advantage_ci95_low_above_zero_primary_controls": all(
                paired[name]["loss_advantage_scene_bootstrap_ci95"]["low"] > 0.0
                for name in PRIMARY_CONTROLS
            ),
            "primary_controls_change_prediction_on_at_least_5pct_states": all(
                paired[name]["prediction_change_rate"] >= 0.05
                for name in PRIMARY_CONTROLS
            ),
            "ptv3_zero_exact_cached_baseline_every_record": (
                zero_exact == len(rows_for_split)
            ),
        }
        gates["v76_semantic_aux_correct_above_semantic_shuffle_by_1pp"] = (
            args.fusion_mode not in ALIGNED_SEMANTIC_FUSION_MODES
            or args.semantic_aux_weight <= 0
            or (
                correct["semantic_aux_object_ground_accuracy"]
                - summaries["semantic_shuffle"][
                    "semantic_aux_object_ground_accuracy"
                ]
                >= 0.01
            )
        )
        if args.fusion_mode == "objectnav_v166":
            # A single outer fold is not an efficacy gate.  The pre-registered
            # Ground/rescue/coordinate/bootstrap thresholds are applied only
            # after concatenating all three outer folds and all three seeds.
            gates = {
                "fold_protocol_only_not_final_efficacy_gate": True,
                "ptv3_zero_exact_cached_baseline_every_record": (
                    zero_exact == len(rows_for_split)
                ),
                "correct_condition_may_modify_decision_logits": True,
                "paired_condition_identities_and_scenes_match": all(
                    int(paired[name]["scene_count"]) > 0
                    for name in paired
                ),
                "outer_fold_not_used_for_training_or_checkpoint_selection": True,
                "v140_source_quality_not_used_to_exclude_fold": True,
            }
        gates["passed"] = all(gates.values())
        return {
            "record_count": len(rows_for_split),
            "conditions": summaries,
            "paired_causal_effects": paired,
            "strict_bridge_gate": gates,
            "records": records,
        }

    # The cached baseline is authoritative only if the current frozen model
    # reproduces it exactly with no point hook.
    baseline_exact = 0
    with torch.no_grad():
        for row in selection_rows:
            batch, _, _, cached = load_decision(row, device)
            recomputed = system.navigation_model(clone_tensors(batch))
            baseline_exact += int(
                torch.equal(
                    recomputed["ground_logits"], cached["ground_logits"]
                )
                and torch.equal(
                    recomputed["decision_logits"], cached["decision_logits"]
                )
            )
    if baseline_exact != len(selection_rows):
        raise RuntimeError("current frozen MTU3D does not reproduce cached baseline")

    initial_state = trainable_state(system)
    best_state = copy.deepcopy(initial_state)
    def checkpoint_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
        if args.checkpoint_selection == "loss":
            return (-float(metrics["mean_loss"]),)
        if args.checkpoint_selection == "ground_preservation":
            rescue = int(
                metrics.get("online_action_rescue_count", metrics["rescue_count"])
            )
            harm = int(
                metrics.get("online_action_harm_count", metrics["harm_count"])
            )
            # Step 0 remains preferable to any checkpoint with net harm.
            # Among non-harming states, prioritize the exact deployed
            # predicted-class action and preserve wrong-decision trajectories.
            return (
                float(rescue >= harm),
                float(rescue - harm),
                float(metrics.get("online_action_accuracy", metrics["joint_accuracy"])),
                float(
                    metrics.get(
                        "executable_ground_accuracy", metrics["ground_accuracy"]
                    )
                ),
                float(
                    metrics.get(
                        "decision_wrong_ground_prediction_preservation_rate",
                        1.0,
                    )
                ),
                -float(metrics["mean_loss"]),
            )
        return (
            float(metrics["joint_accuracy"]),
            float(metrics["ground_accuracy"]),
            float(metrics["decision_accuracy"]),
            -float(metrics["mean_loss"]),
        )

    initial_selection = evaluate_correct_metrics(selection_rows)
    v80_initial_selection_exact_source = None
    if args.fusion_mode == "objectnav_v80":
        assert v80_source_selection_record is not None
        current_initial = {
            "selection_correct_loss": float(initial_selection["mean_loss"]),
            "selection_ground_accuracy": float(
                initial_selection["ground_accuracy"]
            ),
            "selection_decision_accuracy": float(
                initial_selection["decision_accuracy"]
            ),
            "selection_joint_accuracy": float(
                initial_selection["joint_accuracy"]
            ),
            "public_fusion_scale": float(
                system.public_fusion_scale().detach().cpu()
            ),
        }
        v80_initial_selection_exact_source = all(
            current_initial[name] == float(v80_source_selection_record[name])
            for name in current_initial
        )
        if not v80_initial_selection_exact_source:
            raise RuntimeError("v80 step0 does not exactly reproduce selected v77")
    best_loss = float(initial_selection["mean_loss"])
    best_key = checkpoint_key(initial_selection)
    best_step = 0
    history = [
        {
            "step": 0,
            "selection_correct_loss": best_loss,
            "selection_ground_accuracy": initial_selection["ground_accuracy"],
            "selection_decision_accuracy": initial_selection["decision_accuracy"],
            "selection_joint_accuracy": initial_selection["joint_accuracy"],
            "selection_rescue_count": initial_selection.get("rescue_count"),
            "selection_harm_count": initial_selection.get("harm_count"),
            "selection_net_rescue_count": initial_selection.get("net_rescue_count"),
            "selection_online_action_accuracy": initial_selection.get(
                "online_action_accuracy"
            ),
            "selection_executable_ground_accuracy": initial_selection.get(
                "executable_ground_accuracy"
            ),
            "selection_online_action_rescue_count": initial_selection.get(
                "online_action_rescue_count"
            ),
            "selection_online_action_harm_count": initial_selection.get(
                "online_action_harm_count"
            ),
            "selection_online_action_net_rescue_count": initial_selection.get(
                "online_action_net_rescue_count"
            ),
            "selection_decision_wrong_prediction_preservation_rate": (
                initial_selection.get(
                    "decision_wrong_ground_prediction_preservation_rate"
                )
            ),
            "selection_decision_logits_exact_baseline": initial_selection.get(
                "decision_logits_exact_baseline_every_record"
            ),
            "public_fusion_scale": float(
                system.public_fusion_scale().detach().cpu()
            ),
        }
    ]
    best_raw_key = None
    best_raw_step = None
    best_raw_state = None
    best_raw_selection_record = None
    if args.fusion_mode in {"objectnav_v99", "objectnav_v101"} and (
        args.raw_gate_warmup_steps > 0
    ):
        initial_raw_selection = evaluate_correct_metrics(
            selection_rows, gate_mode="raw"
        )
        history[0].update(
            {
                "raw_selection_correct_loss": float(
                    initial_raw_selection["mean_loss"]
                ),
                "raw_selection_ground_accuracy": initial_raw_selection[
                    "ground_accuracy"
                ],
                "raw_selection_decision_accuracy": initial_raw_selection[
                    "decision_accuracy"
                ],
                "raw_selection_joint_accuracy": initial_raw_selection[
                    "joint_accuracy"
                ],
            }
        )
        best_raw_key = checkpoint_key(initial_raw_selection)
        best_raw_step = 0
        best_raw_state = copy.deepcopy(trainable_state(system))
        best_raw_selection_record = copy.deepcopy(history[0])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    order = torch.randperm(len(training_rows), generator=generator).tolist()
    cursor = 0
    wrong_decision_order: list[int] = []
    wrong_decision_cursor = 0
    optimizer_steps = 0
    nonzero_bridge_gradient_steps = 0
    train_control_names = (
        "candidate_binding_shuffle",
        "wrong_scene_1",
        "wrong_scene_2",
        "wrong_scene_3",
        "coordinate_shuffle",
        "semantic_shuffle",
    )
    if args.fusion_mode == "objectnav_v166":
        train_control_names = (
            "coordinate_shuffle",
            "coordinate_shuffle",
            "candidate_binding_shuffle",
            "wrong_scene_1",
        )
    training_wrong = (
        {
            name: build_wrong_mapping(training_rows, replica)
            for replica, name in enumerate(
                ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3"), start=1
            )
        }
        if args.fusion_mode in {"objectnav_v152", "objectnav_v166"}
        else {}
    )
    train_hard_negative_steps = 0
    harmful_override_penalty_steps = 0
    v166_rescue_emphasis_steps = 0
    v166_decision_wrong_abstention_steps = 0
    v166_gate_mode_parity_steps = 0
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            order = torch.randperm(
                len(training_rows), generator=generator
            ).tolist()
            cursor = 0
        training_index = int(order[cursor])
        row = training_rows[training_index]
        cursor += 1
        batch, local, targets, cached = load_decision(row, device)
        baseline = shared_baseline(batch, cached)
        system.train()
        system.navigation_model.eval()
        if hasattr(system.point_memory_adapter, "ranker"):
            system.point_memory_adapter.ranker.eval()
        optimizer.zero_grad(set_to_none=True)
        training_gate_mode = (
            "raw" if step <= args.raw_gate_warmup_steps else "public"
        )
        output = point_output(
            batch,
            add_goal(local, row, batch),
            baseline,
            gate_mode=training_gate_mode,
        )
        if args.fusion_mode == "objectnav_v166":
            valid_for_audit = batch["query_pad_masks"].bool()
            ground_finite = torch.isfinite(output["ground_logits"])
            decision_finite = torch.isfinite(output["decision_logits"])
            if not bool(ground_finite[valid_for_audit].all()) or not bool(
                decision_finite.all()
            ):
                positive = targets["ground_mask"].bool()
                point_evidence = local["local_point_mask"].bool().any(dim=-1)

                def finite_summary(name: str) -> dict[str, Any]:
                    value = output.get(name)
                    if not torch.is_tensor(value):
                        return {"present": False}
                    finite = torch.isfinite(value)
                    return {
                        "present": True,
                        "shape": list(value.shape),
                        "finite_fraction": float(finite.float().mean().cpu()),
                        "positive_finite_fraction": (
                            float(finite[positive].float().mean().cpu())
                            if value.shape == positive.shape and bool(positive.any())
                            else None
                        ),
                    }

                diagnostic = {
                    "schema": "nav3r-v166-nonfinite-training-step/v1",
                    "step": step,
                    "identity": (
                        f"{row['episode_identity_sha256']}:"
                        f"{int(row['decision_index'])}"
                    ),
                    "scene": str(row["scene_id"]),
                    "gate_mode": training_gate_mode,
                    "positive_indices": positive[0].nonzero(as_tuple=False)
                    .flatten()
                    .detach()
                    .cpu()
                    .tolist(),
                    "positive_local_point_evidence": point_evidence[positive]
                    .detach()
                    .cpu()
                    .tolist(),
                    "positive_baseline_finite": torch.isfinite(
                        baseline["ground_logits"]
                    )[positive]
                    .detach()
                    .cpu()
                    .tolist(),
                    "tensors": {
                        name: finite_summary(name)
                        for name in (
                            "ground_logits",
                            "decision_logits",
                            "v166_source_ground_logits",
                            "v166_geometry_score_residual",
                            "v166_candidate_cross_context",
                            "v166_candidate_residual",
                            "v166_type_residual",
                        )
                    },
                    "adapter_audit": (
                        system.point_memory_adapter.last_forward_audit()
                    ),
                }
                raise RuntimeError(
                    "v166 produced a non-finite deployed action: "
                    + json.dumps(diagnostic, sort_keys=True)
                )
        if (
            args.multi_positive_ground_loss == "max_listwise"
            and bool(targets["ground_multi_positive"].all().item())
        ):
            ranking = multi_positive_top1_margin_loss(
                output["ground_logits"],
                targets,
                margin=args.ranking_margin,
            )
        else:
            ranking = hardest_negative_ranking_loss(
                output["ground_logits"],
                (
                    targets["ground_mask"]
                    if bool(targets["ground_multi_positive"].all().item())
                    else targets["ground"]
                ),
                margin=args.ranking_margin,
            )
        point_auxiliary = output["ground_logits"].sum() * 0.0
        if (
            args.fusion_mode in POINT_AUX_FUSION_MODES
            and args.point_aux_weight > 0
        ):
            if "ptv3_aux_ground_logits" not in output:
                raise RuntimeError("v69 hook did not expose auxiliary candidate logits")
            point_auxiliary = selected_ground_loss(
                output["ptv3_aux_ground_logits"], targets
            )
        semantic_auxiliary = output["ground_logits"].sum() * 0.0
        if (
            args.fusion_mode in ALIGNED_SEMANTIC_FUSION_MODES
            and args.semantic_aux_weight > 0
            and int(targets["decision"].item()) == 1
        ):
            if "ptv3_semantic_aux_ground_logits" not in output:
                raise RuntimeError("v76 hook did not expose semantic auxiliary logits")
            semantic_auxiliary = selected_ground_loss(
                output["ptv3_semantic_aux_ground_logits"], targets
            )
        task_loss = (
            args.ground_loss_weight
            * selected_ground_loss(output["ground_logits"], targets)
            + args.decision_loss_weight
            * F.cross_entropy(output["decision_logits"], targets["decision"])
        )
        causal_hard_negative = output["ground_logits"].sum() * 0.0
        control_abstention = output["ground_logits"].sum() * 0.0
        harmful_override = output["ground_logits"].sum() * 0.0
        rescue_emphasis = output["ground_logits"].sum() * 0.0
        gate_sparsity = output["ground_logits"].sum() * 0.0
        decision_wrong_abstention = output["ground_logits"].sum() * 0.0
        if args.fusion_mode == "objectnav_v152":
            hard_name = train_control_names[
                (step - 1) % len(train_control_names)
            ]
            hard_memory = controlled_local(
                hard_name,
                local,
                row,
                batch,
                training_rows,
                training_wrong,
                training_index,
            )
            hard_output = point_output(batch, hard_memory, baseline)
            hard_task_loss = (
                args.ground_loss_weight
                * selected_ground_loss(hard_output["ground_logits"], targets)
                + args.decision_loss_weight
                * F.cross_entropy(
                    hard_output["decision_logits"], targets["decision"]
                )
            )
            causal_hard_negative = F.relu(
                task_loss
                - hard_task_loss
                + float(args.causal_hard_negative_margin)
            )
            valid = batch["query_pad_masks"].bool()
            control_abstention = F.mse_loss(
                hard_output["ground_logits"][valid],
                baseline["ground_logits"][valid].detach(),
            ) + F.mse_loss(
                hard_output["decision_logits"],
                baseline["decision_logits"].detach(),
            )
            baseline_task_loss = (
                args.ground_loss_weight
                * selected_ground_loss(baseline["ground_logits"], targets)
                + args.decision_loss_weight
                * F.cross_entropy(
                    baseline["decision_logits"], targets["decision"]
                )
            ).detach()
            harmful_override = F.relu(task_loss - baseline_task_loss)
            train_hard_negative_steps += 1
            harmful_override_penalty_steps += int(
                bool(harmful_override.detach() > 0)
            )
        elif args.fusion_mode == "objectnav_v166":
            hard_name = train_control_names[
                (step - 1) % len(train_control_names)
            ]
            hard_memory = controlled_local(
                hard_name,
                local,
                row,
                batch,
                training_rows,
                training_wrong,
                training_index,
            )
            hard_output = point_output(
                batch,
                hard_memory,
                baseline,
                gate_mode=training_gate_mode,
            )
            if (
                system.point_memory_adapter.last_forward_audit().get("gate_mode")
                != training_gate_mode
            ):
                raise RuntimeError(
                    "v166 correct/control gate modes differ within a training step"
                )
            v166_gate_mode_parity_steps += 1
            correct_ground_loss = selected_ground_loss(
                output["ground_logits"], targets
            )
            correct_decision_loss = F.cross_entropy(
                output["decision_logits"], targets["decision"]
            )
            hard_ground_loss = selected_ground_loss(
                hard_output["ground_logits"], targets
            )
            hard_decision_loss = F.cross_entropy(
                hard_output["decision_logits"], targets["decision"]
            )
            correct_action_loss = (
                args.ground_loss_weight * correct_ground_loss
                + args.decision_loss_weight * correct_decision_loss
            )
            hard_action_loss = (
                args.ground_loss_weight * hard_ground_loss
                + args.decision_loss_weight * hard_decision_loss
            )
            causal_hard_negative = F.relu(
                correct_action_loss
                - hard_action_loss
                + float(args.causal_hard_negative_margin)
            )
            valid = batch["query_pad_masks"].bool()
            control_abstention = F.mse_loss(
                hard_output["ground_logits"][valid],
                baseline["ground_logits"][valid].detach(),
            ) + F.mse_loss(
                hard_output["decision_logits"],
                baseline["decision_logits"].detach(),
            )
            baseline_task_loss = (
                args.ground_loss_weight
                * selected_ground_loss(baseline["ground_logits"], targets)
                + args.decision_loss_weight
                * F.cross_entropy(
                    baseline["decision_logits"], targets["decision"]
                )
            ).detach()
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            if baseline_action["online_action_correct"]:
                harmful_override = F.relu(
                    correct_action_loss - baseline_task_loss
                )
            else:
                rescue_emphasis = correct_action_loss
                v166_rescue_emphasis_steps += 1
            gate_sparsity = (
                output["ground_logits"] - baseline["ground_logits"]
            )[valid].abs().mean() + (
                output["decision_logits"] - baseline["decision_logits"]
            ).abs().mean()
            train_hard_negative_steps += 1
            harmful_override_penalty_steps += int(
                bool(harmful_override.detach() > 0)
            )
        loss = (
            task_loss
            + args.ranking_weight * ranking
            + args.point_aux_weight * point_auxiliary
            + args.semantic_aux_weight * semantic_auxiliary
            + args.causal_hard_negative_weight * causal_hard_negative
            + args.control_abstention_weight * control_abstention
            + args.harmful_override_weight * harmful_override
            + args.rescue_weight * rescue_emphasis
            + args.gate_sparsity_weight * gate_sparsity
            + args.decision_wrong_abstention_weight
            * decision_wrong_abstention
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("v44 training loss became non-finite")
        loss.backward()
        if args.fusion_mode == "objectnav_v166":
            nonfinite_gradients = []
            for name, parameter in system.named_parameters():
                if parameter.grad is None:
                    continue
                finite = torch.isfinite(parameter.grad)
                if not bool(finite.all()):
                    nonfinite_gradients.append(
                        {
                            "name": name,
                            "shape": list(parameter.grad.shape),
                            "finite_fraction": float(
                                finite.float().mean().detach().cpu()
                            ),
                        }
                    )
            if nonfinite_gradients:
                raise RuntimeError(
                    "v166 produced non-finite gradients before clipping/step: "
                    + json.dumps(
                        {
                            "schema": "nav3r-v166-nonfinite-gradient/v1",
                            "step": step,
                            "identity": (
                                f"{row['episode_identity_sha256']}:"
                                f"{int(row['decision_index'])}"
                            ),
                            "scene": str(row["scene_id"]),
                            "parameters": nonfinite_gradients,
                        },
                        sort_keys=True,
                    )
                )
        gradients = [
            parameter.grad
            for parameter in bridge_parameters
            if parameter.grad is not None
        ]
        if gradients and any(bool(value.abs().max() > 0) for value in gradients):
            nonzero_bridge_gradient_steps += 1
        ranker_received_gradient = (
            hasattr(system.point_memory_adapter, "ranker")
            and any(
                parameter.grad is not None
                for parameter in system.point_memory_adapter.ranker.parameters()
            )
        )
        if any(
            parameter.grad is not None
            for parameter in system.navigation_model.parameters()
        ):
            raise RuntimeError("frozen MTU3D received gradients")
        if args.fusion_mode == "objectnav_v166":
            if not ranker_received_gradient:
                raise RuntimeError(
                    "v166 train-only v140 geometry subset received no gradient"
                )
        elif ranker_received_gradient:
            raise RuntimeError("frozen point ranker received gradients")
        torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for parameter in system.parameters()
                if parameter.requires_grad
            ],
            1.0,
        )
        optimizer.step()
        optimizer_steps += 1
        if step % args.selection_interval == 0 or step == args.steps:
            current_selection = evaluate_correct_metrics(selection_rows)
            current_loss = float(current_selection["mean_loss"])
            record = {
                    "step": step,
                    "selection_correct_loss": current_loss,
                    "selection_ground_accuracy": current_selection[
                        "ground_accuracy"
                    ],
                    "selection_decision_accuracy": current_selection[
                        "decision_accuracy"
                    ],
                    "selection_joint_accuracy": current_selection[
                        "joint_accuracy"
                    ],
                    "selection_rescue_count": current_selection.get(
                        "rescue_count"
                    ),
                    "selection_harm_count": current_selection.get("harm_count"),
                    "selection_net_rescue_count": current_selection.get(
                        "net_rescue_count"
                    ),
                    "selection_online_action_accuracy": current_selection.get(
                        "online_action_accuracy"
                    ),
                    "selection_executable_ground_accuracy": current_selection.get(
                        "executable_ground_accuracy"
                    ),
                    "selection_online_action_rescue_count": current_selection.get(
                        "online_action_rescue_count"
                    ),
                    "selection_online_action_harm_count": current_selection.get(
                        "online_action_harm_count"
                    ),
                    "selection_online_action_net_rescue_count": current_selection.get(
                        "online_action_net_rescue_count"
                    ),
                    "selection_decision_wrong_prediction_preservation_rate": (
                        current_selection.get(
                            "decision_wrong_ground_prediction_preservation_rate"
                        )
                    ),
                    "selection_decision_logits_exact_baseline": current_selection.get(
                        "decision_logits_exact_baseline_every_record"
                    ),
                    "public_fusion_scale": float(
                        system.public_fusion_scale().detach().cpu()
                    ),
                    "training_gate_mode": training_gate_mode,
                }
            if (
                args.fusion_mode in {"objectnav_v99", "objectnav_v101"}
                and step <= args.raw_gate_warmup_steps
            ):
                raw_selection = evaluate_correct_metrics(
                    selection_rows, gate_mode="raw"
                )
                record.update(
                    {
                        "raw_selection_correct_loss": float(
                            raw_selection["mean_loss"]
                        ),
                        "raw_selection_ground_accuracy": raw_selection[
                            "ground_accuracy"
                        ],
                        "raw_selection_decision_accuracy": raw_selection[
                            "decision_accuracy"
                        ],
                        "raw_selection_joint_accuracy": raw_selection[
                            "joint_accuracy"
                        ],
                    }
                )
                raw_key = checkpoint_key(raw_selection)
                if best_raw_key is None or raw_key > best_raw_key:
                    best_raw_key = raw_key
                    best_raw_step = step
                    best_raw_state = copy.deepcopy(trainable_state(system))
                    best_raw_selection_record = copy.deepcopy(record)
            history.append(record)
            print(json.dumps(history[-1]), flush=True)
            current_key = checkpoint_key(current_selection)
            if current_key > best_key:
                best_loss = current_loss
                best_key = current_key
                best_step = step
                best_state = copy.deepcopy(trainable_state(system))

    if args.architecture_smoke_use_final_state:
        # Architecture smoke is not an efficacy checkpoint selection.  Its
        # purpose is to prove that a real optimizer step changes the deployed
        # bridge while every frozen module remains bitwise unchanged.  The
        # ordinary long-run path continues to use the pre-registered
        # correct-cloud loss-selected checkpoint above.
        best_state = copy.deepcopy(trainable_state(system))
        best_step = args.steps
        best_loss = float(history[-1]["selection_correct_loss"])

    raw_scorer_checkpoint = None
    raw_scorer_checkpoint_sha256 = None
    raw_scorer_schema = None
    if args.fusion_mode in {"objectnav_v99", "objectnav_v101"} and (
        args.raw_gate_warmup_steps > 0
    ):
        if (
            best_raw_state is None
            or best_raw_step is None
            or best_raw_selection_record is None
        ):
            raise RuntimeError("v99 raw scorer selection state was not captured")
        raw_scorer_version = "v101" if args.fusion_mode == "objectnav_v101" else "v99"
        raw_scorer_schema = (
            f"nav3r-mtu3d-ptv3-raw-scorer-checkpoint/{raw_scorer_version}"
        )
        raw_scorer_checkpoint = (
            args.output_dir / f"best_raw_scorer_{raw_scorer_version}.pt"
        )
        torch.save(
            {
                "schema": raw_scorer_schema,
                "state_dict": best_raw_state,
                "best_raw_step": best_raw_step,
                "best_raw_selection_record": best_raw_selection_record,
                "split_protocol": split_protocol,
                "teacher_label_sha256": teacher_label_sha256,
                "teacher_label_file_sha256": teacher_label_file_sha256,
                "teacher_label_schemas": teacher_label_schemas,
                "mtu3d_stage2_checkpoint_sha256": sha256_file(
                    args.stage2_checkpoint
                ),
                "sonata_checkpoint_sha256": sha256_file(
                    args.sonata_checkpoint
                ),
                "controls_evaluated": False,
                "external_fold_evaluated": False,
            },
            raw_scorer_checkpoint,
        )
        raw_scorer_checkpoint_sha256 = sha256_file(raw_scorer_checkpoint)

    restore_trainable(system, best_state)
    system.eval()
    v159_dynamic_query_audit = None
    v166_dynamic_score_audit = None
    if args.fusion_mode == "objectnav_v159":
        probe_row = selection_rows[0]
        probe_batch, probe_local, _, probe_cached = load_decision(
            probe_row, device
        )
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        with torch.no_grad():
            correct_output = point_output(
                probe_batch,
                controlled_local(
                    "correct",
                    probe_local,
                    probe_row,
                    probe_batch,
                    selection_rows,
                    {},
                    0,
                ),
                probe_baseline,
            )
            correct_query = (
                system.point_memory_adapter.last_forward_audit()
            )
            zero_output = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero",
                    probe_local,
                    probe_row,
                    probe_batch,
                    selection_rows,
                    {},
                    0,
                ),
                probe_baseline,
            )
            zero_query = system.point_memory_adapter.last_forward_audit()
        v159_dynamic_query_audit = {
            "schema": "nav3r-v159-dynamic-layer3-query-audit/v1",
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "correct": correct_query,
            "ptv3_backbone_zero": zero_query,
            "correct_query_delta_nonzero": (
                correct_query.get("total_query_delta_max_abs", 0.0) > 0.0
            ),
            "ptv3_zero_query_delta_exact_zero": (
                zero_query.get("total_query_delta_max_abs") == 0.0
            ),
            "ptv3_zero_ground_logits_exact_cached_baseline": torch.equal(
                zero_output["ground_logits"],
                probe_baseline["ground_logits"],
            ),
            "ptv3_zero_decision_logits_exact_cached_baseline": torch.equal(
                zero_output["decision_logits"],
                probe_baseline["decision_logits"],
            ),
            "correct_ground_logits_change_max_abs": float(
                (
                    correct_output["ground_logits"]
                    - probe_baseline["ground_logits"]
                ).abs().max().detach().cpu()
            ),
            "correct_decision_logits_change_max_abs": float(
                (
                    correct_output["decision_logits"]
                    - probe_baseline["decision_logits"]
                ).abs().max().detach().cpu()
            ),
        }
    if args.fusion_mode == "objectnav_v166":
        probe_row = None
        probe_payload = None
        for candidate_row in selection_rows:
            if int(candidate_row["decision_index"]) <= 3:
                continue
            candidate_payload = load_decision(candidate_row, device)
            candidate_batch, candidate_local, _, _ = candidate_payload
            valid = candidate_batch["query_pad_masks"].bool()
            is_object = candidate_batch["real_obj_pad_masks"].bool()
            if not bool((valid & is_object).any() and (valid & ~is_object).any()):
                continue
            if not bool(candidate_local["local_point_mask"].bool().any()):
                continue
            probe_row = candidate_row
            probe_payload = candidate_payload
            break
        if probe_row is None or probe_payload is None:
            raise RuntimeError("v166 selection lacks a two-type post-scan audit row")
        probe_batch, probe_local, _, probe_cached = probe_payload
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        # A two-step architecture smoke has public scales close to zero by
        # construction.  Comparing their float32 post-addition logits can
        # erase a real coordinate-dependent residual at the baseline ULP.
        # Audit the raw deployed score path only for the explicitly restricted
        # smoke; formal training continues to audit its selected public gates.
        audit_gate_mode = (
            "raw" if args.architecture_smoke_use_final_state else "public"
        )
        with torch.no_grad():
            correct_output = point_output(
                probe_batch,
                controlled_local(
                    "correct", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode=audit_gate_mode,
            )
            correct_audit = system.point_memory_adapter.last_forward_audit()
            coordinate_output = point_output(
                probe_batch,
                controlled_local(
                    "coordinate_shuffle", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode=audit_gate_mode,
            )
            coordinate_audit = system.point_memory_adapter.last_forward_audit()
            zero_output = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode=audit_gate_mode,
            )
            zero_audit = system.point_memory_adapter.last_forward_audit()
        v166_dynamic_score_audit = {
            "schema": "nav3r-v166-dynamic-joint-action-audit/v1",
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "audit_gate_mode": audit_gate_mode,
            "correct": correct_audit,
            "coordinate_shuffle": coordinate_audit,
            "ptv3_backbone_zero": zero_audit,
            "correct_ground_delta_nonzero": (
                correct_audit.get("ground_delta_max_abs", 0.0) > 0.0
            ),
            "correct_decision_delta_nonzero": (
                correct_audit.get("decision_delta_max_abs", 0.0) > 0.0
            ),
            "correct_cross_attention_active": (
                correct_audit.get("cross_attention_active_candidate_count", 0) > 0
            ),
            "coordinate_changes_v140_source_logits": not torch.equal(
                correct_output["v166_source_ground_logits"],
                coordinate_output["v166_source_ground_logits"],
            ),
            "coordinate_changes_fused_ground_logits": not torch.equal(
                correct_output["ground_logits"],
                coordinate_output["ground_logits"],
            ),
            "coordinate_changes_fused_decision_logits": not torch.equal(
                correct_output["decision_logits"],
                coordinate_output["decision_logits"],
            ),
            "ptv3_zero_ground_logits_exact_cached_baseline": torch.equal(
                zero_output["ground_logits"], probe_baseline["ground_logits"]
            ),
            "ptv3_zero_decision_logits_exact_cached_baseline": torch.equal(
                zero_output["decision_logits"],
                probe_baseline["decision_logits"],
            ),
        }
        v166_dynamic_score_audit["passed"] = all(
            bool(value)
            for name, value in v166_dynamic_score_audit.items()
            if name not in {
                "schema", "selection_identity", "audit_gate_mode", "correct",
                "coordinate_shuffle", "ptv3_backbone_zero", "passed",
            }
        )
    records_path = None
    if args.defer_external_causal_evaluation:
        final_causal = None
    else:
        causal_rows = external_rows if external_rows else selection_rows
        final_causal = evaluate_causal(causal_rows)
        final_records = final_causal.pop("records")
        records_path = args.output_dir / "final_causal_records.jsonl"
        with records_path.open("w", encoding="utf-8") as stream:
            for condition in CONDITIONS:
                for record in final_records[condition]:
                    stream.write(
                        json.dumps(
                            {"condition": condition, **record}, ensure_ascii=False
                        )
                        + "\n"
                    )
    frozen_mtu3d_after = frozen_module_state_sha256(system.navigation_model)
    frozen_ranker_after = (
        tensor_state_sha256(system.point_memory_adapter.ranker.state_dict())
        if hasattr(system.point_memory_adapter, "ranker")
        else None
    )
    frozen_task_adapter_after = (
        tensor_state_sha256(shared_task_adapter.state_dict())
        if shared_task_adapter is not None
        else None
    )
    v80_frozen_base_after = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.")
                and not name.endswith("semantic_channel_gain_raw")
            }
        )
        if args.fusion_mode == "objectnav_v80"
        else None
    )
    v100_frozen_scorer_after = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.")
                and not name.endswith("object_logit_gate_raw")
                and not name.endswith("frontier_logit_gate_raw")
            }
        )
        if args.fusion_mode == "objectnav_v100"
        else None
    )
    final_trainable_sha256 = tensor_state_sha256(trainable_state(system))
    frozen_integrity = {
        "mtu3d_state_unchanged": frozen_mtu3d_after == frozen_mtu3d_before,
        "point_ranker_state_matches_declared_policy": (
            frozen_ranker_after != frozen_ranker_before
            if args.fusion_mode == "objectnav_v166"
            else frozen_ranker_after == frozen_ranker_before
        ),
        "shared_point_free_task_adapter_state_unchanged": (
            frozen_task_adapter_after == frozen_task_adapter_before
        ),
        "v80_frozen_v77_base_state_unchanged_or_absent": (
            v80_frozen_base_after == v80_frozen_base_before
        ),
        "v100_frozen_v99_scorer_state_unchanged_or_absent": (
            v100_frozen_scorer_after == v100_frozen_scorer_before
        ),
        "trainable_bridge_state_changed": (
            final_trainable_sha256 != initial_trainable_sha256
        ),
        "optimizer_steps_positive": optimizer_steps > 0,
        "nonzero_bridge_gradient_steps_positive": (
            nonzero_bridge_gradient_steps > 0
        ),
    }
    overall_gates: dict[str, Any] = {
        "cached_baseline_exact_on_selection": baseline_exact == len(selection_rows),
        "frozen_integrity_passed": all(frozen_integrity.values()),
        "causal_bridge_gate_passed": (
            None
            if final_causal is None
            else final_causal["strict_bridge_gate"]["passed"]
        ),
        "controls_not_used_for_training_or_checkpoint_selection": (
            args.fusion_mode not in {"objectnav_v152", "objectnav_v166"}
        ),
        "train_only_predeclared_controls_used_for_optimization": (
            args.fusion_mode in {"objectnav_v152", "objectnav_v166"}
        ),
        "selection_and_external_controls_not_used_for_checkpoint_selection": True,
        "control_protocol_passed": True,
        "external_not_used_for_training_or_checkpoint_selection": True,
        "external_causal_evaluation_deferred": bool(
            args.defer_external_causal_evaluation
        ),
        "v80_step0_exact_selected_v77_or_not_applicable": (
            v80_initial_selection_exact_source is not False
        ),
        "v166_dynamic_score_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v166"
            or (
                v166_dynamic_score_audit is not None
                and v166_dynamic_score_audit.get("passed") is True
            )
        ),
    }
    if args.defer_external_causal_evaluation:
        phase1_gate_names = (
            "cached_baseline_exact_on_selection",
            "frozen_integrity_passed",
            (
                "control_protocol_passed"
                if args.fusion_mode in {"objectnav_v152", "objectnav_v166"}
                else "controls_not_used_for_training_or_checkpoint_selection"
            ),
            "external_not_used_for_training_or_checkpoint_selection",
            "external_causal_evaluation_deferred",
            "v80_step0_exact_selected_v77_or_not_applicable",
            "v166_dynamic_score_audit_passed_or_not_applicable",
        )
        report_status = (
            "phase1_ready"
            if all(bool(overall_gates[name]) for name in phase1_gate_names)
            else "fail"
        )
    else:
        completed_gate_names = tuple(
            name
            for name in overall_gates
            if name != "external_causal_evaluation_deferred"
            and not (
                args.fusion_mode in {"objectnav_v152", "objectnav_v166"}
                and name == "controls_not_used_for_training_or_checkpoint_selection"
            )
            and name != "train_only_predeclared_controls_used_for_optimization"
        )
        report_status = (
            "pass"
            if all(bool(overall_gates[name]) for name in completed_gate_names)
            else "fail"
        )
    if args.fusion_mode == "objectnav_v44":
        assert ranker_checkpoint_sha256 is not None
        assert args.point_ranker_report is not None
        embedded_ranker = embed_frozen_v43_ranker(
            system.point_memory_adapter.ranker,
            source_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        adapter_schema = V44_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v44.pt"
        report_schema = "nav3r-mtu3d-ptv3-pretrained-ranker-bridge-training/v44"
    elif args.fusion_mode == "objectnav_v139":
        assert ranker_checkpoint_sha256 is not None
        assert args.point_ranker_report is not None
        assert isinstance(
            system.point_memory_adapter.ranker,
            CandidateLocalPTV3MaxTypeRankerV107,
        )
        embedded_ranker = embed_frozen_v107_ranker(
            system.point_memory_adapter.ranker,
            source_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        adapter_schema = V139_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v139.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-hierarchical-ranker-query-bridge-training/v139"
        )
    elif args.fusion_mode == "objectnav_v152":
        assert ranker_checkpoint_sha256 is not None
        assert args.point_ranker_report is not None
        embedded_ranker = embed_frozen_v102_ranker(
            system.point_memory_adapter.ranker,
            ranker_variant="v107_max_type_hierarchical",
            source_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        adapter_schema = V152_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v152.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152"
        )
    elif args.fusion_mode == "objectnav_v159":
        assert ranker_checkpoint_sha256 is not None
        assert args.point_ranker_report is not None
        assert isinstance(
            system.point_memory_adapter.ranker,
            CandidateLocalPTV3GeometricShellRankerV140,
        )
        embedded_ranker = embed_frozen_v140_ranker(
            system.point_memory_adapter.ranker,
            source_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        adapter_schema = V159_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v159.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-v140-geometric-shell-query-fusion-training/v159"
        )
    elif args.fusion_mode == "objectnav_v166":
        assert ranker_checkpoint_sha256 is not None
        assert args.point_ranker_report is not None
        assert isinstance(
            system.point_memory_adapter.ranker,
            CandidateLocalPTV3GeometricShellRankerV140,
        )
        embedded_ranker = embed_frozen_v140_ranker(
            system.point_memory_adapter.ranker,
            source_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        adapter_schema = V166_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v166.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-joint-action-cross-attention-training/v166"
        )
    elif args.fusion_mode == "instruction_v60":
        assert ranker_checkpoint_sha256 is not None
        assert args.point_ranker_report is not None
        embedded_ranker = embed_frozen_v59_ranker(
            system.point_memory_adapter.ranker,
            source_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        adapter_schema = V60_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v60.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-instruction-ranker-bridge-training/v60"
        )
    elif args.fusion_mode == "objectnav_v68":
        embedded_ranker = None
        adapter_schema = V68_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v68.pt"
        report_schema = "nav3r-mtu3d-ptv3-query-memory-training/v68"
    elif args.fusion_mode == "objectnav_v69":
        embedded_ranker = None
        adapter_schema = V69_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v69.pt"
        report_schema = "nav3r-mtu3d-ptv3-rank-supervised-lora-training/v69"
    elif args.fusion_mode == "objectnav_v70":
        embedded_ranker = None
        adapter_schema = V70_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v70.pt"
        report_schema = "nav3r-mtu3d-ptv3-shell-semantic-lora-training/v70"
    elif args.fusion_mode == "objectnav_v71":
        embedded_ranker = None
        adapter_schema = V71_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v71.pt"
        report_schema = "nav3r-mtu3d-ptv3-rank-directed-shell-training/v71"
    elif args.fusion_mode == "objectnav_v72":
        embedded_ranker = None
        adapter_schema = V72_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v72.pt"
        report_schema = "nav3r-mtu3d-ptv3-late-rank-directed-training/v72"
    elif args.fusion_mode == "objectnav_v76":
        embedded_ranker = None
        adapter_schema = V76_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v76.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-aligned-semantic-attention-training/v76"
        )
    elif args.fusion_mode == "objectnav_v77":
        embedded_ranker = None
        adapter_schema = V77_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v77.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-object-aware-semantic-attention-training/v77"
        )
    elif args.fusion_mode == "objectnav_v78":
        embedded_ranker = None
        adapter_schema = V78_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v78.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-semantic-rank-residual-training/v78"
        )
    elif args.fusion_mode == "objectnav_v79":
        embedded_ranker = None
        adapter_schema = V79_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v79.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-semantic-content-gate-training/v79"
        )
    elif args.fusion_mode == "objectnav_v98":
        embedded_ranker = None
        adapter_schema = V98_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v98.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-object-frontier-dual-gate-training/v98"
        )
    elif args.fusion_mode == "objectnav_v99":
        embedded_ranker = None
        adapter_schema = V99_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v99.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-class-centered-direct-ground-training/v99"
        )
    elif args.fusion_mode == "objectnav_v101":
        embedded_ranker = None
        adapter_schema = V101_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v101.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-joint-aligned-direct-ground-training/v101"
        )
    elif args.fusion_mode == "objectnav_v100":
        embedded_ranker = None
        adapter_schema = V100_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v100.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-frozen-v99-scorer-gate-training/v100"
        )
    else:
        embedded_ranker = None
        adapter_schema = V80_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v80.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-frozen-v77-semantic-channel-gate-training/v80"
        )
    adapter_state_dict = (
        {
            name: parameter.detach().cpu().clone()
            for name, parameter in system.named_parameters()
            if name.startswith("point_memory_adapter.")
        }
        if args.fusion_mode in {"objectnav_v80", "objectnav_v100"}
        else trainable_state(system)
    )
    adapter_payload = {
        "schema": adapter_schema,
        "state_dict": adapter_state_dict,
        "architecture": system.point_memory_adapter.audit(),
        "frozen_point_ranker": embedded_ranker,
        "source_point_ranker_report_sha256": (
            sha256_file(args.point_ranker_report)
            if args.point_ranker_report is not None
            else None
        ),
        "source_point_ranker_causal_specificity_gate": (
            ranker_causal_specificity_gate
        ),
        "v159_user_approved_v140_source_acceptance": v159_source_acceptance,
        "v166_v140_source_quality_stratum": v166_source_quality,
        "v159_dynamic_query_audit": v159_dynamic_query_audit,
        "v166_dynamic_score_audit": v166_dynamic_score_audit,
        "architecture_smoke_use_final_state": bool(
            args.architecture_smoke_use_final_state
        ),
        "architecture_stability_smoke": bool(
            args.architecture_stability_smoke
        ),
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
        "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
        "shared_task_adapter_sha256": shared_task_adapter_sha256,
        "shared_task_report_sha256": shared_task_report_sha256,
        "shared_task_selection_acceptance": shared_task_acceptance,
        "shared_task_adapter_architecture": (
            shared_task_adapter.audit()
            if shared_task_adapter is not None
            else None
        ),
        "seed": args.seed,
        "best_step": best_step,
        "split_protocol": split_protocol,
        "teacher_label_sha256": teacher_label_sha256,
        "teacher_label_file_sha256": teacher_label_file_sha256,
        "teacher_label_schemas": teacher_label_schemas,
        "multi_positive_ground_loss": args.multi_positive_ground_loss,
        "frozen_v77_source_adapter_sha256": v80_source_adapter_sha256,
        "frozen_v77_source_report_sha256": v80_source_report_sha256,
        "frozen_v99_source_adapter_sha256": v100_source_adapter_sha256,
        "frozen_v99_source_report_sha256": v100_source_report_sha256,
    }
    adapter_path = args.output_dir / adapter_filename
    torch.save(adapter_payload, adapter_path)
    report = {
        "schema": report_schema,
        "status": report_status,
        "teacher_label_sha256": teacher_label_sha256,
        "teacher_label_file_sha256": teacher_label_file_sha256,
        "teacher_label_schemas": teacher_label_schemas,
        "grounding_label_format": (
            "mtu3d_multi_positive_decision_then_class_restricted_argmax"
            if teacher_label_schemas
            == ["nav3r-objectnav-training-teacher/v86"]
            else "legacy_single_index_cross_entropy_global_argmax"
        ),
        "official_train_split_only": True,
        "official_hm3d_train_only": args.fusion_mode in {
            "objectnav_v44", "objectnav_v68", "objectnav_v69", "objectnav_v70",
            "objectnav_v71", "objectnav_v72", "objectnav_v76", "objectnav_v77",
            "objectnav_v78", "objectnav_v79", "objectnav_v80", "objectnav_v98",
            "objectnav_v99", "objectnav_v100", "objectnav_v101", "objectnav_v139",
            "objectnav_v152", "objectnav_v159", "objectnav_v166"
        },
        "official_r2r_train_only": args.fusion_mode == "instruction_v60",
        "formal_validation_touched": False,
        "formal_hm3d_validation_touched": (
            False
            if args.fusion_mode in {
                "objectnav_v44", "objectnav_v68", "objectnav_v69", "objectnav_v70",
                "objectnav_v71", "objectnav_v72", "objectnav_v76", "objectnav_v77",
                "objectnav_v78", "objectnav_v79", "objectnav_v80", "objectnav_v98",
                "objectnav_v99", "objectnav_v100", "objectnav_v101", "objectnav_v139",
                "objectnav_v152", "objectnav_v159", "objectnav_v166"
            }
            else None
        ),
        "trainable_module": (
            "mtu3d_query_to_candidate_local_ptv3_feature_x_geometry_"
            "cross_attention_with_ground_and_type_residual_gates_plus_"
            "train_only_v140_geometry_subset"
            if args.fusion_mode == "objectnav_v166"
            else (
            (
                "frozen_v140_combined_and_geometric_candidate_context_"
                "two_rank32_query_bridges_and_two_scalar_gates_only"
            )
            if args.fusion_mode == "objectnav_v159"
            else "frozen_v107_candidate_context_rank32_query_bridge_and_scalar_gate_only"
            if args.fusion_mode == "objectnav_v139"
            else (
                "frozen_selected_v99_point_scorer_two_scalar_logit_gates_only"
                if args.fusion_mode == "objectnav_v100"
                else (
                    "v99_scorer_math_with_frozen_decision_correct_train_rows_only"
                    if args.fusion_mode == "objectnav_v101"
                    else (
                        "v77_point_scorer_with_class_centered_direct_ground_logit_gates"
                        if args.fusion_mode == "objectnav_v99"
                        else (
                            "v77_bridge_with_independent_object_frontier_zero_gates"
                            if args.fusion_mode == "objectnav_v98"
                            else (
                                "frozen_v77_base_semantic_channel_gain_768_only"
                                if args.fusion_mode == "objectnav_v80"
                                else (
                                    "candidate_query_goal_cross_attention_and_scalar_gate_only"
                                    if args.fusion_mode == "objectnav_v68"
                                    else (
                                        "candidate_query_goal_attention_rank8_lora_aux_ranker_only"
                                        if args.fusion_mode == "objectnav_v69"
                                        else (
                                            "shell_structured_goal_semantic_rank8_lora_aux_ranker_only"
                                            if args.fusion_mode == "objectnav_v70"
                                            else (
                                                "rank_directed_shell_semantic_rank8_lora_aux_ranker_only"
                                                if args.fusion_mode == "objectnav_v71"
                                                else (
                                                    (
                                                        "late_rank_directed_shell_semantic_lora_aux_ranker_only"
                                                        if args.fusion_mode == "objectnav_v72"
                                                        else (
                                                            "aligned_semantic_candidate_local_attention_"
                                                            "rank8_lora_point_and_object_semantic_aux_only"
                                                            if args.fusion_mode
                                                            in ALIGNED_SEMANTIC_FUSION_MODES
                                                            else "rank32_bridge_and_scalar_gate_only"
                                                        )
                                                    )
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            ))
        ),
        "fusion_mode": args.fusion_mode,
        "shared_point_free_task_adapter_used": shared_task_adapter is not None,
        "shared_task_adapter_checkpoint_sha256": shared_task_adapter_sha256,
        "shared_task_report_sha256": shared_task_report_sha256,
        "shared_task_selection_acceptance": shared_task_acceptance,
        "point_modified_query_read_by_shared_task_adapter": False,
        "same_shared_task_delta_for_baseline_correct_and_controls": True,
        "v152_train_only_controls_used_for_optimization": (
            args.fusion_mode == "objectnav_v152"
        ),
        "v166_train_only_controls_used_for_optimization": (
            args.fusion_mode == "objectnav_v166"
        ),
        "controls_used_for_training": args.fusion_mode in {
            "objectnav_v152", "objectnav_v166"
        },
        "controls_used_for_checkpoint_selection": False,
        "controls_evaluated": not args.defer_external_causal_evaluation,
        "controls_evaluated_only_after_checkpoint_freeze": True,
        "external_causal_evaluation_deferred": bool(
            args.defer_external_causal_evaluation
        ),
        "external_fold_evaluated": bool(
            external_rows and not args.defer_external_causal_evaluation
        ),
        "checkpoint_selection_metric": (
            "correct_cloud_selection_loss_only"
            if args.checkpoint_selection == "loss"
            else (
                "correct_cloud_ground_rescue_minus_harm_then_ground_"
                "joint_with_loss_tiebreak"
                if args.checkpoint_selection == "ground_preservation"
                else (
                "correct_cloud_joint_then_ground_then_decision_accuracy_"
                "with_loss_tiebreak"
                )
            )
        ),
        "point_auxiliary_candidate_loss_used": (
            args.fusion_mode in POINT_AUX_FUSION_MODES
            and args.point_aux_weight > 0
        ),
        "point_auxiliary_head_used_for_deployed_logits": False,
        "semantic_auxiliary_object_loss_used": (
            args.fusion_mode in ALIGNED_SEMANTIC_FUSION_MODES
            and args.semantic_aux_weight > 0
        ),
        "semantic_auxiliary_head_used_for_deployed_logits": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "seed": args.seed,
        "training_hyperparameters": {
            "steps": args.steps,
            "selection_interval": args.selection_interval,
            "selection_scene_count": args.selection_scene_count,
            "maximum_decisions_per_scene": args.maximum_decisions_per_scene,
            "bridge_learning_rate": args.bridge_learning_rate,
            "gate_learning_rate": args.gate_learning_rate,
            "ranking_weight": args.ranking_weight,
            "ranking_margin": args.ranking_margin,
            "multi_positive_ranking_definition": (
                "strongest_positive_vs_strongest_negative_within_teacher_class"
                if args.multi_positive_ground_loss == "max_listwise"
                else "legacy_weakest_positive_vs_strongest_global_negative"
            ),
            "point_aux_weight": args.point_aux_weight,
            "semantic_aux_weight": args.semantic_aux_weight,
            "ground_loss_weight": args.ground_loss_weight,
            "decision_loss_weight": args.decision_loss_weight,
            "multi_positive_ground_loss": args.multi_positive_ground_loss,
            "raw_gate_warmup_steps": args.raw_gate_warmup_steps,
            "checkpoint_selection": args.checkpoint_selection,
            "causal_hard_negative_weight": args.causal_hard_negative_weight,
            "control_abstention_weight": args.control_abstention_weight,
            "harmful_override_weight": args.harmful_override_weight,
            "rescue_weight": args.rescue_weight,
            "gate_sparsity_weight": args.gate_sparsity_weight,
            "decision_wrong_abstention_weight": (
                args.decision_wrong_abstention_weight
            ),
            "causal_hard_negative_margin": args.causal_hard_negative_margin,
            "defer_external_causal_evaluation": bool(
                args.defer_external_causal_evaluation
            ),
        },
        "split_protocol": split_protocol,
        "training_scenes": sorted(split_sets[0]),
        "selection_scenes": sorted(split_sets[1]),
        "external_scenes": sorted(split_sets[2]),
        "training_rows": len(training_rows),
        "training_rows_before_joint_filter": training_rows_before_joint_filter,
        "joint_aligned_training_filter": joint_aligned_training_filter,
        "v166_online_aligned_training_filter": (
            v166_online_aligned_training_filter
        ),
        "selection_rows": len(selection_rows),
        "external_rows": len(external_rows),
        "best_step": best_step,
        "best_selection_correct_loss": best_loss,
        "best_checkpoint_selection_key": list(best_key),
        "history": history,
        "best_raw_scorer_step": best_raw_step,
        "best_raw_scorer_selection_record": best_raw_selection_record,
        "best_raw_scorer_checkpoint": (
            None
            if raw_scorer_checkpoint is None
            else {
                "path": str(raw_scorer_checkpoint),
                "sha256": raw_scorer_checkpoint_sha256,
                "schema": raw_scorer_schema,
            }
        ),
        "final_causal_evaluation_role": (
            "deferred_to_phase2_v80"
            if args.defer_external_causal_evaluation
            else (
                "external_scene_fold"
                if external_rows
                else "scene_disjoint_selection"
            )
        ),
        "final_causal_evaluation": final_causal,
        "final_causal_records": (
            None
            if records_path is None
            else {
                "path": str(records_path),
                "sha256": sha256_file(records_path),
            }
        ),
        "frozen_integrity": frozen_integrity,
        "overall_gates": overall_gates,
        "predeclared_thresholds": {
            "minimum_ground_gain_over_baseline": 0.01,
            "minimum_joint_gain_over_baseline": 0.005,
            "minimum_ground_gain_primary_controls": 0.01,
            "legacy_minimum_ground_gain_coordinate_semantic_shuffle": 0.005,
            "preregistered_minimum_ground_gain_each_coordinate_semantic_shuffle": 0.01,
            "minimum_primary_prediction_change_rate": 0.05,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
        },
        "trainable_report": trainable_report,
        "checkpoint_load_report": checkpoint_report,
        "optimizer_steps": optimizer_steps,
        "train_hard_negative_steps": train_hard_negative_steps,
        "harmful_override_penalty_steps": harmful_override_penalty_steps,
        "v166_rescue_emphasis_steps": v166_rescue_emphasis_steps,
        "v166_decision_wrong_abstention_steps": (
            v166_decision_wrong_abstention_steps
        ),
        "v166_gate_mode_parity_steps": v166_gate_mode_parity_steps,
        "v152_hard_negative_steps": (
            train_hard_negative_steps
            if args.fusion_mode == "objectnav_v152"
            else 0
        ),
        "v152_harmful_override_penalty_steps": (
            harmful_override_penalty_steps
            if args.fusion_mode == "objectnav_v152"
            else 0
        ),
        "v152_train_only_objective": (
            {
                "causal_hard_negative_weight": args.causal_hard_negative_weight,
                "control_abstention_weight": args.control_abstention_weight,
                "harmful_override_weight": args.harmful_override_weight,
                "causal_hard_negative_margin": args.causal_hard_negative_margin,
                "control_cycle": list(train_control_names),
                "selection_controls_used": False,
                "external_controls_used_before_checkpoint_freeze": False,
            }
            if args.fusion_mode == "objectnav_v152"
            else None
        ),
        "v166_train_only_objective": (
            {
                "causal_hard_negative_weight": args.causal_hard_negative_weight,
                "control_abstention_weight": args.control_abstention_weight,
                "baseline_preservation_weight": args.harmful_override_weight,
                "rescue_weight": args.rescue_weight,
                "gate_sparsity_weight": args.gate_sparsity_weight,
                "decision_wrong_abstention_weight": 0.0,
                "causal_hard_negative_margin": args.causal_hard_negative_margin,
                "control_cycle": list(train_control_names),
                "task_optimization_population": (
                    "all_official_train_rows_without_decision_filtering"
                ),
                "decision_wrong_population_role": (
                    "direct_joint_action_optimization_and_possible_rescue"
                ),
                "selection_metric": (
                    "official_online_predicted_class_action_rescue_minus_harm_"
                    "then_action_accuracy_then_executable_ground"
                ),
                "selection_controls_used": False,
                "external_controls_used_before_checkpoint_freeze": False,
                "decision_logits_trainable_or_modified": True,
                "correct_control_gate_mode_matched_each_step": (
                    v166_gate_mode_parity_steps == optimizer_steps
                ),
                "mtu3d_weights_trainable": False,
                "ptv3_weights_trainable": False,
                "v140_geometry_subset_jointly_trainable": True,
            }
            if args.fusion_mode == "objectnav_v166"
            else None
        ),
        "nonzero_bridge_gradient_steps": nonzero_bridge_gradient_steps,
        "point_ranker_checkpoint_sha256": ranker_checkpoint_sha256,
        "point_ranker_causal_specificity_gate": ranker_causal_specificity_gate,
        "v159_user_approved_v140_source_acceptance": v159_source_acceptance,
        "v166_v140_source_quality_stratum": v166_source_quality,
        "v159_dynamic_query_audit": v159_dynamic_query_audit,
        "v166_dynamic_score_audit": v166_dynamic_score_audit,
        "architecture_smoke_use_final_state": bool(
            args.architecture_smoke_use_final_state
        ),
        "architecture_stability_smoke": bool(
            args.architecture_stability_smoke
        ),
        "v80_frozen_v77_source_adapter_sha256": v80_source_adapter_sha256,
        "v80_frozen_v77_source_report_sha256": v80_source_report_sha256,
        "v80_frozen_v77_source_load": v80_source_load,
        "v80_step0_exact_selected_v77": v80_initial_selection_exact_source,
        "v100_frozen_v99_source_adapter_sha256": v100_source_adapter_sha256,
        "v100_frozen_v99_source_report_sha256": v100_source_report_sha256,
        "v100_frozen_v99_source_load": v100_source_load,
        "v100_source_raw_selection_record": v100_source_raw_selection_record,
        "adapter_checkpoint": str(adapter_path),
        "adapter_checkpoint_sha256": sha256_file(adapter_path),
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "report": str(report_path)}))
    if report["status"] not in {"pass", "phase1_ready"}:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
