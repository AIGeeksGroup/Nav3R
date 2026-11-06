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
import math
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
        "objectnav_v170",
        "objectnav_v171",
        "objectnav_v172",
        "objectnav_v178",
        "objectnav_v182_source",
        "objectnav_v182_gate",
        "objectnav_v182b_source",
        "objectnav_v182b_gate",
    }
)
# ``objectnav_v182b_*`` ("b" = bare) reuse the complete v182 architecture,
# phase structure, parameter boundary and default (R0) objectives.  Their
# only default difference is the reference frame: no shared point-free task
# adapter exists anywhere, the cached baseline is the raw frozen MTU3D output
# of the bare on-policy collector, and no task residual is ever added.
V182B_BARE_FUSION_MODES = frozenset(
    {"objectnav_v182b_source", "objectnav_v182b_gate"}
)
V182B_REFERENCE_FRAME = "bare_mtu3d"
V182B_ROLLOUT_POLICY = "frozen_mtu3d_baseline"
V182B_SOURCE_REPORT_SCHEMA = (
    "nav3r-mtu3d-ptv3-layer34-candidate-source-training/v182b"
)
V182B_GATE_REPORT_SCHEMA = (
    "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182b"
)
V183_SIMULATED_FIRST_ELIGIBLE_DECISION_INDEX = 4
# E3b/E4b: an explicit scene-split file replaces the seeded shuffle when given.
V182B_EXPLICIT_SCENE_SPLIT_RULE = "explicit_scene_split_file"
V182B_SCENE_SPLIT_LIST_KEYS = (
    "training_scenes", "selection_scenes", "confirmation_scenes"
)
# Per-teacher-class row weights (recipe R2 = R0 + object=1,frontier=0).  The
# trainer reads a row's teacher class from ``decision_label`` (1 = object
# candidate, 0 = frontier candidate; ``load_decision`` turns it into
# ``targets["decision"]`` and checks it against the synchronized candidate);
# ``target_kind`` is the redundant rule name and must agree when present.
V182B_TEACHER_CLASS_NAMES = ("object", "frontier")
V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS = "object=1.0,frontier=1.0"
V182B_TEACHER_CLASS_BY_DECISION_LABEL = {1: "object", 0: "frontier"}
V182B_TEACHER_CLASS_BY_TARGET_KIND = {
    "object_within_fixed_goal_viewpoint_distance": "object",
    "reachable_frontier_minimum_goal_geodesic": "frontier",
}
ALIGNED_SEMANTIC_FUSION_MODES = frozenset(
    {
        "objectnav_v76", "objectnav_v77", "objectnav_v78", "objectnav_v79",
        "objectnav_v80", "objectnav_v98", "objectnav_v99", "objectnav_v100",
        "objectnav_v101",
        # The v182 reader inherits the v76/v77 point and object-semantic
        # auxiliary heads; phase A of the bare frame may optionally train them.
        "objectnav_v182b_source",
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
    - {"objectnav_v170", "objectnav_v171"}
)
HIERARCHICAL_PRETRAINED_FUSION_MODES = frozenset(
    {
        "objectnav_v139",
        "objectnav_v152",
        "objectnav_v159",
        "objectnav_v161",
        "objectnav_v169",
    }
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
            "objectnav_v161",
            "objectnav_v169",
            "objectnav_v170",
            "objectnav_v171",
            "objectnav_v172",
            "objectnav_v178",
            "objectnav_v182_source",
            "objectnav_v182_gate",
            "objectnav_v182b_source",
            "objectnav_v182b_gate",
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
            "the predeclared 35%% threshold, observed ground accuracy is at "
            "least 33%%, and every other gate passed.  The original failure "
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
        help=(
            "v152/v161/v169/v171 baseline-preservation penalty; v171 applies "
            "it only when the frozen online action is already correct"
        ),
    )
    parser.add_argument("--causal-hard-negative-margin", type=float, default=0.05)
    parser.add_argument(
        "--rescue-weight",
        type=float,
        default=0.0,
        help=(
            "v161-only extra correct-cloud Ground weight on train rows where "
            "frozen MTU3D is wrong and frozen v140 is correct"
        ),
    )
    parser.add_argument(
        "--gate-sparsity-weight",
        type=float,
        default=0.0,
        help="v161-only mean absolute Ground-logit residual penalty",
    )
    parser.add_argument(
        "--decision-wrong-abstention-weight",
        type=float,
        default=0.0,
        help=(
            "v161-only train-label regularizer: on frozen online-decision-"
            "wrong train rows, keep Ground logits at the frozen baseline. "
            "The label is never read by the deployed adapter."
        ),
    )
    parser.add_argument(
        "--expert-loss-weight",
        type=float,
        default=0.0,
        help=(
            "v169-only raw candidate-local point-expert Ground loss weight. "
            "It trains the expert behind the hard public abstention gate."
        ),
    )
    parser.add_argument(
        "--advantage-gate-weight",
        type=float,
        default=0.0,
        help=(
            "v169-only deployment-visible rescue-versus-harm gate "
            "classification weight"
        ),
    )
    parser.add_argument(
        "--checkpoint-selection",
        choices=(
            "loss",
            "joint_ground_loss",
            "ground_preservation",
            "v183_simulated_net_rescue",
        ),
        default="loss",
        help=(
            "v183_simulated_net_rescue (objectnav_v182b_* only): on selection "
            "rows with decision_index >= 4, replay the deployed v183 "
            "active-class-safe arbitration (first four decisions exact "
            "baseline, point/baseline Decision-class agreement, object branch "
            "open or baseline active top1-top2 margin >= 0.025) to decide "
            "whether the point Ground would be used, then maximize teacher-"
            "class top-1 rescues minus harms, tie-breaking by arbitrated "
            "Ground accuracy then lower selection loss.  In objectnav_v182b_gate "
            "step 0 (zero gate == bare baseline) is eligible under both "
            "ground_preservation and v183_simulated_net_rescue; selecting it is "
            "the declared null outcome (report v182b_null_result, status "
            "phase1_ready, adapter flagged as not deployable)."
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help=(
            "objectnav_v182b_* only (required there, forbidden elsewhere): "
            "seed of the deterministic scene-disjoint training/selection/"
            "confirmation partition.  Phase B must reuse phase A's declared "
            "partition exactly."
        ),
    )
    parser.add_argument(
        "--confirmation-scene-count",
        type=int,
        default=0,
        help=(
            "objectnav_v182b_* only: number of scenes held out from BOTH "
            "training and checkpoint selection.  Their rows never enter the "
            "trainer; only their scene ids are declared in the training "
            "report (key 'confirmation_scenes') for one later external use."
        ),
    )
    parser.add_argument(
        "--minimum-decision-index-for-loss",
        type=int,
        default=0,
        help=(
            "objectnav_v182b_* only (default 0 = recipe R0): rows with "
            "decision_index below N contribute zero loss (they are removed "
            "from the optimization population) and are excluded from the "
            "selection metrics.  Deployment (v183) never accepts point "
            "evidence before decision index 4."
        ),
    )
    parser.add_argument(
        "--decision-preservation-kl-weight",
        type=float,
        default=0.0,
        help=(
            "objectnav_v182b_* only (default 0 = recipe R0): adds W * "
            "KL(softmax(baseline_decision) || softmax(point_decision)) to the "
            "training loss.  When W > 0, --decision-loss-weight 0 is permitted "
            "in the v182b modes."
        ),
    )
    parser.add_argument(
        "--gradient-accumulation-rows",
        type=int,
        default=1,
        help=(
            "objectnav_v182b_* only (default 1 = recipe R0): accumulate the "
            "loss of K consecutive training rows (each scaled by 1/K) before "
            "one clipped optimizer update.  --steps still counts rows; --steps "
            "and --selection-interval must be multiples of K."
        ),
    )
    parser.add_argument(
        "--v182b-smoke-allow-single-class-split",
        action="store_true",
        help=(
            "objectnav_v182b_* smoke only (steps <= 16): permit a training or "
            "selection partition that lacks one decision class.  Forbidden for "
            "formal training."
        ),
    )
    parser.add_argument(
        "--scene-split-file",
        type=Path,
        default=None,
        help=(
            "objectnav_v182b_* only: JSON {schema, split_seed_note, "
            "training_scenes, selection_scenes, confirmation_scenes} that "
            "REPLACES the seeded shuffle (split_protocol.scene_partition_rule "
            "'explicit_scene_split_file').  The three lists must be pairwise "
            "disjoint, duplicate-free and cover exactly the scenes present in "
            "the label rows (after the same per-scene capping the seeded path "
            "uses); their lengths must equal --selection-scene-count / "
            "--confirmation-scene-count.  --split-seed stays required and is "
            "recorded as informational only.  Phase B must receive the same "
            "file (SHA256 checked against the phase-A report) and reuses the "
            "declared lists exactly.  File path, SHA256 and the three lists "
            "are echoed in the training report under split_protocol."
        ),
    )
    parser.add_argument(
        "--teacher-class-loss-weights",
        default=V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS,
        help=(
            "objectnav_v182b_* only (default = recipe R0, bitwise unchanged): "
            "'object=W1,frontier=W2' per-row multiplicative weights keyed by "
            "the row's teacher class (decision_label 1 = object = target_kind "
            "object_within_fixed_goal_viewpoint_distance; decision_label 0 = "
            "frontier = reachable_frontier_minimum_goal_geodesic).  The weight "
            "scales the row's Ground listwise NLL, ranking hinge, baseline-"
            "preservation/harm and rescue terms; the Decision cross-entropy, "
            "the Decision-preservation KL, gate sparsity and the auxiliary "
            "heads keep every row unweighted.  Selection rows whose class "
            "weight is 0 are removed from the selection metrics (including the "
            "v183-simulated counting) the same way --minimum-decision-index-"
            "for-loss removes rows; training rows are never removed.  Weights "
            "must be finite, >= 0, with at least one class > 0.  Recipe R2 = "
            "R0 + 'object=1,frontier=0'."
        ),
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
        "--v170-fast-baseline-correct-zero-only",
        "--v171-fast-baseline-correct-zero-only",
        dest="v170_fast_baseline_correct_zero_only",
        action="store_true",
        help=(
            "v170/v171 efficiency protocol: evaluate only baseline, correct ZPlusM "
            "and PTv3-zero. Coordinate/wrong-scene controls are deliberately "
            "deferred until the frozen online system shows a positive gain."
        ),
    )
    parser.add_argument(
        "--v172-export-advantage-probe",
        action="store_true",
        help=(
            "Restricted v172 architecture diagnostic: export deployment-only "
            "decision/candidate features and rescue/harm labels for official-"
            "train and scene-disjoint heldout-train rows. It never changes "
            "training, checkpoint selection, or model outputs."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def partition_rows_by_declared_scene_split(
    rows: list[dict[str, Any]],
    *,
    training_scenes: list[str],
    selection_scenes: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reuse an upstream train/selection scene partition without reselecting it.

    V172 is trained on trajectories collected by the frozen v171 policy.  The
    row counts and class balance of those trajectories necessarily differ from
    the original baseline-policy cache, so running the generic balanced scene
    splitter again would silently exchange train and selection scenes.  This
    helper instead treats the accepted v171 report as the immutable split
    declaration and rejects any missing, extra, or overlapping scene.
    """

    declared_training = {str(scene) for scene in training_scenes}
    declared_selection = {str(scene) for scene in selection_scenes}
    if not declared_training or not declared_selection:
        raise RuntimeError("declared train/selection scene split is empty")
    if len(declared_training) != len(training_scenes) or len(
        declared_selection
    ) != len(selection_scenes):
        raise RuntimeError("declared train/selection scene split has duplicates")
    if declared_training & declared_selection:
        raise RuntimeError("declared train/selection scene split overlaps")

    observed = {str(row["scene_id"]) for row in rows}
    declared = declared_training | declared_selection
    if observed != declared:
        missing = sorted(declared - observed)
        extra = sorted(observed - declared)
        raise RuntimeError(
            "declared scene split does not exactly cover v172 rows: "
            f"missing={missing}, extra={extra}"
        )

    training_rows = [
        row for row in rows if str(row["scene_id"]) in declared_training
    ]
    selection_rows = [
        row for row in rows if str(row["scene_id"]) in declared_selection
    ]
    if not training_rows or not selection_rows:
        raise RuntimeError("declared scene split produced an empty row partition")
    for name, partition in (
        ("training", training_rows),
        ("selection", selection_rows),
    ):
        decision_classes = {int(row["decision_label"]) for row in partition}
        if decision_classes != {0, 1}:
            raise RuntimeError(
                f"declared {name} scene partition lacks a decision class: "
                f"{sorted(decision_classes)}"
            )
    return training_rows, selection_rows


def _decision_classes(rows: list[dict[str, Any]]) -> set[int]:
    return {int(row["decision_label"]) for row in rows}


def choose_seeded_scene_split_v182b(
    rows: list[dict[str, Any]],
    *,
    selection_scene_count: int,
    confirmation_scene_count: int,
    split_seed: int,
    allow_single_class_split: bool = False,
    maximum_attempts: int = 64,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Seeded scene-disjoint training/selection/confirmation partition.

    The existing helpers do not provide this: ``choose_scene_split`` is a
    seed-independent balanced search over train/selection only, and
    ``choose_scene_oof_split`` fixes equal-sized folds under ``CONTROL_SEED``.
    Here the sorted scene list is shuffled by ``random.Random(split_seed)``;
    the first ``selection_scene_count`` scenes select checkpoints, the next
    ``confirmation_scene_count`` scenes are withheld from the trainer
    entirely, and the remainder trains.  Deterministic re-shuffles of the
    same generator are attempted until training and selection both contain
    both decision classes (and confirmation, when requested).
    """

    if selection_scene_count < 1 or confirmation_scene_count < 0:
        raise ValueError(
            "v182b requires >= 1 selection scene and >= 0 confirmation scenes"
        )
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    scenes = sorted(by_scene)
    if selection_scene_count + confirmation_scene_count >= len(scenes):
        raise ValueError(
            "v182b selection+confirmation scenes must leave at least one "
            f"training scene: {selection_scene_count}+{confirmation_scene_count}"
            f" >= {len(scenes)}"
        )
    generator = random.Random(int(split_seed))
    order = list(scenes)
    for attempt in range(int(maximum_attempts)):
        generator.shuffle(order)
        selection_scenes = sorted(order[:selection_scene_count])
        confirmation_scenes = sorted(
            order[selection_scene_count:selection_scene_count + confirmation_scene_count]
        )
        training_scenes = sorted(
            order[selection_scene_count + confirmation_scene_count:]
        )
        parts = {
            "training": [row for scene in training_scenes for row in by_scene[scene]],
            "selection": [row for scene in selection_scenes for row in by_scene[scene]],
            "confirmation": [
                row for scene in confirmation_scenes for row in by_scene[scene]
            ],
        }
        class_complete = all(
            _decision_classes(parts[name]) == {0, 1}
            for name in ("training", "selection")
        ) and (
            not confirmation_scenes
            or _decision_classes(parts["confirmation"]) == {0, 1}
        )
        if class_complete or allow_single_class_split:
            protocol = {
                "fold_count": 1,
                "fold_index": 0,
                "selection_scene_count": int(selection_scene_count),
                "external_split": None,
                "confirmation_scene_count": int(confirmation_scene_count),
                "split_seed": int(split_seed),
                "scene_partition_rule": (
                    "v182b_seeded_shuffle_sorted_scenes_then_selection_"
                    "confirmation_training_slices"
                ),
                "split_attempt": int(attempt),
                "single_class_partition_permitted_for_smoke": bool(
                    allow_single_class_split and not class_complete
                ),
            }
            return (
                parts["training"],
                parts["selection"],
                parts["confirmation"],
                protocol,
            )
    raise RuntimeError(
        f"v182b could not find a class-complete scene partition in "
        f"{maximum_attempts} seeded attempts"
    )


def parse_teacher_class_loss_weights_v182b(text: str) -> dict[str, float]:
    """Parse 'object=W1,frontier=W2' (each class exactly once, W >= 0, one > 0)."""

    weights: dict[str, float] = {}
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        name, separator, value = item.partition("=")
        name = name.strip()
        if (
            not separator
            or name not in V182B_TEACHER_CLASS_NAMES
            or name in weights
        ):
            raise ValueError(
                "--teacher-class-loss-weights expects 'object=W,frontier=W' "
                f"with each class exactly once, got {text!r}"
            )
        try:
            weight = float(value.strip())
        except ValueError as error:
            raise ValueError(
                f"--teacher-class-loss-weights {name} weight is not a number: "
                f"{value!r}"
            ) from error
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                "--teacher-class-loss-weights must be finite and >= 0, got "
                f"{name}={weight!r}"
            )
        weights[name] = weight
    if set(weights) != set(V182B_TEACHER_CLASS_NAMES):
        raise ValueError(
            "--teacher-class-loss-weights requires both object and frontier, "
            f"got {text!r}"
        )
    if max(weights.values()) <= 0.0:
        raise ValueError(
            "--teacher-class-loss-weights needs at least one positive class weight"
        )
    return {name: float(weights[name]) for name in V182B_TEACHER_CLASS_NAMES}


def format_teacher_class_loss_weights_v182b(weights: Mapping[str, float]) -> str:
    """Canonical text form; the default dict formats to the default string."""

    return ",".join(
        f"{name}={float(weights[name])!r}" for name in V182B_TEACHER_CLASS_NAMES
    )


def teacher_class_name_v182b(row: Mapping[str, Any]) -> str:
    """Teacher class of a label row as the trainer already reads it.

    ``decision_label`` (1 = object candidate, 0 = frontier candidate) is what
    ``load_decision`` turns into ``targets["decision"]`` and verifies against
    the synchronized candidate's real-object flag; ``target_kind`` is the
    redundant textual teacher rule and must agree when it is present.
    """

    label = int(row["decision_label"])
    if label not in V182B_TEACHER_CLASS_BY_DECISION_LABEL:
        raise ValueError(f"v182b teacher decision_label must be 0/1, got {label}")
    name = V182B_TEACHER_CLASS_BY_DECISION_LABEL[label]
    target_kind = row.get("target_kind")
    if target_kind is not None and (
        V182B_TEACHER_CLASS_BY_TARGET_KIND.get(str(target_kind)) != name
    ):
        raise ValueError(
            f"v182b teacher class disagrees: decision_label={label} ({name}) "
            f"but target_kind={target_kind!r}"
        )
    return name


def load_explicit_scene_split_file_v182b(path: Path) -> dict[str, Any]:
    """Read and structurally validate an explicit v182b scene split file."""

    path = Path(path)
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("v182b scene split file must be a JSON object")
    lists: dict[str, list[str]] = {}
    for name in V182B_SCENE_SPLIT_LIST_KEYS:
        value = payload.get(name)
        if not isinstance(value, list) or any(
            not isinstance(scene, str) or not scene for scene in value
        ):
            raise ValueError(
                f"v182b scene split file key {name!r} must be a list of scene ids"
            )
        if len(set(value)) != len(value):
            raise ValueError(f"v182b scene split file {name} has duplicate scenes")
        lists[name] = [str(scene) for scene in value]
    for left in range(len(V182B_SCENE_SPLIT_LIST_KEYS)):
        for right in range(left + 1, len(V182B_SCENE_SPLIT_LIST_KEYS)):
            overlap = set(lists[V182B_SCENE_SPLIT_LIST_KEYS[left]]) & set(
                lists[V182B_SCENE_SPLIT_LIST_KEYS[right]]
            )
            if overlap:
                raise ValueError(
                    "v182b scene split file lists overlap: "
                    f"{V182B_SCENE_SPLIT_LIST_KEYS[left]} & "
                    f"{V182B_SCENE_SPLIT_LIST_KEYS[right]}: {sorted(overlap)[:8]}"
                )
    if not lists["training_scenes"] or not lists["selection_scenes"]:
        raise ValueError(
            "v182b scene split file needs >= 1 training and >= 1 selection scene"
        )
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "schema": payload.get("schema"),
        "split_seed_note": payload.get("split_seed_note"),
        **lists,
    }


def partition_rows_by_explicit_v182b_scene_split(
    rows: list[dict[str, Any]],
    *,
    split: Mapping[str, Any],
    selection_scene_count: int,
    confirmation_scene_count: int,
    split_seed: int,
    allow_single_class_split: bool = False,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """An explicit split file replaces the seeded shuffle (phase A).

    Acceptance mirrors ``choose_seeded_scene_split_v182b``: the declared
    lists must cover exactly the scenes present in ``rows`` (after the same
    per-scene capping), match the requested counts, and leave both decision
    classes in training, selection and (when present) confirmation unless
    the smoke-only single-class relaxation is on.  ``split_seed`` is
    recorded as informational only.
    """

    training = list(split["training_scenes"])
    selection = list(split["selection_scenes"])
    confirmation = list(split["confirmation_scenes"])
    if (
        len(selection) != int(selection_scene_count)
        or len(confirmation) != int(confirmation_scene_count)
    ):
        raise ValueError(
            "v182b scene split file counts differ from the request: file has "
            f"selection={len(selection)} confirmation={len(confirmation)}, "
            f"requested selection={selection_scene_count} "
            f"confirmation={confirmation_scene_count}"
        )
    observed = {str(row["scene_id"]) for row in rows}
    declared = set(training) | set(selection) | set(confirmation)
    if observed != declared:
        raise RuntimeError(
            "v182b scene split file does not cover the label scenes exactly: "
            f"missing={sorted(declared - observed)[:8]}, "
            f"extra={sorted(observed - declared)[:8]}"
        )
    training_rows, selection_rows, confirmation_rows = (
        partition_rows_by_declared_v182b_scene_split(
            rows,
            training_scenes=training,
            selection_scenes=selection,
            confirmation_scenes=confirmation,
            allow_single_class_split=allow_single_class_split,
        )
    )
    class_complete = all(
        _decision_classes(part) == {0, 1}
        for part in (training_rows, selection_rows)
    ) and (not confirmation_rows or _decision_classes(confirmation_rows) == {0, 1})
    if not class_complete and not allow_single_class_split:
        raise RuntimeError(
            "v182b scene split file leaves a partition without both decision "
            "classes"
        )
    protocol = {
        "fold_count": 1,
        "fold_index": 0,
        "selection_scene_count": int(selection_scene_count),
        "external_split": None,
        "confirmation_scene_count": int(confirmation_scene_count),
        "split_seed": int(split_seed),
        "scene_partition_rule": V182B_EXPLICIT_SCENE_SPLIT_RULE,
        "split_seed_informational_only": True,
        "scene_split_file": str(split["path"]),
        "scene_split_file_sha256": str(split["sha256"]),
        "scene_split_file_schema": split.get("schema"),
        "scene_split_file_split_seed_note": split.get("split_seed_note"),
        "training_scene_count": len(training),
        "training_scenes": sorted(training),
        "selection_scenes": sorted(selection),
        "confirmation_scenes": sorted(confirmation),
        "single_class_partition_permitted_for_smoke": bool(
            allow_single_class_split and not class_complete
        ),
    }
    return training_rows, selection_rows, confirmation_rows, protocol


def partition_rows_by_declared_v182b_scene_split(
    rows: list[dict[str, Any]],
    *,
    training_scenes: list[str],
    selection_scenes: list[str],
    confirmation_scenes: list[str],
    allow_single_class_split: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Phase B reuses phase A's declared three-way partition exactly."""

    declared_confirmation = {str(scene) for scene in confirmation_scenes}
    if len(declared_confirmation) != len(confirmation_scenes):
        raise RuntimeError("declared v182b confirmation scenes have duplicates")
    declared_training = {str(scene) for scene in training_scenes}
    declared_selection = {str(scene) for scene in selection_scenes}
    if declared_confirmation & (declared_training | declared_selection):
        raise RuntimeError("declared v182b confirmation scenes overlap train/selection")
    confirmation_rows = [
        row for row in rows if str(row["scene_id"]) in declared_confirmation
    ]
    remaining_rows = [
        row for row in rows if str(row["scene_id"]) not in declared_confirmation
    ]
    observed_confirmation = {str(row["scene_id"]) for row in confirmation_rows}
    if observed_confirmation != declared_confirmation:
        raise RuntimeError(
            "declared v182b confirmation scenes are not exactly present: "
            f"missing={sorted(declared_confirmation - observed_confirmation)}"
        )
    if allow_single_class_split:
        # Smoke-only relaxation mirrors ``choose_seeded_scene_split_v182b``.
        observed = {str(row["scene_id"]) for row in remaining_rows}
        if observed != declared_training | declared_selection:
            raise RuntimeError("declared v182b scene split does not cover rows")
        training_rows = [
            row for row in remaining_rows if str(row["scene_id"]) in declared_training
        ]
        selection_rows = [
            row for row in remaining_rows if str(row["scene_id"]) in declared_selection
        ]
        if not training_rows or not selection_rows:
            raise RuntimeError("declared v182b split produced an empty partition")
    else:
        training_rows, selection_rows = partition_rows_by_declared_scene_split(
            remaining_rows,
            training_scenes=list(training_scenes),
            selection_scenes=list(selection_scenes),
        )
    return training_rows, selection_rows, confirmation_rows


def reproduce_cached_bare_baseline(
    fresh_raw: Mapping[str, torch.Tensor],
    cached: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Bare frame: the cache must be the raw frozen MTU3D output, bit for bit.

    No point-free task adapter exists in the v182b frame, so the fresh raw
    forward (which also carries the final candidate query features needed by
    the layer3->4 audit) is returned unchanged after exact verification.
    """

    for key in ("ground_logits", "decision_logits"):
        if not torch.equal(fresh_raw[key], cached[key]):
            finite = torch.isfinite(fresh_raw[key]) & torch.isfinite(cached[key])
            maximum = (
                float((fresh_raw[key][finite] - cached[key][finite]).abs().max())
                if bool(finite.any())
                else float("inf")
            )
            raise RuntimeError(
                f"raw_frozen_mtu3d does not exactly reproduce cached bare {key}; "
                f"finite_max_abs_delta={maximum}"
            )
    output = dict(fresh_raw)
    output["og3d_logits"] = output["ground_logits"]
    return output


def reproduce_cached_baseline_with_shared_task(
    fresh_raw: Mapping[str, torch.Tensor],
    cached: Mapping[str, torch.Tensor],
    *,
    shared_task_adapter: Any,
    batch: Mapping[str, Any],
    cache_contains_shared_task_logits: bool,
) -> dict[str, Any]:
    """Reproduce the exact baseline represented by one decision cache.

    Historical baseline-policy caches store raw frozen MTU3D logits and the
    trainer applies the shared point-free task adapter afterwards.  V172's
    on-policy collector necessarily runs that same task adapter to choose its
    actions and stores the resulting shared-baseline logits.  The distinction
    is explicit here so neither raw nor task-adjusted scores can be accepted
    under the wrong provenance contract.
    """

    if cache_contains_shared_task_logits:
        reproduced = shared_task_adapter.apply(
            dict(fresh_raw), batch, gate_mode="public"
        )
        source = "frozen_mtu3d_plus_shared_point_free_task_adapter"
    else:
        reproduced = dict(fresh_raw)
        source = "raw_frozen_mtu3d"
    for key in ("ground_logits", "decision_logits"):
        if not torch.equal(reproduced[key], cached[key]):
            finite = torch.isfinite(reproduced[key]) & torch.isfinite(cached[key])
            maximum = (
                float((reproduced[key][finite] - cached[key][finite]).abs().max())
                if bool(finite.any())
                else float("inf")
            )
            raise RuntimeError(
                f"{source} does not exactly reproduce cached {key}; "
                f"finite_max_abs_delta={maximum}"
            )
    if cache_contains_shared_task_logits:
        return reproduced
    return shared_task_adapter.apply(
        reproduced, batch, gate_mode="public"
    )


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
    v183_records = [row for row in records if "v183_simulated_eligible" in row]
    if v183_records:
        eligible = [row for row in v183_records if row["v183_simulated_eligible"]]
        rescue = sum(int(row["v183_simulated_rescue"]) for row in eligible)
        harm = sum(int(row["v183_simulated_harm"]) for row in eligible)
        summary.update(
            {
                "v183_simulated_eligible_count": len(eligible),
                "v183_simulated_open_count": int(
                    sum(int(row["v183_simulated_accept_point"]) for row in eligible)
                ),
                "v183_simulated_rescue_count": int(rescue),
                "v183_simulated_harm_count": int(harm),
                "v183_simulated_net_rescue_count": int(rescue - harm),
                "v183_simulated_ground_accuracy": (
                    float(np.mean([row["v183_simulated_ground_correct"] for row in eligible]))
                    if eligible
                    else 0.0
                ),
                "v183_simulated_baseline_ground_accuracy": (
                    float(np.mean([row["baseline_ground_correct"] for row in eligible]))
                    if eligible
                    else 0.0
                ),
                "v183_simulated_decision_class_change_count": int(
                    sum(
                        int(row["v183_simulated_decision_prediction_changed"])
                        for row in eligible
                    )
                ),
            }
        )
    v169_records = [row for row in records if "v169_gate_probability" in row]
    if v169_records:
        summary.update(
            {
                "v169_gate_probability_mean": float(
                    np.mean(
                        [row["v169_gate_probability"] for row in v169_records]
                    )
                ),
                "v169_hard_gate_activation_rate": float(
                    np.mean(
                        [row["v169_hard_gate_active"] for row in v169_records]
                    )
                ),
                "v169_frozen_anchor_online_action_accuracy": float(
                    np.mean(
                        [
                            row["v169_anchor_online_action_correct"]
                            for row in v169_records
                        ]
                    )
                ),
                "v169_candidate_evidence_max_abs_mean": float(
                    np.mean(
                        [
                            row["v169_candidate_evidence_max_abs"]
                            for row in v169_records
                        ]
                    )
                ),
            }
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

    from nav3r.integration.mtu3d_ptv3_ground_score_residual_v161 import (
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


def v169_candidate_only_v140_source_acceptance(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Use only source checks that v169's frozen-decision interface can act on.

    V159/v161 also required a coordinate Joint gain even though v169 never
    modifies the MTU3D decision class.  Requiring that type/decision term for
    a candidate-only product of experts rejects a geometrically specific
    source for a quantity the adapter cannot consume.  This amendment retains
    every provenance, coordinate Top1, prediction-change and loss-margin check
    and does not inspect the outer external fold.
    """

    inherited = v159_user_approved_v140_source_acceptance(report)
    checks = dict(inherited["checks"])
    inherited_joint = checks.pop("coordinate_joint_gain_at_least_2pp")
    checks["candidate_only_interface_freezes_decision_logits"] = True
    checks["coordinate_joint_source_gate_not_applicable"] = True
    return {
        "schema": "nav3r-v169-candidate-only-v140-source-acceptance/v1",
        "inherited_v159_acceptance_passed": inherited["passed"],
        "inherited_coordinate_joint_check": inherited_joint,
        "coordinate_joint_check_used_for_acceptance": False,
        "outer_external_fold_read_for_acceptance": False,
        "checks": checks,
        "passed": all(bool(value) for value in checks.values()),
        "approval_scope": (
            "candidate_local_v140_geometry_source_for_frozen_decision_"
            "within_class_product_of_experts_only"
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
            raise ValueError("v161 rescue/sparsity weights are invalid for v152")
        if args.decision_wrong_abstention_weight != 0.0:
            raise ValueError("v161 decision-wrong abstention is invalid for v152")
    elif args.fusion_mode in {"objectnav_v161", "objectnav_v169"}:
        if min(
            args.causal_hard_negative_weight,
            args.control_abstention_weight,
            args.harmful_override_weight,
            args.causal_hard_negative_margin,
            args.rescue_weight,
            args.gate_sparsity_weight,
            args.decision_wrong_abstention_weight,
        ) <= 0.0:
            raise ValueError(
                f"{args.fusion_mode} requires positive hard-negative, control-abstention, "
                "baseline-preservation, rescue, sparsity, decision-wrong "
                "abstention, and margin values"
            )
        if args.fusion_mode == "objectnav_v169" and min(
            args.expert_loss_weight, args.advantage_gate_weight
        ) <= 0.0:
            raise ValueError(
                "v169 requires positive raw expert and advantage-gate weights"
            )
        if args.fusion_mode == "objectnav_v161" and any(
            value != 0.0
            for value in (args.expert_loss_weight, args.advantage_gate_weight)
        ):
            raise ValueError("v169 expert/gate weights are invalid for v161")
    elif args.fusion_mode == "objectnav_v171":
        if args.harmful_override_weight <= 0.0:
            raise ValueError(
                "v171 requires a positive train-only baseline-preservation weight"
            )
        if any(
            value != 0.0
            for value in (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.rescue_weight,
                args.gate_sparsity_weight,
                args.decision_wrong_abstention_weight,
                args.expert_loss_weight,
                args.advantage_gate_weight,
            )
        ):
            raise ValueError(
                "v171 defers all control/gate objectives and permits only the "
                "correct-cloud ground loss plus baseline preservation"
            )
    elif args.fusion_mode == "objectnav_v172":
        if min(
            args.harmful_override_weight,
            args.rescue_weight,
            args.gate_sparsity_weight,
            args.advantage_gate_weight,
        ) <= 0.0:
            raise ValueError(
                "v172 requires positive baseline-preservation, rescue, trust-"
                "sparsity, and deployment-visible trust-classification weights"
            )
        if any(
            value != 0.0
            for value in (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.decision_wrong_abstention_weight,
                args.expert_loss_weight,
            )
        ):
            raise ValueError(
                "v172 trains only the on-policy trust layer and forbids point-"
                "source/control retraining objectives"
            )
    elif args.fusion_mode == "objectnav_v182_source":
        if args.harmful_override_weight <= 0.0:
            raise ValueError(
                "v182 source training requires positive baseline-preservation weight"
            )
        if min(args.ground_loss_weight, args.decision_loss_weight) <= 0.0:
            raise ValueError(
                "v182 source training jointly optimizes Ground and Decision"
            )
        if any(
            value != 0.0
            for value in (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.rescue_weight,
                args.gate_sparsity_weight,
                args.decision_wrong_abstention_weight,
                args.expert_loss_weight,
                args.advantage_gate_weight,
            )
        ):
            raise ValueError(
                "v182 phase-A trains only the candidate-local source and "
                "baseline-preservation objective"
            )
    elif args.fusion_mode == "objectnav_v182_gate":
        if min(
            args.harmful_override_weight,
            args.rescue_weight,
            args.gate_sparsity_weight,
            args.ground_loss_weight,
            args.decision_loss_weight,
        ) <= 0.0:
            raise ValueError(
                "v182 phase-B requires positive Ground, Decision, baseline-"
                "preservation, source-rescue and gate-sparsity weights"
            )
        if any(
            value != 0.0
            for value in (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.decision_wrong_abstention_weight,
                args.expert_loss_weight,
                args.advantage_gate_weight,
            )
        ):
            raise ValueError(
                "v182 phase-B freezes its source and forbids control/post-logit "
                "objectives"
            )
    elif args.fusion_mode in V182B_BARE_FUSION_MODES:
        # Recipe R0 keeps the v182 objective; the only relaxation is that the
        # Decision cross-entropy may be replaced by the explicit baseline
        # Decision-preservation KL term.
        if args.decision_preservation_kl_weight < 0.0:
            raise ValueError("v182b decision-preservation KL weight must be >= 0")
        if args.ground_loss_weight <= 0.0:
            raise ValueError("v182b training requires a positive Ground weight")
        if args.decision_loss_weight <= 0.0 and (
            args.decision_preservation_kl_weight <= 0.0
        ):
            raise ValueError(
                "v182b requires a positive Decision weight unless a positive "
                "--decision-preservation-kl-weight preserves the bare Decision"
            )
        if args.fusion_mode == "objectnav_v182b_source":
            if args.harmful_override_weight <= 0.0:
                raise ValueError(
                    "v182b source training requires positive baseline-preservation weight"
                )
            forbidden = (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.rescue_weight,
                args.gate_sparsity_weight,
                args.decision_wrong_abstention_weight,
                args.expert_loss_weight,
                args.advantage_gate_weight,
            )
            if any(value != 0.0 for value in forbidden):
                raise ValueError(
                    "v182b phase-A trains only the candidate-local source and "
                    "baseline-preservation objective"
                )
        else:
            if min(
                args.harmful_override_weight,
                args.rescue_weight,
                args.gate_sparsity_weight,
            ) <= 0.0:
                raise ValueError(
                    "v182b phase-B requires positive baseline-preservation, "
                    "source-rescue and gate-sparsity weights"
                )
            forbidden = (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.decision_wrong_abstention_weight,
                args.expert_loss_weight,
                args.advantage_gate_weight,
            )
            if any(value != 0.0 for value in forbidden):
                raise ValueError(
                    "v182b phase-B freezes its source and forbids control/post-logit "
                    "objectives"
                )
    elif args.fusion_mode == "objectnav_v178":
        if min(
            args.harmful_override_weight,
            args.rescue_weight,
            args.gate_sparsity_weight,
            args.decision_wrong_abstention_weight,
        ) <= 0.0:
            raise ValueError(
                "v178 requires positive baseline-preservation, rescue, early-"
                "quality sparsity and decision-wrong abstention weights"
            )
        if any(
            value != 0.0
            for value in (
                args.causal_hard_negative_weight,
                args.control_abstention_weight,
                args.expert_loss_weight,
                args.advantage_gate_weight,
            )
        ):
            raise ValueError(
                "v178 trains correct-cloud early fusion/quality only and "
                "forbids control or post-logit gate objectives"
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
            args.expert_loss_weight,
            args.advantage_gate_weight,
        )
    ):
        raise ValueError(
            "v152/v161/v169/v171/v172 train-only weights are invalid for other modes"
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
        "objectnav_v139", "objectnav_v152", "objectnav_v159", "objectnav_v161",
        "objectnav_v169", "objectnav_v170", "objectnav_v171",
        "objectnav_v172",
        "objectnav_v178",
        "objectnav_v182_source",
        "objectnav_v182_gate",
    } and (
        args.shared_task_adapter is None
    ):
        raise ValueError(
            "v139 requires the frozen shared v132 ObjectNav adapter; "
            "v152/v159/v161/v169/v170/v171/v172 require the same frozen adapter"
        )
    if args.fusion_mode == "objectnav_v44" and args.shared_task_adapter is not None:
        raise ValueError("v44 ObjectNav does not accept a VLN task adapter")
    if args.fusion_mode in V182B_BARE_FUSION_MODES and (
        args.shared_task_adapter is not None
        or args.shared_task_report is not None
        or args.allow_user_approved_shared_task_ground_shortfall
    ):
        raise ValueError(
            "objectnav_v182b_* is the bare frozen-MTU3D frame: "
            "--shared-task-adapter/--shared-task-report and the v132 override "
            "are forbidden"
        )
    v182b_teacher_class_weights = parse_teacher_class_loss_weights_v182b(
        args.teacher_class_loss_weights
    )
    v182b_teacher_class_weighting_active = (
        v182b_teacher_class_weights
        != parse_teacher_class_loss_weights_v182b(
            V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS
        )
    )
    # Canonical text so the R0 reference comparison and the report echo are
    # spelling-independent (the default string is already canonical).
    args.teacher_class_loss_weights = format_teacher_class_loss_weights_v182b(
        v182b_teacher_class_weights
    )
    v182b_only_flags = {
        "--split-seed": args.split_seed is not None,
        "--scene-split-file": args.scene_split_file is not None,
        "--teacher-class-loss-weights": v182b_teacher_class_weighting_active,
        "--confirmation-scene-count": args.confirmation_scene_count != 0,
        "--minimum-decision-index-for-loss": (
            args.minimum_decision_index_for_loss != 0
        ),
        "--decision-preservation-kl-weight": (
            args.decision_preservation_kl_weight != 0.0
        ),
        "--gradient-accumulation-rows": args.gradient_accumulation_rows != 1,
        "--checkpoint-selection v183_simulated_net_rescue": (
            args.checkpoint_selection == "v183_simulated_net_rescue"
        ),
        "--v182b-smoke-allow-single-class-split": bool(
            args.v182b_smoke_allow_single_class_split
        ),
    }
    if args.fusion_mode not in V182B_BARE_FUSION_MODES and any(
        v182b_only_flags.values()
    ):
        raise ValueError(
            "flags restricted to objectnav_v182b_* were given: "
            f"{sorted(name for name, used in v182b_only_flags.items() if used)}"
        )
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        if args.split_seed is None:
            raise ValueError("v182b requires an explicit --split-seed")
        if args.scene_split_file is not None and not args.scene_split_file.is_file():
            raise ValueError(
                f"v182b --scene-split-file does not exist: {args.scene_split_file}"
            )
        if args.confirmation_scene_count < 0:
            raise ValueError("v182b confirmation scene count must be >= 0")
        if args.minimum_decision_index_for_loss < 0:
            raise ValueError("v182b minimum decision index must be >= 0")
        if args.gradient_accumulation_rows < 1:
            raise ValueError("v182b gradient accumulation rows must be >= 1")
        if args.gradient_accumulation_rows > 1 and (
            args.steps % args.gradient_accumulation_rows != 0
            or args.selection_interval % args.gradient_accumulation_rows != 0
        ):
            raise ValueError(
                "v182b --steps and --selection-interval must be multiples of "
                "--gradient-accumulation-rows"
            )
        if args.v182b_smoke_allow_single_class_split and args.steps > 16:
            raise ValueError(
                "the v182b single-class partition relaxation is restricted to "
                "smoke runs of at most 16 steps"
            )
        if args.fusion_mode == "objectnav_v182b_gate" and (
            args.point_aux_weight != 0.0 or args.semantic_aux_weight != 0.0
        ):
            raise ValueError(
                "v182b phase-B freezes the v76/v77 auxiliary heads with the "
                "source; auxiliary weights are permitted only in phase A"
            )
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
    if args.fusion_mode in {"objectnav_v80", "objectnav_v100", "objectnav_v172", "objectnav_v178", "objectnav_v182_gate", "objectnav_v182b_gate"} and initial_pair != (
        True,
        True,
    ):
        raise ValueError("v80/v100/v172/v178 require a matched source adapter and report")
    if args.fusion_mode not in {"objectnav_v80", "objectnav_v100", "objectnav_v172", "objectnav_v178", "objectnav_v182_gate", "objectnav_v182b_gate"} and any(
        initial_pair
    ):
        raise ValueError("only v80/v100/v172/v178 accept an initial point-memory adapter")
    if args.defer_external_causal_evaluation and args.fusion_mode not in {
        "objectnav_v77", "objectnav_v98", "objectnav_v99", "objectnav_v100",
        "objectnav_v101",
        "objectnav_v152",
        "objectnav_v159",
        "objectnav_v161",
        "objectnav_v169",
        "objectnav_v170",
        "objectnav_v171",
        "objectnav_v172",
        "objectnav_v178",
        "objectnav_v182_source",
        "objectnav_v182_gate",
        "objectnav_v182b_source",
        "objectnav_v182b_gate",
    }:
        raise ValueError(
            "external causal deferral is predeclared only for the two-phase "
            "v77/v98-v101/v152 or restricted v159/v161/v169/v170/v171-smoke protocols"
        )
    if (
        args.defer_external_causal_evaluation
        and args.fusion_mode in {
            "objectnav_v159", "objectnav_v161", "objectnav_v169", "objectnav_v170",
            "objectnav_v171",
            "objectnav_v172",
            "objectnav_v178",
        }
        and not args.architecture_smoke_use_final_state
    ):
        raise ValueError(
            "v159/v161/v169/v170/v171/v172 may defer the full causal panel only in its restricted "
            "two-step architecture smoke"
        )
    if args.v172_export_advantage_probe and not (
        args.fusion_mode == "objectnav_v172"
        and args.architecture_smoke_use_final_state
        and args.steps == 2
        and args.selection_interval == 1
        and args.defer_external_causal_evaluation
    ):
        raise ValueError(
            "v172 advantage export is restricted to the two-step train-only "
            "architecture diagnostic"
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
    if args.fusion_mode == "objectnav_v169" and args.raw_gate_warmup_steps != 0:
        raise ValueError(
            "v169 trains its raw expert through an explicit loss and forbids "
            "a public raw-gate warmup"
        )
    if args.architecture_smoke_use_final_state and not (
        args.fusion_mode in {
            "objectnav_v159", "objectnav_v161", "objectnav_v169", "objectnav_v170",
            "objectnav_v171",
            "objectnav_v172",
            "objectnav_v178",
            "objectnav_v182_source",
            "objectnav_v182_gate",
            "objectnav_v182b_source",
            "objectnav_v182b_gate",
        }
        and args.steps == 2
        and args.selection_interval == 1
    ):
        raise ValueError(
            "architecture-smoke final-state persistence is restricted to the "
            "two-step v159/v161/v169/v170/v171/v172 audit"
        )
    if args.v170_fast_baseline_correct_zero_only and (
        args.fusion_mode not in {"objectnav_v170", "objectnav_v171", "objectnav_v172", "objectnav_v178", "objectnav_v182_source", "objectnav_v182_gate", "objectnav_v182b_source", "objectnav_v182b_gate"}
    ):
        raise ValueError("the fast three-condition panel is restricted to v170/v171")
    if args.fusion_mode in {"objectnav_v170", "objectnav_v171", "objectnav_v172", "objectnav_v178", "objectnav_v182_source", "objectnav_v182_gate"} and (
        args.point_aux_weight != 0.0 or args.semantic_aux_weight != 0.0
    ):
        raise ValueError(
            "v170/v171/v172/v178 consume semantics inside early point tokens and forbid auxiliary logits"
        )
    if args.fusion_mode in {"objectnav_v171", "objectnav_v172", "objectnav_v178"} and args.decision_loss_weight != 0.0:
        raise ValueError("v171/v172/v178 preserve decision logits and require decision-loss-weight=0")
    if args.fusion_mode in V182B_BARE_FUSION_MODES and (
        args.multi_positive_ground_loss != "listwise"
        or args.checkpoint_selection
        not in {"ground_preservation", "v183_simulated_net_rescue"}
        or args.selection_scene_count < 1
    ):
        raise ValueError(
            "v182b requires the predeclared positive-mass/listwise objective, "
            "ground_preservation (R0) or v183_simulated_net_rescue checkpoint "
            "selection, and >= 1 scene-disjoint selection scene"
        )
    if args.fusion_mode in {
        "objectnav_v139", "objectnav_v159", "objectnav_v161", "objectnav_v169",
        "objectnav_v170",
        "objectnav_v171",
        "objectnav_v172",
        "objectnav_v178",
        "objectnav_v182_source",
        "objectnav_v182_gate",
    } and (
        args.multi_positive_ground_loss != "listwise"
        or args.checkpoint_selection
        != (
            "ground_preservation"
            if args.fusion_mode in {
                "objectnav_v161", "objectnav_v169", "objectnav_v170",
                "objectnav_v171",
                "objectnav_v172",
                "objectnav_v178",
                "objectnav_v182_source",
                "objectnav_v182_gate",
            }
            else "loss"
        )
        or args.maximum_decisions_per_scene != 96
        or args.selection_scene_count != 29
    ):
        raise ValueError(
            "v139/v159/v161/v169/v170/v171/v172/v178 require the predeclared positive-mass/listwise objective, "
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
    from nav3r.integration.mtu3d_ptv3_ground_score_residual_v161 import (
        MTU3DPTV3GroundScoreResidualV161System,
        V161_ADAPTER_SCHEMA,
        configure_frozen_v161_training,
    )
    from nav3r.integration.mtu3d_ptv3_selective_poe_v169 import (
        MTU3DPTV3SelectiveProductOfExpertsV169System,
        V169_ADAPTER_SCHEMA,
        configure_frozen_v169_training,
    )
    from nav3r.integration.mtu3d_ptv3_early_token_srt_v170 import (
        MTU3DPTV3EarlyTokenSRTV170System,
        V170_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_early_token_ground_v171 import (
        MTU3DPTV3EarlyTokenGroundV171System,
        V171_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_onpolicy_trust_v172 import (
        MTU3DPTV3OnPolicyTrustV172System,
        V172_ADAPTER_SCHEMA,
        configure_frozen_v172_training,
        load_frozen_v171_early_token_source,
    )
    from nav3r.integration.mtu3d_ptv3_early_quality_gate_v178 import (
        MTU3DPTV3EarlyQualityGroundV178System,
        V178_ADAPTER_SCHEMA,
        load_v171_source_into_v178,
    )
    from nav3r.integration.mtu3d_ptv3_layer34_quality_gate_v182 import (
        MTU3DPTV3Layer34QualityV182System,
        V182_SOURCE_SCHEMA,
        V182_ADAPTER_SCHEMA,
        V182_GATE_PARAMETER_FRAGMENTS,
        configure_v182_gate_training,
        configure_v182_source_training,
        load_frozen_v182_source,
        v182_source_state,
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

    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        # Bare frame: confirmation-scene decision caches are reserved for one
        # external evaluation.  Every cache the trainer opens goes through
        # ``load_decision`` (or the provenance audit below, which is limited
        # to training/selection rows), so this wrapper turns the isolation
        # claim into a hard guarantee.
        _load_decision_unguarded = load_decision

        def load_decision(row, device, *extra, **keywords):  # type: ignore[no-redef]
            if str(row["training_cache_path"]) in v182b_confirmation_cache_paths:
                raise RuntimeError(
                    "v182b confirmation-scene decision cache must not be opened "
                    f"by the trainer: {row['training_cache_path']}"
                )
            return _load_decision_unguarded(row, device, *extra, **keywords)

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
    v169_source_acceptance = None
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
            "objectnav_v161": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
            ),
            "objectnav_v169": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
            ),
        }[args.fusion_mode]
        if ranker_report.get("schema") != expected_ranker_report_schema:
            raise ValueError("point-ranker report schema/fusion mode mismatch")
        if args.fusion_mode in {"objectnav_v159", "objectnav_v161"}:
            v159_source_acceptance = v159_user_approved_v140_source_acceptance(
                ranker_report
            )
            if not v159_source_acceptance["passed"]:
                raise RuntimeError(
                    f"{args.fusion_mode} refuses v140 because its user-approved geometry "
                    f"source acceptance failed: {v159_source_acceptance}"
                )
        elif args.fusion_mode == "objectnav_v169":
            v169_source_acceptance = (
                v169_candidate_only_v140_source_acceptance(ranker_report)
            )
            if not v169_source_acceptance["passed"]:
                raise RuntimeError(
                    "objectnav_v169 refuses v140 because its candidate-only "
                    f"source acceptance failed: {v169_source_acceptance}"
                )
        elif not ranker_report["best_selection"]["strict_information_gate"]["passed"]:
            raise RuntimeError("v44/v60 refuses a ranker that failed its information gate")
        if ranker_report.get("formal_validation_touched") is not False:
            raise RuntimeError("point ranker touched formal task validation")
        if args.fusion_mode in {
            "objectnav_v44", "objectnav_v139", "objectnav_v152",
            "objectnav_v159",
            "objectnav_v161",
            "objectnav_v169",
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
        elif args.fusion_mode in {
            "objectnav_v159", "objectnav_v161", "objectnav_v169"
        }:
            ranker_causal_specificity_gate = {
                "schema": "nav3r-v159-v140-geometry-source-gate/v1",
                "passed": True,
                "required_at_source": True,
                "user_approved_source_acceptance": (
                    v169_source_acceptance
                    if args.fusion_mode == "objectnav_v169"
                    else v159_source_acceptance
                ),
                "full_v140_strict_gate_relabelled_as_passed": False,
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
            "objectnav_v161": (
                "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
            ),
            "objectnav_v169": (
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
                raise RuntimeError(
                    "v159/v161/v169 checkpoint variant/objective drifted"
                )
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
    # V172/v178 are deliberately trained on states visited by already frozen
    # point policies.  The generic loader remains baseline-only for every
    # other mode; the stricter schema, SHA, no-coordinate and post-action
    # checks run immediately below after these rows become readable.
    all_rows = read_labels(
        args.label,
        allowed_rollout_policies=(
            {"frozen_v171_point_policy"}
            if args.fusion_mode == "objectnav_v172"
            else (
                {"frozen_v175_bounded_source_policy"}
                if args.fusion_mode in {
                    "objectnav_v178", "objectnav_v182_source", "objectnav_v182_gate"
                }
                else (
                    {V182B_ROLLOUT_POLICY}
                    if args.fusion_mode in V182B_BARE_FUSION_MODES
                    else None
                )
            )
        ),
    )
    teacher_label_schemas = sorted({str(row["schema"]) for row in all_rows})
    v172_onpolicy_label_acceptance = None
    v178_onpolicy_label_acceptance = None
    v182_onpolicy_label_acceptance = None
    v182b_cache_provenance_audit = None
    v182b_phase_a_recipe = None
    v182b_confirmation_cache_paths: set[str] = set()
    if args.fusion_mode == "objectnav_v172":
        assert args.initial_point_memory_adapter is not None
        assert args.shared_task_adapter is not None
        expected_point_sha = sha256_file(args.initial_point_memory_adapter)
        expected_task_sha = sha256_file(args.shared_task_adapter)
        checks = {
            "teacher_schema_is_official_v86": teacher_label_schemas
            == ["nav3r-objectnav-training-teacher/v86"],
            "official_hm3d_train_only": all(
                row.get("split") == "train"
                and row.get("training_collection_role") == "official_train"
                for row in all_rows
            ),
            "frozen_v171_rollout_policy_only": all(
                row.get("rollout_policy") == "frozen_v171_point_policy"
                for row in all_rows
            ),
            "teacher_computed_after_action_and_never_controls_rollout": all(
                row.get("computed_after_policy_decision") is True
                and row.get("used_to_control_rollout") is False
                and row.get("teacher_coordinates_used_for_control") is False
                for row in all_rows
            ),
            "goal_coordinates_absent": all(
                row.get("goal_coordinates_in_training_cache") is False
                and row.get("teacher_coordinates_in_label_artifact") is False
                for row in all_rows
            ),
            "collector_uses_exact_frozen_v171_source": all(
                row.get("collector_point_adapter_sha256") == expected_point_sha
                for row in all_rows
            ),
            "collector_uses_exact_shared_task_baseline": all(
                row.get("collector_shared_task_adapter_sha256")
                == expected_task_sha
                for row in all_rows
            ),
        }
        v172_onpolicy_label_acceptance = {
            "schema": "nav3r-v172-onpolicy-label-acceptance/v1",
            "row_count": len(all_rows),
            "rollout_policy": "frozen_v171_point_policy",
            "checks": checks,
            "passed": all(checks.values()),
        }
        if not v172_onpolicy_label_acceptance["passed"]:
            raise RuntimeError(
                f"v172 refuses non-causal or off-policy labels: {checks}"
            )
    elif args.fusion_mode == "objectnav_v178":
        assert args.initial_point_memory_adapter is not None
        assert args.shared_task_adapter is not None
        expected_point_sha = sha256_file(args.initial_point_memory_adapter)
        expected_task_sha = sha256_file(args.shared_task_adapter)
        checks = {
            "teacher_schema_is_official_v86": teacher_label_schemas
            == ["nav3r-objectnav-training-teacher/v86"],
            "official_hm3d_train_only": all(
                row.get("split") == "train"
                and row.get("training_collection_role") == "official_train"
                for row in all_rows
            ),
            "frozen_v175_bounded_rollout_policy_only": all(
                row.get("rollout_policy")
                == "frozen_v175_bounded_source_policy"
                for row in all_rows
            ),
            "teacher_computed_after_action_and_never_controls_rollout": all(
                row.get("computed_after_policy_decision") is True
                and row.get("used_to_control_rollout") is False
                and row.get("teacher_coordinates_used_for_control") is False
                for row in all_rows
            ),
            "goal_coordinates_absent": all(
                row.get("goal_coordinates_in_training_cache") is False
                and row.get("teacher_coordinates_in_label_artifact") is False
                for row in all_rows
            ),
            "collector_uses_exact_frozen_v175_source": all(
                row.get("collector_point_adapter_sha256") == expected_point_sha
                for row in all_rows
            ),
            "collector_uses_exact_shared_task_baseline": all(
                row.get("collector_shared_task_adapter_sha256")
                == expected_task_sha
                for row in all_rows
            ),
        }
        v178_onpolicy_label_acceptance = {
            "schema": "nav3r-v178-bounded-onpolicy-label-acceptance/v1",
            "row_count": len(all_rows),
            "rollout_policy": "frozen_v175_bounded_source_policy",
            "checks": checks,
            "passed": all(checks.values()),
        }
        if not v178_onpolicy_label_acceptance["passed"]:
            raise RuntimeError(
                f"v178 refuses non-causal or off-policy labels: {checks}"
            )
    elif args.fusion_mode in {"objectnav_v182_source", "objectnav_v182_gate"}:
        assert args.shared_task_adapter is not None
        expected_task_sha = sha256_file(args.shared_task_adapter)
        collector_point_shas = sorted(
            {
                str(row.get("collector_point_adapter_sha256"))
                for row in all_rows
                if row.get("collector_point_adapter_sha256")
            }
        )
        checks = {
            "teacher_schema_is_official_v86": teacher_label_schemas
            == ["nav3r-objectnav-training-teacher/v86"],
            "official_hm3d_train_only": all(
                row.get("split") == "train"
                and row.get("training_collection_role") == "official_train"
                for row in all_rows
            ),
            "frozen_v175_rollout_policy_only": all(
                row.get("rollout_policy") == "frozen_v175_bounded_source_policy"
                for row in all_rows
            ),
            "teacher_computed_after_action_and_never_controls_rollout": all(
                row.get("computed_after_policy_decision") is True
                and row.get("used_to_control_rollout") is False
                and row.get("teacher_coordinates_used_for_control") is False
                for row in all_rows
            ),
            "goal_coordinates_absent": all(
                row.get("goal_coordinates_in_training_cache") is False
                and row.get("teacher_coordinates_in_label_artifact") is False
                for row in all_rows
            ),
            "collector_point_policy_provenance_present": len(
                collector_point_shas
            ) == 1,
            "collector_uses_exact_shared_task_baseline": all(
                row.get("collector_shared_task_adapter_sha256")
                == expected_task_sha
                for row in all_rows
            ),
        }
        v182_onpolicy_label_acceptance = {
            "schema": "nav3r-v182-source-label-acceptance/v1",
            "row_count": len(all_rows),
            "rollout_policy": "frozen_v175_bounded_source_policy",
            "collector_point_adapter_sha256": (
                collector_point_shas[0] if len(collector_point_shas) == 1 else None
            ),
            "labels_used_only_after_policy_action": True,
            "checks": checks,
            "passed": all(checks.values()),
        }
        if not v182_onpolicy_label_acceptance["passed"]:
            raise RuntimeError(
                f"v182 refuses non-causal or unprovenanced labels: {checks}"
            )
    elif args.fusion_mode in V182B_BARE_FUSION_MODES:
        # Bare frame: the collector was the raw frozen MTU3D policy.  No point
        # adapter and no shared task adapter may appear in the provenance.
        assert args.shared_task_adapter is None
        rollout_policies = sorted(
            {str(row.get("rollout_policy")) for row in all_rows}
        )
        checks = {
            "teacher_schema_is_official_v86": teacher_label_schemas
            == ["nav3r-objectnav-training-teacher/v86"],
            "official_hm3d_train_only": all(
                row.get("split") == "train"
                and row.get("training_collection_role") == "official_train"
                for row in all_rows
            ),
            "frozen_mtu3d_baseline_rollout_policy_only": rollout_policies
            == [V182B_ROLLOUT_POLICY],
            "teacher_computed_after_action_and_never_controls_rollout": all(
                row.get("computed_after_policy_decision") is True
                and row.get("used_to_control_rollout") is False
                and row.get("teacher_coordinates_used_for_control") is False
                for row in all_rows
            ),
            "goal_coordinates_absent": all(
                row.get("goal_coordinates_in_training_cache") is False
                and row.get("teacher_coordinates_in_label_artifact") is False
                for row in all_rows
            ),
            # Provenance must be DECLARED absent: a row lacking the key is
            # unprovenanced, not bare.
            "collector_point_adapter_declared_absent": all(
                "collector_point_adapter_sha256" in row
                and row["collector_point_adapter_sha256"] is None
                for row in all_rows
            ),
            "collector_shared_task_adapter_declared_absent": all(
                "collector_shared_task_adapter_sha256" in row
                and row["collector_shared_task_adapter_sha256"] is None
                for row in all_rows
            ),
        }
        v182_onpolicy_label_acceptance = {
            "schema": "nav3r-v182b-bare-label-acceptance/v1",
            "reference_frame": V182B_REFERENCE_FRAME,
            "row_count": len(all_rows),
            "rollout_policy": V182B_ROLLOUT_POLICY,
            "observed_rollout_policies": rollout_policies,
            "collector_point_adapter_sha256": None,
            "collector_shared_task_adapter_sha256": None,
            "labels_used_only_after_policy_action": True,
            "checks": checks,
            "passed": all(checks.values()),
        }
        if not v182_onpolicy_label_acceptance["passed"]:
            raise RuntimeError(
                f"v182b refuses non-bare, non-causal or unprovenanced labels: {checks}"
            )
    rows = cap_rows_per_scene_episode_balanced(
        all_rows, args.maximum_decisions_per_scene
    )
    external_rows: list[dict[str, Any]] = []
    confirmation_rows: list[dict[str, Any]] = []
    v182b_minimum_decision_index_filter = None
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        if args.fold_count != 1 or args.fold_index != 0:
            raise ValueError("v182b uses the single seeded scene partition only")
        expected_v182b_protocol_head = {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": int(args.selection_scene_count),
            "external_split": None,
            "confirmation_scene_count": int(args.confirmation_scene_count),
            "split_seed": int(args.split_seed),
        }
        if args.fusion_mode == "objectnav_v182b_source" and (
            args.scene_split_file is not None
        ):
            # E3b/E4b: the explicit split file replaces the seeded shuffle;
            # --split-seed is recorded as informational only.
            (
                training_rows,
                selection_rows,
                confirmation_rows,
                split_protocol,
            ) = partition_rows_by_explicit_v182b_scene_split(
                rows,
                split=load_explicit_scene_split_file_v182b(args.scene_split_file),
                selection_scene_count=args.selection_scene_count,
                confirmation_scene_count=args.confirmation_scene_count,
                split_seed=args.split_seed,
                allow_single_class_split=bool(
                    args.v182b_smoke_allow_single_class_split
                ),
            )
        elif args.fusion_mode == "objectnav_v182b_source":
            (
                training_rows,
                selection_rows,
                confirmation_rows,
                split_protocol,
            ) = choose_seeded_scene_split_v182b(
                rows,
                selection_scene_count=args.selection_scene_count,
                confirmation_scene_count=args.confirmation_scene_count,
                split_seed=args.split_seed,
                allow_single_class_split=bool(
                    args.v182b_smoke_allow_single_class_split
                ),
            )
        else:
            # Phase B reuses phase A's declared partition exactly: the same
            # seed/counts must be requested and the declared scene lists must
            # cover the rows one-to-one (generalizes the historical 116/29
            # check to "matches the source report's declared counts/lists").
            assert args.initial_point_memory_report is not None
            source_partition_report = json.loads(
                args.initial_point_memory_report.read_text(encoding="utf-8")
            )
            source_split_protocol = source_partition_report.get("split_protocol")
            if not isinstance(source_split_protocol, dict) or any(
                source_split_protocol.get(key) != value
                for key, value in expected_v182b_protocol_head.items()
            ):
                raise RuntimeError(
                    "v182b phase-B source report does not declare the requested "
                    f"seeded split: expected {expected_v182b_protocol_head}, "
                    f"declared {source_split_protocol}"
                )
            declared = {
                name: source_partition_report.get(name)
                for name in (
                    "training_scenes", "selection_scenes", "confirmation_scenes"
                )
            }
            if any(not isinstance(value, list) for value in declared.values()):
                raise RuntimeError(
                    "v182b phase-B source report lacks declared scene identities"
                )
            declared_partition_rule = source_split_protocol.get(
                "scene_partition_rule"
            )
            if args.scene_split_file is not None:
                explicit_split = load_explicit_scene_split_file_v182b(
                    args.scene_split_file
                )
                if (
                    declared_partition_rule != V182B_EXPLICIT_SCENE_SPLIT_RULE
                    or source_split_protocol.get("scene_split_file_sha256")
                    != explicit_split["sha256"]
                ):
                    raise RuntimeError(
                        "v182b phase-B --scene-split-file does not match the "
                        "phase-A declared split (rule/SHA256): phase A declared "
                        f"{declared_partition_rule!r} / "
                        f"{source_split_protocol.get('scene_split_file_sha256')!r}, "
                        f"given {explicit_split['sha256']!r}"
                    )
                if any(
                    sorted(explicit_split[name]) != sorted(declared[name])
                    for name in V182B_SCENE_SPLIT_LIST_KEYS
                ):
                    raise RuntimeError(
                        "v182b phase-B split file lists differ from the phase-A "
                        "declared scene lists"
                    )
            elif declared_partition_rule == V182B_EXPLICIT_SCENE_SPLIT_RULE:
                raise RuntimeError(
                    "v182b phase A used an explicit scene split file; phase B "
                    "must receive the same --scene-split-file"
                )
            if (
                len(declared["selection_scenes"]) != args.selection_scene_count
                or len(declared["confirmation_scenes"])
                != args.confirmation_scene_count
                or len(declared["training_scenes"]) < 1
            ):
                raise RuntimeError(
                    "v182b phase-B declared scene counts differ from the request"
                )
            training_rows, selection_rows, confirmation_rows = (
                partition_rows_by_declared_v182b_scene_split(
                    rows,
                    training_scenes=declared["training_scenes"],
                    selection_scenes=declared["selection_scenes"],
                    confirmation_scenes=declared["confirmation_scenes"],
                    allow_single_class_split=bool(
                        args.v182b_smoke_allow_single_class_split
                    ),
                )
            )
            split_protocol = dict(source_split_protocol)
        if args.minimum_decision_index_for_loss > 0:
            threshold = int(args.minimum_decision_index_for_loss)
            before = (len(training_rows), len(selection_rows))
            training_rows = [
                row for row in training_rows
                if int(row["decision_index"]) >= threshold
            ]
            selection_rows = [
                row for row in selection_rows
                if int(row["decision_index"]) >= threshold
            ]
            if not training_rows or not selection_rows:
                raise RuntimeError(
                    "v182b minimum decision index left an empty train/selection set"
                )
            if not args.v182b_smoke_allow_single_class_split and any(
                _decision_classes(part) != {0, 1}
                for part in (training_rows, selection_rows)
            ):
                raise RuntimeError(
                    "v182b minimum decision index removed a decision class"
                )
            v182b_minimum_decision_index_filter = {
                "rule": "decision_index_at_least_threshold_else_zero_loss",
                "threshold": threshold,
                "training_rows_before": before[0],
                "training_rows_after": len(training_rows),
                "selection_rows_before": before[1],
                "selection_rows_after": len(selection_rows),
                "confirmation_rows_filtered": False,
            }
    elif args.fusion_mode in {"objectnav_v172", "objectnav_v178", "objectnav_v182_gate"}:
        if args.fold_count != 1 or args.fold_index != 0:
            raise ValueError(f"{args.fusion_mode} must preserve the source single-fold split")
        assert args.initial_point_memory_report is not None
        source_partition_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        source_split_protocol = source_partition_report.get("split_protocol")
        if not isinstance(source_split_protocol, dict) or source_split_protocol != {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": args.selection_scene_count,
            "external_split": None,
        }:
            raise RuntimeError(
                f"{args.fusion_mode} source report does not declare the requested immutable split"
            )
        source_training_scenes = source_partition_report.get("training_scenes")
        source_selection_scenes = source_partition_report.get("selection_scenes")
        if not isinstance(source_training_scenes, list) or not isinstance(
            source_selection_scenes, list
        ):
            raise RuntimeError(f"{args.fusion_mode} source report lacks declared scene identities")
        if len(source_training_scenes) != 116 or len(source_selection_scenes) != 29:
            raise RuntimeError(f"{args.fusion_mode} source split is not the accepted 116/29 partition")
        training_rows, selection_rows = partition_rows_by_declared_scene_split(
            rows,
            training_scenes=source_training_scenes,
            selection_scenes=source_selection_scenes,
        )
        split_protocol = dict(source_split_protocol)
    elif args.fold_count > 1:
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
    confirmation_scene_set = {str(row["scene_id"]) for row in confirmation_rows}
    if any(confirmation_scene_set & part for part in split_sets):
        raise RuntimeError("v182b confirmation scenes overlap train/selection")
    v182b_teacher_class_loss_weight_filter = None
    v182b_teacher_class_row_counts = None
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        # Row counts per teacher class (decision_label 1 = object, 0 =
        # frontier) are always echoed; the filter below runs only when a
        # class weight differs from 1.0 so recipe R0 stays untouched.
        def _count_by_teacher_class(part: list[dict[str, Any]]) -> dict[str, int]:
            counts = {name: 0 for name in V182B_TEACHER_CLASS_NAMES}
            for row in part:
                counts[V182B_TEACHER_CLASS_BY_DECISION_LABEL[
                    1 if int(row["decision_label"]) == 1 else 0
                ]] += 1
            return counts

        v182b_teacher_class_row_counts = {
            "training_rows": _count_by_teacher_class(training_rows),
            "selection_rows_before_teacher_class_filter": (
                _count_by_teacher_class(selection_rows)
            ),
        }
        if v182b_teacher_class_weighting_active:
            zero_weight_classes = sorted(
                name
                for name, weight in v182b_teacher_class_weights.items()
                if weight == 0.0
            )
            selection_before = len(selection_rows)
            kept_selection_rows = [
                row
                for row in selection_rows
                if v182b_teacher_class_weights[teacher_class_name_v182b(row)] > 0.0
            ]
            for row in training_rows:
                teacher_class_name_v182b(row)  # strict label/target_kind agreement
            if not kept_selection_rows:
                raise RuntimeError(
                    "v182b teacher-class loss weights left an empty selection set"
                )
            positive_labels = {
                label
                for label, name in V182B_TEACHER_CLASS_BY_DECISION_LABEL.items()
                if v182b_teacher_class_weights[name] > 0.0
            }
            if not args.v182b_smoke_allow_single_class_split and (
                _decision_classes(kept_selection_rows) != positive_labels
            ):
                raise RuntimeError(
                    "v182b selection rows lack a positively weighted teacher class"
                )
            kept_scenes = {str(row["scene_id"]) for row in kept_selection_rows}
            selection_rows = kept_selection_rows
            v182b_teacher_class_loss_weight_filter = {
                "rule": (
                    "selection_rows_of_zero_weight_teacher_classes_removed_from_"
                    "selection_metrics_training_rows_kept_with_zero_ground_weight"
                ),
                "teacher_class_loss_weights": dict(v182b_teacher_class_weights),
                "zero_weight_classes": zero_weight_classes,
                "selection_rows_before": int(selection_before),
                "selection_rows_after": len(selection_rows),
                "selection_rows_after_by_teacher_class": (
                    _count_by_teacher_class(selection_rows)
                ),
                "selection_scenes_without_weighted_rows": sorted(
                    split_sets[1] - kept_scenes
                ),
                "training_rows_filtered": False,
                "training_rows_with_zero_loss_weight": int(
                    sum(
                        v182b_teacher_class_row_counts["training_rows"][name]
                        for name in zero_weight_classes
                    )
                ),
                "confirmation_rows_filtered": False,
                "applied_after": (
                    "minimum_decision_index_filter_and_declared_scene_lists"
                ),
            }
        # Audit the decision-cache provenance of every row the trainer may
        # read (training + selection rows after every filter).  Confirmation
        # caches are NOT opened here: their provenance is checked by the
        # external confirmation evaluator.  Storages are memory-mapped so only
        # metadata is materialized; the bitwise raw-MTU3D reproduction of
        # every consumed baseline is enforced separately by ``shared_baseline``.
        v182b_confirmation_cache_paths = {
            str(row["training_cache_path"]) for row in confirmation_rows
        }
        audited_rows = list(training_rows) + list(selection_rows)
        if any(
            str(row["training_cache_path"]) in v182b_confirmation_cache_paths
            for row in audited_rows
        ):
            raise RuntimeError("v182b confirmation caches leaked into train/selection")
        expected_frozen = {
            "mtu3d_stage2": sha256_file(args.stage2_checkpoint),
            "sonata_ptv3": sha256_file(args.sonata_checkpoint),
        }
        cache_failures: list[dict[str, Any]] = []
        for row in audited_rows:
            cache_path = Path(str(row["training_cache_path"]))
            try:
                payload = torch.load(
                    cache_path, map_location="cpu", weights_only=False, mmap=True
                )
            except (RuntimeError, TypeError, ValueError):
                payload = torch.load(
                    cache_path, map_location="cpu", weights_only=False
                )
            frozen = payload.get("frozen_checkpoint_sha256") or {}
            row_checks = {
                "schema": payload.get("schema")
                == "nav3r-online-candidate-local-decision-cache/v26",
                "rollout_policy": payload.get("rollout_policy")
                == V182B_ROLLOUT_POLICY,
                "collector_point_adapter_declared_absent": (
                    "collector_point_adapter_sha256" in payload
                    and payload["collector_point_adapter_sha256"] is None
                ),
                "collector_shared_task_adapter_declared_absent": (
                    "collector_shared_task_adapter_sha256" in payload
                    and payload["collector_shared_task_adapter_sha256"] is None
                ),
                "baseline_logits_source_raw": payload.get(
                    "baseline_logits_source"
                ) == "raw_frozen_mtu3d_or_declared_collection_policy",
                "captured_before_policy_decision": payload.get(
                    "captured_before_policy_decision"
                ) is True,
                "goal_coordinates_absent": payload.get(
                    "goal_coordinates_in_artifact"
                ) is False,
                "frozen_checkpoint_identity": all(
                    frozen.get(name) == value
                    for name, value in expected_frozen.items()
                ),
            }
            if not all(row_checks.values()):
                cache_failures.append(
                    {
                        "training_cache_path": str(cache_path),
                        "failed": sorted(
                            name for name, ok in row_checks.items() if not ok
                        ),
                    }
                )
            del payload
        v182b_cache_provenance_audit = {
            "schema": "nav3r-v182b-decision-cache-provenance-audit/v1",
            "audited_row_count": len(audited_rows),
            "audited_training_row_count": len(training_rows),
            "audited_selection_row_count": len(selection_rows),
            "confirmation_row_count": len(confirmation_rows),
            "confirmation_caches_opened": False,
            "expected_rollout_policy": V182B_ROLLOUT_POLICY,
            "expected_baseline_logits_source": (
                "raw_frozen_mtu3d_or_declared_collection_policy"
            ),
            "expected_frozen_checkpoint_sha256": expected_frozen,
            "failure_count": len(cache_failures),
            "failures": cache_failures[:16],
            "passed": not cache_failures,
        }
        if cache_failures:
            raise RuntimeError(
                "v182b decision caches carry non-bare provenance: "
                f"{cache_failures[:4]}"
            )
    training_rows_before_joint_filter = len(training_rows)
    joint_aligned_training_filter = None
    v161_online_aligned_training_filter = None
    v161_decision_wrong_training_rows: list[dict[str, Any]] = []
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
        and args.fusion_mode not in {
            "objectnav_v182_source", "objectnav_v182_gate",
            "objectnav_v182b_source", "objectnav_v182b_gate",
        }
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
    v172_source_adapter_sha256 = None
    v172_source_report_sha256 = None
    v172_source_load = None
    v172_source_report = None
    v172_embedded_source_state = None
    v178_source_adapter_sha256 = None
    v178_source_report_sha256 = None
    v178_source_load = None
    v178_source_report = None
    v178_embedded_v171_source_state = None
    v182_source_adapter_sha256 = None
    v182_source_report_sha256 = None
    v182_source_load = None
    v182_embedded_source_state = None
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
    elif args.fusion_mode == "objectnav_v161":
        assert isinstance(
            ranker, CandidateLocalPTV3GeometricShellRankerV140
        )
        assert ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3GroundScoreResidualV161System(
            CachedFrozenPTV3(),
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            hidden_rank=16,
        ).to(device)
        trainable_report = configure_frozen_v161_training(system)
    elif args.fusion_mode == "objectnav_v169":
        assert isinstance(
            ranker, CandidateLocalPTV3GeometricShellRankerV140
        )
        assert ranker_checkpoint_sha256 is not None
        system = MTU3DPTV3SelectiveProductOfExpertsV169System(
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
        trainable_report = configure_frozen_v169_training(system)
    elif args.fusion_mode == "objectnav_v170":
        system = MTU3DPTV3EarlyTokenSRTV170System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            lora_rank=8,
            lora_alpha=8.0,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v171":
        system = MTU3DPTV3EarlyTokenGroundV171System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            lora_rank=8,
            lora_alpha=8.0,
        ).to(device)
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v172":
        assert args.initial_point_memory_adapter is not None
        assert args.initial_point_memory_report is not None
        v172_source_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        if (
            v172_source_report.get("schema")
            != "nav3r-mtu3d-ptv3-early-token-ground-training/v171"
            or v172_source_report.get("status") != "pass"
            or v172_source_report.get("fusion_mode") != "objectnav_v171"
            or v172_source_report.get("formal_validation_touched") is not False
        ):
            raise RuntimeError("v172 source report is not an accepted train-only v171")
        source_payload = torch.load(
            args.initial_point_memory_adapter,
            map_location="cpu",
            weights_only=False,
        )
        if source_payload.get("schema") != V171_ADAPTER_SCHEMA:
            raise RuntimeError("v172 source checkpoint schema is not v171")
        expected_source_hashes = {
            "mtu3d_stage2_checkpoint_sha256": sha256_file(
                args.stage2_checkpoint
            ),
            "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
            "shared_task_adapter_sha256": shared_task_adapter_sha256,
            "shared_task_report_sha256": shared_task_report_sha256,
        }
        for key, expected in expected_source_hashes.items():
            if source_payload.get(key) != expected:
                raise RuntimeError(f"v172 frozen v171 source hash drifted: {key}")
        if source_payload.get("split_protocol") != split_protocol:
            raise RuntimeError(
                "v172 trust split must exactly preserve the frozen v171 source split"
            )
        if sorted(v172_source_report.get("selection_scenes") or []) != sorted(
            split_sets[1]
        ) or sorted(v172_source_report.get("training_scenes") or []) != sorted(
            split_sets[0]
        ):
            raise RuntimeError(
                "v172 on-policy train/selection scene identities drifted from v171"
            )
        v172_source_adapter_sha256 = sha256_file(
            args.initial_point_memory_adapter
        )
        v172_source_report_sha256 = sha256_file(
            args.initial_point_memory_report
        )
        if v172_source_report.get("adapter_checkpoint_sha256") != (
            v172_source_adapter_sha256
        ):
            raise RuntimeError("v172 source v171 adapter/report SHA mismatch")
        v172_embedded_source_state = {
            name: value.detach().cpu().clone()
            for name, value in source_payload["state_dict"].items()
        }
        system = MTU3DPTV3OnPolicyTrustV172System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            lora_rank=8,
            lora_alpha=8.0,
            trust_hidden_dim=32,
        ).to(device)
        v172_source_load = load_frozen_v171_early_token_source(
            system, source_payload["state_dict"]
        )
        trainable_report = configure_frozen_v172_training(system)
    elif args.fusion_mode == "objectnav_v178":
        assert args.initial_point_memory_adapter is not None
        assert args.initial_point_memory_report is not None
        v178_source_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        if (
            v178_source_report.get("schema")
            != "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172"
            or v178_source_report.get("status") != "phase1_ready"
            or v178_source_report.get("fusion_mode") != "objectnav_v172"
            or v178_source_report.get("formal_validation_touched") is not False
        ):
            raise RuntimeError(
                "v178 source report is not the accepted train-only v172 bounded source"
            )
        source_payload = torch.load(
            args.initial_point_memory_adapter,
            map_location="cpu",
            weights_only=False,
        )
        if source_payload.get("schema") != V172_ADAPTER_SCHEMA:
            raise RuntimeError("v178 collector/source checkpoint schema is not v172")
        expected_source_hashes = {
            "mtu3d_stage2_checkpoint_sha256": sha256_file(
                args.stage2_checkpoint
            ),
            "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
            "shared_task_adapter_sha256": shared_task_adapter_sha256,
            "shared_task_report_sha256": shared_task_report_sha256,
        }
        for key, expected in expected_source_hashes.items():
            if source_payload.get(key) != expected:
                raise RuntimeError(f"v178 frozen source hash drifted: {key}")
        if source_payload.get("split_protocol") != split_protocol:
            raise RuntimeError(
                "v178 train split must exactly preserve the bounded source split"
            )
        if sorted(v178_source_report.get("selection_scenes") or []) != sorted(
            split_sets[1]
        ) or sorted(v178_source_report.get("training_scenes") or []) != sorted(
            split_sets[0]
        ):
            raise RuntimeError(
                "v178 bounded on-policy scene identities drifted from its source"
            )
        v178_source_adapter_sha256 = sha256_file(
            args.initial_point_memory_adapter
        )
        v178_source_report_sha256 = sha256_file(
            args.initial_point_memory_report
        )
        if v178_source_report.get("adapter_checkpoint_sha256") != (
            v178_source_adapter_sha256
        ):
            raise RuntimeError("v178 source v172 adapter/report SHA mismatch")
        embedded = source_payload.get("frozen_v171_early_token_source")
        if not isinstance(embedded, Mapping) or not isinstance(
            embedded.get("state_dict"), Mapping
        ):
            raise RuntimeError("v178 v172 source lacks embedded frozen v171 state")
        v178_embedded_v171_source_state = {
            name: value.detach().cpu().clone()
            for name, value in embedded["state_dict"].items()
        }
        system = MTU3DPTV3EarlyQualityGroundV178System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            lora_rank=8,
            lora_alpha=8.0,
            quality_hidden_dim=32,
        ).to(device)
        v178_source_load = load_v171_source_into_v178(
            system, embedded["state_dict"]
        )
        trainable_report = configure_frozen_candidate_memory_training(system)
    elif args.fusion_mode == "objectnav_v182_source":
        system = MTU3DPTV3Layer34QualityV182System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
            quality_rank=16,
            quality_hidden_dim=32,
        ).to(device)
        trainable_report = configure_v182_source_training(system)
    elif args.fusion_mode == "objectnav_v182_gate":
        assert args.initial_point_memory_adapter is not None
        assert args.initial_point_memory_report is not None
        source_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        if (
            source_report.get("schema")
            != "nav3r-mtu3d-ptv3-layer34-candidate-source-training/v182"
            or source_report.get("status") != "phase1_ready"
            or source_report.get("fusion_mode") != "objectnav_v182_source"
            or source_report.get("formal_hm3d_validation_touched") is not False
            or source_report.get("final_causal_evaluation") is not None
        ):
            raise RuntimeError("v182 gate source report is not an accepted phase-A source")
        v182_source_adapter_sha256 = sha256_file(
            args.initial_point_memory_adapter
        )
        v182_source_report_sha256 = sha256_file(
            args.initial_point_memory_report
        )
        if source_report.get("adapter_checkpoint_sha256") != (
            v182_source_adapter_sha256
        ):
            raise RuntimeError("v182 phase-A adapter/report SHA mismatch")
        source_payload = torch.load(
            args.initial_point_memory_adapter,
            map_location="cpu",
            weights_only=False,
        )
        if source_payload.get("schema") != V182_SOURCE_SCHEMA:
            raise RuntimeError("v182 phase-B source checkpoint schema drifted")
        expected_source_hashes = {
            "mtu3d_stage2_checkpoint_sha256": sha256_file(
                args.stage2_checkpoint
            ),
            "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
            "shared_task_adapter_sha256": shared_task_adapter_sha256,
            "shared_task_report_sha256": shared_task_report_sha256,
            "teacher_label_sha256": teacher_label_sha256,
        }
        for key, expected in expected_source_hashes.items():
            if source_payload.get(key) != expected:
                raise RuntimeError(f"v182 frozen source hash drifted: {key}")
        if source_payload.get("split_protocol") != split_protocol:
            raise RuntimeError("v182 phase-B split drifted from phase-A source")
        v182_embedded_source_state = {
            name: value.detach().cpu().clone()
            for name, value in source_payload["state_dict"].items()
        }
        system = MTU3DPTV3Layer34QualityV182System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
            quality_rank=16,
            quality_hidden_dim=32,
        ).to(device)
        v182_source_load = load_frozen_v182_source(
            system, v182_embedded_source_state
        )
        trainable_report = configure_v182_gate_training(system)
    elif args.fusion_mode == "objectnav_v182b_source":
        assert shared_task_adapter is None
        system = MTU3DPTV3Layer34QualityV182System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
            quality_rank=16,
            quality_hidden_dim=32,
        ).to(device)
        trainable_report = configure_v182_source_training(system)
    elif args.fusion_mode == "objectnav_v182b_gate":
        assert shared_task_adapter is None
        assert args.initial_point_memory_adapter is not None
        assert args.initial_point_memory_report is not None
        source_report = json.loads(
            args.initial_point_memory_report.read_text(encoding="utf-8")
        )
        if (
            source_report.get("schema") != V182B_SOURCE_REPORT_SCHEMA
            or source_report.get("status") != "phase1_ready"
            or source_report.get("fusion_mode") != "objectnav_v182b_source"
            or source_report.get("reference_frame") != V182B_REFERENCE_FRAME
            or source_report.get("shared_point_free_task_adapter_used") is not False
            or source_report.get("formal_hm3d_validation_touched") is not False
            or source_report.get("final_causal_evaluation") is not None
        ):
            raise RuntimeError(
                "v182b gate source report is not an accepted bare phase-A source"
            )
        v182b_phase_a_recipe = source_report.get("v182b_recipe")
        if not isinstance(v182b_phase_a_recipe, dict):
            raise RuntimeError("v182b gate source report lacks v182b_recipe")
        v182_source_adapter_sha256 = sha256_file(
            args.initial_point_memory_adapter
        )
        v182_source_report_sha256 = sha256_file(
            args.initial_point_memory_report
        )
        if source_report.get("adapter_checkpoint_sha256") != (
            v182_source_adapter_sha256
        ):
            raise RuntimeError("v182b phase-A adapter/report SHA mismatch")
        source_payload = torch.load(
            args.initial_point_memory_adapter,
            map_location="cpu",
            weights_only=False,
        )
        if (
            source_payload.get("schema") != V182_SOURCE_SCHEMA
            or source_payload.get("reference_frame") != V182B_REFERENCE_FRAME
        ):
            raise RuntimeError(
                "v182b phase-B source checkpoint schema/reference frame drifted"
            )
        expected_source_hashes = {
            "mtu3d_stage2_checkpoint_sha256": sha256_file(
                args.stage2_checkpoint
            ),
            "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
            "shared_task_adapter_sha256": None,
            "shared_task_report_sha256": None,
            "teacher_label_sha256": teacher_label_sha256,
        }
        for key, expected in expected_source_hashes.items():
            if source_payload.get(key) != expected:
                raise RuntimeError(f"v182b frozen source hash drifted: {key}")
        if source_payload.get("split_protocol") != split_protocol:
            raise RuntimeError("v182b phase-B split drifted from phase-A source")
        v182_embedded_source_state = {
            name: value.detach().cpu().clone()
            for name, value in source_payload["state_dict"].items()
        }
        system = MTU3DPTV3Layer34QualityV182System(
            CachedFrozenPTV3(),
            navigation_model,
            point_feature_dim=1088,
            semantic_feature_dim=768,
            layer_index=2,
            attention_rank=64,
            lora_rank=8,
            quality_rank=16,
            quality_hidden_dim=32,
        ).to(device)
        v182_source_load = load_frozen_v182_source(
            system, v182_embedded_source_state
        )
        trainable_report = configure_v182_gate_training(system)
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
    v172_frozen_v171_source_before = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.layers.")
            }
        )
        if args.fusion_mode == "objectnav_v172"
        else None
    )
    v182_frozen_quality_gate_before = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.")
                and any(
                    fragment in name
                    for fragment in V182_GATE_PARAMETER_FRAGMENTS
                )
            }
        )
        if args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}
        else None
    )
    v182_frozen_source_before = (
        tensor_state_sha256(v182_source_state(system))
        if args.fusion_mode in {"objectnav_v182_gate", "objectnav_v182b_gate"}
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
    elif args.fusion_mode == "objectnav_v161":
        gate_parameters = [system.point_memory_adapter.scale_raw]
        bridge_parameters = [
            *system.point_memory_adapter.content_down.parameters(),
            *system.point_memory_adapter.condition_down.parameters(),
            *system.point_memory_adapter.score_up.parameters(),
            *system.point_memory_adapter.gate_down.parameters(),
            *system.point_memory_adapter.gate_up.parameters(),
        ]
    elif args.fusion_mode == "objectnav_v169":
        gate_parameters = [
            system.point_memory_adapter.evidence_scale_raw,
            *system.point_memory_adapter.advantage_down.parameters(),
            *system.point_memory_adapter.advantage_up.parameters(),
        ]
        bridge_parameters = [
            *system.point_memory_adapter.query_down.parameters(),
            *system.point_memory_adapter.point_key.parameters(),
            *system.point_memory_adapter.semantic_key.parameters(),
            *system.point_memory_adapter.geometry_key.parameters(),
            *system.point_memory_adapter.geometry_point_down.parameters(),
            *system.point_memory_adapter.geometry_value_up.parameters(),
            *system.point_memory_adapter.expert_down.parameters(),
            *system.point_memory_adapter.expert_up.parameters(),
        ]
    elif args.fusion_mode == "objectnav_v172":
        gate_parameters = [system.point_memory_adapter.trust_scale_raw]
        bridge_parameters = [
            *system.point_memory_adapter.trust_down.parameters(),
            *system.point_memory_adapter.trust_up.parameters(),
        ]
    elif args.fusion_mode == "objectnav_v178":
        gate_parameters = []
        bridge_parameters = []
        for layer in system.point_memory_adapter.layers.values():
            gate_parameters.extend(
                [
                    layer.gate_raw,
                    *layer.quality_down.parameters(),
                    *layer.quality_up.parameters(),
                ]
            )
            quality_parameter_ids = {
                id(parameter)
                for parameter in (
                    *layer.quality_down.parameters(),
                    *layer.quality_up.parameters(),
                )
            }
            bridge_parameters.extend(
                parameter
                for name, parameter in layer.named_parameters()
                if name != "gate_raw" and id(parameter) not in quality_parameter_ids
            )
    elif args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}:
        gate_parameters = []
        bridge_parameters = [
            parameter
            for parameter in system.point_memory_adapter.parameters()
            if parameter.requires_grad
        ]
    elif args.fusion_mode in {"objectnav_v182_gate", "objectnav_v182b_gate"}:
        gate_parameters = [
            parameter
            for name, parameter in system.point_memory_adapter.named_parameters()
            if parameter.requires_grad and ".quality_score_up." in f".{name}"
        ]
        gate_parameter_ids = {id(parameter) for parameter in gate_parameters}
        bridge_parameters = [
            parameter
            for parameter in system.point_memory_adapter.parameters()
            if parameter.requires_grad and id(parameter) not in gate_parameter_ids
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
        args.fusion_mode not in {
            "objectnav_v80", "objectnav_v100", "objectnav_v182_source",
            "objectnav_v182b_source",
        }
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
            "objectnav_v161",
            "objectnav_v169",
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
            "objectnav_v161",
            "objectnav_v169",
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
            if args.fusion_mode in {"objectnav_v161", "objectnav_v169"}:
                output["decision_index"] = torch.tensor(
                    [int(row["decision_index"])],
                    dtype=torch.long,
                    device=device,
                )
        elif args.fusion_mode == "objectnav_v172":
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

    v172_cached_baseline_contract = (
        {
            "schema": "nav3r-v172-cached-shared-baseline-contract/v1",
            "cache_logit_source": (
                "frozen_mtu3d_plus_shared_point_free_task_adapter"
            ),
            "raw_mtu3d_compared_directly_to_cache": False,
            "shared_task_reproduction_exact": True,
            "checked_forward_count": 0,
        }
        if args.fusion_mode == "objectnav_v172"
        else None
    )
    v178_cached_baseline_contract = (
        {
            "schema": "nav3r-v178-cached-shared-baseline-contract/v1",
            "cache_logit_source": (
                "frozen_mtu3d_plus_shared_point_free_task_adapter"
            ),
            "raw_mtu3d_compared_directly_to_cache": False,
            "shared_task_reproduction_exact": True,
            "checked_forward_count": 0,
        }
        if args.fusion_mode == "objectnav_v178"
        else None
    )

    v182b_cached_baseline_contract = (
        {
            "schema": "nav3r-v182b-cached-bare-baseline-contract/v1",
            "reference_frame": V182B_REFERENCE_FRAME,
            "cache_logit_source": "raw_frozen_mtu3d",
            "shared_point_free_task_adapter_applied": False,
            "task_residual_added_to_point_output": False,
            "raw_mtu3d_compared_directly_to_cache": True,
            "raw_reproduction_exact": True,
            "checked_forward_count": 0,
        }
        if args.fusion_mode in V182B_BARE_FUSION_MODES
        else None
    )

    @torch.no_grad()
    def shared_baseline(
        batch: Mapping[str, Any], cached: Mapping[str, torch.Tensor]
    ) -> dict[str, Any]:
        if v182b_cached_baseline_contract is not None:
            # Bare frame: recompute the raw frozen MTU3D forward, require it to
            # reproduce the cached bare baseline bit for bit, and hand back the
            # fresh output (with final query features) untouched by any adapter.
            fresh = system.navigation_model(clone_tensors(batch))
            output = reproduce_cached_bare_baseline(fresh, cached)
            v182b_cached_baseline_contract["checked_forward_count"] += 1
            return output
        if shared_task_adapter is None:
            return dict(cached)
        fresh = system.navigation_model(clone_tensors(batch))
        output = reproduce_cached_baseline_with_shared_task(
            fresh,
            cached,
            shared_task_adapter=shared_task_adapter,
            batch=batch,
            cache_contains_shared_task_logits=(
                args.fusion_mode in {
                    "objectnav_v172", "objectnav_v178", "objectnav_v182_source",
                    "objectnav_v182_gate",
                }
            ),
        )
        if v172_cached_baseline_contract is not None:
            v172_cached_baseline_contract["checked_forward_count"] += 1
        if v178_cached_baseline_contract is not None:
            v178_cached_baseline_contract["checked_forward_count"] += 1
        return output

    def point_output(
        batch: Mapping[str, Any],
        memory: Mapping[str, Any],
        baseline: Mapping[str, Any],
        *,
        gate_mode: str | None = None,
    ) -> dict[str, Any]:
        # Phase-A v182 trains and selects the candidate-local source with the
        # zero-initialized quality gate deliberately bypassed.  An explicit
        # gate_mode remains available for the dynamic public-zero audit.
        if gate_mode is None:
            gate_mode = (
                "raw" if args.fusion_mode == "objectnav_v182_source"
                or args.fusion_mode == "objectnav_v182b_source"
                else "public"
            )
        output = system.forward_public_from_local_memory(
            batch,
            memory,
            baseline_output=baseline,
            gate_mode=gate_mode,
        )
        if shared_task_adapter is not None and args.fusion_mode in {
            "objectnav_v171", "objectnav_v178"
        }:
            # Ground receives the same frozen point-free task residual as the
            # baseline.  Decision already equals the complete shared baseline
            # and must not receive that residual a second time.
            output["ground_logits"] = (
                output["ground_logits"] + baseline["mtu3d_task_ground_delta"]
            )
            output["og3d_logits"] = output["ground_logits"]
            output["decision_logits"] = baseline["decision_logits"]
            output["nav3r_shared_point_free_task_delta"] = True
            output[
                "v171_decision_logits_exact_shared_baseline"
                if args.fusion_mode == "objectnav_v171"
                else "v178_decision_logits_exact_shared_baseline"
            ] = torch.equal(
                output["decision_logits"], baseline["decision_logits"]
            )
        elif shared_task_adapter is not None and args.fusion_mode not in {
            "objectnav_v161", "objectnav_v169", "objectnav_v172", "objectnav_v178"
        }:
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

    if args.fusion_mode in {
        "objectnav_v161", "objectnav_v169", "objectnav_v171", "objectnav_v172",
        "objectnav_v178",
    }:
        # Teacher labels are used only here, on official train rows, to split
        # task optimization from an abstention regularizer.  The deployed
        # adapter reproduces the online branch from decision logits,
        # candidate availability and decision_index; it never reads this
        # correctness label.
        all_v161_training_rows = list(training_rows)
        aligned_rows: list[dict[str, Any]] = []
        wrong_rows: list[dict[str, Any]] = []
        identity_digest = hashlib.sha256()
        wrong_identity_digest = hashlib.sha256()
        with torch.no_grad():
            for row in all_v161_training_rows:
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
                    aligned_rows.append(row)
                    identity_digest.update(identity)
                else:
                    wrong_rows.append(row)
                    wrong_identity_digest.update(identity)
        if not aligned_rows or not wrong_rows:
            raise RuntimeError(
                f"{args.fusion_mode} online decision train split is degenerate"
            )
        retained_classes = {int(row["decision_label"]) for row in aligned_rows}
        if retained_classes != {0, 1}:
            raise RuntimeError(
                f"{args.fusion_mode} online-aligned train rows lack a class"
            )
        training_rows = aligned_rows
        v161_decision_wrong_training_rows = wrong_rows
        v161_online_aligned_training_filter = {
            "schema": (
                "nav3r-v169-online-action-aligned-training-filter/v1"
                if args.fusion_mode == "objectnav_v169"
                else (
                    "nav3r-v172-onpolicy-trust-online-aligned-training-filter/v1"
                    if args.fusion_mode == "objectnav_v172"
                    else (
                        "nav3r-v178-bounded-onpolicy-early-quality-training-filter/v1"
                        if args.fusion_mode == "objectnav_v178"
                        else (
                            "nav3r-v171-ground-only-online-aligned-training-filter/v1"
                            if args.fusion_mode == "objectnav_v171"
                            else "nav3r-v161-online-action-aligned-training-filter/v1"
                        )
                    )
                )
            ),
            "online_decision_rule": (
                "official_hm3d_online_forced_frontier_through_index3_then_"
                "decision_probability_with_candidate_availability"
            ),
            "teacher_label_used_at_deployment": False,
            "task_rows_rule": "online_predicted_class_equals_teacher_class",
            "decision_wrong_rows_role": (
                "excluded_because_exact_frozen_decision_cannot_rescue_action"
                if args.fusion_mode in {"objectnav_v171", "objectnav_v172"}
                else "train_only_zero_residual_abstention"
            ),
            "rows_before": len(all_v161_training_rows),
            "task_rows_after": len(training_rows),
            "decision_wrong_abstention_rows": len(wrong_rows),
            "task_row_share": len(training_rows) / len(all_v161_training_rows),
            "task_identity_sha256": identity_digest.hexdigest(),
            "decision_wrong_identity_sha256": wrong_identity_digest.hexdigest(),
            "selection_rows_filtered": False,
            "external_rows_filtered": False,
        }

    # The bare frame replays the deployed v183 arbitration on every selection
    # record so that ``--checkpoint-selection v183_simulated_net_rescue`` can
    # pick the state that the runtime rule would actually let through.  The
    # rule implementation is imported from the deployment module verbatim.
    v183_simulation_enabled = args.fusion_mode in V182B_BARE_FUSION_MODES
    if v183_simulation_enabled:
        from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import (
            V183_FRONTIER_MARGIN_THRESHOLD,
            V183_LAST_FORCED_FRONTIER_DECISION_INDEX,
            V183_RULE_SCHEMA,
            apply_v183_active_class_safe_arbitration,
        )

        if V183_LAST_FORCED_FRONTIER_DECISION_INDEX + 1 != (
            V183_SIMULATED_FIRST_ELIGIBLE_DECISION_INDEX
        ):
            raise RuntimeError("v183 forced-frontier horizon drifted from v182b")
        v183_simulation_contract = {
            "schema": "nav3r-v182b-simulated-v183-selection/v1",
            "rule_schema": V183_RULE_SCHEMA,
            "rule_source": (
                "nav3r.integration.mtu3d_ptv3_active_class_safe_v183."
                "apply_v183_active_class_safe_arbitration"
            ),
            "first_eligible_decision_index": (
                V183_SIMULATED_FIRST_ELIGIBLE_DECISION_INDEX
            ),
            "frontier_margin_threshold": float(V183_FRONTIER_MARGIN_THRESHOLD),
            "rescue_definition": (
                "baseline_teacher_class_top1_wrong_and_arbitrated_point_top1_right"
            ),
            "harm_definition": (
                "baseline_teacher_class_top1_right_and_arbitrated_point_top1_wrong"
            ),
            "decision_logits_published": "exact_bare_baseline",
            # Which point path feeds the simulated rule: phase A has no
            # trained gate (raw candidate-local source, as it trains), phase B
            # simulates the deployed public quality-gated output.
            "simulated_point_output_gate_mode": (
                "raw"
                if args.fusion_mode == "objectnav_v182b_source"
                else "public"
            ),
            "simulated_point_path": (
                "phase_A_raw_candidate_local_source_gate_bypassed"
                if args.fusion_mode == "objectnav_v182b_source"
                else "phase_B_public_quality_gated_output_as_deployed"
            ),
        }
    else:
        v183_simulation_contract = None

    @torch.no_grad()
    def v183_simulated_record(
        batch: Mapping[str, Any],
        baseline: Mapping[str, Any],
        output: Mapping[str, Any],
        targets: Mapping[str, torch.Tensor],
        *,
        decision_index: int,
        baseline_ground_correct: bool,
    ) -> dict[str, Any]:
        arbitrated = apply_v183_active_class_safe_arbitration(
            batch=batch,
            baseline_output=baseline,
            point_output=output,
            decision_index=decision_index,
        )
        accept = bool(arbitrated["nav3r_v183_accept_point_branch"].reshape(-1)[0])
        arbitrated_ground = grounding_metrics(
            arbitrated["ground_logits"], batch, targets
        )
        arbitrated_correct = bool(arbitrated_ground["ground_correct"])
        eligible = decision_index >= V183_SIMULATED_FIRST_ELIGIBLE_DECISION_INDEX
        return {
            "v183_simulated_eligible": eligible,
            "v183_simulated_accept_point": accept,
            "v183_simulated_ground_correct": int(arbitrated_correct),
            "v183_simulated_rescue": int(
                eligible and not baseline_ground_correct and arbitrated_correct
            ),
            "v183_simulated_harm": int(
                eligible and baseline_ground_correct and not arbitrated_correct
            ),
            "v183_simulated_decision_prediction_changed": bool(
                arbitrated["nav3r_v183_point_decision_prediction_changed"]
                .reshape(-1)[0]
            ),
            "v183_simulated_online_choose_object": bool(
                arbitrated["nav3r_v183_online_choose_object"].reshape(-1)[0]
            ),
            "v183_simulated_active_top2_margin": float(
                arbitrated["nav3r_v183_active_top2_margin"].reshape(-1)[0]
            ),
            "v183_simulated_decision_logits_exact_baseline": torch.equal(
                arbitrated["decision_logits"], baseline["decision_logits"]
            ),
        }

    def v182b_selection_history_fields(
        selection: Mapping[str, Any]
    ) -> dict[str, Any]:
        if not v183_simulation_enabled:
            return {}
        return {
            "selection_v183_simulated_eligible_count": selection.get(
                "v183_simulated_eligible_count"
            ),
            "selection_v183_simulated_open_count": selection.get(
                "v183_simulated_open_count"
            ),
            "selection_v183_simulated_rescue_count": selection.get(
                "v183_simulated_rescue_count"
            ),
            "selection_v183_simulated_harm_count": selection.get(
                "v183_simulated_harm_count"
            ),
            "selection_v183_simulated_net_rescue_count": selection.get(
                "v183_simulated_net_rescue_count"
            ),
            "selection_v183_simulated_ground_accuracy": selection.get(
                "v183_simulated_ground_accuracy"
            ),
            "selection_v183_simulated_baseline_ground_accuracy": selection.get(
                "v183_simulated_baseline_ground_accuracy"
            ),
        }

    @torch.no_grad()
    def evaluate_correct_metrics(
        rows_for_split: list[dict[str, Any]],
        *,
        gate_mode: str | None = None,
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
                    "identity": (
                        f"{row['episode_identity_sha256']}:"
                        f"{int(row['decision_index'])}"
                    ),
                    "scene": str(row["scene_id"]),
                    "decision_index": int(row["decision_index"]),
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
            if v183_simulation_enabled:
                record.update(
                    v183_simulated_record(
                        batch, baseline, output, targets,
                        decision_index=int(row["decision_index"]),
                        baseline_ground_correct=bool(
                            baseline_ground["ground_correct"]
                        ),
                    )
                )
            if args.v172_export_advantage_probe:
                names = output.get("v172_advantage_probe_feature_names")
                features = output.get("v172_advantage_probe_features")
                if names is None or not torch.is_tensor(features):
                    raise RuntimeError("v172 advantage probe features are absent")
                record.update(
                    {
                        "v172_advantage_probe_feature_names": list(names),
                        "v172_advantage_probe_features": features.detach()
                        .float()
                        .cpu()
                        .reshape(-1)
                        .tolist(),
                        "v172_rescue_label": bool(
                            not baseline_action["online_action_correct"]
                            and action["online_action_correct"]
                        ),
                        "v172_harm_label": bool(
                            baseline_action["online_action_correct"]
                            and not action["online_action_correct"]
                        ),
                    }
                )
            if "v169_gate_probability" in output:
                anchor_action = online_action_metrics(
                    output["v169_anchor_ground_logits"],
                    output["decision_logits"],
                    batch,
                    targets,
                    decision_index=int(row["decision_index"]),
                )
                record.update(
                    {
                        "v169_gate_probability": float(
                            output["v169_gate_probability"].reshape(-1)[0].cpu()
                        ),
                        "v169_hard_gate_active": int(
                            bool(output["v169_hard_gate"].any().item())
                        ),
                        "v169_anchor_online_action_correct": anchor_action[
                            "online_action_correct"
                        ],
                        "v169_anchor_online_candidate_prediction": anchor_action[
                            "online_candidate_prediction"
                        ],
                        "v169_candidate_evidence_max_abs": float(
                            output["v169_candidate_evidence"].abs().max().cpu()
                        ),
                        "v169_public_fusion_scale": float(
                            system.public_fusion_scale().detach().cpu()
                        ),
                    }
                )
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
        summary = condition_summary(records)
        if args.v172_export_advantage_probe and gate_mode == "raw":
            summary["v172_advantage_probe_records"] = records
        return summary

    @torch.no_grad()
    def evaluate_causal(rows_for_split: list[dict[str, Any]]) -> dict[str, Any]:
        system.eval()
        conditions_evaluated = (
            ("baseline", "correct", "ptv3_backbone_zero")
            if args.v170_fast_baseline_correct_zero_only
            else CONDITIONS
        )
        wrong = {
            name: build_wrong_mapping(rows_for_split, replica)
            for replica, name in enumerate(
                ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3"), start=1
            )
        }
        records = {condition: [] for condition in conditions_evaluated}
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
            for condition in conditions_evaluated:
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
                if "v169_gate_probability" in output:
                    anchor_action = online_action_metrics(
                        output["v169_anchor_ground_logits"],
                        output["decision_logits"],
                        batch,
                        targets,
                        decision_index=int(row["decision_index"]),
                    )
                    record.update(
                        {
                            "v169_gate_probability": float(
                                output["v169_gate_probability"]
                                .reshape(-1)[0]
                                .cpu()
                            ),
                            "v169_hard_gate_active": int(
                                bool(output["v169_hard_gate"].any().item())
                            ),
                            "v169_anchor_online_action_correct": anchor_action[
                                "online_action_correct"
                            ],
                            "v169_anchor_online_candidate_prediction": (
                                anchor_action["online_candidate_prediction"]
                            ),
                            "v169_candidate_evidence_max_abs": float(
                                output["v169_candidate_evidence"]
                                .abs()
                                .max()
                                .cpu()
                            ),
                            "v169_public_fusion_scale": float(
                                system.public_fusion_scale().detach().cpu()
                            ),
                        }
                    )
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
            for condition in conditions_evaluated
        }
        paired = {
            condition: paired_scene_bootstrap(
                records["correct"],
                records[condition],
                seed=CONTROL_SEED + offset,
            )
            for offset, condition in enumerate(
                tuple(name for name in conditions_evaluated if name != "correct"),
                start=1,
            )
        }
        correct = summaries["correct"]
        baseline_summary = summaries["baseline"]
        if args.v170_fast_baseline_correct_zero_only:
            gates = {
                "fold_protocol_only_not_final_efficacy_gate": True,
                "exactly_baseline_correct_and_ptv3_zero_evaluated": (
                    conditions_evaluated
                    == ("baseline", "correct", "ptv3_backbone_zero")
                ),
                "ptv3_zero_exact_cached_baseline_every_record": (
                    zero_exact == len(rows_for_split)
                ),
                "paired_condition_identities_and_scenes_match": all(
                    int(paired[name]["scene_count"]) > 0 for name in paired
                ),
                "wrong_and_shuffle_controls_deferred_until_online_gain": True,
            }
            gates["passed"] = all(gates.values())
            return {
                "record_count": len(rows_for_split),
                "conditions_evaluated": list(conditions_evaluated),
                "conditions": summaries,
                "paired_causal_effects": paired,
                "strict_bridge_gate": gates,
                "records": records,
            }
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
        if args.fusion_mode in {"objectnav_v161", "objectnav_v169"}:
            # A single outer fold is not an efficacy gate.  The pre-registered
            # Ground/rescue/coordinate/bootstrap thresholds are applied only
            # after concatenating all three outer folds and all three seeds.
            gates = {
                "fold_protocol_only_not_final_efficacy_gate": True,
                "ptv3_zero_exact_cached_baseline_every_record": (
                    zero_exact == len(rows_for_split)
                ),
                "decision_logits_exact_baseline_all_conditions_every_record": all(
                    summaries[name].get(
                        "decision_logits_exact_baseline_every_record"
                    )
                    is True
                    for name in CONDITIONS
                ),
                "paired_condition_identities_and_scenes_match": all(
                    int(paired[name]["scene_count"]) > 0
                    for name in paired
                ),
                "outer_fold_not_used_for_training_or_checkpoint_selection": True,
            }
        gates["passed"] = all(gates.values())
        return {
            "record_count": len(rows_for_split),
            "conditions_evaluated": list(conditions_evaluated),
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
            recomputed = (
                shared_baseline(batch, cached)
                if args.fusion_mode in {
                    "objectnav_v172", "objectnav_v178", "objectnav_v182_source",
                    "objectnav_v182_gate",
                    "objectnav_v182b_source", "objectnav_v182b_gate",
                }
                else system.navigation_model(clone_tensors(batch))
            )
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

    v182b_step0_bare_reference_audit = None
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        # Before any optimizer step: with the local PTv3 memory zeroed, both the
        # raw source path and the public path must reproduce the cached bare
        # baseline bit for bit, and the zero-initialized public quality gate
        # must reproduce it even with the real local memory.  In phase A the
        # raw path is a seeded random projection and is reported only.
        probe_rows = selection_rows[: min(4, len(selection_rows))]
        step0_checks = {
            "ptv3_zero_raw_ground_exact_cached_bare_baseline": True,
            "ptv3_zero_raw_decision_exact_cached_bare_baseline": True,
            "ptv3_zero_public_ground_exact_cached_bare_baseline": True,
            "ptv3_zero_public_decision_exact_cached_bare_baseline": True,
            "zero_initialized_public_gate_ground_exact_cached_bare_baseline": True,
            "zero_initialized_public_gate_decision_exact_cached_bare_baseline": True,
            "no_task_residual_key_in_point_output": True,
        }
        correct_raw_exact = []
        with torch.no_grad():
            for probe_index, probe_row in enumerate(probe_rows):
                probe_batch, probe_local, _, probe_cached = load_decision(
                    probe_row, device
                )
                probe_baseline = shared_baseline(probe_batch, probe_cached)
                zero_memory = controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, probe_index,
                )
                correct_memory = controlled_local(
                    "correct", probe_local, probe_row, probe_batch,
                    selection_rows, {}, probe_index,
                )
                zero_raw = point_output(
                    probe_batch, zero_memory, probe_baseline, gate_mode="raw"
                )
                zero_public = point_output(
                    probe_batch, zero_memory, probe_baseline, gate_mode="public"
                )
                correct_public = point_output(
                    probe_batch, correct_memory, probe_baseline, gate_mode="public"
                )
                correct_raw = point_output(
                    probe_batch, correct_memory, probe_baseline, gate_mode="raw"
                )
                for name, candidate in (
                    ("ptv3_zero_raw", zero_raw),
                    ("ptv3_zero_public", zero_public),
                    ("zero_initialized_public_gate", correct_public),
                ):
                    step0_checks[f"{name}_ground_exact_cached_bare_baseline"] &= (
                        torch.equal(
                            candidate["ground_logits"], probe_cached["ground_logits"]
                        )
                    )
                    step0_checks[f"{name}_decision_exact_cached_bare_baseline"] &= (
                        torch.equal(
                            candidate["decision_logits"],
                            probe_cached["decision_logits"],
                        )
                    )
                    step0_checks["no_task_residual_key_in_point_output"] &= (
                        "nav3r_shared_point_free_task_delta" not in candidate
                        and "mtu3d_task_ground_delta" not in candidate
                    )
                correct_raw_exact.append(
                    torch.equal(
                        correct_raw["ground_logits"], probe_cached["ground_logits"]
                    )
                    and torch.equal(
                        correct_raw["decision_logits"],
                        probe_cached["decision_logits"],
                    )
                )
        v182b_step0_bare_reference_audit = {
            "schema": "nav3r-v182b-step0-bare-reference-audit/v1",
            "reference_frame": V182B_REFERENCE_FRAME,
            "probe_row_count": len(probe_rows),
            "probe_identities": [
                f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
                for row in probe_rows
            ],
            "cached_baseline_is_raw_frozen_mtu3d_exact_on_selection": (
                baseline_exact == len(selection_rows)
            ),
            "shared_task_adapter_absent": shared_task_adapter is None,
            **step0_checks,
            "step0_correct_raw_exact_cached_bare_baseline_every_probe": all(
                correct_raw_exact
            ),
            "note": (
                "phase A raw source is a seeded random projection at step 0; "
                "phase B raw source is the frozen trained phase-A source; the "
                "deployed (public) path is exact bare baseline at step 0 in both"
            ),
        }
        v182b_step0_bare_reference_audit["passed"] = all(
            bool(value)
            for name, value in step0_checks.items()
        ) and bool(
            v182b_step0_bare_reference_audit[
                "cached_baseline_is_raw_frozen_mtu3d_exact_on_selection"
            ]
            and v182b_step0_bare_reference_audit["shared_task_adapter_absent"]
        )
        if not v182b_step0_bare_reference_audit["passed"]:
            raise RuntimeError(
                "v182b step-0 bare reference audit failed: "
                f"{v182b_step0_bare_reference_audit}"
            )

    initial_state = trainable_state(system)
    best_state = copy.deepcopy(initial_state)
    def checkpoint_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
        if args.checkpoint_selection == "loss":
            return (-float(metrics["mean_loss"]),)
        if args.checkpoint_selection == "v183_simulated_net_rescue":
            # Highest simulated deployed net rescue on decision_index >= 4
            # selection rows, then arbitrated Ground accuracy, then lower
            # correct-cloud selection loss.
            return (
                float(metrics["v183_simulated_net_rescue_count"]),
                float(metrics["v183_simulated_ground_accuracy"]),
                -float(metrics["mean_loss"]),
            )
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
    # Diagnose the frozen early-token source independently of the conservative
    # public trust threshold.  ``raw`` here means the v172 bounded source delta
    # is always enabled when local evidence exists; it does not alter training,
    # checkpoint selection, or any formal validation data.
    v172_always_open_bounded_source_selection = (
        evaluate_correct_metrics(selection_rows, gate_mode="raw")
        if args.fusion_mode == "objectnav_v172"
        else None
    )
    v172_always_open_bounded_source_training_probe = (
        evaluate_correct_metrics(training_rows, gate_mode="raw")
        if args.fusion_mode == "objectnav_v172"
        and args.v172_export_advantage_probe
        else None
    )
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
    # Phase A exists to learn the candidate-local PTv3 source projections.
    # Its raw step-0 output is a seeded random projection, not a trained
    # adapter, so it is retained in ``history`` for diagnostics but cannot be
    # selected as the deployable source.  The launcher already requires
    # ``best_step > 0``; excluding step 0 here makes checkpoint selection
    # consistent with that frozen-integrity contract.  Other modes retain
    # their historical step-0 eligibility unchanged.
    best_key = (
        None
        if args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}
        else checkpoint_key(initial_selection)
    )
    best_step = 0
    # Best TRAINED (step > 0) candidate under the same key, recorded for the
    # v182b null-result diagnostics; never used for selection.
    v182b_best_trained_key = None
    v182b_best_trained_step = None
    history = [
        {
            "step": 0,
            **v182b_selection_history_fields(initial_selection),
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
    wrong_decision_order = (
        torch.randperm(
            len(v161_decision_wrong_training_rows), generator=generator
        ).tolist()
        if args.fusion_mode in {"objectnav_v161", "objectnav_v169", "objectnav_v178"}
        else []
    )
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
    if args.fusion_mode in {"objectnav_v161", "objectnav_v169"}:
        train_control_names = (
            "candidate_binding_shuffle",
            "coordinate_shuffle",
            "wrong_scene_1",
        )
    training_wrong = (
        {
            name: build_wrong_mapping(training_rows, replica)
            for replica, name in enumerate(
                ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3"), start=1
            )
        }
        if args.fusion_mode in {"objectnav_v152", "objectnav_v161", "objectnav_v169"}
        else {}
    )
    train_hard_negative_steps = 0
    harmful_override_penalty_steps = 0
    v161_rescue_emphasis_steps = 0
    v161_decision_wrong_abstention_steps = 0
    v169_gate_positive_steps = 0
    v169_gate_harm_negative_steps = 0
    v182b_accumulation_rows = int(args.gradient_accumulation_rows)
    v182b_decision_preservation_kl_steps = 0
    v182b_teacher_class_training_steps = {
        name: 0 for name in V182B_TEACHER_CLASS_NAMES
    }
    v182b_teacher_class_zero_weight_training_steps = 0
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            order = torch.randperm(
                len(training_rows), generator=generator
            ).tolist()
            cursor = 0
        training_index = int(order[cursor])
        row = training_rows[training_index]
        cursor += 1
        # Per-teacher-class row weight (v182b only; 1.0 leaves every term
        # untouched so recipe R0 and the legacy modes are bitwise unchanged).
        row_teacher_class_weight = 1.0
        if v182b_teacher_class_weighting_active:
            row_teacher_class = teacher_class_name_v182b(row)
            row_teacher_class_weight = float(
                v182b_teacher_class_weights[row_teacher_class]
            )
            v182b_teacher_class_training_steps[row_teacher_class] += 1
            v182b_teacher_class_zero_weight_training_steps += int(
                row_teacher_class_weight == 0.0
            )
        batch, local, targets, cached = load_decision(row, device)
        baseline = shared_baseline(batch, cached)
        system.train()
        system.navigation_model.eval()
        if hasattr(system.point_memory_adapter, "ranker"):
            system.point_memory_adapter.ranker.eval()
        if (step - 1) % v182b_accumulation_rows == 0:
            optimizer.zero_grad(set_to_none=True)
        training_gate_mode = (
            "raw"
            if args.fusion_mode == "objectnav_v182_source"
            or args.fusion_mode == "objectnav_v182b_source"
            or step <= args.raw_gate_warmup_steps
            else "public"
        )
        output = point_output(
            batch,
            add_goal(local, row, batch),
            baseline,
            gate_mode=training_gate_mode,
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
        if row_teacher_class_weight != 1.0:
            ranking = ranking * row_teacher_class_weight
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
        row_ground_loss = selected_ground_loss(output["ground_logits"], targets)
        row_decision_loss = F.cross_entropy(
            output["decision_logits"], targets["decision"]
        )
        task_loss = (
            args.ground_loss_weight * row_ground_loss
            + args.decision_loss_weight * row_decision_loss
        )
        unweighted_task_loss = task_loss
        if row_teacher_class_weight != 1.0:
            # The teacher-class weight scales only the Ground term; the
            # Decision cross-entropy keeps every row.
            task_loss = (
                args.ground_loss_weight
                * (row_ground_loss * row_teacher_class_weight)
                + args.decision_loss_weight * row_decision_loss
            )
        causal_hard_negative = output["ground_logits"].sum() * 0.0
        control_abstention = output["ground_logits"].sum() * 0.0
        harmful_override = output["ground_logits"].sum() * 0.0
        rescue_emphasis = output["ground_logits"].sum() * 0.0
        gate_sparsity = output["ground_logits"].sum() * 0.0
        decision_wrong_abstention = output["ground_logits"].sum() * 0.0
        expert_loss = output["ground_logits"].sum() * 0.0
        advantage_gate_loss = output["ground_logits"].sum() * 0.0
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
        elif args.fusion_mode == "objectnav_v161":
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
            correct_ground_loss = selected_ground_loss(
                output["ground_logits"], targets
            )
            hard_ground_loss = selected_ground_loss(
                hard_output["ground_logits"], targets
            )
            causal_hard_negative = F.relu(
                correct_ground_loss
                - hard_ground_loss
                + float(args.causal_hard_negative_margin)
            )
            valid = batch["query_pad_masks"].bool()
            control_abstention = F.mse_loss(
                hard_output["ground_logits"][valid],
                baseline["ground_logits"][valid].detach(),
            )
            baseline_correct = bool(
                grounding_metrics(
                    baseline["ground_logits"], batch, targets
                )["ground_correct"]
            )
            source_correct = bool(
                grounding_metrics(
                    output["v161_source_ground_logits"], batch, targets
                )["ground_correct"]
            )
            if baseline_correct:
                baseline_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                correct_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                harmful_override = F.relu(
                    baseline_margin - correct_margin
                ).mean()
            if not baseline_correct and source_correct:
                rescue_emphasis = correct_ground_loss
                v161_rescue_emphasis_steps += 1
            gate_sparsity = (
                output["ground_logits"] - baseline["ground_logits"]
            )[valid].abs().mean()
            if wrong_decision_cursor >= len(wrong_decision_order):
                wrong_decision_order = torch.randperm(
                    len(v161_decision_wrong_training_rows),
                    generator=generator,
                ).tolist()
                wrong_decision_cursor = 0
            wrong_row = v161_decision_wrong_training_rows[
                int(wrong_decision_order[wrong_decision_cursor])
            ]
            wrong_decision_cursor += 1
            (
                wrong_batch,
                wrong_local,
                _,
                wrong_cached,
            ) = load_decision(wrong_row, device)
            wrong_baseline = shared_baseline(wrong_batch, wrong_cached)
            wrong_output = point_output(
                wrong_batch,
                add_goal(wrong_local, wrong_row, wrong_batch),
                wrong_baseline,
                gate_mode=training_gate_mode,
            )
            wrong_valid = wrong_batch["query_pad_masks"].bool()
            decision_wrong_abstention = F.mse_loss(
                wrong_output["ground_logits"][wrong_valid],
                wrong_baseline["ground_logits"][wrong_valid].detach(),
            )
            v161_decision_wrong_abstention_steps += 1
            train_hard_negative_steps += 1
            harmful_override_penalty_steps += int(
                bool(harmful_override.detach() > 0)
            )
        elif args.fusion_mode == "objectnav_v169":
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
            # The raw path trains the candidate-local expert without weakening
            # the exact-abstention semantics of the deployed public path.
            raw_output = point_output(
                batch,
                add_goal(local, row, batch),
                baseline,
                gate_mode="raw",
            )
            raw_hard_output = point_output(
                batch, hard_memory, baseline, gate_mode="raw"
            )
            hard_output = point_output(batch, hard_memory, baseline)
            correct_ground_loss = selected_ground_loss(
                output["ground_logits"], targets
            )
            raw_correct_ground_loss = selected_ground_loss(
                raw_output["ground_logits"], targets
            )
            raw_hard_ground_loss = selected_ground_loss(
                raw_hard_output["ground_logits"], targets
            )
            expert_loss = raw_correct_ground_loss
            causal_hard_negative = F.relu(
                raw_correct_ground_loss
                - raw_hard_ground_loss
                + float(args.causal_hard_negative_margin)
            )
            valid = batch["query_pad_masks"].bool()
            control_abstention = F.mse_loss(
                hard_output["ground_logits"][valid],
                baseline["ground_logits"][valid].detach(),
            )
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            anchor_action = online_action_metrics(
                output["v169_anchor_ground_logits"],
                raw_output["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            is_rescue = bool(
                not baseline_action["online_action_correct"]
                and anchor_action["online_action_correct"]
            )
            is_harm = bool(
                baseline_action["online_action_correct"]
                and not anchor_action["online_action_correct"]
            )
            gate_target = output["v169_gate_logit"].new_tensor(
                [float(is_rescue)]
            )
            gate_weight = output["v169_gate_logit"].new_tensor(
                [4.0 if is_harm else (1.0 if is_rescue else 0.25)]
            )
            advantage_gate_loss = F.binary_cross_entropy_with_logits(
                output["v169_gate_logit"].reshape(-1),
                gate_target,
                weight=gate_weight,
            )
            v169_gate_positive_steps += int(is_rescue)
            v169_gate_harm_negative_steps += int(is_harm)
            if baseline_action["online_action_correct"]:
                baseline_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                correct_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                harmful_override = F.relu(
                    baseline_margin - correct_margin
                ).mean()
            if is_rescue:
                rescue_emphasis = correct_ground_loss
                v161_rescue_emphasis_steps += 1
            gate_sparsity = output["v169_gate_probability"].mean()
            if wrong_decision_cursor >= len(wrong_decision_order):
                wrong_decision_order = torch.randperm(
                    len(v161_decision_wrong_training_rows),
                    generator=generator,
                ).tolist()
                wrong_decision_cursor = 0
            wrong_row = v161_decision_wrong_training_rows[
                int(wrong_decision_order[wrong_decision_cursor])
            ]
            wrong_decision_cursor += 1
            wrong_batch, wrong_local, _, wrong_cached = load_decision(
                wrong_row, device
            )
            wrong_baseline = shared_baseline(wrong_batch, wrong_cached)
            wrong_output = point_output(
                wrong_batch,
                add_goal(wrong_local, wrong_row, wrong_batch),
                wrong_baseline,
            )
            wrong_valid = wrong_batch["query_pad_masks"].bool()
            decision_wrong_abstention = F.mse_loss(
                wrong_output["ground_logits"][wrong_valid],
                wrong_baseline["ground_logits"][wrong_valid].detach(),
            )
            v161_decision_wrong_abstention_steps += 1
            train_hard_negative_steps += 1
            harmful_override_penalty_steps += int(
                bool(harmful_override.detach() > 0)
            )
        elif args.fusion_mode in {"objectnav_v182_gate", "objectnav_v182b_gate"}:
            baseline_action = online_action_metrics(
                baseline["ground_logits"], baseline["decision_logits"],
                batch, targets, decision_index=int(row["decision_index"]),
            )
            score, reconstruction, content_active = (
                system.point_memory_adapter.fusion.last_quality_tensors()
            )
            public_gate = (
                torch.tanh(score)
                * reconstruction
                * content_active.to(score.dtype)
            )
            gate_sparsity = public_gate.abs().mean()
            with torch.no_grad():
                raw_source = point_output(
                    batch, add_goal(local, row, batch), baseline, gate_mode="raw"
                )
                raw_source_action = online_action_metrics(
                    raw_source["ground_logits"], raw_source["decision_logits"],
                    batch, targets, decision_index=int(row["decision_index"]),
                )
            is_rescue = bool(
                not baseline_action["online_action_correct"]
                and raw_source_action["online_action_correct"]
            )
            if baseline_action["online_action_correct"]:
                baseline_ground_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                point_ground_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                decision_target = targets["decision"].reshape(-1, 1)
                baseline_positive = baseline["decision_logits"].gather(
                    -1, decision_target
                ).squeeze(-1)
                point_positive = output["decision_logits"].gather(
                    -1, decision_target
                ).squeeze(-1)
                baseline_negative = baseline["decision_logits"].scatter(
                    -1, decision_target, -torch.inf
                ).amax(dim=-1)
                point_negative = output["decision_logits"].scatter(
                    -1, decision_target, -torch.inf
                ).amax(dim=-1)
                harmful_override = (
                    F.relu(baseline_ground_margin - point_ground_margin).mean()
                    + F.relu(
                        (baseline_positive - baseline_negative).detach()
                        - (point_positive - point_negative)
                    ).mean()
                )
                harmful_override_penalty_steps += int(
                    bool(harmful_override.detach() > 0)
                )
            if is_rescue:
                # Ground + Decision loss of the rescue row; the teacher-class
                # weight is applied once to the whole term below (same
                # object as task_loss when the weight is 1.0).
                rescue_emphasis = unweighted_task_loss
                v161_rescue_emphasis_steps += 1
        elif args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}:
            # Preserve a correct point-free action while still allowing the
            # early layer3->4 insertion to repair either candidate grounding
            # or the object/frontier decision.  This reads train labels only;
            # the deployed adapter never reads them.
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            if baseline_action["online_action_correct"]:
                baseline_ground_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                point_ground_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                decision_target = targets["decision"].reshape(-1, 1)
                baseline_positive = baseline["decision_logits"].gather(
                    -1, decision_target
                ).squeeze(-1)
                point_positive = output["decision_logits"].gather(
                    -1, decision_target
                ).squeeze(-1)
                baseline_negative = baseline["decision_logits"].scatter(
                    -1, decision_target, -torch.inf
                ).amax(dim=-1)
                point_negative = output["decision_logits"].scatter(
                    -1, decision_target, -torch.inf
                ).amax(dim=-1)
                harmful_override = (
                    F.relu(baseline_ground_margin - point_ground_margin).mean()
                    + F.relu(
                        (baseline_positive - baseline_negative).detach()
                        - (point_positive - point_negative)
                    ).mean()
                )
                harmful_override_penalty_steps += int(
                    bool(harmful_override.detach() > 0)
                )
        elif args.fusion_mode == "objectnav_v171":
            # V171 cannot repair a wrong object/frontier decision because that
            # branch is bit-exact frozen.  Training rows were therefore
            # prefiltered to online-decision-correct states.  On states where
            # the full frozen action is already correct, preserve its teacher-
            # class top-1 margin so candidate rescues are not paid for with a
            # larger number of avoidable baseline harms.
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            if baseline_action["online_action_correct"]:
                baseline_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                correct_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                harmful_override = F.relu(
                    baseline_margin - correct_margin
                ).mean()
                harmful_override_penalty_steps += int(
                    bool(harmful_override.detach() > 0)
                )
        elif args.fusion_mode == "objectnav_v178":
            # Train the early candidate-local quality gate on states visited
            # by the bounded v175 policy.  Correct-decision rows optimize the
            # actual online candidate class.  A separately sampled wrong-
            # decision row teaches exact abstention because this branch keeps
            # object/frontier logits bit-identical and cannot repair that
            # class error.  Raw v171 is read only to identify genuine rescue
            # opportunities; no control cloud enters optimization.
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            # Preserve the graph from the deployed/public forward before the
            # no-grad raw source diagnostic overwrites layer-local audit state.
            gate_sparsity = (
                system.point_memory_adapter.last_quality_probability_mean()
            )
            with torch.no_grad():
                raw_source = point_output(
                    batch,
                    add_goal(local, row, batch),
                    baseline,
                    gate_mode="raw",
                )
                raw_source_action = online_action_metrics(
                    raw_source["ground_logits"],
                    raw_source["decision_logits"],
                    batch,
                    targets,
                    decision_index=int(row["decision_index"]),
                )
            is_rescue = bool(
                not baseline_action["online_action_correct"]
                and raw_source_action["online_action_correct"]
            )
            if baseline_action["online_action_correct"]:
                baseline_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                correct_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                harmful_override = F.relu(
                    baseline_margin - correct_margin
                ).mean()
                harmful_override_penalty_steps += int(
                    bool(harmful_override.detach() > 0)
                )
            if is_rescue:
                rescue_emphasis = selected_ground_loss(
                    output["ground_logits"], targets
                )
                v161_rescue_emphasis_steps += 1
            if wrong_decision_cursor >= len(wrong_decision_order):
                wrong_decision_order = torch.randperm(
                    len(v161_decision_wrong_training_rows),
                    generator=generator,
                ).tolist()
                wrong_decision_cursor = 0
            wrong_row = v161_decision_wrong_training_rows[
                int(wrong_decision_order[wrong_decision_cursor])
            ]
            wrong_decision_cursor += 1
            wrong_batch, wrong_local, _, wrong_cached = load_decision(
                wrong_row, device
            )
            wrong_baseline = shared_baseline(wrong_batch, wrong_cached)
            wrong_output = point_output(
                wrong_batch,
                add_goal(wrong_local, wrong_row, wrong_batch),
                wrong_baseline,
            )
            wrong_valid = wrong_batch["query_pad_masks"].bool()
            decision_wrong_abstention = F.mse_loss(
                wrong_output["ground_logits"][wrong_valid],
                wrong_baseline["ground_logits"][wrong_valid].detach(),
            )
            v161_decision_wrong_abstention_steps += 1
        elif args.fusion_mode == "objectnav_v172":
            # The source expert is frozen v171 and the row comes from its
            # actual train-split rollout.  Train only a deployment-visible
            # trust decision: open on source-only rescues, close aggressively
            # on source harms, and prefer abstention on neutral states.
            baseline_action = online_action_metrics(
                baseline["ground_logits"],
                baseline["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            source_action = online_action_metrics(
                output["v172_early_source_ground_logits"],
                output["decision_logits"],
                batch,
                targets,
                decision_index=int(row["decision_index"]),
            )
            is_rescue = bool(
                not baseline_action["online_action_correct"]
                and source_action["online_action_correct"]
            )
            is_harm = bool(
                baseline_action["online_action_correct"]
                and not source_action["online_action_correct"]
            )
            gate_target = output["v172_trust_logit"].new_tensor(
                [float(is_rescue)]
            )
            gate_weight = output["v172_trust_logit"].new_tensor(
                [4.0 if (is_harm or is_rescue) else 0.25]
            )
            advantage_gate_loss = F.binary_cross_entropy_with_logits(
                output["v172_trust_logit"].reshape(-1),
                gate_target,
                weight=gate_weight,
            )
            v169_gate_positive_steps += int(is_rescue)
            v169_gate_harm_negative_steps += int(is_harm)
            if baseline_action["online_action_correct"]:
                baseline_margin = teacher_class_top1_margin(
                    baseline["ground_logits"], targets
                ).detach()
                correct_margin = teacher_class_top1_margin(
                    output["ground_logits"], targets
                )
                harmful_override = F.relu(
                    baseline_margin - correct_margin
                ).mean()
                harmful_override_penalty_steps += int(
                    bool(harmful_override.detach() > 0)
                )
            if is_rescue:
                rescue_emphasis = selected_ground_loss(
                    output["ground_logits"], targets
                )
                v161_rescue_emphasis_steps += 1
            gate_sparsity = output["v172_trust_probability"].mean()
        if row_teacher_class_weight != 1.0:
            # Baseline-preservation/harm and rescue are per-row terms of the
            # same teacher row: scale them by its class weight.  Decision CE,
            # Decision-preservation KL, gate sparsity and the auxiliary heads
            # are deliberately left unweighted.
            harmful_override = harmful_override * row_teacher_class_weight
            rescue_emphasis = rescue_emphasis * row_teacher_class_weight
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
            + args.expert_loss_weight * expert_loss
            + args.advantage_gate_weight * advantage_gate_loss
        )
        if (
            args.fusion_mode in V182B_BARE_FUSION_MODES
            and args.decision_preservation_kl_weight > 0.0
        ):
            # KL(softmax(bare baseline Decision) || softmax(point Decision)):
            # keeps the early-fused object/frontier decision distribution
            # anchored to the exact bare MTU3D decision.
            decision_preservation_kl = F.kl_div(
                F.log_softmax(output["decision_logits"].float(), dim=-1),
                F.softmax(baseline["decision_logits"].detach().float(), dim=-1),
                reduction="batchmean",
            )
            loss = loss + args.decision_preservation_kl_weight * decision_preservation_kl
            v182b_decision_preservation_kl_steps += 1
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("v44 training loss became non-finite")
        if v182b_accumulation_rows > 1:
            (loss / float(v182b_accumulation_rows)).backward()
        else:
            loss.backward()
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
        ) or ranker_received_gradient:
            raise RuntimeError("frozen MTU3D/ranker received gradients")
        if step % v182b_accumulation_rows == 0:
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
                    **v182b_selection_history_fields(current_selection),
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
            if v182b_best_trained_key is None or current_key > v182b_best_trained_key:
                v182b_best_trained_key = current_key
                v182b_best_trained_step = step
            if best_key is None or current_key > best_key:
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

    # v182b phase B: under the preregistered selection rules step 0 (the
    # zero-initialized quality gate, bitwise equal to the bare frozen MTU3D
    # baseline) is an eligible candidate.  Selecting it is the DECLARED NULL
    # OUTCOME ("no evaluated trained gate beat the bare baseline on the
    # selection scenes"), not a broken run: the two post-restore checks that
    # presuppose a trained nonzero gate are waived and recorded below, every
    # bare-frame gate is kept, and the adapter is flagged so it is never
    # deployed as an intervention.  v182_gate keeps its historical semantics.
    v182b_null_result_zero_gate_selected = bool(
        args.fusion_mode == "objectnav_v182b_gate" and int(best_step) == 0
    )
    v182b_null_result_waived_dynamic_checks = (
        {"trained_public_gate_nonzero", "coordinate_changes_public_query_or_logits"}
        if v182b_null_result_zero_gate_selected
        else set()
    )
    restore_trainable(system, best_state)
    system.eval()
    v159_dynamic_query_audit = None
    v161_dynamic_score_audit = None
    v169_dynamic_selective_audit = None
    v170_dynamic_early_token_audit = None
    v171_dynamic_early_token_audit = None
    v172_dynamic_onpolicy_trust_audit = None
    v178_dynamic_early_quality_audit = None
    v182_dynamic_layer34_source_audit = None
    if args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}:
        probe_row = selection_rows[0]
        probe_batch, probe_local, _, probe_cached = load_decision(
            probe_row, device
        )
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        with torch.no_grad():
            correct_memory = controlled_local(
                "correct", probe_local, probe_row, probe_batch,
                selection_rows, {}, 0,
            )
            correct_raw = point_output(
                probe_batch, correct_memory, probe_baseline, gate_mode="raw"
            )
            correct_raw_audit = copy.deepcopy(system.point_memory_adapter.audit())
            coordinate_raw = point_output(
                probe_batch,
                controlled_local(
                    "coordinate_shuffle", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode="raw",
            )
            zero_raw = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode="raw",
            )
            correct_public = point_output(
                probe_batch, correct_memory, probe_baseline, gate_mode="public"
            )
            correct_public_audit = copy.deepcopy(system.point_memory_adapter.audit())
        correct_query_delta = (
            correct_raw["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        zero_query_delta = (
            zero_raw["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        v182_dynamic_layer34_source_audit = {
            "schema": "nav3r-v182-dynamic-layer34-source-audit/v1",
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "architecture": correct_raw_audit,
            "public_zero_gate_audit": correct_public_audit,
            "single_insertion_after_layer3_before_layer4": (
                correct_raw_audit.get("insertion_count_per_forward") == 1
                and correct_raw_audit.get("human_insertion_after_layer") == 3
                and correct_raw_audit.get("human_insertion_before_layer") == 4
            ),
            "correct_raw_query_delta_nonzero": bool(
                (correct_query_delta > 0).any().item()
            ),
            "coordinate_changes_raw_query_or_logits": (
                not torch.equal(
                    correct_raw["mtu3d_query_features"],
                    coordinate_raw["mtu3d_query_features"],
                )
                or not torch.equal(
                    correct_raw["ground_logits"], coordinate_raw["ground_logits"]
                )
            ),
            "ptv3_zero_raw_query_delta_exact_zero": bool(
                (zero_query_delta == 0).all().item()
            ),
            "ptv3_zero_raw_ground_exact_cached_baseline": torch.equal(
                zero_raw["ground_logits"], probe_baseline["ground_logits"]
            ),
            "ptv3_zero_raw_decision_exact_cached_baseline": torch.equal(
                zero_raw["decision_logits"], probe_baseline["decision_logits"]
            ),
            "frozen_public_quality_gate_ground_exact_cached_baseline": torch.equal(
                correct_public["ground_logits"], probe_baseline["ground_logits"]
            ),
            "frozen_public_quality_gate_decision_exact_cached_baseline": torch.equal(
                correct_public["decision_logits"], probe_baseline["decision_logits"]
            ),
            "raw_ground_logits_change_max_abs": float(
                (correct_raw["ground_logits"] - probe_baseline["ground_logits"])
                .abs().max().detach().cpu()
            ),
            "raw_decision_logits_change_max_abs": float(
                (correct_raw["decision_logits"] - probe_baseline["decision_logits"])
                .abs().max().detach().cpu()
            ),
        }
        v182_dynamic_layer34_source_audit["passed"] = all(
            bool(value)
            for name, value in v182_dynamic_layer34_source_audit.items()
            if name not in {
                "schema", "selection_identity", "architecture",
                "public_zero_gate_audit", "raw_ground_logits_change_max_abs",
                "raw_decision_logits_change_max_abs", "passed",
            }
        )
    elif args.fusion_mode in {"objectnav_v182_gate", "objectnav_v182b_gate"}:
        probe_row = selection_rows[0]
        probe_batch, probe_local, _, probe_cached = load_decision(
            probe_row, device
        )
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        with torch.no_grad():
            correct_memory = controlled_local(
                "correct", probe_local, probe_row, probe_batch,
                selection_rows, {}, 0,
            )
            correct_public = point_output(
                probe_batch, correct_memory, probe_baseline, gate_mode="public"
            )
            correct_gate_audit = copy.deepcopy(
                system.point_memory_adapter.fusion.last_gate_audit()
            )
            correct_architecture = copy.deepcopy(
                system.point_memory_adapter.audit()
            )
            coordinate_public = point_output(
                probe_batch,
                controlled_local(
                    "coordinate_shuffle", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode="public",
            )
            zero_public = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode="public",
            )
            raw_source = point_output(
                probe_batch, correct_memory, probe_baseline, gate_mode="raw"
            )
        public_query_delta = (
            correct_public["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        zero_query_delta = (
            zero_public["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        raw_query_delta = (
            raw_source["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        v182_dynamic_layer34_source_audit = {
            "schema": "nav3r-v182-dynamic-layer34-quality-gate-audit/v1",
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "architecture": correct_architecture,
            "correct_public_gate_audit": correct_gate_audit,
            "single_insertion_after_layer3_before_layer4": (
                correct_architecture.get("insertion_count_per_forward") == 1
                and correct_architecture.get("human_insertion_after_layer") == 3
                and correct_architecture.get("human_insertion_before_layer") == 4
            ),
            "frozen_source_raw_query_delta_nonzero": bool(
                (raw_query_delta > 0).any().item()
            ),
            "trained_public_gate_nonzero": (
                int(correct_gate_audit.get("nonzero_candidate_count", 0)) > 0
                and bool((public_query_delta > 0).any().item())
            ),
            "coordinate_changes_public_query_or_logits": (
                not torch.equal(
                    correct_public["mtu3d_query_features"],
                    coordinate_public["mtu3d_query_features"],
                )
                or not torch.equal(
                    correct_public["ground_logits"],
                    coordinate_public["ground_logits"],
                )
            ),
            "ptv3_zero_public_query_delta_exact_zero": bool(
                (zero_query_delta == 0).all().item()
            ),
            "ptv3_zero_public_ground_exact_cached_baseline": torch.equal(
                zero_public["ground_logits"], probe_baseline["ground_logits"]
            ),
            "ptv3_zero_public_decision_exact_cached_baseline": torch.equal(
                zero_public["decision_logits"], probe_baseline["decision_logits"]
            ),
            "public_ground_logits_change_max_abs": float(
                (correct_public["ground_logits"] - probe_baseline["ground_logits"])
                .abs().max().detach().cpu()
            ),
            "public_decision_logits_change_max_abs": float(
                (correct_public["decision_logits"] - probe_baseline["decision_logits"])
                .abs().max().detach().cpu()
            ),
        }
        v182_dynamic_layer34_source_audit["passed"] = all(
            bool(value)
            for name, value in v182_dynamic_layer34_source_audit.items()
            if name not in {
                "schema", "selection_identity", "architecture",
                "correct_public_gate_audit", "public_ground_logits_change_max_abs",
                "public_decision_logits_change_max_abs", "passed",
            }
            and name not in v182b_null_result_waived_dynamic_checks
        )
        if args.fusion_mode == "objectnav_v182b_gate":
            # Null result: the selected zero gate cannot show a trained
            # nonzero public delta or a coordinate-dependent public output
            # (both presuppose a trained gate); instead it MUST reproduce the
            # cached bare baseline bitwise on the public path.
            null_public_exact = (
                bool(
                    torch.equal(
                        correct_public["ground_logits"],
                        probe_baseline["ground_logits"],
                    )
                    and torch.equal(
                        correct_public["decision_logits"],
                        probe_baseline["decision_logits"],
                    )
                )
                if v182b_null_result_zero_gate_selected
                else None
            )
            v182_dynamic_layer34_source_audit["v182b_null_result_waived_checks"] = (
                sorted(v182b_null_result_waived_dynamic_checks)
            )
            v182_dynamic_layer34_source_audit[
                "v182b_null_result_zero_gate_public_exact_cached_baseline"
            ] = null_public_exact
            if v182b_null_result_zero_gate_selected and not null_public_exact:
                v182_dynamic_layer34_source_audit["passed"] = False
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
    if args.fusion_mode == "objectnav_v161":
        probe_row = selection_rows[0]
        probe_batch, probe_local, _, probe_cached = load_decision(
            probe_row, device
        )
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        with torch.no_grad():
            correct_output = point_output(
                probe_batch,
                controlled_local(
                    "correct", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
            )
            correct_audit = system.point_memory_adapter.last_forward_audit()
            coordinate_output = point_output(
                probe_batch,
                controlled_local(
                    "coordinate_shuffle", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
            )
            coordinate_audit = system.point_memory_adapter.last_forward_audit()
            zero_output = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
            )
            zero_audit = system.point_memory_adapter.last_forward_audit()
        v161_dynamic_score_audit = {
            "schema": "nav3r-v161-dynamic-ground-score-audit/v1",
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "correct": correct_audit,
            "coordinate_shuffle": coordinate_audit,
            "ptv3_backbone_zero": zero_audit,
            "correct_ground_delta_nonzero": (
                correct_audit.get("ground_delta_max_abs", 0.0) > 0.0
            ),
            "coordinate_changes_v140_source_logits": not torch.equal(
                correct_output["v161_source_ground_logits"],
                coordinate_output["v161_source_ground_logits"],
            ),
            "coordinate_changes_fused_ground_logits": not torch.equal(
                correct_output["ground_logits"],
                coordinate_output["ground_logits"],
            ),
            "ptv3_zero_ground_logits_exact_cached_baseline": torch.equal(
                zero_output["ground_logits"], probe_baseline["ground_logits"]
            ),
            "decision_logits_exact_cached_baseline_all_three": all(
                torch.equal(
                    output["decision_logits"], probe_baseline["decision_logits"]
                )
                for output in (correct_output, coordinate_output, zero_output)
            ),
        }
        v161_dynamic_score_audit["passed"] = all(
            bool(value)
            for name, value in v161_dynamic_score_audit.items()
            if name not in {
                "schema", "selection_identity", "correct",
                "coordinate_shuffle", "ptv3_backbone_zero", "passed",
            }
        )
    if args.fusion_mode == "objectnav_v169":
        probe_row = selection_rows[0]
        probe_batch, probe_local, _, probe_cached = load_decision(
            probe_row, device
        )
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        with torch.no_grad():
            correct_memory = controlled_local(
                "correct", probe_local, probe_row, probe_batch,
                selection_rows, {}, 0,
            )
            correct_public = point_output(
                probe_batch, correct_memory, probe_baseline
            )
            correct_public_audit = (
                system.point_memory_adapter.last_forward_audit()
            )
            correct_raw = point_output(
                probe_batch, correct_memory, probe_baseline, gate_mode="raw"
            )
            correct_raw_audit = (
                system.point_memory_adapter.last_forward_audit()
            )
            coordinate_raw = point_output(
                probe_batch,
                controlled_local(
                    "coordinate_shuffle", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode="raw",
            )
            coordinate_raw_audit = (
                system.point_memory_adapter.last_forward_audit()
            )
            zero_public = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
            )
            zero_public_audit = (
                system.point_memory_adapter.last_forward_audit()
            )
        v169_dynamic_selective_audit = {
            "schema": "nav3r-v169-dynamic-selective-poe-audit/v1",
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "correct_public": correct_public_audit,
            "correct_raw": correct_raw_audit,
            "coordinate_raw": coordinate_raw_audit,
            "ptv3_backbone_zero_public": zero_public_audit,
            "raw_correct_ground_delta_nonzero": (
                correct_raw_audit.get("ground_delta_max_abs", 0.0) > 0.0
            ),
            "coordinate_changes_v140_source_logits": not torch.equal(
                correct_raw["v169_source_ground_logits"],
                coordinate_raw["v169_source_ground_logits"],
            ),
            "coordinate_changes_raw_candidate_evidence": not torch.equal(
                correct_raw["v169_candidate_evidence"],
                coordinate_raw["v169_candidate_evidence"],
            ),
            "ptv3_zero_ground_logits_exact_cached_baseline": torch.equal(
                zero_public["ground_logits"], probe_baseline["ground_logits"]
            ),
            "ptv3_zero_hard_gate_inactive": not bool(
                zero_public["v169_hard_gate"].any().item()
            ),
            "inactive_candidate_class_delta_exact_zero": bool(
                correct_raw_audit.get(
                    "inactive_class_ground_delta_exact_zero", False
                )
            ),
            "decision_logits_exact_cached_baseline_all_conditions": all(
                torch.equal(
                    value["decision_logits"], probe_baseline["decision_logits"]
                )
                for value in (
                    correct_public, correct_raw, coordinate_raw, zero_public
                )
            ),
        }
        v169_dynamic_selective_audit["passed"] = all(
            bool(value)
            for name, value in v169_dynamic_selective_audit.items()
            if name not in {
                "schema", "selection_identity", "correct_public",
                "correct_raw", "coordinate_raw", "ptv3_backbone_zero_public",
                "passed",
            }
        )
    if args.fusion_mode in {"objectnav_v170", "objectnav_v171", "objectnav_v172", "objectnav_v178"}:
        probe_row = selection_rows[0]
        probe_batch, probe_local, _, probe_cached = load_decision(
            probe_row, device
        )
        probe_baseline = shared_baseline(probe_batch, probe_cached)
        with torch.no_grad():
            correct_raw = point_output(
                probe_batch,
                controlled_local(
                    "correct", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
                gate_mode="raw",
            )
            correct_audit = system.point_memory_adapter.audit()
            zero_public = point_output(
                probe_batch,
                controlled_local(
                    "ptv3_backbone_zero", probe_local, probe_row, probe_batch,
                    selection_rows, {}, 0,
                ),
                probe_baseline,
            )
            zero_audit = system.point_memory_adapter.audit()
        correct_query_delta = (
            correct_raw["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        zero_query_delta = (
            zero_public["mtu3d_query_features"]
            - probe_baseline["mtu3d_query_features"]
        ).abs()
        correct_layers = correct_audit.get("last_forward") or {}
        zero_layers = zero_audit.get("last_forward") or {}
        correct_quality_layers = correct_audit.get("quality_gates") or {}
        zero_quality_layers = zero_audit.get("quality_gates") or {}
        v170_dynamic_early_token_audit = {
            "schema": (
                "nav3r-v172-dynamic-onpolicy-trust-audit/v1"
                if args.fusion_mode == "objectnav_v172"
                else (
                    "nav3r-v178-dynamic-early-quality-gate-audit/v1"
                    if args.fusion_mode == "objectnav_v178"
                    else (
                        "nav3r-v171-dynamic-early-token-ground-audit/v1"
                        if args.fusion_mode == "objectnav_v171"
                        else "nav3r-v170-dynamic-early-token-srt-audit/v1"
                    )
                )
            ),
            "selection_identity": (
                f"{probe_row['episode_identity_sha256']}:"
                f"{int(probe_row['decision_index'])}"
            ),
            "correct_raw_layer_audits": correct_layers,
            "ptv3_backbone_zero_public_layer_audits": zero_layers,
            "correct_raw_query_delta_max_abs": float(
                correct_query_delta.max().detach().cpu()
            ),
            "correct_raw_query_delta_nonzero": bool(
                (correct_query_delta > 0).any().item()
            ),
            "all_three_early_layers_executed_with_local_points": (
                set(correct_layers) == {"0", "1", "2"}
                and all(
                    int(value.get("active_candidate_count", 0)) > 0
                    for value in correct_layers.values()
                )
            ),
            "ptv3_zero_query_delta_exact_zero": bool(
                (zero_query_delta == 0).all().item()
            ),
            "ptv3_zero_all_layer_deltas_exact_zero": (
                set(zero_layers) == {"0", "1", "2"}
                and all(
                    float(value.get("max_abs_delta", float("inf"))) == 0.0
                    for value in zero_layers.values()
                )
            ),
            "ptv3_zero_ground_logits_exact_cached_baseline": torch.equal(
                zero_public["ground_logits"], probe_baseline["ground_logits"]
            ),
            "ptv3_zero_decision_logits_exact_cached_baseline": torch.equal(
                zero_public["decision_logits"], probe_baseline["decision_logits"]
            ),
            "correct_decision_logits_exact_cached_baseline_or_not_applicable": (
                args.fusion_mode not in {"objectnav_v171", "objectnav_v172", "objectnav_v178"}
                or torch.equal(
                    correct_raw["decision_logits"],
                    probe_baseline["decision_logits"],
                )
            ),
            "post_logit_residual_absent": (
                zero_public.get("ptv3_post_logit_residual_enabled")
                is (args.fusion_mode == "objectnav_v172")
            ),
        }
        if args.fusion_mode == "objectnav_v178":
            v170_dynamic_early_token_audit.update(
                {
                    "online_reconstruction_quality_snapshot_consumed": (
                        (probe_local.get("reconstruction_quality") or {}).get(
                            "schema"
                        )
                        == "nav3r-zplusm-reconstruction-quality-snapshot/v1"
                    ),
                    "all_three_quality_gates_audited": (
                        set(correct_quality_layers) == {"0", "1", "2"}
                        and set(zero_quality_layers) == {"0", "1", "2"}
                    ),
                    "correct_raw_bypasses_only_quality_gate_all_layers": all(
                        value.get("raw_bypasses_quality_gate") is True
                        for value in correct_quality_layers.values()
                    ),
                    "correct_quality_probabilities_finite_and_bounded": all(
                        math.isfinite(
                            float(value.get("quality_probability_mean", float("nan")))
                        )
                        and 0.0 <= float(
                            value.get("quality_probability_mean", float("nan"))
                        ) <= 1.0
                        for value in correct_quality_layers.values()
                    ),
                    "ptv3_zero_quality_gates_closed_all_layers": all(
                        float(value.get("quality_gate_open_fraction", float("inf")))
                        == 0.0
                        and float(value.get("max_abs_quality_gated_delta", float("inf")))
                        == 0.0
                        for value in zero_quality_layers.values()
                    ),
                    "correct_raw_quality_gate_audits": correct_quality_layers,
                    "ptv3_zero_public_quality_gate_audits": zero_quality_layers,
                }
            )
        v170_dynamic_early_token_audit["passed"] = all(
            bool(value)
            for name, value in v170_dynamic_early_token_audit.items()
            if name not in {
                "schema", "selection_identity", "correct_raw_layer_audits",
                "ptv3_backbone_zero_public_layer_audits",
                "correct_raw_quality_gate_audits",
                "ptv3_zero_public_quality_gate_audits",
                "correct_raw_query_delta_max_abs", "passed",
            }
        )
        if args.fusion_mode == "objectnav_v171":
            v171_dynamic_early_token_audit = v170_dynamic_early_token_audit
            v170_dynamic_early_token_audit = None
        elif args.fusion_mode == "objectnav_v172":
            v172_dynamic_onpolicy_trust_audit = v170_dynamic_early_token_audit
            v170_dynamic_early_token_audit = None
        elif args.fusion_mode == "objectnav_v178":
            v178_dynamic_early_quality_audit = v170_dynamic_early_token_audit
            v170_dynamic_early_token_audit = None
    records_path = None
    if args.defer_external_causal_evaluation:
        final_causal = None
    else:
        causal_rows = external_rows if external_rows else selection_rows
        final_causal = evaluate_causal(causal_rows)
        final_condition_names = tuple(
            final_causal.get("conditions_evaluated", CONDITIONS)
        )
        final_records = final_causal.pop("records")
        records_path = args.output_dir / "final_causal_records.jsonl"
        with records_path.open("w", encoding="utf-8") as stream:
            for condition in final_condition_names:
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
    v172_frozen_v171_source_after = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.layers.")
            }
        )
        if args.fusion_mode == "objectnav_v172"
        else None
    )
    v182_frozen_quality_gate_after = (
        tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if name.startswith("point_memory_adapter.")
                and any(
                    fragment in name
                    for fragment in V182_GATE_PARAMETER_FRAGMENTS
                )
            }
        )
        if args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}
        else None
    )
    v182_frozen_source_after = (
        tensor_state_sha256(v182_source_state(system))
        if args.fusion_mode in {"objectnav_v182_gate", "objectnav_v182b_gate"}
        else None
    )
    final_trainable_sha256 = tensor_state_sha256(trainable_state(system))
    frozen_integrity = {
        "mtu3d_state_unchanged": frozen_mtu3d_after == frozen_mtu3d_before,
        "point_ranker_state_unchanged_or_absent": (
            frozen_ranker_after == frozen_ranker_before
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
        "v172_frozen_v171_early_token_source_unchanged_or_absent": (
            v172_frozen_v171_source_after == v172_frozen_v171_source_before
        ),
        "v182_quality_gate_frozen_unchanged_or_absent": (
            v182_frozen_quality_gate_after == v182_frozen_quality_gate_before
        ),
        "v182_phase_a_source_frozen_unchanged_or_absent": (
            v182_frozen_source_after == v182_frozen_source_before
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
        "frozen_integrity_passed": all(
            value
            for name, value in frozen_integrity.items()
            if not (
                v182b_null_result_zero_gate_selected
                and name == "trainable_bridge_state_changed"
            )
        ),
        "causal_bridge_gate_passed": (
            None
            if final_causal is None
            else final_causal["strict_bridge_gate"]["passed"]
        ),
        "controls_not_used_for_training_or_checkpoint_selection": (
            args.fusion_mode not in {
                "objectnav_v152", "objectnav_v161", "objectnav_v169"
            }
        ),
        "train_only_predeclared_controls_used_for_optimization": (
            args.fusion_mode in {
                "objectnav_v152", "objectnav_v161", "objectnav_v169"
            }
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
        "v161_dynamic_score_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v161"
            or (
                v161_dynamic_score_audit is not None
                and v161_dynamic_score_audit.get("passed") is True
            )
        ),
        "v169_dynamic_selective_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v169"
            or (
                v169_dynamic_selective_audit is not None
                and v169_dynamic_selective_audit.get("passed") is True
            )
        ),
        "v170_dynamic_early_token_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v170"
            or (
                v170_dynamic_early_token_audit is not None
                and v170_dynamic_early_token_audit.get("passed") is True
            )
        ),
        "v171_dynamic_early_token_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v171"
            or (
                v171_dynamic_early_token_audit is not None
                and v171_dynamic_early_token_audit.get("passed") is True
            )
        ),
        "v172_dynamic_onpolicy_trust_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v172"
            or (
                v172_dynamic_onpolicy_trust_audit is not None
                and v172_dynamic_onpolicy_trust_audit.get("passed") is True
            )
        ),
        "v178_dynamic_early_quality_audit_passed_or_not_applicable": (
            args.fusion_mode != "objectnav_v178"
            or (
                v178_dynamic_early_quality_audit is not None
                and v178_dynamic_early_quality_audit.get("passed") is True
            )
        ),
        "v182_dynamic_layer34_source_audit_passed_or_not_applicable": (
            args.fusion_mode not in {
                "objectnav_v182_source", "objectnav_v182_gate",
                "objectnav_v182b_source", "objectnav_v182b_gate",
            }
            or (
                v182_dynamic_layer34_source_audit is not None
                and v182_dynamic_layer34_source_audit.get("passed") is True
            )
        ),
    }
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        overall_gates["v182b_step0_bare_reference_audit_passed"] = bool(
            v182b_step0_bare_reference_audit is not None
            and v182b_step0_bare_reference_audit.get("passed") is True
        )
        overall_gates["v182b_cache_provenance_audit_passed"] = bool(
            v182b_cache_provenance_audit is not None
            and v182b_cache_provenance_audit.get("passed") is True
        )
        overall_gates["v182b_no_shared_task_adapter_anywhere"] = bool(
            shared_task_adapter is None
            and shared_task_adapter_sha256 is None
            and shared_task_report_sha256 is None
        )
        overall_gates["v182b_every_consumed_baseline_reproduced_by_raw_mtu3d"] = bool(
            v182b_cached_baseline_contract is not None
            and v182b_cached_baseline_contract["checked_forward_count"] > 0
        )
    if args.defer_external_causal_evaluation:
        phase1_gate_names = (
            "cached_baseline_exact_on_selection",
            "frozen_integrity_passed",
            (
                "control_protocol_passed"
                if args.fusion_mode in {
                    "objectnav_v152", "objectnav_v161", "objectnav_v169"
                }
                else "controls_not_used_for_training_or_checkpoint_selection"
            ),
            "external_not_used_for_training_or_checkpoint_selection",
            "external_causal_evaluation_deferred",
            "v80_step0_exact_selected_v77_or_not_applicable",
            "v161_dynamic_score_audit_passed_or_not_applicable",
            "v169_dynamic_selective_audit_passed_or_not_applicable",
            "v170_dynamic_early_token_audit_passed_or_not_applicable",
            "v171_dynamic_early_token_audit_passed_or_not_applicable",
            "v172_dynamic_onpolicy_trust_audit_passed_or_not_applicable",
            "v178_dynamic_early_quality_audit_passed_or_not_applicable",
            "v182_dynamic_layer34_source_audit_passed_or_not_applicable",
        )
        if args.fusion_mode in V182B_BARE_FUSION_MODES:
            phase1_gate_names = phase1_gate_names + (
                "v182b_step0_bare_reference_audit_passed",
                "v182b_cache_provenance_audit_passed",
                "v182b_no_shared_task_adapter_anywhere",
                "v182b_every_consumed_baseline_reproduced_by_raw_mtu3d",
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
                args.fusion_mode in {
                    "objectnav_v152", "objectnav_v161", "objectnav_v169"
                }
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
    elif args.fusion_mode == "objectnav_v161":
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
        adapter_schema = V161_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v161.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-v140-ground-score-residual-training/v161"
        )
    elif args.fusion_mode == "objectnav_v169":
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
        adapter_schema = V169_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v169.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-selective-candidate-poe-training/v169"
        )
    elif args.fusion_mode == "objectnav_v170":
        embedded_ranker = None
        adapter_schema = V170_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v170.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-early-token-srt-training/v170"
        )
    elif args.fusion_mode == "objectnav_v171":
        embedded_ranker = None
        adapter_schema = V171_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v171.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-early-token-ground-training/v171"
        )
    elif args.fusion_mode == "objectnav_v172":
        embedded_ranker = None
        adapter_schema = V172_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v172.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172"
        )
    elif args.fusion_mode == "objectnav_v178":
        embedded_ranker = None
        adapter_schema = V178_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v178.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-early-quality-gate-training/v178"
        )
    elif args.fusion_mode == "objectnav_v182_source":
        embedded_ranker = None
        adapter_schema = V182_SOURCE_SCHEMA
        adapter_filename = "best_source_v182.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-layer34-candidate-source-training/v182"
        )
    elif args.fusion_mode == "objectnav_v182_gate":
        embedded_ranker = None
        adapter_schema = V182_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v182.pt"
        report_schema = (
            "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182"
        )
    elif args.fusion_mode == "objectnav_v182b_source":
        embedded_ranker = None
        adapter_schema = V182_SOURCE_SCHEMA
        adapter_filename = "best_source_v182b.pt"
        report_schema = V182B_SOURCE_REPORT_SCHEMA
    elif args.fusion_mode == "objectnav_v182b_gate":
        embedded_ranker = None
        # The deployed payload keeps the v182 adapter schema so the worker
        # recognizes ``candidate_local_v182``; ``reference_frame`` marks the
        # bare frame and ``shared_task_adapter_sha256`` is None.
        adapter_schema = V182_ADAPTER_SCHEMA
        adapter_filename = "best_adapter_v182b.pt"
        report_schema = V182B_GATE_REPORT_SCHEMA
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
        v182_source_state(system)
        if args.fusion_mode in {"objectnav_v182_source", "objectnav_v182b_source"}
        else (
        {
            name: parameter.detach().cpu().clone()
            for name, parameter in system.named_parameters()
            if name.startswith("point_memory_adapter.")
        }
        if args.fusion_mode in {"objectnav_v80", "objectnav_v100"}
        else trainable_state(system)
        )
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
        "v169_candidate_only_v140_source_acceptance": v169_source_acceptance,
        "v159_dynamic_query_audit": v159_dynamic_query_audit,
        "v161_dynamic_score_audit": v161_dynamic_score_audit,
        "v169_dynamic_selective_audit": v169_dynamic_selective_audit,
        "v170_dynamic_early_token_audit": v170_dynamic_early_token_audit,
        "v171_dynamic_early_token_audit": v171_dynamic_early_token_audit,
        "v172_dynamic_onpolicy_trust_audit": (
            v172_dynamic_onpolicy_trust_audit
        ),
        "v178_dynamic_early_quality_audit": (
            v178_dynamic_early_quality_audit
        ),
        "v182_dynamic_layer34_source_audit": (
            v182_dynamic_layer34_source_audit
        ),
        "v172_frozen_v171_source_adapter_sha256": (
            v172_source_adapter_sha256
        ),
        "v172_frozen_v171_source_report_sha256": (
            v172_source_report_sha256
        ),
        "v172_frozen_v171_source_load": v172_source_load,
        "frozen_v171_early_token_source": (
            {
                "schema": V171_ADAPTER_SCHEMA,
                "source_adapter_sha256": v172_source_adapter_sha256,
                "source_report_sha256": v172_source_report_sha256,
                "state_dict": v172_embedded_source_state,
            }
            if args.fusion_mode == "objectnav_v172"
            else None
        ),
        "v172_onpolicy_label_acceptance": v172_onpolicy_label_acceptance,
        "v172_cached_baseline_contract": v172_cached_baseline_contract,
        "v178_bounded_source_adapter_sha256": v178_source_adapter_sha256,
        "v178_bounded_source_report_sha256": v178_source_report_sha256,
        "v178_v171_source_load": v178_source_load,
        "v182_phase_a_source_state_schema": (
            V182_SOURCE_SCHEMA
            if args.fusion_mode == "objectnav_v182_source"
            else None
        ),
        "v182_onpolicy_label_acceptance": v182_onpolicy_label_acceptance,
        "v182_frozen_source_adapter_sha256": v182_source_adapter_sha256,
        "v182_frozen_source_report_sha256": v182_source_report_sha256,
        "v182_frozen_source_load": v182_source_load,
        "frozen_v182_layer34_source": (
            {
                "schema": V182_SOURCE_SCHEMA,
                "source_adapter_sha256": v182_source_adapter_sha256,
                "source_report_sha256": v182_source_report_sha256,
                "state_dict": v182_embedded_source_state,
            }
            if args.fusion_mode == "objectnav_v182_gate"
            else None
        ),
        "v178_initial_v171_early_token_source": (
            {
                "schema": V171_ADAPTER_SCHEMA,
                "source_v172_adapter_sha256": v178_source_adapter_sha256,
                "source_v172_report_sha256": v178_source_report_sha256,
                "state_dict": v178_embedded_v171_source_state,
            }
            if args.fusion_mode == "objectnav_v178"
            else None
        ),
        "v178_onpolicy_label_acceptance": v178_onpolicy_label_acceptance,
        "v178_cached_baseline_contract": v178_cached_baseline_contract,
        "v182_onpolicy_label_acceptance": v182_onpolicy_label_acceptance,
        "v172_always_open_bounded_source_selection": (
            v172_always_open_bounded_source_selection
        ),
        "architecture_smoke_use_final_state": bool(
            args.architecture_smoke_use_final_state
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
    # R0 = the exact v182 formal launcher recipe per phase (see
    # launch_objectnav_v182_layer34_{source,gate}_formal_h100.sh).  Every
    # hyper-parameter is compared; any difference is listed by name.
    v182b_r0_reference = (
        {
            "steps": (
                3000 if args.fusion_mode == "objectnav_v182b_source" else 1500
            ),
            "selection_interval": 250,
            "maximum_decisions_per_scene": 96,
            "bridge_learning_rate": 1.0e-4,
            "gate_learning_rate": 5.0e-4,
            "ranking_weight": 0.5,
            "ranking_margin": 0.20,
            "point_aux_weight": 0.0,
            "semantic_aux_weight": 0.0,
            "ground_loss_weight": 1.0,
            "decision_loss_weight": 1.0,
            "harmful_override_weight": 1.0,
            "rescue_weight": (
                0.0 if args.fusion_mode == "objectnav_v182b_source" else 1.0
            ),
            "gate_sparsity_weight": (
                0.0 if args.fusion_mode == "objectnav_v182b_source" else 0.01
            ),
            "checkpoint_selection": "ground_preservation",
            "multi_positive_ground_loss": "listwise",
            "raw_gate_warmup_steps": 0,
            "minimum_decision_index_for_loss": 0,
            "decision_preservation_kl_weight": 0.0,
            "gradient_accumulation_rows": 1,
            "teacher_class_loss_weights": V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS,
            "architecture_smoke_use_final_state": False,
            "v182b_smoke_allow_single_class_split": False,
        }
        if args.fusion_mode in V182B_BARE_FUSION_MODES
        else None
    )
    v182b_r0_deviations = (
        {
            name: {"value": getattr(args, name), "r0": expected}
            for name, expected in v182b_r0_reference.items()
            if getattr(args, name) != expected
        }
        if v182b_r0_reference is not None
        else None
    )
    v182b_recipe = (
        {
            "schema": "nav3r-v182b-bare-frame-recipe/v1",
            "reference_frame": V182B_REFERENCE_FRAME,
            "rollout_policy": V182B_ROLLOUT_POLICY,
            "default_recipe_name": "R0_identical_to_v182_objectives",
            "steps_count_rows": True,
            "split_seed": int(args.split_seed),
            "selection_scene_count": int(args.selection_scene_count),
            "confirmation_scene_count": int(args.confirmation_scene_count),
            "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene),
            "minimum_decision_index_for_loss": int(
                args.minimum_decision_index_for_loss
            ),
            "decision_preservation_kl_weight": float(
                args.decision_preservation_kl_weight
            ),
            "decision_preservation_kl_steps": int(
                v182b_decision_preservation_kl_steps
            ),
            "gradient_accumulation_rows": int(args.gradient_accumulation_rows),
            "optimizer_updates": int(optimizer_steps),
            "checkpoint_selection": args.checkpoint_selection,
            "step0_eligible_for_checkpoint_selection": (
                args.fusion_mode == "objectnav_v182b_gate"
            ),
            "point_aux_weight": float(args.point_aux_weight),
            "semantic_aux_weight": float(args.semantic_aux_weight),
            "ground_loss_weight": float(args.ground_loss_weight),
            "decision_loss_weight": float(args.decision_loss_weight),
            "ranking_weight": float(args.ranking_weight),
            "ranking_margin": float(args.ranking_margin),
            "harmful_override_weight": float(args.harmful_override_weight),
            "rescue_weight": float(args.rescue_weight),
            "gate_sparsity_weight": float(args.gate_sparsity_weight),
            "bridge_learning_rate": float(args.bridge_learning_rate),
            "gate_learning_rate": float(args.gate_learning_rate),
            "multi_positive_ground_loss": args.multi_positive_ground_loss,
            "v182b_smoke_allow_single_class_split": bool(
                args.v182b_smoke_allow_single_class_split
            ),
            "steps": int(args.steps),
            "selection_interval": int(args.selection_interval),
            "raw_gate_warmup_steps": int(args.raw_gate_warmup_steps),
            "architecture_smoke_use_final_state": bool(
                args.architecture_smoke_use_final_state
            ),
            "r0_reference": v182b_r0_reference,
            "r0_deviations": v182b_r0_deviations,
            "recipe_deviates_from_R0": bool(v182b_r0_deviations),
            "phase_a_recipe_deviates_from_R0": (
                v182b_phase_a_recipe.get("recipe_deviates_from_R0")
                if v182b_phase_a_recipe is not None
                else None
            ),
            "minimum_decision_index_for_loss_matches_phase_a": (
                v182b_phase_a_recipe.get("minimum_decision_index_for_loss")
                == int(args.minimum_decision_index_for_loss)
                if v182b_phase_a_recipe is not None
                else None
            ),
            "teacher_class_loss_weights": dict(v182b_teacher_class_weights),
            "teacher_class_loss_weights_text": args.teacher_class_loss_weights,
            "teacher_class_weighting_active": bool(
                v182b_teacher_class_weighting_active
            ),
            "teacher_class_source": (
                "decision_label (1=object, 0=frontier), cross-checked against "
                "target_kind when the weighting is active"
            ),
            "teacher_class_weighted_terms": [
                "ground_listwise_nll",
                "ranking_hinge",
                "baseline_preservation_harm",
                "rescue",
                "v183_simulated_selection_counting_via_selection_row_filter",
            ],
            "teacher_class_unweighted_terms": [
                "decision_cross_entropy",
                "decision_preservation_kl",
                "gate_sparsity",
                "point_aux",
                "semantic_aux",
            ],
            "teacher_class_row_counts": v182b_teacher_class_row_counts,
            "teacher_class_training_steps": dict(
                v182b_teacher_class_training_steps
            ),
            "teacher_class_zero_weight_training_steps": int(
                v182b_teacher_class_zero_weight_training_steps
            ),
            "teacher_class_loss_weight_filter": (
                v182b_teacher_class_loss_weight_filter
            ),
            "teacher_class_loss_weights_matches_phase_a": (
                v182b_phase_a_recipe.get(
                    "teacher_class_loss_weights_text",
                    V182B_DEFAULT_TEACHER_CLASS_LOSS_WEIGHTS,
                )
                == args.teacher_class_loss_weights
                if v182b_phase_a_recipe is not None
                else None
            ),
            "scene_split_file": (
                str(args.scene_split_file)
                if args.scene_split_file is not None
                else None
            ),
            "scene_split_file_sha256": split_protocol.get(
                "scene_split_file_sha256"
            ),
            "scene_partition_rule": split_protocol.get("scene_partition_rule"),
        }
        if args.fusion_mode in V182B_BARE_FUSION_MODES
        else None
    )
    v182b_null_result = (
        {
            "schema": "nav3r-v182b-null-result/v1",
            "zero_gate_selected": v182b_null_result_zero_gate_selected,
            "declared_null_outcome_rule": (
                "objectnav_v182b_gate: step 0 (zero-initialized quality gate, "
                "bitwise equal to the bare frozen MTU3D baseline) is an "
                "eligible checkpoint; when the preregistered selection picks "
                "it, no evaluated trained gate beat the bare baseline on the "
                "selection scenes.  The run is a valid null result, not a "
                "failure; the adapter equals the bare baseline and must not be "
                "deployed as an intervention."
            ),
            "checkpoint_selection": args.checkpoint_selection,
            "best_step": int(best_step),
            "waived_post_restore_checks": (
                [
                    "v182_dynamic_layer34_source_audit.trained_public_gate_nonzero",
                    "v182_dynamic_layer34_source_audit."
                    "coordinate_changes_public_query_or_logits",
                    "frozen_integrity.trainable_bridge_state_changed",
                ]
                if v182b_null_result_zero_gate_selected
                else []
            ),
            "added_null_result_check": (
                "v182_dynamic_layer34_source_audit."
                "v182b_null_result_zero_gate_public_exact_cached_baseline"
                if v182b_null_result_zero_gate_selected
                else None
            ),
            "bare_frame_gates_waived": [],
            "adapter_equals_bare_baseline": v182b_null_result_zero_gate_selected,
            "deployable_as_intervention": not v182b_null_result_zero_gate_selected,
            "evaluated_checkpoint_count": len(history),
            "step0_selection_key": [
                float(value) for value in checkpoint_key(initial_selection)
            ],
            "best_trained_checkpoint": {
                "step": v182b_best_trained_step,
                "selection_key": (
                    [float(value) for value in v182b_best_trained_key]
                    if v182b_best_trained_key is not None
                    else None
                ),
            },
        }
        if args.fusion_mode == "objectnav_v182b_gate"
        else None
    )
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        adapter_payload.update(
            {
                "reference_frame": V182B_REFERENCE_FRAME,
                "shared_task_adapter_sha256": None,
                "shared_task_report_sha256": None,
                "collector_rollout_policy": V182B_ROLLOUT_POLICY,
                "collector_point_adapter_sha256": None,
                "collector_shared_task_adapter_sha256": None,
                "v182b_cached_baseline_contract": v182b_cached_baseline_contract,
                "v182b_cache_provenance_audit": v182b_cache_provenance_audit,
                "v182b_step0_bare_reference_audit": (
                    v182b_step0_bare_reference_audit
                ),
                "v182b_recipe": v182b_recipe,
                "v182b_phase_a_recipe": v182b_phase_a_recipe,
                "v182b_null_result": v182b_null_result,
                "v182b_null_result_zero_gate_selected": (
                    v182b_null_result_zero_gate_selected
                ),
                "v183_simulation_contract": v183_simulation_contract,
                "confirmation_scenes": sorted(confirmation_scene_set),
                "v182_phase_a_source_state_schema": (
                    V182_SOURCE_SCHEMA
                    if args.fusion_mode == "objectnav_v182b_source"
                    else None
                ),
                "frozen_v182_layer34_source": (
                    {
                        "schema": V182_SOURCE_SCHEMA,
                        "reference_frame": V182B_REFERENCE_FRAME,
                        "source_adapter_sha256": v182_source_adapter_sha256,
                        "source_report_sha256": v182_source_report_sha256,
                        "state_dict": v182_embedded_source_state,
                    }
                    if args.fusion_mode == "objectnav_v182b_gate"
                    else None
                ),
            }
        )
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
            "objectnav_v152", "objectnav_v159", "objectnav_v161",
            "objectnav_v169", "objectnav_v170", "objectnav_v171",
            "objectnav_v172",
            "objectnav_v178",
            "objectnav_v182_source",
            "objectnav_v182_gate",
            "objectnav_v182b_source",
            "objectnav_v182b_gate",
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
                "objectnav_v152", "objectnav_v159", "objectnav_v161",
                "objectnav_v169", "objectnav_v170", "objectnav_v171",
                "objectnav_v172",
                "objectnav_v178",
                "objectnav_v182_source",
                "objectnav_v182_gate",
                "objectnav_v182b_source",
                "objectnav_v182b_gate",
            }
            else None
        ),
        "trainable_module": (
            "zero_initialized_candidate_quality_gate_over_frozen_v182b_"
            "layer3_to_layer4_candidate_local_ptv3_source_bare_mtu3d_reference"
            if args.fusion_mode == "objectnav_v182b_gate"
            else (
            "candidate_owned_64_high_resolution_frozen_ptv3_tokens_with_same_"
            "source_visual_semantics_and_goal_conditioning_once_after_mtu3d_"
            "layer3_before_layer4_phase_a_source_only_bare_mtu3d_reference"
            if args.fusion_mode == "objectnav_v182b_source"
            else (
            "zero_initialized_candidate_quality_gate_over_frozen_v182_"
            "layer3_to_layer4_candidate_local_ptv3_source"
            if args.fusion_mode == "objectnav_v182_gate"
            else (
            "candidate_owned_64_high_resolution_frozen_ptv3_tokens_with_same_"
            "source_visual_semantics_and_goal_conditioning_once_after_mtu3d_"
            "layer3_before_layer4_phase_a_source_only"
            if args.fusion_mode == "objectnav_v182_source"
            else (
            "candidate_relative_hard_quality_gate_and_onpolicy_finetuned_"
            "v171_candidate_owned_ptv3_tokens_inside_frozen_mtu3d_srt_layers_0_1_2"
            if args.fusion_mode == "objectnav_v178"
            else (
            "deployment_visible_onpolicy_trust_mlp_and_bounded_scale_over_"
            "frozen_v171_early_ptv3_token_source"
            if args.fusion_mode == "objectnav_v172"
            else (
            "candidate_owned_64_ptv3_tokens_with_relative_geometry_"
            "three_zero_exact_rank8_lora_injections_before_mtu3d_"
            "spatial_reasoning_layers_0_1_2_ground_only_with_exact_"
            "frozen_shared_baseline_decision_logits"
            if args.fusion_mode == "objectnav_v171"
            else (
            "candidate_owned_64_ptv3_tokens_with_relative_geometry_"
            "three_zero_exact_rank8_lora_injections_before_mtu3d_"
            "spatial_reasoning_layers_0_1_2"
            if args.fusion_mode == "objectnav_v170"
            else (
            "frozen_v140_high_resolution_candidate_local_point_expert_"
            "plus_hard_rescue_harm_advantage_gate"
            if args.fusion_mode == "objectnav_v169"
            else (
            "frozen_v140_final_ground_and_geometry_score_"
            "candidatewise_residual_and_conservative_gate_only"
            if args.fusion_mode == "objectnav_v161"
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
            )))))))))))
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
        "v161_train_only_controls_used_for_optimization": (
            args.fusion_mode == "objectnav_v161"
        ),
        "v169_train_only_controls_used_for_optimization": (
            args.fusion_mode == "objectnav_v169"
        ),
        "controls_used_for_training": args.fusion_mode in {
            "objectnav_v152", "objectnav_v161", "objectnav_v169"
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
                "simulated_v183_deployed_net_rescue_on_decision_index_ge4_"
                "then_arbitrated_ground_accuracy_with_loss_tiebreak"
                if args.checkpoint_selection == "v183_simulated_net_rescue"
                else (
                "correct_cloud_joint_then_ground_then_decision_accuracy_"
                "with_loss_tiebreak"
                )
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
            "v170_fast_baseline_correct_zero_only": bool(
                args.v170_fast_baseline_correct_zero_only
            ),
            "causal_hard_negative_weight": args.causal_hard_negative_weight,
            "control_abstention_weight": args.control_abstention_weight,
            "harmful_override_weight": args.harmful_override_weight,
            "rescue_weight": args.rescue_weight,
            "gate_sparsity_weight": args.gate_sparsity_weight,
            "decision_wrong_abstention_weight": (
                args.decision_wrong_abstention_weight
            ),
            "expert_loss_weight": args.expert_loss_weight,
            "advantage_gate_weight": args.advantage_gate_weight,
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
        "v161_online_aligned_training_filter": (
            v161_online_aligned_training_filter
        ),
        "v171_online_aligned_training_filter": (
            v161_online_aligned_training_filter
            if args.fusion_mode == "objectnav_v171"
            else None
        ),
        "v172_online_aligned_training_filter": (
            v161_online_aligned_training_filter
            if args.fusion_mode == "objectnav_v172"
            else None
        ),
        "v178_online_aligned_training_filter": (
            v161_online_aligned_training_filter
            if args.fusion_mode == "objectnav_v178"
            else None
        ),
        "v172_onpolicy_label_acceptance": v172_onpolicy_label_acceptance,
        "v172_cached_baseline_contract": v172_cached_baseline_contract,
        "v172_always_open_bounded_source_selection": (
            v172_always_open_bounded_source_selection
        ),
        "v172_always_open_bounded_source_training_probe": (
            v172_always_open_bounded_source_training_probe
        ),
        "v178_onpolicy_label_acceptance": v178_onpolicy_label_acceptance,
        "v178_cached_baseline_contract": v178_cached_baseline_contract,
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
        "v161_rescue_emphasis_steps": v161_rescue_emphasis_steps,
        "v161_decision_wrong_abstention_steps": (
            v161_decision_wrong_abstention_steps
        ),
        "v169_gate_positive_steps": v169_gate_positive_steps,
        "v169_gate_harm_negative_steps": v169_gate_harm_negative_steps,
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
        "v161_train_only_objective": (
            {
                "causal_hard_negative_weight": args.causal_hard_negative_weight,
                "control_abstention_weight": args.control_abstention_weight,
                "baseline_preservation_weight": args.harmful_override_weight,
                "rescue_weight": args.rescue_weight,
                "gate_sparsity_weight": args.gate_sparsity_weight,
                "decision_wrong_abstention_weight": (
                    args.decision_wrong_abstention_weight
                ),
                "causal_hard_negative_margin": args.causal_hard_negative_margin,
                "control_cycle": list(train_control_names),
                "task_optimization_population": (
                    "official_train_online_decision_correct_rows_only"
                ),
                "decision_wrong_population_role": (
                    "train_only_zero_residual_abstention"
                ),
                "selection_metric": (
                    "official_online_predicted_class_action_rescue_minus_harm_"
                    "then_action_accuracy_then_executable_ground"
                ),
                "selection_controls_used": False,
                "external_controls_used_before_checkpoint_freeze": False,
                "decision_logits_trainable_or_modified": False,
            }
            if args.fusion_mode == "objectnav_v161"
            else None
        ),
        "v169_train_only_objective": (
            {
                "raw_candidate_local_expert_weight": args.expert_loss_weight,
                "advantage_gate_weight": args.advantage_gate_weight,
                "causal_hard_negative_weight": args.causal_hard_negative_weight,
                "control_abstention_weight": args.control_abstention_weight,
                "baseline_preservation_weight": args.harmful_override_weight,
                "rescue_weight": args.rescue_weight,
                "gate_sparsity_weight": args.gate_sparsity_weight,
                "decision_wrong_abstention_weight": (
                    args.decision_wrong_abstention_weight
                ),
                "causal_hard_negative_margin": (
                    args.causal_hard_negative_margin
                ),
                "gate_positive_rule": (
                    "frozen_v140_poe_anchor_rescues_incorrect_frozen_mtu3d_"
                    "online_action"
                ),
                "gate_harm_negative_weight": 4.0,
                "gate_other_negative_weight": 0.25,
                "expert_and_gate_optimization_decoupled": True,
                "candidate_scope": "frozen_mtu3d_selected_class_only",
                "decision_logits_trainable_or_modified": False,
                "selection_controls_used": False,
                "external_controls_used_before_checkpoint_freeze": False,
            }
            if args.fusion_mode == "objectnav_v169"
            else None
        ),
        "v171_train_only_objective": (
            {
                "task_population": (
                    "official_train_online_decision_correct_rows_only"
                ),
                "decision_wrong_rows_role": (
                    "excluded_because_exact_frozen_decision_cannot_rescue_action"
                ),
                "ground_loss_weight": args.ground_loss_weight,
                "ranking_weight": args.ranking_weight,
                "baseline_margin_preservation_weight": (
                    args.harmful_override_weight
                ),
                "baseline_preservation_population": (
                    "official_train_frozen_online_action_correct_rows"
                ),
                "decision_loss_weight": args.decision_loss_weight,
                "decision_logits_trainable_or_modified": False,
                "checkpoint_selection": (
                    "online_action_rescue_minus_harm_then_accuracy"
                ),
                "coordinate_or_wrong_controls_used_for_training": False,
                "coordinate_or_wrong_controls_evaluated_in_fast_gate": False,
            }
            if args.fusion_mode == "objectnav_v171"
            else None
        ),
        "v172_train_only_objective": (
            {
                "task_population": (
                    "official_hm3d_train_frozen_v171_onpolicy_states_with_"
                    "frozen_online_decision_correct"
                ),
                "frozen_source": "selected_v171_early_ptv3_token_ground",
                "trainable_parameters": (
                    "deployment_visible_trust_mlp_and_bounded_scale_only"
                ),
                "source_rescue_gate_target": 1.0,
                "source_rescue_gate_weight": 4.0,
                "source_harm_gate_target": 0.0,
                "source_harm_gate_weight": 4.0,
                "neutral_gate_weight": 0.25,
                "baseline_margin_preservation_weight": (
                    args.harmful_override_weight
                ),
                "rescue_weight": args.rescue_weight,
                "trust_sparsity_weight": args.gate_sparsity_weight,
                "trust_classification_weight": args.advantage_gate_weight,
                "decision_logits_trainable_or_modified": False,
                "checkpoint_selection": (
                    "online_action_rescue_minus_harm_then_accuracy"
                ),
                "controls_used_for_training_or_selection": False,
                "source_and_trust_selection_scene_disjoint_from_source_train": True,
            }
            if args.fusion_mode == "objectnav_v172"
            else None
        ),
        "v178_train_only_objective": (
            {
                "task_population": (
                    "official_hm3d_train_frozen_v175_bounded_onpolicy_states_"
                    "with_frozen_online_decision_correct"
                ),
                "initial_early_source": (
                    "v171_candidate_owned_64_ptv3_tokens_inside_mtu3d_"
                    "spatial_reasoning_layers_0_1_2"
                ),
                "trainable_parameters": (
                    "candidate_relative_early_quality_gates_plus_v171_"
                    "lora_point_semantic_geometry_projectors"
                ),
                "quality_feature_scope": (
                    "candidate_local_absolute_and_within_step_relative_"
                    "confidence_observation_age_semantics_shells_compactness_"
                    "plus_causal_reconstruction_quality"
                ),
                "baseline_margin_preservation_weight": (
                    args.harmful_override_weight
                ),
                "raw_source_rescue_weight": args.rescue_weight,
                "quality_gate_sparsity_weight": args.gate_sparsity_weight,
                "decision_wrong_abstention_weight": (
                    args.decision_wrong_abstention_weight
                ),
                "decision_logits_trainable_or_modified": False,
                "candidate_gate_closed_exact_frozen_baseline": True,
                "checkpoint_selection": (
                    "online_action_rescue_minus_harm_then_accuracy"
                ),
                "controls_used_for_training_or_selection": False,
                "training_and_selection_scenes_disjoint": True,
            }
            if args.fusion_mode == "objectnav_v178"
            else None
        ),
        "v182_train_only_objective": (
            {
                "phase": (
                    "A_candidate_local_source"
                    if args.fusion_mode == "objectnav_v182_source"
                    else "B_zero_initialized_quality_gate"
                ),
                "point_source": (
                    "decision_synchronous_zplusm_high_resolution_frozen_ptv3"
                ),
                "insertion": "once_after_mtu3d_layer3_before_layer4",
                "ground_loss_weight": args.ground_loss_weight,
                "decision_loss_weight": args.decision_loss_weight,
                "candidate_ranking_weight": args.ranking_weight,
                "baseline_preservation_weight": args.harmful_override_weight,
                "source_rescue_weight": args.rescue_weight,
                "quality_gate_sparsity_weight": args.gate_sparsity_weight,
                "controls_used_for_training_or_selection": False,
                "quality_gate_formula": (
                    "tanh(candidate_score)*Q_recon*has_local_ptv3"
                ),
                "mtu3d_ptv3_and_other_phase_frozen": True,
            }
            if args.fusion_mode in {
                "objectnav_v182_source", "objectnav_v182_gate"
            }
            else None
        ),
        "nonzero_bridge_gradient_steps": nonzero_bridge_gradient_steps,
        "point_ranker_checkpoint_sha256": ranker_checkpoint_sha256,
        "point_ranker_causal_specificity_gate": ranker_causal_specificity_gate,
        "v159_user_approved_v140_source_acceptance": v159_source_acceptance,
        "v169_candidate_only_v140_source_acceptance": v169_source_acceptance,
        "v159_dynamic_query_audit": v159_dynamic_query_audit,
        "v161_dynamic_score_audit": v161_dynamic_score_audit,
        "v169_dynamic_selective_audit": v169_dynamic_selective_audit,
        "v170_dynamic_early_token_audit": v170_dynamic_early_token_audit,
        "v171_dynamic_early_token_audit": v171_dynamic_early_token_audit,
        "v172_dynamic_onpolicy_trust_audit": (
            v172_dynamic_onpolicy_trust_audit
        ),
        "v172_frozen_v171_source_adapter_sha256": (
            v172_source_adapter_sha256
        ),
        "v172_frozen_v171_source_report_sha256": (
            v172_source_report_sha256
        ),
        "v172_frozen_v171_source_load": v172_source_load,
        "v178_dynamic_early_quality_audit": (
            v178_dynamic_early_quality_audit
        ),
        "v182_dynamic_layer34_source_audit": (
            v182_dynamic_layer34_source_audit
        ),
        "v178_bounded_source_adapter_sha256": v178_source_adapter_sha256,
        "v178_bounded_source_report_sha256": v178_source_report_sha256,
        "v178_v171_source_load": v178_source_load,
        "v182_phase_a_source_state_schema": (
            V182_SOURCE_SCHEMA
            if args.fusion_mode == "objectnav_v182_source"
            else None
        ),
        "v182_onpolicy_label_acceptance": v182_onpolicy_label_acceptance,
        "v182_frozen_source_adapter_sha256": v182_source_adapter_sha256,
        "v182_frozen_source_report_sha256": v182_source_report_sha256,
        "v182_frozen_source_load": v182_source_load,
        "architecture_smoke_use_final_state": bool(
            args.architecture_smoke_use_final_state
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
    if args.fusion_mode in V182B_BARE_FUSION_MODES:
        report["training_hyperparameters"].update(
            {
                "split_seed": int(args.split_seed),
                "confirmation_scene_count": int(args.confirmation_scene_count),
                "minimum_decision_index_for_loss": int(
                    args.minimum_decision_index_for_loss
                ),
                "decision_preservation_kl_weight": float(
                    args.decision_preservation_kl_weight
                ),
                "gradient_accumulation_rows": int(
                    args.gradient_accumulation_rows
                ),
                "v182b_smoke_allow_single_class_split": bool(
                    args.v182b_smoke_allow_single_class_split
                ),
                "teacher_class_loss_weights": args.teacher_class_loss_weights,
                "scene_split_file": (
                    str(args.scene_split_file)
                    if args.scene_split_file is not None
                    else None
                ),
            }
        )
        report.update(
            {
                "reference_frame": V182B_REFERENCE_FRAME,
                "baseline_definition": (
                    "bare_frozen_mtu3d_raw_logits_no_point_free_task_adapter"
                ),
                "shared_task_adapter_forbidden": True,
                "task_residual_added_to_point_output": False,
                "confirmation_scenes": sorted(confirmation_scene_set),
                "confirmation_rows_excluded_from_training_and_selection": (
                    len(confirmation_rows)
                ),
                "confirmation_rows_used_for_training_or_selection": False,
                "confirmation_label_rows_parsed_for_partition_only": True,
                "confirmation_decision_caches_opened_by_trainer": False,
                "v182b_null_result": v182b_null_result,
                "v182b_null_result_zero_gate_selected": (
                    v182b_null_result_zero_gate_selected
                ),
                "v182b_phase_a_recipe": v182b_phase_a_recipe,
                "selection_rows_before_minimum_decision_index_filter": (
                    v182b_minimum_decision_index_filter[
                        "selection_rows_before"
                    ]
                    if v182b_minimum_decision_index_filter is not None
                    else len(selection_rows)
                ),
                "v182b_minimum_decision_index_filter": (
                    v182b_minimum_decision_index_filter
                ),
                "v182b_teacher_class_loss_weight_filter": (
                    v182b_teacher_class_loss_weight_filter
                ),
                "v182b_teacher_class_row_counts": v182b_teacher_class_row_counts,
                "v182b_recipe": v182b_recipe,
                "v182b_cached_baseline_contract": v182b_cached_baseline_contract,
                "v182b_cache_provenance_audit": v182b_cache_provenance_audit,
                "v182b_step0_bare_reference_audit": (
                    v182b_step0_bare_reference_audit
                ),
                "v183_simulation_contract": v183_simulation_contract,
                "v182b_train_only_objective": {
                    "phase": (
                        "A_candidate_local_source"
                        if args.fusion_mode == "objectnav_v182b_source"
                        else "B_zero_initialized_quality_gate"
                    ),
                    "reference_frame": V182B_REFERENCE_FRAME,
                    "point_source": (
                        "decision_synchronous_zplusm_high_resolution_frozen_ptv3"
                    ),
                    "insertion": "once_after_mtu3d_layer3_before_layer4",
                    "ground_loss_weight": args.ground_loss_weight,
                    "decision_loss_weight": args.decision_loss_weight,
                    "decision_preservation_kl_weight": (
                        args.decision_preservation_kl_weight
                    ),
                    "candidate_ranking_weight": args.ranking_weight,
                    "baseline_preservation_weight": args.harmful_override_weight,
                    "source_rescue_weight": args.rescue_weight,
                    "quality_gate_sparsity_weight": args.gate_sparsity_weight,
                    "point_aux_weight": args.point_aux_weight,
                    "semantic_aux_weight": args.semantic_aux_weight,
                    "controls_used_for_training_or_selection": False,
                    "quality_gate_formula": (
                        "tanh(candidate_score)*Q_recon*has_local_ptv3"
                    ),
                    "mtu3d_ptv3_and_other_phase_frozen": True,
                    "shared_point_free_task_adapter_anywhere": False,
                },
            }
        )
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "report": str(report_path)}))
    if args.fusion_mode == "objectnav_v182b_gate":
        print(
            json.dumps(
                {
                    "v182b_null_result_zero_gate_selected": (
                        v182b_null_result_zero_gate_selected
                    ),
                    "best_step": int(best_step),
                }
            )
        )
    if report["status"] not in {"pass", "phase1_ready"}:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
