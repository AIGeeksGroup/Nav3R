#!/usr/bin/env python3
"""Train three scalar gates over a frozen v102 ranker and frozen MTU3D logits."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
    finish_accumulated_optimizer_step,
    hierarchical_causal_specificity_gate,
    multi_positive_listwise_loss,
    paired_scene_bootstrap,
    positive_mask_tensor,
    sha256_file,
    state_dict_sha256,
)


CONTROL_SEED = 2026081703
CONTROL_NAMES = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "ptv3_backbone_zero",
)
PRIMARY_CONTROLS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--point-ranker-checkpoint", type=Path, required=True)
    parser.add_argument("--point-ranker-report", type=Path, required=True)
    parser.add_argument("--point-control-binding-audit", type=Path)
    parser.add_argument(
        "--evaluation-only-gate-checkpoint",
        type=Path,
        help=(
            "Recover a previously trained, hash-locked gate and rerun only "
            "the complete selection/control evaluation. No optimizer step is taken."
        ),
    )
    parser.add_argument("--mtu3d-stage2-checkpoint", type=Path)
    parser.add_argument("--shared-task-adapter", type=Path)
    parser.add_argument("--shared-task-report", type=Path)
    parser.add_argument("--shared-task-logit-cache", type=Path)
    parser.add_argument(
        "--allow-user-approved-shared-task-ground-shortfall",
        action="store_true",
        help=(
            "Accept a point-free shared task baseline only when its sole "
            "predeclared-gate failure is ground accuracy below 35%, its "
            "observed ground accuracy is at least 33%, and every other gate "
            "passes.  The original failed status remains unchanged and the "
            "override is recorded in the fusion artifacts."
        ),
    )
    parser.add_argument(
        "--allow-user-approved-coordinate-specificity-shortfall",
        action="store_true",
        help=(
            "Permit formal navigation evaluation of a point ranker whose "
            "original causal gate passed and whose semantic/PTv3 specificity "
            "passes, but whose correct-minus-coordinate-shuffle top-1 gap is "
            "non-negative and below the predeclared 1pp threshold. This "
            "requires an exact passing control-binding audit; every artifact "
            "preserves the shortfall and excludes a fine-geometry claim."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--selection-interval", type=int, default=100)
    parser.add_argument(
        "--gradient-accumulation-rows",
        type=int,
        default=1,
        help=(
            "Number of independently sampled decisions whose mean gradient "
            "forms one scalar-gate optimizer update."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=1.0e-2)
    parser.add_argument("--ground-loss-weight", type=float, default=1.0)
    parser.add_argument("--decision-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--positive-set-objective",
        choices=("peak", "probability_mass"),
        default="peak",
        help="Listwise grounding objective for official multi-positive labels.",
    )
    parser.add_argument(
        "--joint-aligned-ground-loss",
        action="store_true",
        help=(
            "For ground-only fusion, emphasize rows where the frozen MTU3D "
            "object/frontier decision is correct.  This aligns the trainable "
            "ground gate with the deployed joint decision without changing "
            "the evaluation metric or using labels at inference."
        ),
    )
    parser.add_argument(
        "--joint-aligned-ground-aux-weight",
        type=float,
        default=0.25,
        help=(
            "Ground-loss weight retained on rows whose frozen MTU3D type "
            "decision is wrong; the remaining weight is joint-aligned."
        ),
    )
    parser.add_argument(
        "--fusion-variant",
        choices=(
            "v103_scalar",
            "v105_confidence",
            "v108_calibrated_confidence",
            "v115_predicted_class_calibrated",
        ),
        default="v103_scalar",
    )
    parser.add_argument(
        "--ground-only-fusion",
        action="store_true",
        help=(
            "Keep the frozen MTU3D object/frontier decision logits exact and "
            "train only within-type PTv3 candidate reranking."
        ),
    )
    parser.add_argument(
        "--allow-v102-type-threshold-only-development",
        action="store_true",
        help=(
            "Permit a development-only complementarity probe when the v102 "
            "source failed exactly and only its absolute 58% type threshold. "
            "The resulting checkpoint/report is never formal evidence."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def shared_task_selection_acceptance(
    task_report: Mapping[str, Any],
    *,
    allow_user_approved_ground_shortfall: bool,
) -> dict[str, Any]:
    """Fail closed unless a shared baseline passed or has one approved shortfall."""

    selection = task_report.get("selection")
    if not isinstance(selection, Mapping):
        raise RuntimeError("v120 shared task selection is missing")
    gate = selection.get("gate")
    task = selection.get("task")
    if not isinstance(gate, Mapping) or not isinstance(task, Mapping):
        raise RuntimeError("v120 shared task gate/metrics are missing")
    failures = sorted(
        key for key, value in gate.items() if key != "passed" and value is not True
    )
    if task_report.get("status") == "phase1_ready" and gate.get("passed") is True:
        return {
            "mode": "predeclared_gate_pass",
            "original_status": "phase1_ready",
            "original_gate_passed": True,
            "original_gate_failures": [],
            "user_approved_override": False,
        }
    allowed_failure = ["absolute_ground_at_least_35pct"]
    observed_ground = float(task.get("ground_accuracy", float("nan")))
    if (
        allow_user_approved_ground_shortfall
        and task_report.get("status") == "fail"
        and gate.get("passed") is False
        and failures == allowed_failure
        and observed_ground >= 0.33
    ):
        return {
            "mode": "explicit_user_approved_ground_shortfall",
            "original_status": "fail",
            "original_gate_passed": False,
            "original_gate_failures": failures,
            "user_approved_override": True,
            "predeclared_ground_threshold": 0.35,
            "minimum_approved_ground_accuracy": 0.33,
            "observed_ground_accuracy": observed_ground,
        }
    raise RuntimeError(
        "v120 refuses a shared task adapter that failed; "
        f"failures={failures}, observed_ground={observed_ground:.6f}, "
        "approved_shortfall="
        f"{allow_user_approved_ground_shortfall}"
    )


def point_ranker_source_acceptance(
    ranker_report: Mapping[str, Any],
    *,
    allow_user_approved_coordinate_shortfall: bool,
    allow_type_threshold_only_development: bool = False,
) -> dict[str, Any]:
    """Fail closed, except for the explicitly approved coordinate-only shortfall."""

    best = ranker_report.get("best_selection")
    if not isinstance(best, Mapping):
        raise RuntimeError("v103 point-ranker best selection is missing")
    source_gate = best.get("strict_information_gate")
    conditions = best.get("conditions")
    if not isinstance(source_gate, Mapping) or not isinstance(conditions, Mapping):
        raise RuntimeError("v103 point-ranker causal gate/conditions are missing")
    source_specificity_gate = hierarchical_causal_specificity_gate(conditions)
    source_gate_failures = sorted(
        key
        for key, value in source_gate.items()
        if key != "passed" and value is not True
    )
    specificity_failures = sorted(
        key for key, value in source_specificity_gate.items() if value is not True
    )
    correct = float(conditions["correct"]["top1_accuracy"])
    gaps = {
        name: correct - float(conditions[name]["top1_accuracy"])
        for name in (
            "coordinate_shuffle",
            "semantic_shuffle",
            "ptv3_backbone_zero",
        )
    }
    if (
        source_gate.get("passed") is True
        and not source_gate_failures
        and not specificity_failures
    ):
        return {
            "mode": "all_predeclared_source_gates_pass",
            "original_information_gate_passed": True,
            "original_information_gate_failures": [],
            "specificity_gate": source_specificity_gate,
            "specificity_gate_failures": [],
            "observed_top1_gaps": gaps,
            "coordinate_specificity_user_approved_override": False,
            "full_predeclared_causal_claim_eligible": True,
            "formal_navigation_evaluation_eligible": True,
        }
    if (
        allow_type_threshold_only_development
        and source_gate.get("passed") is False
        and source_gate_failures == ["correct_type_accuracy_at_least_58pct"]
        and not specificity_failures
    ):
        return {
            "mode": "development_only_type_threshold_shortfall",
            "original_information_gate_passed": False,
            "original_information_gate_failures": source_gate_failures,
            "specificity_gate": source_specificity_gate,
            "specificity_gate_failures": [],
            "observed_top1_gaps": gaps,
            "coordinate_specificity_user_approved_override": False,
            "full_predeclared_causal_claim_eligible": False,
            "formal_navigation_evaluation_eligible": False,
        }
    allowed_specificity_failure = [
        "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle"
    ]
    coordinate_only_shortfall = (
        source_gate.get("passed") is True
        and not source_gate_failures
        and specificity_failures == allowed_specificity_failure
        and 0.0 <= gaps["coordinate_shuffle"] < 0.01
        and gaps["semantic_shuffle"] >= 0.01
        and gaps["ptv3_backbone_zero"] >= 0.03
    )
    if allow_user_approved_coordinate_shortfall and coordinate_only_shortfall:
        return {
            "mode": "explicit_user_approved_coordinate_specificity_shortfall",
            "original_information_gate_passed": True,
            "original_information_gate_failures": [],
            "specificity_gate": source_specificity_gate,
            "specificity_gate_failures": specificity_failures,
            "observed_top1_gaps": gaps,
            "predeclared_coordinate_gap": 0.01,
            "coordinate_specificity_user_approved_override": True,
            "full_predeclared_causal_claim_eligible": False,
            "formal_navigation_evaluation_eligible": True,
        }
    raise RuntimeError(
        "v103 refuses a point ranker without the required causal specificity; "
        f"information_failures={source_gate_failures}, "
        f"specificity_failures={specificity_failures}, gaps={gaps}, "
        "coordinate_shortfall_approved="
        f"{allow_user_approved_coordinate_shortfall}"
    )


def tensor_sha256(path: Path) -> str:
    return sha256_file(path)


def json_safe_argument(value: Any) -> Any:
    """Convert argparse values to JSON without losing path provenance."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_safe_argument(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): json_safe_argument(item) for key, item in value.items()}
    return value


def tensor_value_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def condition_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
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
    }


def joint_aligned_ground_weight(
    *,
    frozen_decision_prediction: int,
    decision_target: int,
    auxiliary_weight: float,
) -> float:
    """Return a bounded train-only weight aligned with frozen-decision joint utility."""

    if not 0.0 <= auxiliary_weight <= 1.0:
        raise ValueError("joint-aligned auxiliary weight must be within [0, 1]")
    frozen_correct = int(frozen_decision_prediction) == int(decision_target)
    return float(auxiliary_weight + (1.0 - auxiliary_weight) * frozen_correct)


def fusion_checkpoint_selection_key(
    correct_condition: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    """Select a control-free dev checkpoint by deployed discrete behavior."""

    return (
        float(correct_condition["joint_accuracy"]),
        float(correct_condition["ground_accuracy"]),
        float(correct_condition["decision_accuracy"]),
        -float(correct_condition["mean_loss"]),
    )


def complementarity_summary(
    baseline: list[dict[str, Any]], fused: list[dict[str, Any]]
) -> dict[str, Any]:
    """Describe whether fusion adds correct states or merely replaces them."""

    if len(baseline) != len(fused) or not baseline:
        raise ValueError("v103 complementarity needs aligned non-empty records")
    for left, right in zip(baseline, fused):
        if left["identity"] != right["identity"]:
            raise RuntimeError("v103 complementarity record identity drift")
    result: dict[str, Any] = {
        "record_count": len(baseline),
        "joint_prediction_change_rate": float(
            np.mean(
                [
                    left["prediction"] != right["prediction"]
                    for left, right in zip(baseline, fused)
                ]
            )
        ),
    }
    for metric in ("ground_correct", "decision_correct", "joint_correct"):
        left = np.asarray([bool(row[metric]) for row in baseline], dtype=bool)
        right = np.asarray([bool(row[metric]) for row in fused], dtype=bool)
        result[metric] = {
            "both_correct": float(np.mean(left & right)),
            "fused_only_correct": float(np.mean((~left) & right)),
            "baseline_only_correct": float(np.mean(left & (~right))),
            "either_correct_oracle": float(np.mean(left | right)),
            "both_wrong": float(np.mean((~left) & (~right))),
        }
    return result


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.label = [path.resolve() for path in args.label]
    args.point_ranker_checkpoint = args.point_ranker_checkpoint.resolve()
    args.point_ranker_report = args.point_ranker_report.resolve()
    if args.point_control_binding_audit is not None:
        args.point_control_binding_audit = args.point_control_binding_audit.resolve()
    if args.evaluation_only_gate_checkpoint is not None:
        args.evaluation_only_gate_checkpoint = (
            args.evaluation_only_gate_checkpoint.resolve()
        )
    if (
        args.allow_user_approved_coordinate_specificity_shortfall
        and args.point_control_binding_audit is None
    ):
        raise ValueError(
            "coordinate-specificity approval requires a point control-binding audit"
        )
    shared_paths = (
        args.shared_task_adapter,
        args.shared_task_report,
        args.shared_task_logit_cache,
    )
    if any(value is not None for value in shared_paths) and not all(
        value is not None for value in shared_paths
    ):
        raise ValueError("v120 shared task adapter/report/logit cache are a matched trio")
    if all(value is not None for value in shared_paths):
        args.shared_task_adapter = args.shared_task_adapter.resolve()
        args.shared_task_report = args.shared_task_report.resolve()
        args.shared_task_logit_cache = args.shared_task_logit_cache.resolve()
    if args.mtu3d_stage2_checkpoint is not None:
        args.mtu3d_stage2_checkpoint = args.mtu3d_stage2_checkpoint.resolve()
    if args.shared_task_adapter is not None and args.mtu3d_stage2_checkpoint is None:
        raise ValueError("v120 shared task fusion requires the MTU3D stage-2 file")
    if (
        args.allow_user_approved_shared_task_ground_shortfall
        and args.shared_task_adapter is None
    ):
        raise ValueError("shared-task ground shortfall approval requires a shared task")
    expected_mtu3d_stage2_sha256 = (
        sha256_file(args.mtu3d_stage2_checkpoint)
        if args.mtu3d_stage2_checkpoint is not None
        else None
    )
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(
        args.steps,
        args.selection_interval,
        args.gradient_accumulation_rows,
        args.maximum_decisions_per_scene,
    ) < 1:
        raise ValueError("v103 step/count arguments must be positive")
    if args.steps < args.gradient_accumulation_rows:
        raise ValueError("v113 steps must cover at least one accumulated batch")
    if args.steps % args.gradient_accumulation_rows != 0:
        raise ValueError("v113 steps must be divisible by accumulation rows")
    if args.selection_interval % args.gradient_accumulation_rows != 0:
        raise ValueError(
            "v113 selection interval must be divisible by accumulation rows"
        )
    if min(args.learning_rate, args.ground_loss_weight, args.decision_loss_weight) <= 0:
        raise ValueError("v103 learning rate and loss weights must be positive")
    if not 0.0 <= args.joint_aligned_ground_aux_weight <= 1.0:
        raise ValueError("joint-aligned ground auxiliary weight must be within [0, 1]")
    if args.joint_aligned_ground_loss and not args.ground_only_fusion:
        raise ValueError("joint-aligned ground loss requires ground-only fusion")
    if args.ground_only_fusion and args.fusion_variant not in {
        "v105_confidence",
        "v108_calibrated_confidence",
        "v115_predicted_class_calibrated",
    }:
        raise ValueError("ground-only fusion requires a confidence variant")
    if (
        args.fusion_variant == "v115_predicted_class_calibrated"
        and not args.ground_only_fusion
    ):
        raise ValueError("v115 requires ground-only fusion")
    sys.path.insert(0, str(args.project_root))
    from nav3r.integration.mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
        FrozenV102HierarchicalLogitFusionV103,
        V103_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_confidence_logit_fusion_v105 import (
        FrozenV102ConfidenceLogitFusionV105,
        V105_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_calibrated_confidence_logit_fusion_v108 import (
        FrozenV102CalibratedConfidenceLogitFusionV108,
        V108_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_predicted_class_logit_fusion_v115 import (
        FrozenV102PredictedClassLogitFusionV115,
        V115_ADAPTER_SCHEMA,
    )
    from nav3r.integration.ptv3_candidate_type_ranker_v66 import (
        CandidateLocalPTV3TypeRankerV66,
    )
    from nav3r.integration.ptv3_candidate_goal_type_ranker_v104 import (
        CandidateLocalPTV3GoalTypeRankerV104,
    )
    from nav3r.integration.ptv3_candidate_dual_type_ranker_v106 import (
        CandidateLocalPTV3DualTypeRankerV106,
    )
    from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
        CandidateLocalPTV3MaxTypeRankerV107,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        build_wrong_mapping,
        canonical_sha,
        choose_scene_oof_split,
        choose_scene_split,
        load_payload,
        nested_to,
        read_labels,
        shuffle_coordinates,
        shuffle_semantics,
        shuffled_local_memory,
        transplant_local_memory,
        zero_ptv3_backbone,
        zero_semantics,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("v103 requested CUDA but none is available")
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    ranker_report = json.loads(args.point_ranker_report.read_text(encoding="utf-8"))
    if ranker_report.get("schema") != (
        "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
    ):
        raise RuntimeError("v103 requires a v102 point-ranker report")
    if ranker_report.get("formal_hm3d_validation_touched") is not False:
        raise RuntimeError("v103 point ranker touched formal HM3D validation")
    source_gate = ranker_report["best_selection"]["strict_information_gate"]
    source_acceptance = point_ranker_source_acceptance(
        ranker_report,
        allow_user_approved_coordinate_shortfall=(
            args.allow_user_approved_coordinate_specificity_shortfall
        ),
        allow_type_threshold_only_development=(
            args.allow_v102_type_threshold_only_development
        ),
    )
    source_specificity_gate = source_acceptance["specificity_gate"]
    source_gate_failures = sorted(
        key
        for key, value in source_gate.items()
        if key != "passed" and value is not True
    )
    development_source_override = False
    if not source_gate["passed"]:
        development_source_override = bool(
            args.allow_v102_type_threshold_only_development
            and source_gate_failures == ["correct_type_accuracy_at_least_58pct"]
        )
        if not development_source_override:
            raise RuntimeError(
                "v103 refuses a v102 ranker that failed its causal gate; "
                f"failures={source_gate_failures}"
            )
    point_control_binding_audit = None
    if args.point_control_binding_audit is not None:
        point_control_binding_audit = json.loads(
            args.point_control_binding_audit.read_text(encoding="utf-8")
        )
        expected_label_sha256 = sha256_file(args.label[0])
        if (
            point_control_binding_audit.get("schema")
            != "nav3r-candidate-control-binding-audit/v74"
            or point_control_binding_audit.get("status") != "pass"
            or point_control_binding_audit.get("gates", {}).get("passed") is not True
            or point_control_binding_audit.get("labels_sha256")
            != expected_label_sha256
        ):
            raise RuntimeError(
                "coordinate-specificity approval requires the exact passing "
                "v74 audit for the current labels"
            )
    payload = torch.load(
        args.point_ranker_checkpoint, map_location="cpu", weights_only=False
    )
    if payload.get("schema") != (
        "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
    ):
        raise RuntimeError("v103 point-ranker checkpoint schema mismatch")
    ranker_class = {
        "v66_type_hierarchical": CandidateLocalPTV3TypeRankerV66,
        "v104_goal_type_hierarchical": CandidateLocalPTV3GoalTypeRankerV104,
        "v106_dual_type_hierarchical": CandidateLocalPTV3DualTypeRankerV106,
        "v107_max_type_hierarchical": CandidateLocalPTV3MaxTypeRankerV107,
    }.get(str(payload.get("ranker_variant")))
    if ranker_class is None:
        raise RuntimeError("v103 does not recognize the v102 ranker variant")
    ranker = ranker_class(
        categories=payload["categories"],
        rank=int(payload["rank"]),
        num_heads=int(payload["heads"]),
    )
    ranker.load_state_dict(payload["state_dict"], strict=True)
    if state_dict_sha256(ranker.state_dict()) != ranker_report.get(
        "selected_ranker_state_sha256_after_training"
    ):
        raise RuntimeError("v103 point-ranker state/report identity mismatch")
    ranker_checkpoint_sha256 = tensor_sha256(args.point_ranker_checkpoint)
    fusion_class = {
        "v103_scalar": FrozenV102HierarchicalLogitFusionV103,
        "v105_confidence": FrozenV102ConfidenceLogitFusionV105,
        "v108_calibrated_confidence": (
            FrozenV102CalibratedConfidenceLogitFusionV108
        ),
        "v115_predicted_class_calibrated": (
            FrozenV102PredictedClassLogitFusionV115
        ),
    }[args.fusion_variant]
    fusion = fusion_class(
        ranker, ranker_checkpoint_sha256=ranker_checkpoint_sha256
    ).to(device)
    for parameter in fusion.parameters():
        parameter.requires_grad = False
    if args.fusion_variant in {
        "v105_confidence",
        "v108_calibrated_confidence",
        "v115_predicted_class_calibrated",
    }:
        for name, parameter in fusion.named_parameters():
            parameter.requires_grad = not name.startswith("ranker.") and not (
                args.ground_only_fusion and name.startswith("decision_gate.")
            )
    else:
        for parameter in (
            fusion.object_ground_gate_raw,
            fusion.frontier_ground_gate_raw,
            fusion.decision_gate_raw,
        ):
            parameter.requires_grad = True
    trainable = {
        name: parameter
        for name, parameter in fusion.named_parameters()
        if parameter.requires_grad
    }
    expected_trainable_count = (
        12
        if args.ground_only_fusion
        else (
            18
            if args.fusion_variant
            in {
                "v105_confidence",
                "v108_calibrated_confidence",
                "v115_predicted_class_calibrated",
            }
            else 3
        )
    )
    if sum(parameter.numel() for parameter in trainable.values()) != expected_trainable_count:
        raise RuntimeError("v103/v105 trainable parameter boundary drifted")
    ranker_state_before = state_dict_sha256(fusion.ranker.state_dict())

    all_rows = read_labels(args.label)
    if any(
        row.get("schema") != "nav3r-objectnav-training-teacher/v86"
        for row in all_rows
    ):
        raise RuntimeError("v103 requires only v86 multi-positive labels")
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
            raise ValueError("v103 fold-index must be zero for fold-count one")
        training_rows, selection_rows = choose_scene_split(
            rows, args.selection_scene_count
        )
        split_protocol = {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": args.selection_scene_count,
            "external_split": None,
        }
    split_scene_sets = [
        {str(row["scene_id"]) for row in values}
        for values in (training_rows, selection_rows, external_rows)
    ]
    if any(
        split_scene_sets[left] & split_scene_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("v103 scene split overlap")
    ranker_split = ranker_report.get("split_protocol") or {}
    if int(ranker_split.get("fold_count", -1)) != args.fold_count or int(
        ranker_split.get("fold_index", -1)
    ) != args.fold_index:
        raise RuntimeError("v102 ranker and v103 fusion use different folds")
    if args.fold_count == 1 and int(
        ranker_split.get("selection_scene_count", -1)
    ) != args.selection_scene_count:
        raise RuntimeError("v102 ranker and v103 selection scenes differ")

    shared_task_records: Mapping[str, Mapping[str, Any]] | None = None
    shared_task_metadata: dict[str, Any] | None = None
    if args.shared_task_adapter is not None:
        assert args.shared_task_report is not None
        assert args.shared_task_logit_cache is not None
        task_report = json.loads(
            args.shared_task_report.read_text(encoding="utf-8")
        )
        if task_report.get("schema") != (
            "nav3r-frozen-mtu3d-objectnav-task-training/v119"
        ):
            raise RuntimeError("v120 shared task report schema mismatch")
        task_selection_acceptance = shared_task_selection_acceptance(
            task_report,
            allow_user_approved_ground_shortfall=(
                args.allow_user_approved_shared_task_ground_shortfall
            ),
        )
        if task_report.get("formal_hm3d_validation_touched") is not False:
            raise RuntimeError("v120 shared task adapter touched formal validation")
        if task_report.get("task_adapter_uses_points") is not False or (
            task_report.get("task_adapter_uses_goal_coordinates") is not False
        ):
            raise RuntimeError("v120 shared task baseline is not point/goal free")
        task_adapter_sha = sha256_file(args.shared_task_adapter)
        task_cache_sha = sha256_file(args.shared_task_logit_cache)
        if task_report.get("checkpoint_sha256") != task_adapter_sha or (
            task_report.get("logit_cache_sha256") != task_cache_sha
        ):
            raise RuntimeError("v120 shared task artifact hashes drifted")
        task_split = task_report.get("split_protocol") or {}
        if task_split != split_protocol:
            raise RuntimeError("v120 point fusion and shared task splits differ")
        cache_payload = torch.load(
            args.shared_task_logit_cache, map_location="cpu", weights_only=False
        )
        if cache_payload.get("schema") != (
            "nav3r-frozen-mtu3d-objectnav-task-logits/v119"
        ):
            raise RuntimeError("v120 shared task logit cache schema mismatch")
        if cache_payload.get("task_adapter_checkpoint_sha256") != task_adapter_sha:
            raise RuntimeError("v120 shared task logit/adapter identity mismatch")
        if (
            cache_payload.get("mtu3d_stage2_checkpoint_sha256")
            != expected_mtu3d_stage2_sha256
        ):
            raise RuntimeError("v120 shared task MTU3D checkpoint identity mismatch")
        expected_row_identity = canonical_sha(
            sorted(
                [
                    [
                        str(row["episode_identity_sha256"]),
                        int(row["decision_index"]),
                    ]
                    for row in rows
                ]
            )
        )
        if (
            cache_payload.get("row_identity_sha256") != expected_row_identity
            or int(cache_payload.get("record_count", -1)) != len(rows)
            or task_report.get("row_identity_sha256") != expected_row_identity
        ):
            raise RuntimeError("v120 shared task row population drifted")
        shared_task_records = cache_payload.get("records")
        if not isinstance(shared_task_records, Mapping) or len(
            shared_task_records
        ) != len(rows):
            raise RuntimeError("v120 shared task cache records are incomplete")
        shared_task_metadata = {
            "adapter": str(args.shared_task_adapter),
            "adapter_sha256": task_adapter_sha,
            "report": str(args.shared_task_report),
            "report_sha256": sha256_file(args.shared_task_report),
            "logit_cache": str(args.shared_task_logit_cache),
            "logit_cache_sha256": task_cache_sha,
            "row_identity_sha256": expected_row_identity,
            "uses_points": False,
            "uses_goal_coordinates": False,
            "same_logits_for_baseline_correct_and_all_controls": True,
            "selection_acceptance": task_selection_acceptance,
        }

    category_to_index = fusion.ranker.category_to_index
    training_wrong = {
        f"wrong_scene_{replica}": build_wrong_mapping(training_rows, replica)
        for replica in range(1, 4)
    }
    selection_wrong = {
        f"wrong_scene_{replica}": build_wrong_mapping(selection_rows, replica)
        for replica in range(1, 4)
    }

    def load_row(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        cached = load_payload(row)
        observed_mtu3d_sha = str(
            (cached.get("frozen_checkpoint_sha256") or {}).get(
                "mtu3d_stage2", ""
            )
        )
        if expected_mtu3d_stage2_sha256 is not None and (
            observed_mtu3d_sha != expected_mtu3d_stage2_sha256
        ):
            raise RuntimeError(
                "v120 decision cache MTU3D checkpoint identity drift: "
                f"{observed_mtu3d_sha} != {expected_mtu3d_stage2_sha256}"
            )
        if shared_task_records is not None:
            identity = (
                f"{row['episode_identity_sha256']}:"
                f"{int(row['decision_index'])}"
            )
            task_value = shared_task_records.get(identity)
            if not isinstance(task_value, Mapping):
                raise RuntimeError("v120 shared task row is missing")
            if task_value.get("baseline_ground_sha256") != tensor_value_sha256(
                cached["baseline_ground_logits"]
            ) or task_value.get(
                "baseline_decision_sha256"
            ) != tensor_value_sha256(cached["baseline_decision_logits"]):
                raise RuntimeError("v120 shared task/raw baseline logit identity drift")
            cached = dict(cached)
            cached["raw_mtu3d_ground_logits"] = cached["baseline_ground_logits"]
            cached["raw_mtu3d_decision_logits"] = cached[
                "baseline_decision_logits"
            ]
            cached["baseline_ground_logits"] = task_value[
                "ground_logits"
            ].clone()
            cached["baseline_decision_logits"] = task_value[
                "decision_logits"
            ].clone()
        local = nested_to(cached["local_memory"], device)
        batch = nested_to(cached["batch"], device)
        local["candidate_is_object"] = batch["real_obj_pad_masks"].bool()
        return cached, {"local": local, "batch": batch}

    def category(row: Mapping[str, Any]) -> torch.Tensor:
        return torch.tensor(
            [category_to_index[str(row["object_category"])]],
            dtype=torch.long,
            device=device,
        )

    def controlled_local(
        name: str,
        local: Mapping[str, Any],
        split_rows: list[dict[str, Any]],
        wrong: Mapping[str, Mapping[int, int]],
        index: int,
    ) -> dict[str, Any]:
        if name == "candidate_binding_shuffle":
            return shuffled_local_memory(local, seed=CONTROL_SEED + index)
        if name == "semantic_zero":
            return zero_semantics(local)
        if name == "coordinate_shuffle":
            return shuffle_coordinates(local, seed=CONTROL_SEED + index)
        if name == "semantic_shuffle":
            return shuffle_semantics(local, seed=CONTROL_SEED + index)
        if name == "ptv3_backbone_zero":
            return zero_ptv3_backbone(local)
        if name not in wrong:
            raise ValueError(f"unknown v103 control {name}")
        _, source = load_row(split_rows[int(wrong[name][index])])
        return transplant_local_memory(
            local, source["local"], seed=CONTROL_SEED + index
        )

    def fused_logits(
        cached: Mapping[str, Any],
        batch: Mapping[str, Any],
        local: Mapping[str, Any],
        goal: torch.Tensor,
        *,
        gate_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = fusion.residuals(
            local,
            goal,
            real_object_mask=batch["real_obj_pad_masks"],
            **(
                {
                    "baseline_ground_logits": cached["baseline_ground_logits"].to(
                        device
                    ).float(),
                    "baseline_decision_logits": cached["baseline_decision_logits"].to(
                        device
                    ).float(),
                }
                if args.fusion_variant
                in {
                    "v105_confidence",
                    "v108_calibrated_confidence",
                    "v115_predicted_class_calibrated",
                }
                else {}
            ),
            gate_mode=gate_mode,
        )
        decision_delta = residual["decision_delta"]
        if args.ground_only_fusion:
            decision_delta = torch.zeros_like(decision_delta)
        ground = cached["baseline_ground_logits"].to(device).float()
        decision = cached["baseline_decision_logits"].to(device).float()
        return ground + residual["ground_delta"], decision + decision_delta

    def row_loss_metrics(
        row: Mapping[str, Any],
        local: Mapping[str, Any],
        ground: torch.Tensor,
        decision: torch.Tensor,
    ) -> dict[str, Any]:
        positive = positive_mask_tensor(row, local)
        decision_target = int(row["decision_label"])
        real = local["candidate_is_object"].bool()
        valid = local["query_valid"].bool()
        teacher_class = real if decision_target == 1 else (~real & valid)
        ground_loss = multi_positive_listwise_loss(
            ground,
            positive,
            teacher_class,
            objective=args.positive_set_objective,
        )
        decision_target_tensor = torch.tensor(
            [decision_target], dtype=torch.long, device=device
        )
        decision_loss = F.cross_entropy(decision, decision_target_tensor)
        decision_prediction = int(decision.argmax(dim=-1).item())
        ground_training_weight = (
            joint_aligned_ground_weight(
                frozen_decision_prediction=decision_prediction,
                decision_target=decision_target,
                auxiliary_weight=args.joint_aligned_ground_aux_weight,
            )
            if args.joint_aligned_ground_loss
            else 1.0
        )
        optimization_loss = (
            args.ground_loss_weight * ground_training_weight * ground_loss
            + args.decision_loss_weight * decision_loss
        )
        evaluation_loss = (
            args.ground_loss_weight * ground_loss
            + args.decision_loss_weight * decision_loss
        )
        ground_prediction = int(
            ground.masked_fill(~teacher_class, float("-inf"))
            .argmax(dim=-1)
            .item()
        )
        ground_correct = int(bool(positive[0, ground_prediction]))
        decision_correct = int(decision_prediction == decision_target)
        return {
            "loss_tensor": optimization_loss,
            "loss": float(evaluation_loss.detach().cpu()),
            "optimization_loss": float(optimization_loss.detach().cpu()),
            "ground_training_weight": ground_training_weight,
            "ground_prediction": ground_prediction,
            "decision_prediction": decision_prediction,
            "ground_correct": ground_correct,
            "decision_correct": decision_correct,
            "joint_correct": ground_correct * decision_correct,
            "valid_logits": ground[teacher_class].detach().cpu().tolist(),
        }

    @torch.no_grad()
    def evaluate(
        split_rows: list[dict[str, Any]], *, include_controls: bool
    ) -> dict[str, Any]:
        fusion.eval()
        wrong = {}
        if include_controls:
            wrong = selection_wrong if split_rows is selection_rows else {
                name: build_wrong_mapping(split_rows, replica)
                for replica, name in enumerate(
                    ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3"), start=1
                )
            }
        names = ("baseline", "correct", *CONTROL_NAMES) if include_controls else (
            "correct",
        )
        records = {name: [] for name in names}
        exact_zero = 0
        for index, row in enumerate(split_rows):
            cached, loaded = load_row(row)
            local = loaded["local"]
            batch = loaded["batch"]
            goal = category(row)
            baseline_ground = cached["baseline_ground_logits"].to(device).float()
            baseline_decision = cached["baseline_decision_logits"].to(device).float()
            condition_local = {"correct": local}
            if include_controls:
                for name in CONTROL_NAMES:
                    condition_local[name] = controlled_local(
                        name, local, split_rows, wrong, index
                    )
            for name in names:
                if name == "baseline":
                    ground, decision = baseline_ground, baseline_decision
                else:
                    ground, decision = fused_logits(
                        cached, batch, condition_local[name], goal, gate_mode="public"
                    )
                metrics = row_loss_metrics(row, local, ground, decision)
                records[name].append(
                    {
                        "identity": (
                            f"{row['episode_identity_sha256']}:"
                            f"{int(row['decision_index'])}"
                        ),
                        "scene": str(row["scene_id"]),
                        "prediction": (
                            f"{metrics['decision_prediction']}:"
                            f"{metrics['ground_prediction']}"
                        ),
                        "correct": metrics["ground_correct"],
                        "type_correct": metrics["decision_correct"],
                        **{key: value for key, value in metrics.items() if key != "loss_tensor"},
                    }
                )
                if name == "ptv3_backbone_zero":
                    exact_zero += int(
                        torch.equal(ground, baseline_ground)
                        and torch.equal(decision, baseline_decision)
                    )
        conditions = {name: condition_summary(values) for name, values in records.items()}
        if not include_controls:
            return {"conditions": conditions, "record_count": len(split_rows)}
        paired = {
            name: paired_scene_bootstrap(
                {"records": records["correct"]},
                {"records": records[name]},
                CONTROL_SEED + offset,
            )
            for offset, name in enumerate(("baseline", *CONTROL_NAMES), start=1)
        }
        wrong_joint_mean = float(
            np.mean([conditions[name]["joint_accuracy"] for name in PRIMARY_CONTROLS])
        )
        gate = {
            "correct_loss_below_frozen_mtu3d_baseline": (
                conditions["correct"]["mean_loss"] < conditions["baseline"]["mean_loss"]
            ),
            "correct_joint_gain_at_least_1pp_over_baseline": (
                conditions["correct"]["joint_accuracy"]
                - conditions["baseline"]["joint_accuracy"]
                >= 0.01
            ),
            "correct_ground_not_worse_than_baseline_by_more_than_0_5pp": (
                conditions["correct"]["ground_accuracy"]
                - conditions["baseline"]["ground_accuracy"]
                >= -0.005
            ),
            "correct_joint_at_least_1pp_over_primary_control_mean": (
                conditions["correct"]["joint_accuracy"] - wrong_joint_mean >= 0.01
            ),
            "correct_loss_advantage_ci_low_above_zero_primary_controls": all(
                paired[name]["loss_margin_scene_bootstrap_ci95"]["low"] > 0
                for name in PRIMARY_CONTROLS
            ),
            "ptv3_zero_exact_frozen_mtu3d_baseline_every_record": (
                exact_zero == len(split_rows)
            ),
        }
        gate["passed"] = all(gate.values())
        return {
            "conditions": conditions,
            "paired_causal_effects": paired,
            "baseline_fusion_complementarity": complementarity_summary(
                records["baseline"], records["correct"]
            ),
            "primary_control_joint_mean": wrong_joint_mean,
            "strict_fusion_gate": gate,
            "record_count": len(split_rows),
        }

    evaluation_only_recovery: dict[str, Any] | None = None
    if args.evaluation_only_gate_checkpoint is not None:
        recovery_path = args.evaluation_only_gate_checkpoint
        recovery_sha256 = sha256_file(recovery_path)
        recovery = torch.load(recovery_path, map_location="cpu", weights_only=False)
        expected_recovery_schema = {
            "v103_scalar": (
                "nav3r-frozen-v102-mtu3d-hierarchical-logit-checkpoint/v103"
            ),
            "v105_confidence": (
                "nav3r-frozen-v102-mtu3d-confidence-logit-checkpoint/v105"
            ),
            "v108_calibrated_confidence": (
                "nav3r-frozen-v102-mtu3d-calibrated-confidence-logit-checkpoint/v108"
            ),
            "v115_predicted_class_calibrated": (
                "nav3r-frozen-v102-mtu3d-predicted-class-calibrated-confidence-"
                "logit-checkpoint/v115"
            ),
        }[args.fusion_variant]
        recovery_state = recovery.get("gate_state") or {}
        if (
            recovery.get("schema") != expected_recovery_schema
            or recovery.get("fusion_variant") != args.fusion_variant
            or bool(recovery.get("ground_only_fusion"))
            != bool(args.ground_only_fusion)
            or recovery.get("ranker_checkpoint_sha256")
            != ranker_checkpoint_sha256
            or set(recovery_state) != set(trainable)
            or recovery.get("shared_task_adapter_sha256")
            != (
                shared_task_metadata["adapter_sha256"]
                if shared_task_metadata is not None
                else None
            )
        ):
            raise RuntimeError("evaluation-only recovery checkpoint identity drift")
        with torch.no_grad():
            for name, value in recovery_state.items():
                trainable[name].copy_(value.to(trainable[name].device))
        evaluation_only_recovery = {
            "source_checkpoint": str(recovery_path),
            "source_checkpoint_sha256": recovery_sha256,
            "source_best_step": int(recovery.get("best_step", -1)),
            "optimizer_steps_taken_in_recovery": 0,
        }

    optimizer = torch.optim.Adam(trainable.values(), lr=args.learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    order = torch.randperm(len(training_rows), generator=generator).tolist()
    cursor = 0
    best_loss = float("inf")
    best_selection_key: tuple[float, float, float, float] | None = None
    best_step = (
        int(evaluation_only_recovery["source_best_step"])
        if evaluation_only_recovery is not None
        else 0
    )
    best_state = {
        name: parameter.detach().cpu().clone() for name, parameter in trainable.items()
    }
    history = []
    optimizer_steps = 0
    nonzero_gradient_steps = 0
    accumulated_gradient_rows = 0
    accumulated_train_loss = 0.0
    last_optimizer_batch_loss: float | None = None
    training_steps_this_run = 0 if evaluation_only_recovery is not None else args.steps
    for step in range(1, training_steps_this_run + 1):
        if cursor >= len(order):
            order = torch.randperm(len(training_rows), generator=generator).tolist()
            cursor = 0
        row = training_rows[int(order[cursor])]
        cursor += 1
        cached, loaded = load_row(row)
        fusion.train()
        if accumulated_gradient_rows == 0:
            optimizer.zero_grad(set_to_none=True)
        ground, decision = fused_logits(
            cached, loaded["batch"], loaded["local"], category(row), gate_mode="public"
        )
        metrics = row_loss_metrics(row, loaded["local"], ground, decision)
        loss = metrics["loss_tensor"]
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("v103 non-finite training loss")
        (loss / float(args.gradient_accumulation_rows)).backward()
        accumulated_gradient_rows += 1
        accumulated_train_loss += float(loss.detach().cpu())
        if accumulated_gradient_rows == args.gradient_accumulation_rows:
            if finish_accumulated_optimizer_step(
                fusion,
                optimizer,
                accumulated_rows=accumulated_gradient_rows,
                target_rows=args.gradient_accumulation_rows,
            ):
                nonzero_gradient_steps += 1
            optimizer_steps += 1
            last_optimizer_batch_loss = (
                accumulated_train_loss / float(accumulated_gradient_rows)
            )
            accumulated_gradient_rows = 0
            accumulated_train_loss = 0.0
        if (
            step == args.gradient_accumulation_rows
            or step % args.selection_interval == 0
            or step == args.steps
        ):
            if accumulated_gradient_rows != 0 or last_optimizer_batch_loss is None:
                raise RuntimeError(
                    "v113 checkpoint selection occurred outside an optimizer boundary"
                )
            selected = evaluate(selection_rows, include_controls=False)
            correct_selection = selected["conditions"]["correct"]
            selection_loss = correct_selection["mean_loss"]
            selection_key = fusion_checkpoint_selection_key(correct_selection)
            record = {
                "step": step,
                "train_loss": last_optimizer_batch_loss,
                "gradient_accumulation_rows": int(args.gradient_accumulation_rows),
                "optimizer_steps": int(optimizer_steps),
                "selection": selected,
                "public_gates": (
                    {
                        name: {
                            "scale": float(value["scale"].detach().cpu()),
                            "feature_weight": value["feature_weight"]
                            .detach()
                            .cpu()
                            .tolist(),
                            "bias": float(value["bias"].detach().cpu()),
                        }
                        for name, value in fusion.public_parameters().items()
                    }
                    if args.fusion_variant
                    in {
                        "v105_confidence",
                        "v108_calibrated_confidence",
                        "v115_predicted_class_calibrated",
                    }
                    else {
                        name: float(value.detach().cpu())
                        for name, value in fusion.public_gate_by_head().items()
                    }
                ),
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if best_selection_key is None or selection_key > best_selection_key:
                best_loss = selection_loss
                best_selection_key = selection_key
                best_step = step
                best_state = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in trainable.items()
                }

    with torch.no_grad():
        for name, value in best_state.items():
            trainable[name].copy_(value.to(trainable[name].device))
    best_selection = evaluate(selection_rows, include_controls=True)
    external = (
        evaluate(external_rows, include_controls=True) if external_rows else None
    )
    ranker_state_after = state_dict_sha256(fusion.ranker.state_dict())
    if ranker_state_after != ranker_state_before:
        raise RuntimeError("v103 changed its frozen v102 ranker")
    checkpoint_schema = {
        "v103_scalar": "nav3r-frozen-v102-mtu3d-hierarchical-logit-checkpoint/v103",
        "v105_confidence": "nav3r-frozen-v102-mtu3d-confidence-logit-checkpoint/v105",
        "v108_calibrated_confidence": (
            "nav3r-frozen-v102-mtu3d-calibrated-confidence-logit-checkpoint/v108"
        ),
        "v115_predicted_class_calibrated": (
            "nav3r-frozen-v102-mtu3d-predicted-class-calibrated-confidence-"
            "logit-checkpoint/v115"
        ),
    }[args.fusion_variant]
    report_schema = {
        "v103_scalar": "nav3r-frozen-v102-mtu3d-hierarchical-logit-training/v103",
        "v105_confidence": "nav3r-frozen-v102-mtu3d-confidence-logit-training/v105",
        "v108_calibrated_confidence": (
            "nav3r-frozen-v102-mtu3d-calibrated-confidence-logit-training/v108"
        ),
        "v115_predicted_class_calibrated": (
            "nav3r-frozen-v102-mtu3d-predicted-class-calibrated-confidence-"
            "logit-training/v115"
        ),
    }[args.fusion_variant]
    checkpoint = {
        "schema": checkpoint_schema,
        "gate_state": best_state,
        "ranker_checkpoint_sha256": ranker_checkpoint_sha256,
        "ranker_report_sha256": sha256_file(args.point_ranker_report),
        "ranker_causal_specificity_gate": source_specificity_gate,
        "ranker_source_acceptance": source_acceptance,
        "point_control_binding_audit_sha256": (
            sha256_file(args.point_control_binding_audit)
            if args.point_control_binding_audit is not None
            else None
        ),
        "adapter_audit": fusion.audit(),
        "best_step": best_step,
        "split_protocol": split_protocol,
        "development_source_override": development_source_override,
        "formal_evidence_eligible": not development_source_override,
        "formal_navigation_evaluation_eligible": bool(
            source_acceptance["formal_navigation_evaluation_eligible"]
            and not development_source_override
        ),
        "full_predeclared_causal_claim_eligible": bool(
            source_acceptance["full_predeclared_causal_claim_eligible"]
            and not development_source_override
        ),
        "fusion_variant": args.fusion_variant,
        "ground_only_fusion": bool(args.ground_only_fusion),
        "positive_set_objective": args.positive_set_objective,
        "shared_task_adapter_sha256": (
            shared_task_metadata["adapter_sha256"]
            if shared_task_metadata is not None
            else None
        ),
        "shared_point_free_task_baseline_used": shared_task_metadata is not None,
        "mtu3d_stage2_checkpoint_sha256": expected_mtu3d_stage2_sha256,
    }
    checkpoint_path = args.output_dir / {
        "v103_scalar": "best_v103_gates.pt",
        "v105_confidence": "best_v105_gates.pt",
        "v108_calibrated_confidence": "best_v108_gates.pt",
        "v115_predicted_class_calibrated": "best_v115_gates.pt",
    }[args.fusion_variant]
    torch.save(checkpoint, checkpoint_path)
    report = {
        "schema": report_schema,
        "status": (
            (
                "diagnostic_only_pass"
                if best_selection["strict_fusion_gate"]["passed"]
                else "diagnostic_only_fail"
            )
            if development_source_override
            else (
                "phase1_ready"
                if best_selection["strict_fusion_gate"]["passed"]
                else "fail"
            )
        ),
        "role": "offline_frozen_mtu3d_logit_fusion_development_not_navigation_metric",
        "fusion_variant": args.fusion_variant,
        "ground_only_fusion": bool(args.ground_only_fusion),
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "frozen_cached_mtu3d_logits_read_only": True,
        "shared_point_free_task_baseline": shared_task_metadata,
        "baseline_condition_definition": (
            "frozen_mtu3d_plus_shared_point_free_objectnav_task_adapter"
            if shared_task_metadata is not None
            else "raw_frozen_mtu3d"
        ),
        "raw_frozen_mtu3d_logits_verified_before_shared_override": (
            shared_task_metadata is not None
        ),
        "decision_cache_mtu3d_checkpoint_verified_on_every_load": (
            expected_mtu3d_stage2_sha256 is not None
        ),
        "mtu3d_stage2_checkpoint_sha256": expected_mtu3d_stage2_sha256,
        "frozen_cached_ptv3_features_read_only": True,
        "ranker_causal_specificity_gate": source_specificity_gate,
        "ranker_source_acceptance": source_acceptance,
        "point_control_binding_audit": (
            {
                "path": str(args.point_control_binding_audit),
                "sha256": sha256_file(args.point_control_binding_audit),
                "schema": point_control_binding_audit["schema"],
                "status": point_control_binding_audit["status"],
                "labels_sha256": point_control_binding_audit["labels_sha256"],
                "gates": point_control_binding_audit["gates"],
            }
            if point_control_binding_audit is not None
            else None
        ),
        "trainable_parameter_count": expected_trainable_count,
        "trainable_parameters": sorted(trainable),
        "training_sampled_row_steps": int(args.steps),
        "training_sampled_row_steps_this_run": int(training_steps_this_run),
        "evaluation_only_checkpoint_recovery": evaluation_only_recovery,
        "gradient_accumulation_rows": int(args.gradient_accumulation_rows),
        "optimizer_gradient_definition": "mean_over_independently_sampled_rows",
        "ground_optimization_objective": (
            (
                f"{args.joint_aligned_ground_aux_weight:.6f}_all_rows_plus_"
                f"{1.0 - args.joint_aligned_ground_aux_weight:.6f}_"
                "frozen_decision_correct_rows"
            )
            if args.joint_aligned_ground_loss
            else "all_rows_equal_weight"
        ),
        "positive_set_objective": args.positive_set_objective,
        "evaluation_loss_definition_unchanged": True,
        "optimizer_steps": int(optimizer_steps),
        "nonzero_gate_gradient_steps": int(nonzero_gradient_steps),
        "goal_coordinates_used": False,
        "teacher_used_to_control_rollout": False,
        "teacher_labels_used_only_after_cached_policy_decision": True,
        "controls_used_for_optimization_or_checkpoint_selection": False,
        "checkpoint_selection_objective": (
            "lexicographic_joint_then_ground_then_decision_then_negative_loss"
        ),
        "development_source_override": development_source_override,
        "development_source_override_reason": (
            "v102_failed_only_predeclared_absolute_58pct_type_threshold; "
            "all_relative_causal_ground_type_joint_and_bootstrap_gates_passed"
            if development_source_override
            else None
        ),
        "source_v102_gate_failures": source_gate_failures,
        "formal_evidence_eligible": not development_source_override,
        "formal_navigation_evaluation_eligible": bool(
            source_acceptance["formal_navigation_evaluation_eligible"]
            and not development_source_override
        ),
        "full_predeclared_causal_claim_eligible": bool(
            source_acceptance["full_predeclared_causal_claim_eligible"]
            and not development_source_override
        ),
        "point_ranker": {
            "checkpoint": str(args.point_ranker_checkpoint),
            "checkpoint_sha256": ranker_checkpoint_sha256,
            "report": str(args.point_ranker_report),
            "report_sha256": sha256_file(args.point_ranker_report),
            "frozen_state_unchanged": ranker_state_before == ranker_state_after,
        },
        "adapter_schema": {
            "v103_scalar": V103_ADAPTER_SCHEMA,
            "v105_confidence": V105_ADAPTER_SCHEMA,
            "v108_calibrated_confidence": V108_ADAPTER_SCHEMA,
            "v115_predicted_class_calibrated": V115_ADAPTER_SCHEMA,
        }[args.fusion_variant],
        "adapter_audit": fusion.audit(),
        "label_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in args.label
        ],
        "row_count_after_cap": len(rows),
        "training_rows": len(training_rows),
        "selection_rows": len(selection_rows),
        "external_rows": len(external_rows),
        "split_protocol": split_protocol,
        "best_step": best_step,
        "evaluation_only_checkpoint_recovery": evaluation_only_recovery,
        "best_selection": best_selection,
        "external_evaluation": external,
        "external_used_for_optimization_or_checkpoint_selection": False,
        "predeclared_thresholds": {
            "minimum_joint_gain_over_baseline": 0.01,
            "maximum_allowed_ground_regression": 0.005,
            "minimum_joint_gain_over_primary_control_mean": 0.01,
            "primary_control_loss_advantage_scene_bootstrap_ci_low": 0.0,
        },
        "hyperparameters": {
            key: json_safe_argument(value)
            for key, value in vars(args).items()
            if key
            not in {
                "project_root",
                "label",
                "point_ranker_checkpoint",
                "point_ranker_report",
                "mtu3d_stage2_checkpoint",
                "shared_task_adapter",
                "shared_task_report",
                "shared_task_logit_cache",
                "output_dir",
                "device",
            }
        },
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "history": history,
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "report": str(report_path)}), flush=True)


if __name__ == "__main__":
    main()
