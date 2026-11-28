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
    multi_positive_max_listwise_loss,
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--selection-interval", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1.0e-2)
    parser.add_argument("--ground-loss-weight", type=float, default=1.0)
    parser.add_argument("--decision-loss-weight", type=float, default=1.0)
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


def tensor_sha256(path: Path) -> str:
    return sha256_file(path)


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
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(
        args.steps,
        args.selection_interval,
        args.maximum_decisions_per_scene,
    ) < 1:
        raise ValueError("v103 step/count arguments must be positive")
    if min(args.learning_rate, args.ground_loss_weight, args.decision_loss_weight) <= 0:
        raise ValueError("v103 learning rate and loss weights must be positive")
    sys.path.insert(0, str(args.project_root))
    from nav3r.integration.mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
        FrozenV102HierarchicalLogitFusionV103,
        V103_ADAPTER_SCHEMA,
    )
    from nav3r.integration.ptv3_candidate_type_ranker_v66 import (
        CandidateLocalPTV3TypeRankerV66,
    )
    from nav3r.integration.ptv3_candidate_goal_type_ranker_v104 import (
        CandidateLocalPTV3GoalTypeRankerV104,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        build_wrong_mapping,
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
    fusion = FrozenV102HierarchicalLogitFusionV103(
        ranker,
        ranker_checkpoint_sha256=ranker_checkpoint_sha256,
    ).to(device)
    for parameter in fusion.parameters():
        parameter.requires_grad = False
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
    if set(trainable) != {
        "object_ground_gate_raw",
        "frontier_ground_gate_raw",
        "decision_gate_raw",
    }:
        raise RuntimeError("v103 trainable parameter boundary drifted")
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
            gate_mode=gate_mode,
        )
        ground = cached["baseline_ground_logits"].to(device).float()
        decision = cached["baseline_decision_logits"].to(device).float()
        return ground + residual["ground_delta"], decision + residual[
            "decision_delta"
        ]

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
        ground_loss = multi_positive_max_listwise_loss(
            ground, positive, teacher_class
        )
        decision_target_tensor = torch.tensor(
            [decision_target], dtype=torch.long, device=device
        )
        decision_loss = F.cross_entropy(decision, decision_target_tensor)
        loss = (
            args.ground_loss_weight * ground_loss
            + args.decision_loss_weight * decision_loss
        )
        ground_prediction = int(
            ground.masked_fill(~teacher_class, float("-inf"))
            .argmax(dim=-1)
            .item()
        )
        decision_prediction = int(decision.argmax(dim=-1).item())
        ground_correct = int(bool(positive[0, ground_prediction]))
        decision_correct = int(decision_prediction == decision_target)
        return {
            "loss_tensor": loss,
            "loss": float(loss.detach().cpu()),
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

    optimizer = torch.optim.Adam(trainable.values(), lr=args.learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    order = torch.randperm(len(training_rows), generator=generator).tolist()
    cursor = 0
    best_loss = float("inf")
    best_step = 0
    best_state = {
        name: parameter.detach().cpu().clone() for name, parameter in trainable.items()
    }
    history = []
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            order = torch.randperm(len(training_rows), generator=generator).tolist()
            cursor = 0
        row = training_rows[int(order[cursor])]
        cursor += 1
        cached, loaded = load_row(row)
        fusion.train()
        optimizer.zero_grad(set_to_none=True)
        ground, decision = fused_logits(
            cached, loaded["batch"], loaded["local"], category(row), gate_mode="public"
        )
        metrics = row_loss_metrics(row, loaded["local"], ground, decision)
        loss = metrics["loss_tensor"]
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("v103 non-finite training loss")
        loss.backward()
        if any(
            parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
            for parameter in trainable.values()
        ):
            raise RuntimeError("v103 missing or non-finite scalar gradients")
        optimizer.step()
        if step == 1 or step % args.selection_interval == 0 or step == args.steps:
            selected = evaluate(selection_rows, include_controls=False)
            selection_loss = selected["conditions"]["correct"]["mean_loss"]
            record = {
                "step": step,
                "train_loss": float(loss.detach().cpu()),
                "selection": selected,
                "public_gates": {
                    name: float(value.detach().cpu())
                    for name, value in fusion.public_gate_by_head().items()
                },
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if selection_loss < best_loss:
                best_loss = selection_loss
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
    checkpoint = {
        "schema": "nav3r-frozen-v102-mtu3d-hierarchical-logit-checkpoint/v103",
        "gate_state": best_state,
        "ranker_checkpoint_sha256": ranker_checkpoint_sha256,
        "ranker_report_sha256": sha256_file(args.point_ranker_report),
        "adapter_audit": fusion.audit(),
        "best_step": best_step,
        "split_protocol": split_protocol,
        "development_source_override": development_source_override,
        "formal_evidence_eligible": not development_source_override,
    }
    checkpoint_path = args.output_dir / "best_v103_gates.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "schema": "nav3r-frozen-v102-mtu3d-hierarchical-logit-training/v103",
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
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "frozen_cached_mtu3d_logits_read_only": True,
        "frozen_cached_ptv3_features_read_only": True,
        "trainable_parameter_count": 3,
        "trainable_parameters": sorted(trainable),
        "goal_coordinates_used": False,
        "teacher_used_to_control_rollout": False,
        "teacher_labels_used_only_after_cached_policy_decision": True,
        "controls_used_for_optimization_or_checkpoint_selection": False,
        "development_source_override": development_source_override,
        "development_source_override_reason": (
            "v102_failed_only_predeclared_absolute_58pct_type_threshold; "
            "all_relative_causal_ground_type_joint_and_bootstrap_gates_passed"
            if development_source_override
            else None
        ),
        "source_v102_gate_failures": source_gate_failures,
        "formal_evidence_eligible": not development_source_override,
        "point_ranker": {
            "checkpoint": str(args.point_ranker_checkpoint),
            "checkpoint_sha256": ranker_checkpoint_sha256,
            "report": str(args.point_ranker_report),
            "report_sha256": sha256_file(args.point_ranker_report),
            "frozen_state_unchanged": ranker_state_before == ranker_state_after,
        },
        "adapter_schema": V103_ADAPTER_SCHEMA,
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
            key: value
            for key, value in vars(args).items()
            if key
            not in {
                "project_root",
                "label",
                "point_ranker_checkpoint",
                "point_ranker_report",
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
