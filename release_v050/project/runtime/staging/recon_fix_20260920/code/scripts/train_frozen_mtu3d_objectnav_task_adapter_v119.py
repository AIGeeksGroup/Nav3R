#!/usr/bin/env python3
"""Train a shared point-free ObjectNav task adapter on official HM3D train caches.

The adapter consumes only frozen MTU3D goal-conditioned candidate queries and
candidate type masks.  It is therefore a task-alignment baseline, not point
evidence.  A later PTv3 fusion must apply this exact residual to the baseline,
correct cloud, and every causal point-cloud control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    canonical_sha,
    choose_scene_oof_split,
    choose_scene_split,
    load_decision,
    read_labels,
    restore_trainable,
    sha256_file,
    trainable_state,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
    finish_accumulated_optimizer_step,
    paired_scene_bootstrap,
    state_dict_sha256,
)


REPORT_SCHEMA = "nav3r-frozen-mtu3d-objectnav-task-training/v119"
LOGIT_CACHE_SCHEMA = "nav3r-frozen-mtu3d-objectnav-task-logits/v119"


def task_checkpoint_selection_key(
    selection: Mapping[str, Any],
) -> tuple[float, ...]:
    """Prefer a checkpoint satisfying every predeclared gate before accuracy."""

    task = selection["task"]
    return (
        float(selection["gate"]["passed"]),
        float(task["joint_accuracy"]),
        float(task["ground_accuracy"]),
        float(task["decision_accuracy"]),
        -float(task["mean_loss"]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--stage2-checkpoint-profile",
        choices=("sg3d", "pretrain_all", "ovon"),
        default="pretrain_all",
    )
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--selection-interval", type=int, default=1000)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--gradient-accumulation-rows", type=int, default=8)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument(
        "--adapter-variant",
        choices=(
            "v31_shared",
            "v123_decoupled",
            "v132_goal_conditioned",
            "v134_visual_semantic",
        ),
        default="v31_shared",
    )
    parser.add_argument("--adapter-lr", type=float, default=2.0e-4)
    parser.add_argument("--gate-lr", type=float, default=5.0e-4)
    parser.add_argument("--raw-aux-weight", type=float, default=0.25)
    parser.add_argument(
        "--positive-set-objective",
        choices=("peak", "probability_mass"),
        default="peak",
        help=(
            "probability_mass matches the any-positive ObjectNav metric by "
            "placing all teacher-positive candidates in the numerator"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def objectnav_task_loss(
    output: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    *,
    positive_set_objective: str = "peak",
) -> torch.Tensor:
    """Class-restricted any-positive grounding plus object/frontier CE."""

    logits = output["ground_logits"]
    positive = targets["ground_mask"].bool()
    valid = targets["ground_candidate_mask"].bool() & torch.isfinite(logits)
    positive &= valid
    if not bool(valid.any(dim=-1).all()) or not bool(positive.any(dim=-1).all()):
        raise ValueError("v119 needs a valid teacher class and positive candidate")
    all_mass = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1)
    if positive_set_objective == "peak":
        positive_mass = logits.masked_fill(~positive, -torch.inf).amax(dim=-1)
    elif positive_set_objective == "probability_mass":
        positive_mass = torch.logsumexp(
            logits.masked_fill(~positive, -torch.inf), dim=-1
        )
    else:
        raise ValueError(
            f"unknown ObjectNav positive-set objective: {positive_set_objective}"
        )
    ground = (all_mass - positive_mass).mean()
    decision = F.cross_entropy(output["decision_logits"], targets["decision"])
    return ground + decision


def row_metrics(
    output: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    *,
    positive_set_objective: str = "peak",
) -> dict[str, Any]:
    ground_logits = output["ground_logits"]
    teacher_class = targets["ground_candidate_mask"].bool()
    prediction = int(
        ground_logits.masked_fill(~teacher_class, -torch.inf).argmax(-1).item()
    )
    decision_prediction = int(output["decision_logits"].argmax(-1).item())
    ground_correct = int(bool(targets["ground_mask"][0, prediction]))
    decision_correct = int(
        decision_prediction == int(targets["decision"].item())
    )
    return {
        "loss": float(
            objectnav_task_loss(
                output,
                targets,
                positive_set_objective=positive_set_objective,
            )
            .detach()
            .cpu()
        ),
        "ground_prediction": prediction,
        "decision_prediction": decision_prediction,
        "ground_correct": ground_correct,
        "decision_correct": decision_correct,
        "joint_correct": ground_correct * decision_correct,
        "valid_logits": ground_logits[teacher_class].detach().cpu().tolist(),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_count": len(records),
        "scene_count": len({str(row["scene"]) for row in records}),
        "mean_loss": float(np.mean([row["loss"] for row in records])),
        "ground_accuracy": float(np.mean([row["ground_correct"] for row in records])),
        "decision_accuracy": float(
            np.mean([row["decision_correct"] for row in records])
        ),
        "joint_accuracy": float(np.mean([row["joint_correct"] for row in records])),
    }


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    for key in (
        "project_root",
        "mtu3d_root",
        "stage2_checkpoint",
        "output_dir",
    ):
        setattr(args, key, getattr(args, key).resolve())
    args.label = [path.resolve() for path in args.label]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(
        args.steps,
        args.selection_interval,
        args.gradient_accumulation_rows,
        args.rank,
        args.maximum_decisions_per_scene,
    ) < 1:
        raise ValueError("v119 count/rank arguments must be positive")
    if args.steps % args.gradient_accumulation_rows != 0:
        raise ValueError("v119 steps must be divisible by accumulated rows")
    if args.selection_interval % args.gradient_accumulation_rows != 0:
        raise ValueError("v119 selection interval must divide accumulated rows")
    if min(args.adapter_lr, args.gate_lr) <= 0 or args.raw_aux_weight < 0:
        raise ValueError("v119 learning rates must be positive and aux nonnegative")

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [str(args.project_root), str(args.mtu3d_root)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_frozen_task_adapter import (
        FrozenMTU3DDecoupledTaskResidualV123,
        FrozenMTU3DGoalConditionedTaskResidualV132,
        FrozenMTU3DVisualSemanticTaskResidualV134,
        FrozenMTU3DTaskResidual,
    )
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("v119 requested CUDA but none is available")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device(args.device)

    all_rows = read_labels(args.label)
    if any(
        row.get("schema") != "nav3r-objectnav-training-teacher/v86"
        or row.get("split") != "train"
        or row.get("dataset") != "official HM3D ObjectNav-v2"
        for row in all_rows
    ):
        raise RuntimeError("v119 accepts only official HM3D train v86 labels")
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
            raise ValueError("v119 fold index must be zero for one fold")
        training_rows, selection_rows = choose_scene_split(
            rows, args.selection_scene_count
        )
        split_protocol = {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": int(args.selection_scene_count),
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
        raise RuntimeError("v119 scene split overlap")

    cfg = OmegaConf.load(
        args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml"
    )
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=(
            MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS
            if args.stage2_checkpoint_profile in {"sg3d", "ovon"}
            else ()
        ),
    )
    checkpoint_report["declared_profile"] = args.stage2_checkpoint_profile
    navigation_model.eval().to(device)
    for parameter in navigation_model.parameters():
        parameter.requires_grad = False
    frozen_mtu3d_before = state_dict_sha256(navigation_model.state_dict())

    adapter_class = {
        "v31_shared": FrozenMTU3DTaskResidual,
        "v123_decoupled": FrozenMTU3DDecoupledTaskResidualV123,
        "v132_goal_conditioned": FrozenMTU3DGoalConditionedTaskResidualV132,
        "v134_visual_semantic": FrozenMTU3DVisualSemanticTaskResidualV134,
    }[args.adapter_variant]
    adapter = adapter_class(hidden_size=768, rank=args.rank).to(device)
    gate_names = {
        name for name, _ in adapter.named_parameters() if name.endswith("gate_raw")
    }
    if not gate_names:
        raise RuntimeError("v119 task adapter exposes no zero-initialized gate")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    parameter
                    for name, parameter in adapter.named_parameters()
                    if name not in gate_names
                ],
                "lr": args.adapter_lr,
            },
            {
                "params": [
                    parameter
                    for name, parameter in adapter.named_parameters()
                    if name in gate_names
                ],
                "lr": args.gate_lr,
            },
        ],
        weight_decay=0.0,
    )

    def frozen_baseline_with_query(
        batch: Mapping[str, Any], cached: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            fresh = navigation_model(dict(batch))
        for key in ("ground_logits", "decision_logits"):
            if not torch.allclose(
                cached[key], fresh[key], rtol=1.0e-5, atol=1.0e-5, equal_nan=True
            ):
                raise RuntimeError(f"v119 cached/recomputed MTU3D {key} drift")
        result = dict(fresh)
        result["ground_logits"] = cached["ground_logits"]
        result["og3d_logits"] = cached["ground_logits"]
        result["decision_logits"] = cached["decision_logits"]
        return result

    @torch.no_grad()
    def evaluate(
        split_rows: list[dict[str, Any]], *, collect_logits: bool = False
    ) -> dict[str, Any]:
        adapter.eval()
        records: dict[str, list[dict[str, Any]]] = {
            "baseline": [],
            "task": [],
        }
        logit_records: dict[str, dict[str, Any]] = {}
        cached_exact = 0
        off_exact = 0
        for row in split_rows:
            batch, _, targets, cached = load_decision(row, device)
            baseline = frozen_baseline_with_query(batch, cached)
            task = adapter.apply(baseline, batch, gate_mode="public")
            off = adapter.apply(baseline, batch, gate_mode="off")
            identity = (
                f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
            )
            cached_exact += int(
                torch.equal(baseline["ground_logits"], cached["ground_logits"])
                and torch.equal(
                    baseline["decision_logits"], cached["decision_logits"]
                )
            )
            off_exact += int(
                torch.equal(off["ground_logits"], baseline["ground_logits"])
                and torch.equal(
                    off["decision_logits"], baseline["decision_logits"]
                )
            )
            for name, output in (("baseline", baseline), ("task", task)):
                metrics = row_metrics(
                    output,
                    targets,
                    positive_set_objective=args.positive_set_objective,
                )
                records[name].append(
                    {
                        "identity": identity,
                        "scene": str(row["scene_id"]),
                        "prediction": (
                            f"{metrics['decision_prediction']}:"
                            f"{metrics['ground_prediction']}"
                        ),
                        "correct": metrics["ground_correct"],
                        "type_correct": metrics["decision_correct"],
                        **metrics,
                    }
                )
            if collect_logits:
                logit_records[identity] = {
                    "scene_id": str(row["scene_id"]),
                    "episode_identity_sha256": str(row["episode_identity_sha256"]),
                    "decision_index": int(row["decision_index"]),
                    "baseline_ground_sha256": tensor_sha256(
                        cached["ground_logits"]
                    ),
                    "baseline_decision_sha256": tensor_sha256(
                        cached["decision_logits"]
                    ),
                    "ground_logits": task["ground_logits"].detach().cpu(),
                    "decision_logits": task["decision_logits"].detach().cpu(),
                }
        result = {
            "baseline": summarize(records["baseline"]),
            "task": summarize(records["task"]),
            "paired_scene_bootstrap": paired_scene_bootstrap(
                {"records": records["task"]},
                {"records": records["baseline"]},
                2026081819,
            ),
            "cached_baseline_exact_records": cached_exact,
            "off_gate_exact_records": off_exact,
            "record_count": len(split_rows),
        }
        base = result["baseline"]
        task_value = result["task"]
        bootstrap = result["paired_scene_bootstrap"]
        result["gate"] = {
            "loss_below_raw_mtu3d": task_value["mean_loss"] < base["mean_loss"],
            "ground_above_raw_mtu3d": (
                task_value["ground_accuracy"] > base["ground_accuracy"]
            ),
            "decision_above_raw_mtu3d": (
                task_value["decision_accuracy"] > base["decision_accuracy"]
            ),
            "joint_gain_at_least_2pp": (
                task_value["joint_accuracy"] - base["joint_accuracy"] >= 0.02
            ),
            "absolute_ground_at_least_35pct": (
                task_value["ground_accuracy"] >= 0.35
            ),
            "absolute_decision_at_least_65pct": (
                task_value["decision_accuracy"] >= 0.65
            ),
            "absolute_joint_at_least_24pct": task_value["joint_accuracy"] >= 0.24,
            "joint_scene_bootstrap_ci_low_above_zero": (
                bootstrap["joint_accuracy_gain_scene_bootstrap_ci95"]["low"] > 0
            ),
            "cached_baseline_exact_every_record": cached_exact == len(split_rows),
            "off_gate_exact_every_record": off_exact == len(split_rows),
        }
        result["gate"]["passed"] = all(result["gate"].values())
        if collect_logits:
            result["logit_records"] = logit_records
        adapter.train()
        return result

    adapter.train()
    best_state = trainable_state(adapter)
    best_step = 0
    best_selection = evaluate(selection_rows)
    best_key = task_checkpoint_selection_key(best_selection)
    history = [{"step": 0, "selection": best_selection}]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    order = torch.randperm(len(training_rows), generator=generator).tolist()
    cursor = 0
    accumulated_rows = 0
    accumulated_loss = 0.0
    optimizer_steps = 0
    nonzero_gradient_steps = 0
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            order = torch.randperm(len(training_rows), generator=generator).tolist()
            cursor = 0
        row = training_rows[int(order[cursor])]
        cursor += 1
        batch, _, targets, cached = load_decision(row, device)
        baseline = frozen_baseline_with_query(batch, cached)
        if accumulated_rows == 0:
            optimizer.zero_grad(set_to_none=True)
        output = adapter.apply_with_raw(baseline, batch)
        public_loss = objectnav_task_loss(
            output,
            targets,
            positive_set_objective=args.positive_set_objective,
        )
        raw_loss = objectnav_task_loss(
            {
                "ground_logits": output["mtu3d_task_raw_ground_logits"],
                "decision_logits": output["mtu3d_task_raw_decision_logits"],
            },
            targets,
            positive_set_objective=args.positive_set_objective,
        )
        loss = public_loss + args.raw_aux_weight * raw_loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"v119 non-finite loss at step {step}")
        (loss / float(args.gradient_accumulation_rows)).backward()
        accumulated_rows += 1
        accumulated_loss += float(loss.detach().cpu())
        if accumulated_rows == args.gradient_accumulation_rows:
            if any(
                parameter.grad is not None
                for parameter in navigation_model.parameters()
            ):
                raise RuntimeError("v119 frozen MTU3D received gradients")
            if finish_accumulated_optimizer_step(
                adapter,
                optimizer,
                accumulated_rows=accumulated_rows,
                target_rows=args.gradient_accumulation_rows,
            ):
                nonzero_gradient_steps += 1
            optimizer_steps += 1
            accumulated_rows = 0
            accumulated_loss = 0.0
        if step % args.selection_interval == 0 or step == args.steps:
            selection = evaluate(selection_rows)
            record = {
                "step": step,
                "selection": selection,
                "optimizer_steps": optimizer_steps,
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            key = task_checkpoint_selection_key(selection)
            if key > best_key:
                best_key = key
                best_selection = selection
                best_state = trainable_state(adapter)
                best_step = step

    if accumulated_rows:
        raise RuntimeError("v119 ended with an incomplete accumulated batch")
    restore_trainable(adapter, best_state)
    final_selection = evaluate(selection_rows, collect_logits=True)
    final_training = evaluate(training_rows, collect_logits=True)
    final_external = (
        evaluate(external_rows, collect_logits=True) if external_rows else None
    )
    frozen_mtu3d_after = state_dict_sha256(navigation_model.state_dict())
    if frozen_mtu3d_after != frozen_mtu3d_before:
        raise RuntimeError("v119 changed frozen MTU3D tensors")

    checkpoint_path = args.output_dir / "best_objectnav_task_adapter.pt"
    checkpoint_payload = {
        "schema": (
            {
                "v31_shared": "nav3r-frozen-mtu3d-task-adapter/v31",
                "v123_decoupled": (
                    "nav3r-frozen-mtu3d-decoupled-task-adapter/v123"
                ),
                "v132_goal_conditioned": (
                    "nav3r-frozen-mtu3d-goal-conditioned-task-adapter/v132"
                ),
                "v134_visual_semantic": (
                    "nav3r-frozen-mtu3d-visual-semantic-task-adapter/v134"
                ),
            }[args.adapter_variant]
        ),
        "state_dict": trainable_state(adapter),
        "architecture": adapter.audit(),
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
        "seed": args.seed,
        "best_step": best_step,
        "selection_gate": final_selection["gate"],
        "split_protocol": split_protocol,
        "training_role": "shared_point_free_objectnav_task_alignment_v119",
        "adapter_variant": args.adapter_variant,
        "positive_set_objective": args.positive_set_objective,
        "uses_points": False,
        "uses_goal_coordinates": False,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    checkpoint_sha = sha256_file(checkpoint_path)

    logit_records: dict[str, dict[str, Any]] = {}
    for evaluation in (final_training, final_selection, final_external):
        if evaluation is not None:
            for key, value in evaluation.pop("logit_records").items():
                if key in logit_records:
                    raise RuntimeError("v119 duplicate row in exported logit cache")
                logit_records[key] = value
    row_identity_sha = canonical_sha(
        sorted(
            [
                [str(row["episode_identity_sha256"]), int(row["decision_index"])]
                for row in rows
            ]
        )
    )
    logit_cache_path = args.output_dir / "shared_task_logits.pt"
    torch.save(
        {
            "schema": LOGIT_CACHE_SCHEMA,
            "task_adapter_checkpoint_sha256": checkpoint_sha,
            "mtu3d_stage2_checkpoint_sha256": sha256_file(
                args.stage2_checkpoint
            ),
            "row_identity_sha256": row_identity_sha,
            "record_count": len(logit_records),
            "records": logit_records,
            "uses_points": False,
            "uses_goal_coordinates": False,
            "positive_set_objective": args.positive_set_objective,
        },
        logit_cache_path,
    )

    report = {
        "schema": REPORT_SCHEMA,
        "status": "phase1_ready" if final_selection["gate"]["passed"] else "fail",
        "role": "shared_point_free_objectnav_baseline_alignment",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "logit_cache": str(logit_cache_path),
        "logit_cache_sha256": sha256_file(logit_cache_path),
        "best_step": best_step,
        "selection": final_selection,
        "training": final_training,
        "external": final_external,
        "external_used_for_training_or_checkpoint_selection": False,
        "history": history,
        "training_scene_count": len(split_scene_sets[0]),
        "selection_scene_count": len(split_scene_sets[1]),
        "external_scene_count": len(split_scene_sets[2]),
        "scene_disjoint": True,
        "split_protocol": split_protocol,
        "row_identity_sha256": row_identity_sha,
        "row_count_after_cap": len(rows),
        "exported_logit_record_count": len(logit_records),
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "task_adapter_uses_points": False,
        "task_adapter_uses_goal_coordinates": False,
        "task_adapter_uses_official_goal_category_prompt": (
            args.adapter_variant
            in {"v132_goal_conditioned", "v134_visual_semantic"}
        ),
        "task_adapter_uses_native_mtu3d_visual_semantic_features": (
            args.adapter_variant == "v134_visual_semantic"
        ),
        "task_adapter_variant": args.adapter_variant,
        "positive_set_objective": args.positive_set_objective,
        "teacher_used_to_control_rollout": False,
        "teacher_labels_used_only_after_cached_policy_decision": True,
        "frozen_mtu3d_state_unchanged": True,
        "optimizer_steps": optimizer_steps,
        "nonzero_gradient_steps": nonzero_gradient_steps,
        "gradient_accumulation_rows": args.gradient_accumulation_rows,
        "predeclared_selection_thresholds": {
            "minimum_joint_gain": 0.02,
            "minimum_absolute_ground_accuracy": 0.35,
            "minimum_absolute_decision_accuracy": 0.65,
            "minimum_absolute_joint_accuracy": 0.24,
            "minimum_joint_scene_bootstrap_ci_low": 0.0,
        },
        "checkpoint_loading": checkpoint_report,
        "label_files": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in args.label
        ],
        "hyperparameters": {
            key: (
                [str(item) for item in value]
                if isinstance(value, list) and value and isinstance(value[0], Path)
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
            if key != "device"
        },
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "checkpoint": str(checkpoint_path),
                "logit_cache": str(logit_cache_path),
                "best_step": best_step,
                "selection": final_selection,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
