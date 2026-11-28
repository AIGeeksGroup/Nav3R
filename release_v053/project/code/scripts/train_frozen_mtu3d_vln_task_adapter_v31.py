#!/usr/bin/env python3
"""Train a point-free VLN candidate/STOP head on official R2R train caches."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from train_online_candidate_local_ptv3_mtu3d_v26 import (
    canonical_sha,
    cap_rows_per_scene,
    choose_scene_split,
    load_decision,
    read_labels,
    restore_trainable,
    sha256_file,
    trainable_state,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--stage2-checkpoint-profile",
        choices=("sg3d", "pretrain_all", "ovon"),
        default="sg3d",
    )
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--selection-interval", type=int, default=100)
    parser.add_argument("--selection-scene-count", type=int, default=12)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--adapter-lr", type=float, default=2.0e-4)
    parser.add_argument("--gate-lr", type=float, default=5.0e-4)
    parser.add_argument("--raw-aux-weight", type=float, default=0.25)
    return parser.parse_args()


def task_loss(output: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return F.cross_entropy(output["ground_logits"], targets["ground"]) + F.cross_entropy(
        output["decision_logits"], targets["decision"]
    )


def main() -> None:
    args = parse_args()
    for key in ("project_root", "mtu3d_root", "stage2_checkpoint", "output_dir"):
        setattr(args, key, getattr(args, key).resolve())
    args.label = [path.resolve() for path in args.label]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(args.steps, args.selection_interval, args.rank) < 1:
        raise ValueError("steps, selection interval and rank must be positive")
    if min(args.adapter_lr, args.gate_lr) <= 0:
        raise ValueError("learning rates must be positive")

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [str(args.project_root), str(args.mtu3d_root)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_frozen_task_adapter import FrozenMTU3DTaskResidual
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        choose_scene_oof_split,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("frozen MTU3D task adapter training requires CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device("cuda:0")

    rows = cap_rows_per_scene(read_labels(args.label), args.maximum_decisions_per_scene)
    external_rows: list[dict[str, Any]] = []
    if args.fold_count > 1:
        training_rows, selection_rows, external_rows, split_protocol = (
            choose_scene_oof_split(rows, args.fold_count, args.fold_index)
        )
    else:
        if args.fold_index != 0:
            raise ValueError("fold-index must be zero when fold-count is one")
        training_rows, selection_rows = choose_scene_split(
            rows, args.selection_scene_count
        )
        split_protocol = {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": int(args.selection_scene_count),
            "external_split": None,
        }
    training_scenes = sorted({str(row["scene_id"]) for row in training_rows})
    selection_scenes = sorted({str(row["scene_id"]) for row in selection_rows})
    external_scenes = sorted({str(row["scene_id"]) for row in external_rows})
    split_sets = [set(training_scenes), set(selection_scenes), set(external_scenes)]
    if any(
        split_sets[left] & split_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("scene leakage across task train/selection/external")

    cfg = OmegaConf.load(args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml")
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
    adapter = FrozenMTU3DTaskResidual(hidden_size=768, rank=args.rank).to(device)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in adapter.named_parameters() if n != "gate_raw"],
                "lr": args.adapter_lr,
            },
            {"params": [adapter.gate_raw], "lr": args.gate_lr},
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
                raise RuntimeError(f"cached and recomputed frozen MTU3D {key} disagree")
        result = dict(cached)
        result["mtu3d_query_features"] = fresh["mtu3d_query_features"]
        return result

    @torch.no_grad()
    def evaluate(split_rows: list[dict[str, Any]]) -> dict[str, Any]:
        adapter.eval()
        totals = {
            "baseline": {"loss": 0.0, "ground": 0, "decision": 0, "joint": 0},
            "task": {"loss": 0.0, "ground": 0, "decision": 0, "joint": 0},
        }
        for row in split_rows:
            batch, _, targets, cached = load_decision(row, device)
            baseline = frozen_baseline_with_query(batch, cached)
            outputs = {"baseline": baseline, "task": adapter.apply(baseline, batch)}
            for name, output in outputs.items():
                ground = bool(torch.equal(output["ground_logits"].argmax(-1), targets["ground"]))
                decision = bool(
                    torch.equal(output["decision_logits"].argmax(-1), targets["decision"])
                )
                totals[name]["loss"] += float(task_loss(output, targets).cpu())
                totals[name]["ground"] += int(ground)
                totals[name]["decision"] += int(decision)
                totals[name]["joint"] += int(ground and decision)
        count = len(split_rows)
        result = {
            name: {
                "sample_count": count,
                "mean_loss": value["loss"] / count,
                "ground_accuracy": value["ground"] / count,
                "decision_accuracy": value["decision"] / count,
                "joint_accuracy": value["joint"] / count,
            }
            for name, value in totals.items()
        }
        result["gate"] = {
            "ground_above_raw_mtu3d": result["task"]["ground_accuracy"]
            > result["baseline"]["ground_accuracy"],
            "decision_above_raw_mtu3d": result["task"]["decision_accuracy"]
            > result["baseline"]["decision_accuracy"],
            "joint_above_raw_mtu3d": result["task"]["joint_accuracy"]
            > result["baseline"]["joint_accuracy"],
            "loss_below_raw_mtu3d": result["task"]["mean_loss"]
            < result["baseline"]["mean_loss"] - 1.0e-4,
        }
        result["gate"]["passed"] = all(result["gate"].values())
        adapter.train()
        return result

    def selection_key(value: Mapping[str, Any]) -> tuple[float, ...]:
        task = value["task"]
        base = value["baseline"]
        return (
            float(value["gate"]["passed"]),
            task["joint_accuracy"] - base["joint_accuracy"],
            task["ground_accuracy"] - base["ground_accuracy"],
            task["decision_accuracy"] - base["decision_accuracy"],
            base["mean_loss"] - task["mean_loss"],
        )

    adapter.train()
    best_state = trainable_state(adapter)
    best_step = 0
    best_selection = evaluate(selection_rows)
    history = [{"step": 0, "selection": best_selection}]
    order = list(range(len(training_rows)))
    schedule = random.Random(args.seed)
    for step in range(1, args.steps + 1):
        if (step - 1) % len(order) == 0:
            schedule.shuffle(order)
        row = training_rows[order[(step - 1) % len(order)]]
        batch, _, targets, cached = load_decision(row, device)
        baseline = frozen_baseline_with_query(batch, cached)
        optimizer.zero_grad(set_to_none=True)
        output = adapter.apply_with_raw(baseline, batch)
        public_loss = task_loss(output, targets)
        raw_loss = F.cross_entropy(
            output["mtu3d_task_raw_ground_logits"], targets["ground"]
        ) + F.cross_entropy(
            output["mtu3d_task_raw_decision_logits"], targets["decision"]
        )
        loss = public_loss + args.raw_aux_weight * raw_loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite task adapter loss at step {step}")
        loss.backward()
        if any(parameter.grad is not None for parameter in navigation_model.parameters()):
            raise RuntimeError("frozen MTU3D received task-adapter gradients")
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        if step % args.selection_interval == 0 or step == args.steps:
            selection = evaluate(selection_rows)
            record = {
                "step": step,
                "train_loss": float(loss.detach().cpu()),
                "public_loss": float(public_loss.detach().cpu()),
                "raw_loss": float(raw_loss.detach().cpu()),
                "selection": selection,
            }
            history.append(record)
            if selection_key(selection) > selection_key(best_selection):
                best_selection = selection
                best_state = trainable_state(adapter)
                best_step = step
            print(json.dumps(record, ensure_ascii=False), flush=True)

    restore_trainable(adapter, best_state)
    final_selection = evaluate(selection_rows)
    final_training = evaluate(training_rows)
    final_external = evaluate(external_rows) if external_rows else None
    payload = {
        "schema": "nav3r-frozen-mtu3d-task-adapter/v31",
        "state_dict": trainable_state(adapter),
        "architecture": adapter.audit(),
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
        "seed": args.seed,
        "best_step": best_step,
        "selection_gate": final_selection["gate"],
        "split_protocol": split_protocol,
    }
    checkpoint = args.output_dir / "best_task_adapter.pt"
    torch.save(payload, checkpoint)
    report = {
        "schema": "nav3r-frozen-mtu3d-vln-task-training/v31",
        "status": "complete",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "best_step": best_step,
        "selection": final_selection,
        "training": final_training,
        "external": final_external,
        "external_used_for_training_or_checkpoint_selection": False,
        "history": history,
        "training_scene_count": len(training_scenes),
        "selection_scene_count": len(selection_scenes),
        "training_scenes": training_scenes,
        "selection_scenes": selection_scenes,
        "external_scenes": external_scenes,
        "scene_disjoint": True,
        "split_protocol": split_protocol,
        "row_identity_sha256": canonical_sha(
            [[row["episode_identity_sha256"], row["decision_index"]] for row in rows]
        ),
        "teacher_uses_official_train_only": True,
        "task_adapter_uses_points": False,
        "task_adapter_uses_goal_coordinates": False,
        "frozen_mtu3d_gradient_seen": False,
        "checkpoint_loading": checkpoint_report,
        "hyperparameters": vars(args) | {"label": [str(path) for path in args.label]},
    }
    report["hyperparameters"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in report["hyperparameters"].items()
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"status": "complete", "checkpoint": str(checkpoint), "best_step": best_step, "selection": final_selection}, ensure_ascii=False))


if __name__ == "__main__":
    main()
