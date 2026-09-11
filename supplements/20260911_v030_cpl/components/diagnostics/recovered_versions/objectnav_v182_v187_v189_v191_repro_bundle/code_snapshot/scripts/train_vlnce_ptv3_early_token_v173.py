#!/usr/bin/env python3
"""Train instruction-conditioned early PTv3 tokens for frozen MTU3D VLN-CE.

V173 deliberately reuses the already audited v170 candidate-owned token read,
but trains and reports it under an R2R/VLN-CE-only protocol.  Frozen MTU3D
queries first consume their instruction prompt, then each query reads only its
own 64 local frozen-PTv3 points before spatial reasoning in layers 1--3.  A
single point-free VLN task adapter is shared by baseline, correct cloud and
PTv3-zero conditions and never reads the point-modified query.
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

import numpy as np
import torch
import torch.nn.functional as F


V173_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-instruction-early-token-adapter/v173"
V173_REPORT_SCHEMA = "nav3r-mtu3d-ptv3-instruction-early-token-training/v173"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--shared-task-adapter", type=Path, required=True)
    parser.add_argument("--shared-task-report", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--selection-interval", type=int, default=250)
    parser.add_argument("--selection-scene-count", type=int, default=12)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--bridge-learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--gate-learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--ground-loss-weight", type=float, default=1.0)
    parser.add_argument("--decision-loss-weight", type=float, default=0.5)
    parser.add_argument("--ranking-weight", type=float, default=0.25)
    parser.add_argument("--ranking-margin", type=float, default=0.20)
    parser.add_argument("--baseline-preservation-weight", type=float, default=2.0)
    parser.add_argument("--raw-gate-warmup-steps", type=int, default=100)
    parser.add_argument(
        "--architecture-smoke-use-final-state",
        action="store_true",
        help=(
            "Persist the actually optimized state for the restricted two-step "
            "architecture smoke only; formal training always uses the "
            "predeclared selection rule."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def validate_architecture_smoke_protocol(args: argparse.Namespace) -> None:
    """Keep final-state persistence impossible in a performance experiment."""

    if not bool(args.architecture_smoke_use_final_state):
        return
    required = {
        "steps": 2,
        "selection_interval": 1,
        "selection_scene_count": 1,
    }
    mismatches = [
        f"{name}={getattr(args, name)!r} (expected {value!r})"
        for name, value in required.items()
        if getattr(args, name) != value
    ]
    if int(args.maximum_decisions_per_scene) > 2:
        mismatches.append(
            "maximum_decisions_per_scene="
            f"{args.maximum_decisions_per_scene!r} (expected <=2)"
        )
    if mismatches:
        raise ValueError(
            "v173 final-state persistence is restricted to architecture smoke: "
            + "; ".join(mismatches)
        )


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }


def _restore(module: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    named = dict(module.named_parameters())
    expected = {name for name, parameter in named.items() if parameter.requires_grad}
    if set(state) != expected:
        raise RuntimeError("v173 trainable checkpoint names drifted")
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))


def _tensor_state_sha(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _loss(
    output: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    *,
    ground_weight: float,
    decision_weight: float,
    ground_supervised_loss,
) -> torch.Tensor:
    return ground_weight * ground_supervised_loss(
        output["ground_logits"], targets
    ) + decision_weight * F.cross_entropy(
        output["decision_logits"], targets["decision"]
    )


def main() -> None:
    args = parse_args()
    for key in (
        "project_root", "mtu3d_root", "stage2_checkpoint", "sonata_checkpoint",
        "shared_task_adapter", "shared_task_report", "output_dir",
    ):
        setattr(args, key, getattr(args, key).resolve())
    args.label = [path.resolve() for path in args.label]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if min(args.steps, args.selection_interval, args.selection_scene_count) < 1:
        raise ValueError("v173 steps/selection settings must be positive")
    if min(
        args.bridge_learning_rate,
        args.gate_learning_rate,
        args.ground_loss_weight,
        args.decision_loss_weight,
    ) <= 0:
        raise ValueError("v173 learning rates and task weights must be positive")
    if min(args.ranking_weight, args.baseline_preservation_weight) < 0:
        raise ValueError("v173 auxiliary weights cannot be negative")
    validate_architecture_smoke_protocol(args)

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [str(args.project_root), str(args.mtu3d_root)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_frozen_task_adapter import (
        load_frozen_mtu3d_task_adapter,
    )
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory import (
        configure_frozen_candidate_memory_training,
    )
    from nav3r.integration.mtu3d_ptv3_early_token_srt_v170 import (
        MTU3DPTV3EarlyTokenSRTV170System,
    )
    from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
        online_action_metrics,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        CachedFrozenPTV3,
        choose_scene_split,
        clone_tensors,
        frozen_module_state_sha256,
        ground_supervised_loss,
        hardest_negative_ranking_loss,
        load_decision,
        read_labels,
        sha256_file,
        zero_ptv3_backbone,
    )
    from scripts.train_ptv3_candidate_token_ranker_v43 import (
        cap_rows_per_scene_episode_balanced,
    )

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("v173 CUDA device requested but unavailable")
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

    task_report = json.loads(args.shared_task_report.read_text(encoding="utf-8"))
    task_sha = sha256_file(args.shared_task_adapter)
    if task_report.get("schema") != "nav3r-frozen-mtu3d-vln-task-training/v31":
        raise RuntimeError("v173 shared VLN task report schema mismatch")
    if task_report.get("status") != "complete":
        raise RuntimeError("v173 shared VLN task adapter did not complete")
    if task_report.get("checkpoint_sha256") != task_sha:
        raise RuntimeError("v173 shared VLN task checkpoint/report identity mismatch")
    if task_report.get("teacher_uses_official_train_only") is not True:
        raise RuntimeError("v173 shared VLN task adapter is not R2R-train-only")
    if task_report.get("task_adapter_uses_points") is not False:
        raise RuntimeError("v173 shared VLN task adapter used points")
    if task_report.get("task_adapter_uses_goal_coordinates") is not False:
        raise RuntimeError("v173 shared VLN task adapter used goal coordinates")

    rows = cap_rows_per_scene_episode_balanced(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    schemas = sorted({str(row.get("schema")) for row in rows})
    if schemas != ["nav3r-vlnce-training-teacher/v30"]:
        raise RuntimeError(f"v173 expected only official VLN teacher rows, got {schemas}")
    if any(str(row.get("split")) != "train" for row in rows):
        raise RuntimeError("v173 found a non-train teacher row")
    training_rows, selection_rows = choose_scene_split(
        rows, args.selection_scene_count
    )
    training_scenes = sorted({str(row["scene_id"]) for row in training_rows})
    selection_scenes = sorted({str(row["scene_id"]) for row in selection_rows})
    if set(training_scenes) & set(selection_scenes):
        raise RuntimeError("v173 scene leakage across train and selection")

    cfg = OmegaConf.load(args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml")
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
    )
    checkpoint_report["declared_profile"] = "sg3d"
    navigation_model.eval().to(device)
    for parameter in navigation_model.parameters():
        parameter.requires_grad = False
    task_adapter, task_payload = load_frozen_mtu3d_task_adapter(
        str(args.shared_task_adapter),
        device=device,
        expected_stage2_sha256=sha256_file(args.stage2_checkpoint),
    )
    task_adapter.eval()
    for parameter in task_adapter.parameters():
        parameter.requires_grad = False
    system = MTU3DPTV3EarlyTokenSRTV170System(
        CachedFrozenPTV3(),
        navigation_model,
        point_feature_dim=1088,
        semantic_feature_dim=768,
        lora_rank=8,
        lora_alpha=8.0,
    ).to(device)
    trainable_report = configure_frozen_candidate_memory_training(system)
    frozen_mtu3d_before = frozen_module_state_sha256(navigation_model)
    frozen_task_before = _tensor_state_sha(task_adapter.state_dict())
    initial_trainable = _state(system)
    initial_trainable_sha = _tensor_state_sha(initial_trainable)

    bridge_parameters = []
    gate_parameters = []
    for name, parameter in system.named_parameters():
        if not parameter.requires_grad:
            continue
        (gate_parameters if name.endswith("gate_raw") else bridge_parameters).append(parameter)
    if not bridge_parameters or len(gate_parameters) != 3:
        raise RuntimeError("v173 expected bridge parameters and exactly three layer gates")
    optimizer = torch.optim.AdamW(
        [
            {"params": bridge_parameters, "lr": args.bridge_learning_rate},
            {"params": gate_parameters, "lr": args.gate_learning_rate},
        ],
        weight_decay=0.0,
    )

    @torch.no_grad()
    def shared_baseline(
        batch: Mapping[str, Any], cached: Mapping[str, torch.Tensor]
    ) -> dict[str, Any]:
        fresh = navigation_model(clone_tensors(batch))
        for key in ("ground_logits", "decision_logits"):
            if not torch.allclose(
                fresh[key], cached[key], rtol=1.0e-5, atol=1.0e-5, equal_nan=True
            ):
                raise RuntimeError(f"v173 cached/recomputed frozen MTU3D {key} drift")
        return task_adapter.apply(fresh, batch, gate_mode="public")

    def point_output(
        batch: Mapping[str, Any],
        local: Mapping[str, Any],
        baseline: Mapping[str, Any],
        *,
        gate_mode: str = "public",
    ) -> dict[str, Any]:
        output = system.forward_public_from_local_memory(
            batch,
            local,
            baseline_output=baseline,
            gate_mode=gate_mode,
        )
        output["ground_logits"] = (
            output["ground_logits"] + baseline["mtu3d_task_ground_delta"]
        )
        output["og3d_logits"] = output["ground_logits"]
        output["decision_logits"] = (
            output["decision_logits"] + baseline["mtu3d_task_decision_delta"]
        )
        output["nav3r_shared_point_free_task_delta"] = True
        return output

    @torch.no_grad()
    def evaluate(split_rows: list[dict[str, Any]]) -> dict[str, Any]:
        system.eval()
        totals = {
            "baseline": {"loss": 0.0, "ground": 0, "decision": 0, "joint": 0, "online": 0},
            "correct": {"loss": 0.0, "ground": 0, "decision": 0, "joint": 0, "online": 0},
        }
        rescue = harm = 0
        for row in split_rows:
            batch, local, targets, cached = load_decision(row, device)
            baseline = shared_baseline(batch, cached)
            correct = point_output(batch, local, baseline)
            outputs = {"baseline": baseline, "correct": correct}
            action = {}
            for name, output in outputs.items():
                value = _loss(
                    output,
                    targets,
                    ground_weight=args.ground_loss_weight,
                    decision_weight=args.decision_loss_weight,
                    ground_supervised_loss=ground_supervised_loss,
                )
                ground = int(output["ground_logits"].argmax(-1).item() == targets["ground"].item())
                decision = int(
                    output["decision_logits"].argmax(-1).item()
                    == targets["decision"].item()
                )
                online = online_action_metrics(
                    output["ground_logits"],
                    output["decision_logits"],
                    batch,
                    targets,
                    decision_index=int(row["decision_index"]),
                )["online_action_correct"]
                totals[name]["loss"] += float(value.detach().cpu())
                totals[name]["ground"] += ground
                totals[name]["decision"] += decision
                totals[name]["joint"] += int(ground and decision)
                totals[name]["online"] += int(online)
                action[name] = int(online)
            rescue += int(not action["baseline"] and action["correct"])
            harm += int(action["baseline"] and not action["correct"])
        count = len(split_rows)
        result = {
            name: {
                "sample_count": count,
                "mean_loss": value["loss"] / count,
                "ground_accuracy": value["ground"] / count,
                "decision_accuracy": value["decision"] / count,
                "joint_accuracy": value["joint"] / count,
                "online_action_accuracy": value["online"] / count,
            }
            for name, value in totals.items()
        }
        result["paired"] = {
            "online_action_rescue_count": rescue,
            "online_action_harm_count": harm,
            "online_action_net_rescue_count": rescue - harm,
            "online_action_gain": (
                result["correct"]["online_action_accuracy"]
                - result["baseline"]["online_action_accuracy"]
            ),
            "ground_gain": (
                result["correct"]["ground_accuracy"]
                - result["baseline"]["ground_accuracy"]
            ),
            "joint_gain": (
                result["correct"]["joint_accuracy"]
                - result["baseline"]["joint_accuracy"]
            ),
        }
        system.train()
        navigation_model.eval()
        task_adapter.eval()
        return result

    def selection_key(value: Mapping[str, Any]) -> tuple[float, ...]:
        paired = value["paired"]
        correct = value["correct"]
        baseline = value["baseline"]
        return (
            float(paired["online_action_net_rescue_count"]),
            float(paired["online_action_gain"]),
            float(paired["joint_gain"]),
            float(paired["ground_gain"]),
            float(baseline["mean_loss"] - correct["mean_loss"]),
        )

    initial_selection = evaluate(selection_rows)
    best_selection = initial_selection
    best_state = _state(system)
    best_step = 0
    history = [{"step": 0, "selection": initial_selection}]
    order = list(range(len(training_rows)))
    scheduler = random.Random(args.seed)
    cursor = len(order)
    nonzero_gradient_steps = 0
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            scheduler.shuffle(order)
            cursor = 0
        row = training_rows[order[cursor]]
        cursor += 1
        batch, local, targets, cached = load_decision(row, device)
        baseline = shared_baseline(batch, cached)
        system.train()
        navigation_model.eval()
        task_adapter.eval()
        optimizer.zero_grad(set_to_none=True)
        gate_mode = "raw" if step <= args.raw_gate_warmup_steps else "public"
        output = point_output(batch, local, baseline, gate_mode=gate_mode)
        public_loss = _loss(
            output,
            targets,
            ground_weight=args.ground_loss_weight,
            decision_weight=args.decision_loss_weight,
            ground_supervised_loss=ground_supervised_loss,
        )
        ranking = hardest_negative_ranking_loss(
            output["ground_logits"], targets["ground"], margin=args.ranking_margin
        )
        baseline_loss = _loss(
            baseline,
            targets,
            ground_weight=args.ground_loss_weight,
            decision_weight=args.decision_loss_weight,
            ground_supervised_loss=ground_supervised_loss,
        ).detach()
        baseline_action = online_action_metrics(
            baseline["ground_logits"],
            baseline["decision_logits"],
            batch,
            targets,
            decision_index=int(row["decision_index"]),
        )["online_action_correct"]
        preservation = (
            F.relu(public_loss - baseline_loss)
            if baseline_action
            else public_loss.new_zeros(())
        )
        loss = (
            public_loss
            + args.ranking_weight * ranking
            + args.baseline_preservation_weight * preservation
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"v173 non-finite loss at step {step}")
        loss.backward()
        if any(parameter.grad is not None for parameter in navigation_model.parameters()):
            raise RuntimeError("v173 frozen MTU3D received gradients")
        if any(parameter.grad is not None for parameter in task_adapter.parameters()):
            raise RuntimeError("v173 frozen shared task adapter received gradients")
        if any(
            parameter.grad is not None and bool((parameter.grad != 0).any())
            for parameter in system.parameters()
            if parameter.requires_grad
        ):
            nonzero_gradient_steps += 1
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in system.parameters() if parameter.requires_grad], 1.0
        )
        optimizer.step()
        if step % args.selection_interval == 0 or step == args.steps:
            selection = evaluate(selection_rows)
            record = {
                "step": step,
                "train_loss": float(loss.detach().cpu()),
                "public_loss": float(public_loss.detach().cpu()),
                "ranking_loss": float(ranking.detach().cpu()),
                "preservation_loss": float(preservation.detach().cpu()),
                "selection": selection,
            }
            history.append(record)
            if selection_key(selection) > selection_key(best_selection):
                best_selection = selection
                best_state = _state(system)
                best_step = step
            print(json.dumps(record, ensure_ascii=False), flush=True)

    # A two-step smoke answers only whether gradients, parameter updates and
    # zero-control invariants are wired correctly.  Its selection panel is far
    # too small to judge performance, so the explicitly restricted smoke mode
    # preserves the state that was actually optimized instead of silently
    # restoring the zero-gate step-0 candidate.  Formal runs never enter this
    # branch and retain the predeclared selection rule above.
    if args.architecture_smoke_use_final_state:
        best_state = _state(system)
        best_step = args.steps
    _restore(system, best_state)
    final_selection = evaluate(selection_rows)
    final_training = evaluate(training_rows)
    probe_row = selection_rows[0]
    probe_batch, probe_local, _, probe_cached = load_decision(probe_row, device)
    probe_baseline = shared_baseline(probe_batch, probe_cached)
    with torch.no_grad():
        correct_raw = point_output(
            probe_batch, probe_local, probe_baseline, gate_mode="raw"
        )
        correct_audit = system.point_memory_adapter.audit()
        zero_public = point_output(
            probe_batch,
            zero_ptv3_backbone(probe_local),
            probe_baseline,
            gate_mode="public",
        )
        zero_audit = system.point_memory_adapter.audit()
    query_delta = (
        correct_raw["mtu3d_query_features"]
        - probe_baseline["mtu3d_query_features"]
    ).abs()
    dynamic_audit = {
        "schema": "nav3r-v173-dynamic-instruction-early-token-audit/v1",
        "selection_identity": (
            f"{probe_row['episode_identity_sha256']}:{int(probe_row['decision_index'])}"
        ),
        "correct_raw_query_delta_nonzero": bool((query_delta > 0).any().item()),
        "correct_raw_query_delta_max_abs": float(query_delta.max().detach().cpu()),
        "all_three_early_layers_executed_with_local_points": (
            set((correct_audit.get("last_forward") or {})) == {"0", "1", "2"}
            and all(
                int(value.get("active_candidate_count", 0)) > 0
                for value in (correct_audit.get("last_forward") or {}).values()
            )
        ),
        "ptv3_zero_all_layer_deltas_exact_zero": (
            set((zero_audit.get("last_forward") or {})) == {"0", "1", "2"}
            and all(
                float(value.get("max_abs_delta", float("inf"))) == 0.0
                for value in (zero_audit.get("last_forward") or {}).values()
            )
        ),
        "ptv3_zero_query_exact_baseline": torch.equal(
            zero_public["mtu3d_query_features"],
            probe_baseline["mtu3d_query_features"],
        ),
        "ptv3_zero_ground_logits_exact_baseline": torch.equal(
            zero_public["ground_logits"], probe_baseline["ground_logits"]
        ),
        "ptv3_zero_decision_logits_exact_baseline": torch.equal(
            zero_public["decision_logits"], probe_baseline["decision_logits"]
        ),
        "post_logit_residual_absent": (
            zero_public.get("ptv3_post_logit_residual_enabled") is False
        ),
    }
    dynamic_audit["passed"] = all(
        bool(value)
        for name, value in dynamic_audit.items()
        if name not in {
            "schema", "selection_identity", "correct_raw_query_delta_max_abs", "passed"
        }
    )
    frozen_integrity = {
        "mtu3d_state_unchanged": (
            frozen_module_state_sha256(navigation_model) == frozen_mtu3d_before
        ),
        "shared_task_adapter_state_unchanged": (
            _tensor_state_sha(task_adapter.state_dict()) == frozen_task_before
        ),
        "trainable_state_changed": (
            _tensor_state_sha(_state(system)) != initial_trainable_sha
        ),
        "nonzero_gradient_steps_positive": nonzero_gradient_steps > 0,
    }
    safety_passed = bool(dynamic_audit["passed"] and all(frozen_integrity.values()))
    architecture = system.point_memory_adapter.audit()
    adapter_payload = {
        "schema": V173_ADAPTER_SCHEMA,
        "state_dict": _state(system),
        "architecture": architecture,
        "architecture_source_schema": architecture.get("schema"),
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
        "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
        "shared_task_adapter_sha256": task_sha,
        "shared_task_report_sha256": sha256_file(args.shared_task_report),
        "seed": args.seed,
        "best_step": best_step,
        "split_protocol": {
            "training_scenes": training_scenes,
            "selection_scenes": selection_scenes,
            "scene_disjoint": True,
        },
    }
    checkpoint = args.output_dir / "best_adapter_v173.pt"
    torch.save(adapter_payload, checkpoint)
    report = {
        "schema": V173_REPORT_SCHEMA,
        "status": "pass" if safety_passed else "fail",
        "fusion_mode": "vlnce_v173",
        "adapter_checkpoint": str(checkpoint.resolve()),
        "adapter_checkpoint_sha256": sha256_file(checkpoint),
        "seed": args.seed,
        "best_step": best_step,
        "initial_selection": initial_selection,
        "selection": final_selection,
        "training": final_training,
        "history": history,
        "dynamic_early_token_audit": dynamic_audit,
        "frozen_integrity": frozen_integrity,
        "trainable_configuration": trainable_report,
        "official_r2r_train_only": True,
        "formal_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "architecture_smoke_use_final_state": bool(
            args.architecture_smoke_use_final_state
        ),
        "conditions_evaluated": ["baseline", "correct", "ptv3_backbone_zero"],
        "same_shared_task_delta_for_baseline_correct_and_zero": True,
        "point_modified_query_read_by_shared_task_adapter": False,
        "shared_task_adapter_sha256": task_sha,
        "shared_task_report_sha256": sha256_file(args.shared_task_report),
        "training_scene_count": len(training_scenes),
        "selection_scene_count": len(selection_scenes),
        "training_scenes": training_scenes,
        "selection_scenes": selection_scenes,
        "scene_disjoint": True,
        "teacher_label_file_sha256": [sha256_file(path) for path in args.label],
        "checkpoint_loading": checkpoint_report,
        "shared_task_payload_schema": task_payload.get("schema"),
        "hyperparameters": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "label"
        } | {"label": [str(path) for path in args.label]},
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "checkpoint": str(checkpoint),
                "best_step": best_step,
                "selection": final_selection,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if report["status"] != "pass":
        raise RuntimeError("v173 safety audit failed")


if __name__ == "__main__":
    main()
