#!/usr/bin/env python3
"""Train PTv3 -> frozen MTU3D from decision-synchronous online caches.

Unlike the older scene-level training path, every row loaded here binds one
official train-split teacher label to the cumulative point cache and MTU3D
candidate batch that existed at that exact decision.  The script also treats
wrong-episode and position-shuffled point memories as causal controls.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def nested_to(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: nested_to(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [nested_to(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(nested_to(item, device) for item in value)
    return value


def clone_cache(cache: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in cache.items()
    }


def shuffled_position_cache(
    cache: Mapping[str, Any], *, seed: int
) -> dict[str, Any]:
    output = clone_cache(cache)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    for prefix in ("", "spatial_"):
        mask = output.get(f"{prefix}point_token_mask")
        if mask is None:
            continue
        valid_count = int(mask[0].sum().item())
        permutation = torch.randperm(valid_count, generator=generator).to(mask.device)
        for key in (
            f"{prefix}point_token_locs",
            f"{prefix}pooled_agent_coord",
        ):
            value = output.get(key)
            if value is None:
                continue
            shuffled = value.clone()
            shuffled[0, :valid_count] = value[0, permutation]
            output[key] = shuffled
    return output


def read_labels(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("schema") != "nav3r-objectnav-training-teacher/v20":
                    raise ValueError(f"unsupported teacher row in {path}")
                role = row.get("training_collection_role", "official_train")
                if role == "official_train":
                    if row.get("split") != "train":
                        raise ValueError(
                            "official-train adapter rows require split=train"
                        )
                elif role == "scene_disjoint_val_development":
                    if row.get("split") != "val":
                        raise ValueError(
                            "scene-disjoint val development rows require split=val"
                        )
                else:
                    raise ValueError(f"unsupported training collection role: {role}")
                if not row.get("computed_after_policy_decision"):
                    raise ValueError("teacher was not computed after policy decision")
                if row.get("used_to_control_rollout"):
                    raise ValueError("teacher-contaminated rollout is forbidden")
                identity = (
                    str(row["episode_identity_sha256"]),
                    int(row["decision_index"]),
                )
                if identity in seen:
                    raise ValueError(f"duplicate decision identity: {identity}")
                seen.add(identity)
                cache_path = Path(row["training_cache_path"])
                if not cache_path.is_file():
                    raise FileNotFoundError(cache_path)
                rows.append(row)
    if len(rows) < 4:
        raise RuntimeError(f"only {len(rows)} synchronized decisions were collected")
    return sorted(
        rows,
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        ),
    )


def class_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    objects = sum(int(row["decision_label"]) == 1 for row in rows)
    return {
        "object": int(objects),
        "frontier": int(len(rows) - objects),
        "total": int(len(rows)),
    }


def build_wrong_mapping(
    rows: list[dict[str, Any]], *, negative_count: int
) -> dict[int, list[dict[str, Any]]]:
    """Bind decisions to multiple caches from different HM3D scenes."""
    if negative_count < 1:
        raise ValueError("negative_count must be positive")
    mapping: dict[int, list[dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        negatives = []
        for offset in range(1, len(rows)):
            candidate = rows[(index + offset) % len(rows)]
            if str(candidate["scene_id"]) != str(row["scene_id"]):
                negatives.append(candidate)
                if len(negatives) == negative_count:
                    break
        if not negatives:
            raise RuntimeError("wrong-scene control needs at least two scenes")
        mapping[index] = negatives
    return mapping


def choose_scene_split(
    rows: list[dict[str, Any]], *, selection_scene_count: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    scenes = sorted(by_scene)
    if len(scenes) <= selection_scene_count:
        raise RuntimeError("selection split would consume every training scene")
    candidates = list(itertools.combinations(scenes, selection_scene_count))
    # Prefer the first deterministic scene-disjoint split containing both
    # decision classes on both sides. Fall back to the most balanced split.
    best = None
    best_score = None
    for chosen in candidates:
        chosen_set = set(chosen)
        selection = [row for scene in chosen for row in by_scene[scene]]
        training = [
            row for scene in scenes if scene not in chosen_set for row in by_scene[scene]
        ]
        selection_counts = class_counts(selection)
        training_counts = class_counts(training)
        both = all(
            counts["object"] > 0 and counts["frontier"] > 0
            for counts in (selection_counts, training_counts)
        )
        balance = min(
            selection_counts["object"],
            selection_counts["frontier"],
            training_counts["object"],
            training_counts["frontier"],
        )
        score = (int(both), balance, -abs(len(selection) - len(rows) * 0.2))
        if best_score is None or score > best_score:
            best = (training, selection)
            best_score = score
    assert best is not None
    return best


def load_decision(
    row: Mapping[str, Any], *, device: torch.device
) -> tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(
        Path(row["training_cache_path"]), map_location="cpu", weights_only=False
    )
    if payload.get("schema") != "nav3r-online-decision-cache/v20":
        raise ValueError("unsupported online decision cache")
    if payload.get("goal_coordinates_in_artifact"):
        raise ValueError("goal coordinates leaked into the point cache")
    if str(payload["episode_identity_sha256"]) != str(
        row["episode_identity_sha256"]
    ) or int(payload["decision_index"]) != int(row["decision_index"]):
        raise ValueError("teacher/cache decision identity mismatch")
    batch = nested_to(payload["batch"], device)
    cache = nested_to(payload["point_cache"], device)
    query_count = int(batch["query_pad_masks"][0].sum().item())
    target_index = int(row["target_candidate_index"])
    if not 0 <= target_index < query_count:
        raise ValueError("teacher target is outside its synchronized candidates")
    real_mask = batch["real_obj_pad_masks"][0].bool()
    if int(real_mask[target_index].item()) != int(row["decision_label"]):
        raise ValueError("teacher object/frontier label disagrees with cached batch")
    targets = {
        "ground": torch.tensor([target_index], dtype=torch.long, device=device),
        "decision": torch.tensor(
            [int(row["decision_label"])], dtype=torch.long, device=device
        ),
    }
    return batch, cache, targets


def supervised_loss(
    output: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    return F.cross_entropy(output["ground_logits"], targets["ground"]) + F.cross_entropy(
        output["decision_logits"], targets["decision"]
    )


def baseline_distillation_loss(
    output: Mapping[str, torch.Tensor], baseline: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Keep mismatched point inputs at the frozen MTU3D prediction."""
    losses = []
    for key in ("ground_logits", "decision_logits"):
        student = output[key]
        teacher = baseline[key].detach()
        for batch_index in range(student.shape[0]):
            valid = torch.isfinite(student[batch_index]) & torch.isfinite(
                teacher[batch_index]
            )
            if not valid.any():
                continue
            losses.append(
                F.kl_div(
                    F.log_softmax(student[batch_index][valid], dim=-1),
                    F.softmax(teacher[batch_index][valid], dim=-1),
                    reduction="sum",
                )
            )
    if not losses:
        raise RuntimeError("no finite logits for baseline distillation")
    return torch.stack(losses).mean()


def logits_metrics(
    output: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
) -> tuple[float, bool, bool]:
    loss = float(supervised_loss(output, targets).detach().cpu())
    ground = bool(
        torch.equal(output["ground_logits"].argmax(dim=-1), targets["ground"])
    )
    decision = bool(
        torch.equal(output["decision_logits"].argmax(dim=-1), targets["decision"])
    )
    return loss, ground, decision


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    count = max(len(records), 1)
    return {
        "count": len(records),
        "mean_loss": float(sum(row["loss"] for row in records) / count),
        "ground_accuracy": float(sum(row["ground"] for row in records) / count),
        "decision_accuracy": float(sum(row["decision"] for row in records) / count),
        "joint_accuracy": float(
            sum(row["ground"] and row["decision"] for row in records) / count
        ),
    }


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
        raise RuntimeError("adapter state does not match trainable parameter set")
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-source", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--selection-interval", type=int, default=50)
    parser.add_argument("--selection-scene-count", type=int, default=2)
    parser.add_argument("--point-token-count", type=int, default=512)
    parser.add_argument("--adapter-lr", type=float, default=1.0e-4)
    parser.add_argument("--gate-lr", type=float, default=5.0e-4)
    parser.add_argument("--causal-margin", type=float, default=0.05)
    parser.add_argument("--baseline-ranking-weight", type=float, default=0.5)
    parser.add_argument("--wrong-cache-ranking-weight", type=float, default=0.5)
    parser.add_argument(
        "--shuffled-position-ranking-weight", type=float, default=0.5
    )
    parser.add_argument("--wrong-negative-count", type=int, default=3)
    parser.add_argument("--control-distillation-weight", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in (
        "project_root",
        "mtu3d_root",
        "stage2_checkpoint",
        "sonata_checkpoint",
        "sonata_source",
        "output_dir",
    ):
        setattr(args, name, getattr(args, name).resolve())
    args.label = [path.resolve() for path in args.label]
    if args.init_adapter is not None:
        args.init_adapter = args.init_adapter.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.steps < 1 or args.selection_interval < 1:
        raise ValueError("steps and selection interval must be positive")
    if args.selection_scene_count < 1:
        raise ValueError("selection scene count must be positive")

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [
        str(args.project_root),
        str(args.mtu3d_root),
        str(args.sonata_source),
    ]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.mtu3d_ptv3_point_memory_lora import (
        MTU3DPTV3PointMemoryLoRASystem,
        configure_frozen_point_memory_lora_training,
        point_memory_lora_optimizer_groups,
    )
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("online point-adapter training requires CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")

    rows = read_labels(args.label)
    collection_roles = sorted(
        {
            str(row.get("training_collection_role", "official_train"))
            for row in rows
        }
    )
    if len(collection_roles) != 1:
        raise RuntimeError(
            f"mixed training collection roles are forbidden: {collection_roles}"
        )
    training_collection_role = collection_roles[0]
    training_rows, selection_rows = choose_scene_split(
        rows, selection_scene_count=args.selection_scene_count
    )
    split_audit = {
        "all": class_counts(rows),
        "training": class_counts(training_rows),
        "selection": class_counts(selection_rows),
        "training_scenes": sorted({str(row["scene_id"]) for row in training_rows}),
        "selection_scenes": sorted({str(row["scene_id"]) for row in selection_rows}),
        "training_collection_role": training_collection_role,
    }
    if set(split_audit["training_scenes"]) & set(split_audit["selection_scenes"]):
        raise RuntimeError("scene leakage between training and selection")
    for split_name in ("training", "selection"):
        counts = split_audit[split_name]
        if counts["object"] < 1 or counts["frontier"] < 1:
            raise RuntimeError(
                f"{split_name} split lacks both decision classes: {counts}"
            )

    cfg = OmegaConf.load(
        args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml"
    )
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
    )
    navigation_model.eval().to(device)
    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(args.sonata_checkpoint),
        download_root=str(args.sonata_checkpoint.parent),
        hidden_size=768,
        num_tokens=args.point_token_count,
        spatial_residual_num_tokens=args.point_token_count,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
        shuffle_orders=False,
        deterministic_inference_seed=20260805,
        initial_fusion_scale=0.10,
    ).to(device)
    system = MTU3DPTV3PointMemoryLoRASystem(
        point_encoder,
        navigation_model,
        rank=8,
        alpha=8.0,
        layer_indices=(2, 3),
    ).to(device)
    trainable_report = configure_frozen_point_memory_lora_training(system)
    if args.init_adapter is not None:
        initial_payload = torch.load(
            args.init_adapter, map_location="cpu", weights_only=True
        )
        if int(initial_payload.get("point_token_count", -1)) != args.point_token_count:
            raise ValueError("initial adapter point-token count mismatch")
        restore_trainable(system, initial_payload["state_dict"])
    optimizer = torch.optim.AdamW(
        point_memory_lora_optimizer_groups(
            system, adapter_lr=args.adapter_lr, gate_lr=args.gate_lr
        ),
        weight_decay=0.0,
    )

    wrong_training = build_wrong_mapping(
        training_rows, negative_count=args.wrong_negative_count
    )
    wrong_selection = build_wrong_mapping(
        selection_rows, negative_count=args.wrong_negative_count
    )

    def evaluate(
        split_rows: list[dict[str, Any]],
        wrong_mapping: Mapping[int, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        system.eval()
        correct_records = []
        baseline_records = []
        wrong_records = []
        shuffled_records = []
        with torch.inference_mode():
            for index, row in enumerate(split_rows):
                batch, cache, targets = load_decision(row, device=device)
                source_payload = torch.load(
                    Path(row["training_cache_path"]),
                    map_location="cpu",
                    weights_only=False,
                )
                baseline = {
                    "ground_logits": source_payload[
                        "baseline_ground_logits"
                    ].to(device),
                    "decision_logits": source_payload[
                        "baseline_decision_logits"
                    ].to(device),
                }
                correct = system.forward_from_point_cache(
                    dict(batch), cache, baseline_output=baseline
                )
                wrong_outputs = []
                for wrong_row in wrong_mapping[index]:
                    _, wrong_cache, _ = load_decision(
                        wrong_row, device=device
                    )
                    wrong_outputs.append(
                        system.forward_from_point_cache(
                            dict(batch), wrong_cache, baseline_output=baseline
                        )
                    )
                shuffled = system.forward_from_point_cache(
                    dict(batch),
                    shuffled_position_cache(
                        cache,
                        seed=args.seed * 1_000_003 + index,
                    ),
                    baseline_output=baseline,
                )
                for target, output in (
                    (correct_records, correct),
                    (baseline_records, baseline),
                    (shuffled_records, shuffled),
                ):
                    loss, ground, decision = logits_metrics(output, targets)
                    target.append(
                        {"loss": loss, "ground": ground, "decision": decision}
                    )
                wrong_metrics = [
                    logits_metrics(output, targets) for output in wrong_outputs
                ]
                # The causal gate uses the hardest mismatched cache: correct
                # geometry must beat even the wrong cache that best fits the
                # privileged development teacher.
                wrong_loss, wrong_ground, wrong_decision = min(
                    wrong_metrics, key=lambda values: values[0]
                )
                wrong_records.append(
                    {
                        "loss": wrong_loss,
                        "ground": wrong_ground,
                        "decision": wrong_decision,
                    }
                )
        system.train()
        system.navigation_model.eval()
        system.point_encoder.backbone.eval()
        metrics = {
            "correct": aggregate_metrics(correct_records),
            "baseline": aggregate_metrics(baseline_records),
            "wrong_episode": aggregate_metrics(wrong_records),
            "shuffled_positions": aggregate_metrics(shuffled_records),
        }
        metrics["causal_gate"] = {
            "correct_loss_below_baseline": (
                metrics["correct"]["mean_loss"]
                < metrics["baseline"]["mean_loss"] - 1.0e-4
            ),
            "correct_loss_below_wrong": (
                metrics["correct"]["mean_loss"]
                < metrics["wrong_episode"]["mean_loss"] - 1.0e-4
            ),
            "correct_loss_below_shuffled": (
                metrics["correct"]["mean_loss"]
                < metrics["shuffled_positions"]["mean_loss"] - 1.0e-4
            ),
            "correct_joint_not_below_baseline": (
                metrics["correct"]["joint_accuracy"]
                >= metrics["baseline"]["joint_accuracy"]
            ),
        }
        metrics["causal_gate"]["passed"] = all(
            metrics["causal_gate"].values()
        )
        return metrics

    history = []
    best_state = trainable_state(system)
    best_metrics = evaluate(selection_rows, wrong_selection)
    best_step = 0

    def selection_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
        return (
            float(metrics["causal_gate"]["passed"]),
            float(metrics["correct"]["joint_accuracy"]),
            float(metrics["correct"]["ground_accuracy"]),
            -float(metrics["correct"]["mean_loss"]),
            float(metrics["wrong_episode"]["mean_loss"])
            - float(metrics["correct"]["mean_loss"]),
            float(metrics["shuffled_positions"]["mean_loss"])
            - float(metrics["correct"]["mean_loss"]),
        )

    order = list(range(len(training_rows)))
    rng = random.Random(args.seed)
    system.train()
    system.navigation_model.eval()
    system.point_encoder.backbone.eval()
    for step in range(1, args.steps + 1):
        if (step - 1) % len(order) == 0:
            rng.shuffle(order)
        sample_index = order[(step - 1) % len(order)]
        row = training_rows[sample_index]
        batch, cache, targets = load_decision(row, device=device)
        source_payload = torch.load(
            Path(row["training_cache_path"]), map_location="cpu", weights_only=False
        )
        baseline = {
            "ground_logits": source_payload["baseline_ground_logits"].to(device),
            "decision_logits": source_payload["baseline_decision_logits"].to(device),
        }
        correct = system.forward_from_point_cache(
            dict(batch), cache, baseline_output=baseline
        )
        correct_loss = supervised_loss(correct, targets)
        wrong_outputs = []
        wrong_losses = []
        for wrong_row in wrong_training[sample_index]:
            _, wrong_cache, _ = load_decision(wrong_row, device=device)
            wrong = system.forward_from_point_cache(
                dict(batch), wrong_cache, baseline_output=baseline
            )
            wrong_outputs.append(wrong)
            wrong_losses.append(supervised_loss(wrong, targets))
        wrong_loss = torch.stack(wrong_losses).min()
        shuffled = system.forward_from_point_cache(
            dict(batch),
            shuffled_position_cache(
                cache,
                seed=args.seed * 1_000_003 + step,
            ),
            baseline_output=baseline,
        )
        shuffled_loss = supervised_loss(shuffled, targets)
        baseline_loss = supervised_loss(baseline, targets).detach()
        loss = correct_loss
        loss = loss + args.baseline_ranking_weight * F.relu(
            args.causal_margin + correct_loss - baseline_loss
        )
        loss = loss + args.wrong_cache_ranking_weight * F.relu(
            args.causal_margin + correct_loss - wrong_loss
        )
        loss = loss + args.shuffled_position_ranking_weight * F.relu(
            args.causal_margin + correct_loss - shuffled_loss
        )
        control_distillation = torch.stack(
            [
                baseline_distillation_loss(output, baseline)
                for output in (*wrong_outputs, shuffled)
            ]
        ).mean()
        loss = loss + args.control_distillation_weight * control_distillation
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in system.parameters() if parameter.requires_grad],
            max_norm=1.0,
        )
        optimizer.step()

        if step % args.selection_interval == 0 or step == args.steps:
            metrics = evaluate(selection_rows, wrong_selection)
            history.append({"step": step, "metrics": metrics})
            if selection_key(metrics) > selection_key(best_metrics):
                best_metrics = metrics
                best_state = trainable_state(system)
                best_step = step
            print(
                json.dumps(
                    {
                        "step": step,
                        "train_loss": float(loss.detach().cpu()),
                        "selection": metrics,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    restore_trainable(system, best_state)
    final_selection = evaluate(selection_rows, wrong_selection)
    training_metrics = evaluate(training_rows, wrong_training)
    adapter_payload = {
        "schema": "nav3r-online-point-memory-adapter/v20",
        "state_dict": trainable_state(system),
        "bridge_architecture": "independent_point_memory_lora",
        "point_token_count": int(args.point_token_count),
        "point_memory_append_enabled": False,
        "spatial_query_coordinate_frame": (
            "fixed_reference_agent_metric_x_right_y_forward_z_up"
        ),
        "stage2_coordinate_frame": "official_world",
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
        "independent_point_memory_audit": system.point_memory_adapter.audit(),
        "logit_calibration": {"enabled": False},
        "seed": int(args.seed),
        "best_step": int(best_step),
        "training_protocol": (
            "decision_synchronous_persistent_zplusm_ptv3_cache_"
            f"{training_collection_role}_teacher_after_decision"
        ),
        "selection_causal_gate": final_selection["causal_gate"],
    }
    adapter_path = args.output_dir / "best_adapter.pt"
    torch.save(adapter_payload, adapter_path)
    report = {
        "schema": "nav3r-online-point-memory-training/v20",
        "status": "complete",
        "seed": int(args.seed),
        "best_step": int(best_step),
        "adapter": str(adapter_path),
        "adapter_sha256": sha256_file(adapter_path),
        "labels": [
            {"path": str(path), "sha256": sha256_file(path)} for path in args.label
        ],
        "decision_identity_sha256": canonical_sha(
            [
                [row["episode_identity_sha256"], row["decision_index"]]
                for row in rows
            ]
        ),
        "split_audit": split_audit,
        "training_collection_role": training_collection_role,
        "training_hyperparameters": {
            "steps": int(args.steps),
            "selection_interval": int(args.selection_interval),
            "selection_scene_count": int(args.selection_scene_count),
            "point_token_count": int(args.point_token_count),
            "adapter_lr": float(args.adapter_lr),
            "gate_lr": float(args.gate_lr),
            "causal_margin": float(args.causal_margin),
            "baseline_ranking_weight": float(args.baseline_ranking_weight),
            "wrong_cache_ranking_weight": float(
                args.wrong_cache_ranking_weight
            ),
            "shuffled_position_ranking_weight": float(
                args.shuffled_position_ranking_weight
            ),
            "wrong_negative_count": int(args.wrong_negative_count),
            "control_distillation_weight": float(
                args.control_distillation_weight
            ),
        },
        "teacher_coordinates_used_for_policy_or_rollout": False,
        "point_cache_contains_goal_coordinates": False,
        "checkpoint_report": checkpoint_report,
        "trainable_report": trainable_report,
        "initial_adapter": (
            {"path": str(args.init_adapter), "sha256": sha256_file(args.init_adapter)}
            if args.init_adapter is not None
            else None
        ),
        "training_metrics": training_metrics,
        "selection_metrics": final_selection,
        "history": history,
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
