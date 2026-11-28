#!/usr/bin/env python3
"""Scene-disjoint linear information probe for frozen candidate PTv3 tokens.

This is a diagnostic, not a navigation score and not a component of the
deployed policy.  It tests whether target-category-conditioned candidate
ranking information is linearly accessible from frozen high-resolution PTv3
features before blaming or tuning MTU3D fusion.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BOOTSTRAP_SAMPLES = 5000
CONTROL_SEED = 2026081601
MIN_TOP1_ACCURACY = 0.10
MIN_CHANCE_MULTIPLIER = 2.0
MIN_TOP1_GAIN_OVER_EACH_CONTROL = 0.02


class CategoryConditionedLinearPTV3Probe(nn.Module):
    """One category-specific linear ranker over frozen PTv3 summaries."""

    def __init__(self, category_count: int, feature_dim: int) -> None:
        super().__init__()
        if min(category_count, feature_dim) < 1:
            raise ValueError("category count and feature dimension must be positive")
        self.weight = nn.Embedding(category_count, feature_dim)
        nn.init.normal_(self.weight.weight, mean=0.0, std=0.01)

    def forward(
        self,
        features: torch.Tensor,
        category: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.weight(category).unsqueeze(1)
        logits = (features * weight).sum(dim=-1) / math.sqrt(features.shape[-1])
        return logits.masked_fill(~valid.bool(), torch.finfo(logits.dtype).min)


def pool_ptv3(local: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean+max is used only to test accessible information, never for fusion."""

    features = local["local_backbone_features"][0].float()
    point_valid = local["local_point_mask"][0].bool()
    query_valid = local["query_valid"][0].bool()
    point_valid = point_valid & query_valid.unsqueeze(-1)
    count = point_valid.sum(dim=-1, keepdim=True).clamp_min(1).float()
    mean = (
        torch.nan_to_num(features)
        * point_valid.unsqueeze(-1).to(features.dtype)
    ).sum(dim=1) / count
    maximum = torch.nan_to_num(features).masked_fill(
        ~point_valid.unsqueeze(-1), torch.finfo(features.dtype).min
    ).amax(dim=1)
    maximum = torch.where(
        point_valid.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum)
    )
    pooled = torch.cat((mean, maximum), dim=-1)
    pooled = F.layer_norm(pooled, (pooled.shape[-1],))
    pooled = pooled * query_valid.unsqueeze(-1).to(pooled.dtype)
    return pooled.half(), query_valid


def _load_local(row: Mapping[str, Any]) -> dict[str, Any]:
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import load_payload

    return load_payload(row)["local_memory"]


def pack_rows(
    rows: list[dict[str, Any]],
    category_to_index: Mapping[str, int],
    *,
    control: str = "correct",
    wrong_mapping: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        transplant_local_memory,
    )

    if control.startswith("wrong_scene_") and wrong_mapping is None:
        raise ValueError("wrong-scene packing requires a pre-fixed mapping")
    pooled_rows: list[torch.Tensor] = []
    valid_rows: list[torch.Tensor] = []
    targets = []
    categories = []
    identities = []
    scenes = []
    for index, row in enumerate(rows):
        local = _load_local(row)
        if control == "candidate_binding_shuffle":
            pooled, valid = pool_ptv3(local)
            valid_indices = valid.nonzero().flatten()
            if len(valid_indices) > 1:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(CONTROL_SEED + index)
                order = valid_indices[
                    torch.randperm(len(valid_indices), generator=generator)
                ]
                changed = pooled.clone()
                changed[valid_indices] = pooled[order]
                pooled = changed
        elif control.startswith("wrong_scene_"):
            assert wrong_mapping is not None
            wrong_local = _load_local(rows[int(wrong_mapping[index])])
            local = transplant_local_memory(
                local, wrong_local, seed=CONTROL_SEED + index
            )
            pooled, valid = pool_ptv3(local)
        elif control == "correct":
            pooled, valid = pool_ptv3(local)
        else:
            raise ValueError(f"unknown information-probe control: {control}")
        target = int(row["target_candidate_index"])
        if not 0 <= target < len(valid) or not bool(valid[target]):
            raise RuntimeError("probe teacher target is not a valid synchronized candidate")
        pooled_rows.append(pooled)
        valid_rows.append(valid)
        targets.append(target)
        categories.append(category_to_index[str(row["object_category"])])
        identities.append(
            f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
        )
        scenes.append(str(row["scene_id"]))

    maximum_queries = max(len(value) for value in valid_rows)
    feature_dim = pooled_rows[0].shape[-1]
    features = torch.zeros(
        len(rows), maximum_queries, feature_dim, dtype=torch.float16
    )
    valid = torch.zeros(len(rows), maximum_queries, dtype=torch.bool)
    for index, (pooled, mask) in enumerate(zip(pooled_rows, valid_rows)):
        features[index, : len(mask)] = pooled
        valid[index, : len(mask)] = mask
    return {
        "features": features,
        "valid": valid,
        "target": torch.tensor(targets, dtype=torch.long),
        "category": torch.tensor(categories, dtype=torch.long),
        "identity": identities,
        "scene": scenes,
        "control": control,
    }


@torch.no_grad()
def evaluate(
    model: CategoryConditionedLinearPTV3Probe,
    packed: Mapping[str, Any],
    device: torch.device,
    *,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    losses = []
    predictions = []
    reciprocal_ranks = []
    targets = packed["target"]
    for start in range(0, len(targets), batch_size):
        end = min(start + batch_size, len(targets))
        features = packed["features"][start:end].to(device).float()
        valid = packed["valid"][start:end].to(device)
        category = packed["category"][start:end].to(device)
        target = targets[start:end].to(device)
        logits = model(features, category, valid)
        loss = F.cross_entropy(logits, target, reduction="none")
        prediction = logits.argmax(dim=-1)
        order = logits.argsort(dim=-1, descending=True)
        rank = (order == target.unsqueeze(-1)).nonzero()[:, 1] + 1
        losses.extend(loss.cpu().tolist())
        predictions.extend(prediction.cpu().tolist())
        reciprocal_ranks.extend((1.0 / rank.float()).cpu().tolist())
    correct = [int(a == b) for a, b in zip(predictions, targets.tolist())]
    return {
        "condition": str(packed["control"]),
        "count": len(targets),
        "scene_count": len(set(packed["scene"])),
        "mean_cross_entropy": float(np.mean(losses)),
        "top1_accuracy": float(np.mean(correct)),
        "mean_reciprocal_rank": float(np.mean(reciprocal_ranks)),
        "records": [
            {
                "identity": identity,
                "scene": scene,
                "loss": float(loss),
                "correct": int(is_correct),
                "prediction": int(prediction),
                "target": int(target),
            }
            for identity, scene, loss, is_correct, prediction, target in zip(
                packed["identity"],
                packed["scene"],
                losses,
                correct,
                predictions,
                targets.tolist(),
            )
        ],
    }


def paired_scene_bootstrap(
    correct: Mapping[str, Any],
    control: Mapping[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    correct_records = correct["records"]
    control_records = control["records"]
    if len(correct_records) != len(control_records):
        raise ValueError("paired information probe conditions have different size")
    scene_loss: dict[str, list[float]] = {}
    scene_accuracy: dict[str, list[float]] = {}
    for good, bad in zip(correct_records, control_records):
        if good["identity"] != bad["identity"]:
            raise RuntimeError("information probe condition identity drift")
        scene = str(good["scene"])
        scene_loss.setdefault(scene, []).append(float(bad["loss"]) - float(good["loss"]))
        scene_accuracy.setdefault(scene, []).append(
            float(good["correct"]) - float(bad["correct"])
        )
    scenes = sorted(scene_loss)
    loss_means = np.asarray([np.mean(scene_loss[scene]) for scene in scenes])
    accuracy_means = np.asarray([np.mean(scene_accuracy[scene]) for scene in scenes])
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(
        0, len(scenes), size=(BOOTSTRAP_SAMPLES, len(scenes))
    )
    loss_samples = loss_means[indices].mean(axis=1)
    accuracy_samples = accuracy_means[indices].mean(axis=1)

    def interval(values: np.ndarray) -> dict[str, float | int]:
        return {
            "low": float(np.quantile(values, 0.025)),
            "high": float(np.quantile(values, 0.975)),
            "samples": BOOTSTRAP_SAMPLES,
        }

    return {
        "scene_count": len(scenes),
        "loss_margin_positive_means_correct_better": float(loss_means.mean()),
        "loss_margin_scene_bootstrap_ci95": interval(loss_samples),
        "top1_gain_positive_means_correct_better": float(accuracy_means.mean()),
        "top1_gain_scene_bootstrap_ci95": interval(accuracy_samples),
    }


def train_probe(
    model: CategoryConditionedLinearPTV3Probe,
    training: Mapping[str, Any],
    selection: Mapping[str, Any],
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1.0e-3
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(training["target"]), generator=generator)
        total_loss = 0.0
        count = 0
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            features = training["features"][index].to(device).float()
            valid = training["valid"][index].to(device)
            category = training["category"][index].to(device)
            target = training["target"][index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, category, valid)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(index)
            count += len(index)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            selected = evaluate(model, selection, device, batch_size=batch_size)
            record = {
                "epoch": epoch,
                "train_cross_entropy": total_loss / max(count, 1),
                "selection_cross_entropy": selected["mean_cross_entropy"],
                "selection_top1_accuracy": selected["top1_accuracy"],
                "selection_mrr": selected["mean_reciprocal_rank"],
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if selected["mean_cross_entropy"] < best_loss:
                best_loss = selected["mean_cross_entropy"]
                best_state = copy.deepcopy(model.state_dict())
    return best_state, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-scene-count", type=int, default=20)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3.0e-3)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.label = [path.resolve() for path in args.label]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project_root))
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        build_wrong_mapping,
        cap_rows_per_scene,
        choose_scene_split,
        read_labels,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for information probe but unavailable")
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    rows = cap_rows_per_scene(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    training_rows, selection_rows = choose_scene_split(
        rows, args.selection_scene_count
    )
    if {row["scene_id"] for row in training_rows} & {
        row["scene_id"] for row in selection_rows
    }:
        raise RuntimeError("scene leakage in information probe")
    categories = sorted({str(row["object_category"]) for row in rows})
    category_to_index = {name: index for index, name in enumerate(categories)}

    print(json.dumps({"status": "pool_training", "rows": len(training_rows)}), flush=True)
    training = pack_rows(training_rows, category_to_index)
    print(json.dumps({"status": "pool_selection", "rows": len(selection_rows)}), flush=True)
    selection = pack_rows(selection_rows, category_to_index)
    model = CategoryConditionedLinearPTV3Probe(
        len(categories), training["features"].shape[-1]
    ).to(device)
    best_state, history = train_probe(
        model,
        training,
        selection,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    model.load_state_dict(best_state)
    correct = evaluate(model, selection, device, batch_size=args.batch_size)
    controls: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    control_names = (
        "candidate_binding_shuffle",
        "wrong_scene_1",
        "wrong_scene_2",
        "wrong_scene_3",
    )
    for offset, control_name in enumerate(control_names, start=1):
        mapping = None
        if control_name.startswith("wrong_scene_"):
            mapping = build_wrong_mapping(
                selection_rows, int(control_name.rsplit("_", 1)[-1])
            )
        print(json.dumps({"status": "pool_control", "control": control_name}), flush=True)
        packed = pack_rows(
            selection_rows,
            category_to_index,
            control=control_name,
            wrong_mapping=mapping,
        )
        controls[control_name] = evaluate(
            model, packed, device, batch_size=args.batch_size
        )
        paired[control_name] = paired_scene_bootstrap(
            correct, controls[control_name], seed=CONTROL_SEED + offset
        )
        controls[control_name].pop("records")
    correct_records = correct.pop("records")
    del correct_records

    uniform_chance = float(
        (1.0 / selection["valid"].sum(dim=-1).clamp_min(1).float()).mean()
    )
    minimum_required_top1 = max(
        MIN_TOP1_ACCURACY, MIN_CHANCE_MULTIPLIER * uniform_chance
    )
    gate = {
        "correct_top1_at_least_predeclared_absolute_or_2x_chance": (
            correct["top1_accuracy"] >= minimum_required_top1
        ),
        "correct_top1_gain_at_least_2pp_over_every_control": all(
            correct["top1_accuracy"] - controls[name]["top1_accuracy"]
            >= MIN_TOP1_GAIN_OVER_EACH_CONTROL
            for name in control_names
        ),
        "correct_loss_below_every_control": all(
            correct["mean_cross_entropy"] < controls[name]["mean_cross_entropy"]
            for name in control_names
        ),
        "scene_bootstrap_loss_margin_low_above_zero_every_control": all(
            paired[name]["loss_margin_scene_bootstrap_ci95"]["low"] > 0.0
            for name in control_names
        ),
    }
    gate["passed"] = all(gate.values())
    checkpoint = {
        "schema": "nav3r-frozen-ptv3-candidate-linear-information-probe/v32",
        "state_dict": {key: value.cpu() for key, value in best_state.items()},
        "categories": categories,
        "feature_dim": int(training["features"].shape[-1]),
        "seed": int(args.seed),
    }
    checkpoint_path = args.output_dir / "linear_probe.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "schema": "nav3r-frozen-ptv3-candidate-information-report/v32",
        "status": "complete",
        "diagnostic_not_navigation_metric": True,
        "frozen_ptv3_features_only": True,
        "same_source_semantics_used": False,
        "candidate_coordinates_used": False,
        "goal_coordinates_used": False,
        "teacher_target_used_only_as_supervised_probe_label": True,
        "model": "category_conditioned_linear_ranker_over_candidate_ptv3_mean_max",
        "categories": categories,
        "feature_dim": int(training["features"].shape[-1]),
        "training_rows": len(training_rows),
        "selection_rows": len(selection_rows),
        "training_scene_count": len({row["scene_id"] for row in training_rows}),
        "selection_scene_count": len({row["scene_id"] for row in selection_rows}),
        "scene_overlap_count": 0,
        "correct": correct,
        "controls": controls,
        "paired_scene_bootstrap": paired,
        "uniform_expected_top1_chance": uniform_chance,
        "predeclared_thresholds": {
            "minimum_absolute_top1_accuracy": MIN_TOP1_ACCURACY,
            "minimum_chance_multiplier": MIN_CHANCE_MULTIPLIER,
            "minimum_required_top1_this_split": minimum_required_top1,
            "minimum_top1_gain_over_each_control": MIN_TOP1_GAIN_OVER_EACH_CONTROL,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
        },
        "information_gate": gate,
        "history": history,
        "checkpoint": str(checkpoint_path),
    }
    report_path = args.output_dir / "information_probe_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

