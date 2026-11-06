#!/usr/bin/env python3
"""Three-way scene-disjoint candidate PTv3 residual diagnostic.

Eighty HM3D train scenes fit a tiny category-conditioned linear residual over
per-candidate frozen PTv3 mean+max features.  Twenty different train scenes
select the checkpoint, and another twenty scenes are evaluated once with
fixed wrong-scene and candidate-binding controls.  MTU3D and PTv3 stay frozen.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_frozen_ptv3_candidate_information_v32 import (  # noqa: E402
    CONTROL_SEED,
    pack_rows,
)
from scripts.probe_frozen_ptv3_mtu3d_complementarity_v35 import (  # noqa: E402
    MIN_ABSOLUTE_LOSS_MARGIN,
    MIN_CONTROL_FRACTION,
    MIN_GROUND_GAIN_BASELINE,
    MIN_GROUND_GAIN_CONTROL,
    MIN_JOINT_GAIN_BASELINE,
    MIN_JOINT_GAIN_CONTROL,
    MIN_PREDICTION_CHANGE,
    _baseline_pack,
    _evaluate,
    _paired,
)


class CategoryPTV3Residual(nn.Module):
    """Bias-free candidate score; zero features always yield zero residual."""

    def __init__(self, category_count: int, feature_dim: int) -> None:
        super().__init__()
        self.weight = nn.Embedding(category_count, feature_dim)
        nn.init.zeros_(self.weight.weight)

    def forward(
        self,
        features: torch.Tensor,
        category: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        score = (features * self.weight(category).unsqueeze(1)).sum(dim=-1)
        score = score / math.sqrt(features.shape[-1])
        return torch.where(valid.bool(), score, torch.zeros_like(score))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--external-scene-count", type=int, default=20)
    parser.add_argument("--calibration-scene-count", type=int, default=20)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--selection-interval", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


@torch.no_grad()
def residual_logits(
    model: CategoryPTV3Residual,
    packed: Mapping[str, Any],
    device: torch.device,
    *,
    batch_size: int,
) -> torch.Tensor:
    output = []
    for start in range(0, len(packed["target"]), batch_size):
        end = min(start + batch_size, len(packed["target"]))
        output.append(
            model(
                packed["features"][start:end].to(device).float(),
                packed["category"][start:end].to(device),
                packed["valid"][start:end].to(device),
            ).cpu()
        )
    return torch.cat(output, dim=0)


@torch.no_grad()
def selection_metrics(
    model: CategoryPTV3Residual,
    packed: Mapping[str, Any],
    baseline: Mapping[str, Any],
    device: torch.device,
    *,
    batch_size: int,
) -> dict[str, float]:
    residual = residual_logits(model, packed, device, batch_size=batch_size)
    combined = baseline["ground"] + residual
    ground_prediction = combined.argmax(dim=-1)
    decision_prediction = baseline["decision"].argmax(dim=-1)
    ground_correct = ground_prediction.eq(baseline["target"])
    decision_correct = decision_prediction.eq(baseline["decision_target"])
    return {
        "ground_cross_entropy": float(
            F.cross_entropy(combined, baseline["target"]).item()
        ),
        "ground_accuracy": float(ground_correct.float().mean()),
        "joint_accuracy": float((ground_correct & decision_correct).float().mean()),
    }


def train_residual(
    model: CategoryPTV3Residual,
    training: Mapping[str, Any],
    training_baseline: Mapping[str, Any],
    calibration: Mapping[str, Any],
    calibration_baseline: Mapping[str, Any],
    device: torch.device,
    *,
    epochs: int,
    interval: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    best_state = copy.deepcopy(model.state_dict())
    baseline_calibration = selection_metrics(
        model,
        calibration,
        calibration_baseline,
        device,
        batch_size=batch_size,
    )
    best_key = (
        baseline_calibration["joint_accuracy"],
        baseline_calibration["ground_accuracy"],
        -baseline_calibration["ground_cross_entropy"],
    )
    history = [{"epoch": 0, "calibration": baseline_calibration}]
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(training["target"]), generator=generator)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            features = training["features"][index].to(device).float()
            category = training["category"][index].to(device)
            valid = training["valid"][index].to(device)
            baseline_logits = training_baseline["ground"][index].to(device)
            target = training_baseline["target"][index].to(device)
            optimizer.zero_grad(set_to_none=True)
            combined = baseline_logits + model(features, category, valid)
            loss = F.cross_entropy(combined, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(index)
        if epoch % interval == 0 or epoch == epochs:
            model.eval()
            selected = selection_metrics(
                model,
                calibration,
                calibration_baseline,
                device,
                batch_size=batch_size,
            )
            record = {
                "epoch": epoch,
                "training_ground_cross_entropy": total_loss / len(order),
                "calibration": selected,
            }
            history.append(record)
            key = (
                selected["joint_accuracy"],
                selected["ground_accuracy"],
                -selected["ground_cross_entropy"],
            )
            if key > best_key:
                best_key = key
                best_state = copy.deepcopy(model.state_dict())
            print(json.dumps(record, ensure_ascii=False), flush=True)
    return best_state, history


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
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    rows = cap_rows_per_scene(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    fit_rows, heldout_rows = choose_scene_split(
        rows, args.external_scene_count + args.calibration_scene_count
    )
    calibration_rows, external_rows = choose_scene_split(
        heldout_rows, args.external_scene_count
    )
    split_scenes = [
        {str(row["scene_id"]) for row in split}
        for split in (fit_rows, calibration_rows, external_rows)
    ]
    if any(
        split_scenes[left] & split_scenes[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("three-way scene split overlaps")
    categories = sorted({str(row["object_category"]) for row in rows})
    category_to_index = {name: index for index, name in enumerate(categories)}

    print(json.dumps({"status": "pack_fit", "rows": len(fit_rows)}), flush=True)
    fit = pack_rows(fit_rows, category_to_index)
    fit_baseline = _baseline_pack(fit_rows, fit["features"].shape[1])
    print(
        json.dumps({"status": "pack_calibration", "rows": len(calibration_rows)}),
        flush=True,
    )
    calibration = pack_rows(calibration_rows, category_to_index)
    calibration_baseline = _baseline_pack(
        calibration_rows, calibration["features"].shape[1]
    )
    model = CategoryPTV3Residual(len(categories), fit["features"].shape[-1]).to(
        device
    )
    best_state, history = train_residual(
        model,
        fit,
        fit_baseline,
        calibration,
        calibration_baseline,
        device,
        epochs=args.epochs,
        interval=args.selection_interval,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    model.load_state_dict(best_state)
    model.eval()
    del fit, fit_baseline, calibration, calibration_baseline

    print(json.dumps({"status": "pack_external", "rows": len(external_rows)}), flush=True)
    external = pack_rows(external_rows, category_to_index)
    external_baseline = _baseline_pack(external_rows, external["features"].shape[1])
    baseline = _evaluate(external_baseline, None, 0.0, condition="baseline")
    correct = _evaluate(
        external_baseline,
        residual_logits(model, external, device, batch_size=args.batch_size),
        1.0,
        condition="correct",
    )
    conditions = {"baseline": baseline, "correct": correct}
    effects = {"correct_vs_baseline": _paired(correct, baseline, CONTROL_SEED)}
    control_names = ["candidate_binding_shuffle"]
    for replica in range(1, 4):
        control_names.append(f"wrong_scene_{replica}")
    for offset, name in enumerate(control_names, start=1):
        print(json.dumps({"status": "pack_control", "control": name}), flush=True)
        mapping = (
            build_wrong_mapping(external_rows, int(name.rsplit("_", 1)[-1]))
            if name.startswith("wrong_scene_")
            else None
        )
        packed = pack_rows(
            external_rows,
            category_to_index,
            control=name,
            wrong_mapping=mapping,
        )
        condition = _evaluate(
            external_baseline,
            residual_logits(model, packed, device, batch_size=args.batch_size),
            1.0,
            condition=name,
        )
        conditions[name] = condition
        effects[f"correct_vs_{name}"] = _paired(
            correct, condition, CONTROL_SEED + offset
        )

    baseline_gain = baseline["mean_loss"] - correct["mean_loss"]
    required_margin = max(
        MIN_ABSOLUTE_LOSS_MARGIN, MIN_CONTROL_FRACTION * max(baseline_gain, 0.0)
    )
    gate = {
        "ground_gain_over_baseline_at_least_2pp": (
            effects["correct_vs_baseline"]["ground_accuracy_gain"]
            >= MIN_GROUND_GAIN_BASELINE
        ),
        "joint_gain_over_baseline_at_least_0p5pp": (
            effects["correct_vs_baseline"]["joint_accuracy_gain"]
            >= MIN_JOINT_GAIN_BASELINE
        ),
        "ground_prediction_change_rate_at_least_3pct": (
            effects["correct_vs_baseline"]["ground_prediction_change_rate"]
            >= MIN_PREDICTION_CHANGE
        ),
        "correct_loss_margin_material_vs_every_control": all(
            conditions[name]["mean_loss"] - correct["mean_loss"] >= required_margin
            for name in control_names
        ),
        "correct_ground_gain_at_least_1pp_vs_every_control": all(
            effects[f"correct_vs_{name}"]["ground_accuracy_gain"]
            >= MIN_GROUND_GAIN_CONTROL
            for name in control_names
        ),
        "correct_joint_gain_at_least_0p5pp_vs_every_control": all(
            effects[f"correct_vs_{name}"]["joint_accuracy_gain"]
            >= MIN_JOINT_GAIN_CONTROL
            for name in control_names
        ),
        "scene_bootstrap_loss_margin_low_above_zero_every_control": all(
            effects[f"correct_vs_{name}"]["loss_margin_scene_bootstrap_ci95"]["low"]
            > 0.0
            for name in control_names
        ),
        "scene_bootstrap_loss_gain_low_above_zero_vs_baseline": (
            effects["correct_vs_baseline"]["loss_margin_scene_bootstrap_ci95"]["low"]
            > 0.0
        ),
    }
    gate["passed"] = all(gate.values())
    for condition in conditions.values():
        condition.pop("records")
    checkpoint = {
        "schema": "nav3r-category-ptv3-frozen-mtu3d-residual/v36",
        "state_dict": {key: value.cpu() for key, value in best_state.items()},
        "categories": categories,
        "feature_dim": int(model.weight.embedding_dim),
        "architecture": "bias_free_category_linear_per_candidate_ptv3_mean_max_residual",
    }
    checkpoint_path = args.output_dir / "residual.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "schema": "nav3r-threeway-ptv3-mtu3d-residual-diagnostic/v36",
        "status": "complete",
        "diagnostic_not_navigation_metric": True,
        "official_hm3d_train_only": True,
        "final_validation_touched": False,
        "three_way_scene_disjoint": True,
        "mtu3d_parameters_changed": False,
        "ptv3_parameters_changed": False,
        "goal_coordinates_used": False,
        "official_object_category_used": True,
        "trainable_parameter_count": int(model.weight.weight.numel()),
        "checkpoint": str(checkpoint_path),
        "split": {
            "fit_rows": len(fit_rows),
            "calibration_rows": len(calibration_rows),
            "external_rows": len(external_rows),
            "fit_scenes": len(split_scenes[0]),
            "calibration_scenes": len(split_scenes[1]),
            "external_scenes": len(split_scenes[2]),
            "pairwise_scene_overlap_count": 0,
        },
        "checkpoint_selection": (
            "calibration_joint_accuracy_then_ground_accuracy_then_cross_entropy"
        ),
        "external_controls_used_for_training_or_selection": False,
        "conditions": conditions,
        "paired_effects": effects,
        "predeclared_gate": gate,
        "required_control_loss_margin": required_margin,
        "hyperparameters": {
            "seed": args.seed,
            "epochs": args.epochs,
            "selection_interval": args.selection_interval,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "history": history,
    }
    report_path = args.output_dir / "residual_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
