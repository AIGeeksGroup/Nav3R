#!/usr/bin/env python3
"""Three-way confidence arbitration between frozen MTU3D and PTv3 scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_frozen_ptv3_candidate_information_v32 import (  # noqa: E402
    CONTROL_SEED,
    CategoryConditionedLinearPTV3Probe,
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
    _prediction_overlap,
    _probe_logits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--external-scene-count", type=int, default=20)
    parser.add_argument("--calibration-scene-count", type=int, default=20)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--probe-learning-rate", type=float, default=3.0e-3)
    parser.add_argument(
        "--class-consistent",
        action="store_true",
        help=(
            "v38: restrict the point candidate to the frozen MTU3D decision "
            "head's predicted object/frontier class"
        ),
    )
    parser.add_argument(
        "--couple-decision-to-selected-candidate",
        action="store_true",
        help=(
            "v40: on a point-gated switch, make the binary decision head "
            "consistent with the selected candidate's public object/frontier mask"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def train_fixed_probe(
    model: CategoryConditionedLinearPTV3Probe,
    packed: Mapping[str, Any],
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> list[dict[str, float | int]]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1.0e-3
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(packed["target"]), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            logits = model(
                packed["features"][index].to(device).float(),
                packed["category"][index].to(device),
                packed["valid"][index].to(device),
            )
            target = packed["target"][index].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            record = {
                "epoch": epoch,
                "fit_cross_entropy": total / len(order),
            }
            history.append(record)
            print(json.dumps(record), flush=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return history


def _top_margin(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    masked = logits.masked_fill(~valid.bool(), -torch.inf)
    top = masked.topk(min(2, masked.shape[-1]), dim=-1).values
    if top.shape[-1] == 1:
        return torch.full_like(top[:, 0], torch.inf)
    return top[:, 0] - top[:, 1]


def gated_residual(
    baseline: Mapping[str, Any],
    point_logits: torch.Tensor,
    threshold: float,
    *,
    class_consistent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = baseline["valid"].bool()
    baseline_margin = _top_margin(baseline["ground"], valid)
    point_masked = point_logits.masked_fill(~valid, -torch.inf)
    point_margin = _top_margin(point_masked, valid)
    switch = point_margin >= float(threshold) * baseline_margin
    # If both branches already choose the same candidate, no policy switch is
    # needed and the exact MTU3D logits are retained.
    switch = switch & point_masked.argmax(-1).ne(baseline["ground"].argmax(-1))
    if class_consistent:
        point_prediction = point_masked.argmax(dim=-1)
        point_prediction_is_object = baseline["candidate_is_object"].gather(
            1, point_prediction.unsqueeze(-1)
        ).squeeze(-1)
        predicted_class = baseline["decision"].argmax(dim=-1).bool()
        switch = switch & point_prediction_is_object.eq(predicted_class)
    switched_residual = torch.where(
        valid,
        point_masked - baseline["ground"],
        torch.zeros_like(point_masked),
    )
    residual = torch.where(
        switch.unsqueeze(-1), switched_residual, torch.zeros_like(switched_residual)
    )
    return residual, switch


def coupled_decision_logits(
    baseline: Mapping[str, Any],
    ground_residual: torch.Tensor,
    switch: torch.Tensor,
) -> torch.Tensor:
    """Keep original decision logits except for a gated candidate switch."""

    combined_ground = baseline["ground"] + ground_residual
    selected = combined_ground.argmax(dim=-1)
    selected_is_object = baseline["candidate_is_object"].gather(
        1, selected.unsqueeze(-1)
    ).squeeze(-1).long()
    decision = baseline["decision"].clone()
    current = decision.argmax(dim=-1)
    change = switch.bool() & current.ne(selected_is_object)
    if bool(change.any()):
        row = change.nonzero().flatten()
        desired = selected_is_object[row]
        # Minimal finite override: preserve both original logits and only move
        # the structurally required class just above the current maximum.
        decision[row, desired] = decision[row].amax(dim=-1) + 1.0e-4
    return decision


def _gate_metrics(
    baseline: Mapping[str, Any],
    point_logits: torch.Tensor,
    threshold: float,
    *,
    class_consistent: bool = False,
    couple_decision: bool = False,
) -> dict[str, float]:
    residual, switch = gated_residual(
        baseline,
        point_logits,
        threshold,
        class_consistent=class_consistent,
    )
    combined = baseline["ground"] + residual
    ground_correct = combined.argmax(-1).eq(baseline["target"])
    decision_logits = (
        coupled_decision_logits(baseline, residual, switch)
        if couple_decision
        else baseline["decision"]
    )
    decision_correct = decision_logits.argmax(-1).eq(
        baseline["decision_target"]
    )
    return {
        "threshold": float(threshold),
        "mean_loss": float(
            (
                F.cross_entropy(
                    combined, baseline["target"], reduction="none"
                )
                + F.cross_entropy(
                    decision_logits,
                    baseline["decision_target"],
                    reduction="none",
                )
            ).mean()
        ),
        "ground_accuracy": float(ground_correct.float().mean()),
        "joint_accuracy": float((ground_correct & decision_correct).float().mean()),
        "switch_rate": float(switch.float().mean()),
    }


def select_threshold(
    baseline: Mapping[str, Any],
    point_logits: torch.Tensor,
    *,
    class_consistent: bool = False,
    couple_decision: bool = False,
) -> dict[str, Any]:
    grid = [0.0, *np.logspace(-3.0, 3.0, 601).tolist(), float("inf")]
    metrics = [
        _gate_metrics(
            baseline,
            point_logits,
            value,
            class_consistent=class_consistent,
            couple_decision=couple_decision,
        )
        for value in grid
    ]

    def key(value: Mapping[str, float]) -> tuple[float, ...]:
        return (
            value["joint_accuracy"],
            value["ground_accuracy"],
            -value["switch_rate"],
            -value["mean_loss"],
        )

    best = max(metrics, key=key)
    baseline_metrics = metrics[-1]
    return {
        "threshold": best["threshold"],
        "calibration_metrics": best,
        "calibration_baseline_metrics": baseline_metrics,
        "grid_rule": (
            "switch_when_point_top1_top2_margin_ge_threshold_times_"
            "mtu3d_top1_top2_margin"
        ),
        "grid_positive_log10_bounds": [-3.0, 3.0],
        "grid_positive_count": 601,
        "controls_used": False,
        "external_scenes_used": False,
        "candidate_class_constraint": (
            "frozen_mtu3d_decision_prediction"
            if class_consistent
            else "none"
        ),
        "decision_candidate_coupling": bool(couple_decision),
    }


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
    if args.fold_count > 1:
        if args.fold_count < 3 or not 0 <= args.fold_index < args.fold_count:
            raise ValueError("OOF mode requires at least three folds and a valid index")
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_scene.setdefault(str(row["scene_id"]), []).append(row)
        shuffled_scenes = sorted(by_scene)
        random.Random(CONTROL_SEED).shuffle(shuffled_scenes)
        scene_folds = [
            list(values)
            for values in np.array_split(
                np.asarray(shuffled_scenes, dtype=object), args.fold_count
            )
        ]
        external_scene_set = set(scene_folds[args.fold_index])
        calibration_scene_set = set(
            scene_folds[(args.fold_index + 1) % args.fold_count]
        )
        fit_scene_set = set(shuffled_scenes) - external_scene_set - calibration_scene_set

        def rows_for(scene_set: set[str]) -> list[dict[str, Any]]:
            return [
                row
                for scene in sorted(scene_set)
                for row in by_scene[str(scene)]
            ]

        fit_rows = rows_for(fit_scene_set)
        calibration_rows = rows_for(calibration_scene_set)
        external_rows = rows_for(external_scene_set)
    else:
        if args.fold_index != 0:
            raise ValueError("fold-index must be zero when fold-count is one")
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
        raise RuntimeError("v37 three-way scene split overlaps")
    categories = sorted({str(row["object_category"]) for row in rows})
    category_to_index = {name: index for index, name in enumerate(categories)}

    print(json.dumps({"status": "pack_fit", "rows": len(fit_rows)}), flush=True)
    fit = pack_rows(fit_rows, category_to_index)
    model = CategoryConditionedLinearPTV3Probe(
        len(categories), fit["features"].shape[-1]
    ).to(device)
    history = train_fixed_probe(
        model,
        fit,
        device,
        epochs=args.probe_epochs,
        batch_size=args.batch_size,
        learning_rate=args.probe_learning_rate,
        seed=args.seed,
    )
    del fit

    print(json.dumps({"status": "pack_calibration"}), flush=True)
    calibration = pack_rows(calibration_rows, category_to_index)
    calibration_baseline = _baseline_pack(
        calibration_rows, calibration["features"].shape[1]
    )
    calibration_point = _probe_logits(model, calibration, device)
    gate = select_threshold(
        calibration_baseline,
        calibration_point,
        class_consistent=args.class_consistent,
        couple_decision=args.couple_decision_to_selected_candidate,
    )
    del calibration, calibration_baseline, calibration_point

    print(json.dumps({"status": "pack_external"}), flush=True)
    external = pack_rows(external_rows, category_to_index)
    external_baseline = _baseline_pack(external_rows, external["features"].shape[1])
    external_point = _probe_logits(model, external, device)
    overlap = _prediction_overlap(external_baseline, external_point)
    residual, switch = gated_residual(
        external_baseline,
        external_point,
        gate["threshold"],
        class_consistent=args.class_consistent,
    )
    correct_decision_logits = (
        coupled_decision_logits(external_baseline, residual, switch)
        if args.couple_decision_to_selected_candidate
        else None
    )
    baseline = _evaluate(external_baseline, None, 0.0, condition="baseline")
    correct = _evaluate(
        external_baseline,
        residual,
        1.0,
        condition="correct",
        decision_logits=correct_decision_logits,
    )
    conditions = {"baseline": baseline, "correct": correct}
    effects = {"correct_vs_baseline": _paired(correct, baseline, CONTROL_SEED)}
    switch_rates = {"correct": float(switch.float().mean())}
    control_names = ["candidate_binding_shuffle"] + [
        f"wrong_scene_{replica}" for replica in range(1, 4)
    ]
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
        point = _probe_logits(model, packed, device)
        control_residual, control_switch = gated_residual(
            external_baseline,
            point,
            gate["threshold"],
            class_consistent=args.class_consistent,
        )
        control_decision_logits = (
            coupled_decision_logits(
                external_baseline, control_residual, control_switch
            )
            if args.couple_decision_to_selected_candidate
            else None
        )
        condition = _evaluate(
            external_baseline,
            control_residual,
            1.0,
            condition=name,
            decision_logits=control_decision_logits,
        )
        conditions[name] = condition
        effects[f"correct_vs_{name}"] = _paired(
            correct, condition, CONTROL_SEED + offset
        )
        switch_rates[name] = float(control_switch.float().mean())

    baseline_gain = baseline["mean_loss"] - correct["mean_loss"]
    required_margin = max(
        MIN_ABSOLUTE_LOSS_MARGIN, MIN_CONTROL_FRACTION * max(baseline_gain, 0.0)
    )
    strict = {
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
    strict["passed"] = all(strict.values())
    external_records_path = args.output_dir / "external_records.jsonl"
    condition_names = tuple(conditions)
    record_count = len(conditions["baseline"]["records"])
    with external_records_path.open("w", encoding="utf-8") as stream:
        for index in range(record_count):
            reference = conditions["baseline"]["records"][index]
            item = {
                "identity": reference["identity"],
                "scene": reference["scene"],
                "conditions": {},
            }
            for name in condition_names:
                record = conditions[name]["records"][index]
                if (
                    record["identity"] != item["identity"]
                    or record["scene"] != item["scene"]
                ):
                    raise RuntimeError("external condition record order drift")
                item["conditions"][name] = {
                    "loss": record["loss"],
                    "ground_prediction": record["ground_prediction"],
                    "ground_correct": record["ground_correct"],
                    "joint_correct": record["joint_correct"],
                }
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    for condition in conditions.values():
        condition.pop("records")
    checkpoint = {
        "schema": (
            "nav3r-decision-coupled-confidence-arbitrated-ptv3-mtu3d/v40"
            if args.couple_decision_to_selected_candidate
            else "nav3r-class-consistent-confidence-arbitrated-ptv3-mtu3d/v38"
            if args.class_consistent
            else "nav3r-confidence-arbitrated-ptv3-mtu3d/v37"
        ),
        "probe_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "categories": categories,
        "feature_dim": int(model.weight.embedding_dim),
        "threshold": gate["threshold"],
    }
    checkpoint_path = args.output_dir / "arbiter.pt"
    torch.save(checkpoint, checkpoint_path)
    report = {
        "schema": (
            "nav3r-threeway-decision-coupled-confidence-arbitration-diagnostic/v40"
            if args.couple_decision_to_selected_candidate
            else "nav3r-threeway-class-consistent-confidence-arbitration-diagnostic/v38"
            if args.class_consistent
            else "nav3r-threeway-confidence-arbitration-diagnostic/v37"
        ),
        "status": "complete",
        "diagnostic_not_navigation_metric": True,
        "official_hm3d_train_only": True,
        "final_validation_touched": False,
        "three_way_scene_disjoint": True,
        "oof_protocol": (
            {
                "fold_count": args.fold_count,
                "fold_index": args.fold_index,
                "external_fold": args.fold_index,
                "calibration_fold": (args.fold_index + 1) % args.fold_count,
                "fit_folds": [
                    value
                    for value in range(args.fold_count)
                    if value
                    not in {
                        args.fold_index,
                        (args.fold_index + 1) % args.fold_count,
                    }
                ],
                "scene_partition_seed": CONTROL_SEED,
            }
            if args.fold_count > 1
            else None
        ),
        "external_split_role": (
            "fixed_five_fold_out_of_fold_train_robustness"
            if args.fold_count > 1
            else "adaptive_train_development_after_v37_not_confirmatory"
            if (
                args.class_consistent
                or args.couple_decision_to_selected_candidate
            )
            else "first_use_external_train_development"
        ),
        "architecture_change_informed_by_v37_same_external_split": bool(
            args.class_consistent
            or args.couple_decision_to_selected_candidate
        ),
        "mtu3d_parameters_changed": False,
        "ptv3_parameters_changed": False,
        "probe_training_uses_calibration_or_external": False,
        "gate_calibration_uses_external_or_controls": False,
        "class_consistency_uses_teacher_or_goal_coordinates": False,
        "class_consistency_source": (
            "frozen_mtu3d_decision_prediction"
            if args.class_consistent
            else None
        ),
        "decision_candidate_coupling_uses_teacher_or_goal_coordinates": False,
        "decision_candidate_coupling_source": (
            "selected_candidate_real_obj_pad_mask"
            if args.couple_decision_to_selected_candidate
            else None
        ),
        "fixed_probe_epochs_predeclared_from_prior_diagnostic": args.probe_epochs,
        "checkpoint": str(checkpoint_path),
        "external_records": str(external_records_path),
        "split": {
            "fit_rows": len(fit_rows),
            "calibration_rows": len(calibration_rows),
            "external_rows": len(external_rows),
            "fit_scenes": len(split_scenes[0]),
            "calibration_scenes": len(split_scenes[1]),
            "external_scenes": len(split_scenes[2]),
            "pairwise_scene_overlap_count": 0,
        },
        "gate": gate,
        "external_point_mtu3d_overlap": overlap,
        "external_switch_rates": switch_rates,
        "conditions": conditions,
        "paired_effects": effects,
        "predeclared_gate": strict,
        "required_control_loss_margin": required_margin,
        "probe_history": history,
    }
    report_path = args.output_dir / "arbitration_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
