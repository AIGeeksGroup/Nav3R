#!/usr/bin/env python3
"""Test whether a frozen PTv3 ranker complements frozen MTU3D logits.

This is an architecture-selection diagnostic on official HM3D train scenes,
not a navigation result.  It calibrates one non-negative scalar using only the
training-scene correct point clouds, then evaluates once on scene-disjoint
train-selection scenes with fixed candidate-binding and three wrong-scene
controls.  No MTU3D, PTv3, or probe parameter is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_frozen_ptv3_candidate_information_v32 import (
    BOOTSTRAP_SAMPLES,
    CONTROL_SEED,
    CategoryConditionedLinearPTV3Probe,
    pack_rows,
)


MIN_GROUND_GAIN_BASELINE = 0.02
MIN_JOINT_GAIN_BASELINE = 0.005
MIN_GROUND_GAIN_CONTROL = 0.01
MIN_JOINT_GAIN_CONTROL = 0.005
MIN_PREDICTION_CHANGE = 0.03
MIN_ABSOLUTE_LOSS_MARGIN = 0.01
MIN_CONTROL_FRACTION = 0.20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--probe-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-scene-count", type=int, default=20)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def _baseline_pack(
    rows: list[dict[str, Any]], maximum_queries: int
) -> dict[str, Any]:
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import load_payload

    ground = torch.full((len(rows), maximum_queries), -torch.inf)
    decision = torch.empty((len(rows), 2), dtype=torch.float32)
    target = torch.empty(len(rows), dtype=torch.long)
    decision_target = torch.empty(len(rows), dtype=torch.long)
    valid = torch.zeros((len(rows), maximum_queries), dtype=torch.bool)
    candidate_is_object = torch.zeros(
        (len(rows), maximum_queries), dtype=torch.bool
    )
    scenes: list[str] = []
    identities: list[str] = []
    for index, row in enumerate(rows):
        payload = load_payload(row)
        mask = payload["batch"]["query_pad_masks"][0].bool()
        count = len(mask)
        if count > maximum_queries:
            raise RuntimeError("cached MTU3D candidates exceed packed PTv3 candidates")
        cached_ground = payload["baseline_ground_logits"][0].float()
        if cached_ground.shape != mask.shape:
            raise RuntimeError("cached MTU3D ground logits and query mask disagree")
        ground[index, :count] = cached_ground.masked_fill(~mask, -torch.inf)
        valid[index, :count] = mask
        real = payload["batch"]["real_obj_pad_masks"][0].bool()
        if real.shape != mask.shape:
            raise RuntimeError("cached MTU3D object/frontier mask disagrees with queries")
        candidate_is_object[index, :count] = real
        cached_decision = payload["baseline_decision_logits"][0].float()
        if cached_decision.shape != (2,):
            raise RuntimeError("cached MTU3D decision logits are not binary")
        decision[index] = cached_decision
        target[index] = int(row["target_candidate_index"])
        decision_target[index] = int(row["decision_label"])
        scenes.append(str(row["scene_id"]))
        identities.append(
            f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
        )
    return {
        "ground": ground,
        "decision": decision,
        "target": target,
        "decision_target": decision_target,
        "valid": valid,
        "candidate_is_object": candidate_is_object,
        "scene": scenes,
        "identity": identities,
    }


@torch.no_grad()
def _probe_logits(
    model: CategoryConditionedLinearPTV3Probe,
    packed: Mapping[str, Any],
    device: torch.device,
    *,
    batch_size: int = 64,
) -> torch.Tensor:
    values = []
    for start in range(0, len(packed["target"]), batch_size):
        end = min(start + batch_size, len(packed["target"]))
        values.append(
            model(
                packed["features"][start:end].to(device).float(),
                packed["category"][start:end].to(device),
                packed["valid"][start:end].to(device),
            ).cpu()
        )
    logits = torch.cat(values, dim=0)
    valid = packed["valid"].bool()
    finite = torch.where(valid, logits, torch.zeros_like(logits))
    center = finite.sum(dim=-1, keepdim=True) / valid.sum(
        dim=-1, keepdim=True
    ).clamp_min(1)
    # Baseline MTU3D logits already carry the invalid-candidate mask.  Keep the
    # additive point residual exactly zero there so alpha=0 is finite/exact.
    return torch.where(valid, finite - center, torch.zeros_like(finite))


def _cross_entropy(
    baseline: Mapping[str, Any], point_logits: torch.Tensor, alpha: float
) -> float:
    combined = baseline["ground"] + float(alpha) * point_logits
    return float(F.cross_entropy(combined, baseline["target"]).item())


def _select_global_alpha(
    baseline: Mapping[str, Any], point_logits: torch.Tensor
) -> dict[str, Any]:
    # Fixed before evaluation: zero plus a dense positive log grid.  The
    # scalar is fit only on correct training-scene evidence.
    grid = np.concatenate(([0.0], np.logspace(-3.0, 3.0, 601)))
    losses = np.asarray(
        [_cross_entropy(baseline, point_logits, float(alpha)) for alpha in grid]
    )
    best = int(np.argmin(losses))
    return {
        "alpha": float(grid[best]),
        "training_ground_cross_entropy": float(losses[best]),
        "baseline_training_ground_cross_entropy": float(losses[0]),
        "grid_min": 0.0,
        "grid_positive_log10_bounds": [-3.0, 3.0],
        "grid_positive_count": 601,
        "selected_using_controls": False,
        "selected_using_selection_scenes": False,
    }


def _evaluate(
    baseline: Mapping[str, Any],
    point_logits: torch.Tensor | None,
    alpha: float,
    *,
    condition: str,
    decision_logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    ground = baseline["ground"]
    if point_logits is not None:
        ground = ground + float(alpha) * point_logits
    ground_loss = F.cross_entropy(ground, baseline["target"], reduction="none")
    evaluated_decision = (
        baseline["decision"] if decision_logits is None else decision_logits
    )
    decision_loss = F.cross_entropy(
        evaluated_decision, baseline["decision_target"], reduction="none"
    )
    ground_prediction = ground.argmax(dim=-1)
    decision_prediction = evaluated_decision.argmax(dim=-1)
    ground_correct = ground_prediction.eq(baseline["target"])
    decision_correct = decision_prediction.eq(baseline["decision_target"])
    return {
        "condition": condition,
        "count": len(ground),
        "scene_count": len(set(baseline["scene"])),
        "mean_loss": float((ground_loss + decision_loss).mean()),
        "ground_cross_entropy": float(ground_loss.mean()),
        "ground_accuracy": float(ground_correct.float().mean()),
        "decision_accuracy": float(decision_correct.float().mean()),
        "joint_accuracy": float((ground_correct & decision_correct).float().mean()),
        "records": [
            {
                "identity": identity,
                "scene": scene,
                "loss": float(loss),
                "ground_prediction": int(prediction),
                "ground_correct": int(correct),
                "joint_correct": int(correct and decision_ok),
            }
            for identity, scene, loss, prediction, correct, decision_ok in zip(
                baseline["identity"],
                baseline["scene"],
                (ground_loss + decision_loss).tolist(),
                ground_prediction.tolist(),
                ground_correct.tolist(),
                decision_correct.tolist(),
            )
        ],
    }


def _prediction_overlap(
    baseline: Mapping[str, Any], point_logits: torch.Tensor
) -> dict[str, Any]:
    baseline_prediction = baseline["ground"].argmax(dim=-1)
    point_prediction = point_logits.masked_fill(
        ~baseline["valid"].bool(), -torch.inf
    ).argmax(dim=-1)
    target = baseline["target"]
    baseline_correct = baseline_prediction.eq(target)
    point_correct = point_prediction.eq(target)
    both = baseline_correct & point_correct
    baseline_only = baseline_correct & ~point_correct
    point_only = ~baseline_correct & point_correct
    neither = ~baseline_correct & ~point_correct
    count = len(target)

    def rate(mask: torch.Tensor) -> float:
        return float(mask.float().mean())

    topk = {}
    for k in (1, 3, 5):
        effective = min(k, point_logits.shape[-1])
        baseline_hit = baseline["ground"].topk(effective, dim=-1).indices.eq(
            target.unsqueeze(-1)
        ).any(dim=-1)
        point_hit = point_logits.masked_fill(
            ~baseline["valid"].bool(), -torch.inf
        ).topk(effective, dim=-1).indices.eq(target.unsqueeze(-1)).any(dim=-1)
        topk[str(k)] = {
            "baseline_recall": rate(baseline_hit),
            "point_recall": rate(point_hit),
            "oracle_union_recall": rate(baseline_hit | point_hit),
            "point_only_recall": rate(~baseline_hit & point_hit),
        }
    return {
        "count": count,
        "baseline_correct_rate": rate(baseline_correct),
        "point_correct_rate": rate(point_correct),
        "both_correct_rate": rate(both),
        "baseline_only_correct_rate": rate(baseline_only),
        "point_only_correct_rate": rate(point_only),
        "neither_correct_rate": rate(neither),
        "oracle_union_top1_rate": rate(baseline_correct | point_correct),
        "prediction_agreement_rate": rate(
            baseline_prediction.eq(point_prediction)
        ),
        "point_has_nonzero_top1_complementarity": bool(point_only.any()),
        "topk": topk,
    }


def _paired(correct: Mapping[str, Any], control: Mapping[str, Any], seed: int) -> dict[str, Any]:
    scene_loss: dict[str, list[float]] = {}
    ground_gain = []
    joint_gain = []
    changed = []
    for good, bad in zip(correct["records"], control["records"]):
        if good["identity"] != bad["identity"]:
            raise RuntimeError("paired complementarity identities disagree")
        scene_loss.setdefault(str(good["scene"]), []).append(
            float(bad["loss"]) - float(good["loss"])
        )
        ground_gain.append(int(good["ground_correct"]) - int(bad["ground_correct"]))
        joint_gain.append(int(good["joint_correct"]) - int(bad["joint_correct"]))
        changed.append(int(good["ground_prediction"] != bad["ground_prediction"]))
    scene_means = np.asarray(
        [np.mean(scene_loss[scene]) for scene in sorted(scene_loss)], dtype=np.float64
    )
    rng = np.random.default_rng(int(seed))
    samples = scene_means[
        rng.integers(0, len(scene_means), size=(BOOTSTRAP_SAMPLES, len(scene_means)))
    ].mean(axis=1)
    return {
        "loss_margin_positive_means_correct_better": float(scene_means.mean()),
        "loss_margin_scene_bootstrap_ci95": {
            "low": float(np.quantile(samples, 0.025)),
            "high": float(np.quantile(samples, 0.975)),
            "samples": BOOTSTRAP_SAMPLES,
        },
        "ground_accuracy_gain": float(np.mean(ground_gain)),
        "joint_accuracy_gain": float(np.mean(joint_gain)),
        "ground_prediction_change_rate": float(np.mean(changed)),
    }


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.probe_checkpoint = args.probe_checkpoint.resolve()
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

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    rows = cap_rows_per_scene(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    training_rows, selection_rows = choose_scene_split(
        rows, args.selection_scene_count
    )
    if {row["scene_id"] for row in training_rows} & {
        row["scene_id"] for row in selection_rows
    }:
        raise RuntimeError("scene leakage in complementarity diagnostic")
    probe_payload = torch.load(
        args.probe_checkpoint, map_location="cpu", weights_only=False
    )
    if probe_payload.get("schema") != (
        "nav3r-frozen-ptv3-candidate-linear-information-probe/v32"
    ):
        raise ValueError("unexpected frozen information-probe schema")
    categories = [str(value) for value in probe_payload["categories"]]
    category_to_index = {name: index for index, name in enumerate(categories)}
    if {str(row["object_category"]) for row in rows} - set(categories):
        raise RuntimeError("frozen probe does not cover all ObjectNav categories")
    model = CategoryConditionedLinearPTV3Probe(
        len(categories), int(probe_payload["feature_dim"])
    ).to(device)
    model.load_state_dict(probe_payload["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    print(json.dumps({"status": "pack_training_correct"}), flush=True)
    training = pack_rows(training_rows, category_to_index)
    training_baseline = _baseline_pack(training_rows, training["features"].shape[1])
    training_point = _probe_logits(model, training, device)
    calibration = _select_global_alpha(training_baseline, training_point)
    del training, training_baseline, training_point

    print(json.dumps({"status": "pack_selection_correct"}), flush=True)
    selection = pack_rows(selection_rows, category_to_index)
    selection_baseline = _baseline_pack(selection_rows, selection["features"].shape[1])
    baseline = _evaluate(
        selection_baseline, None, 0.0, condition="frozen_mtu3d_baseline"
    )
    selection_point_logits = _probe_logits(model, selection, device)
    overlap = _prediction_overlap(selection_baseline, selection_point_logits)
    correct = _evaluate(
        selection_baseline,
        selection_point_logits,
        calibration["alpha"],
        condition="correct_point_cloud",
    )
    conditions = {"baseline": baseline, "correct": correct}
    effects = {
        "correct_vs_baseline": _paired(correct, baseline, CONTROL_SEED)
    }
    for replica in range(1, 4):
        name = f"wrong_scene_{replica}"
        print(json.dumps({"status": "pack_control", "control": name}), flush=True)
        packed = pack_rows(
            selection_rows,
            category_to_index,
            control=name,
            wrong_mapping=build_wrong_mapping(selection_rows, replica),
        )
        condition = _evaluate(
            selection_baseline,
            _probe_logits(model, packed, device),
            calibration["alpha"],
            condition=name,
        )
        conditions[name] = condition
        effects[f"correct_vs_{name}"] = _paired(
            correct, condition, CONTROL_SEED + replica
        )
    print(json.dumps({"status": "pack_control", "control": "candidate_binding_shuffle"}), flush=True)
    binding = pack_rows(
        selection_rows, category_to_index, control="candidate_binding_shuffle"
    )
    binding_condition = _evaluate(
        selection_baseline,
        _probe_logits(model, binding, device),
        calibration["alpha"],
        condition="candidate_binding_shuffle",
    )
    conditions["candidate_binding_shuffle"] = binding_condition
    effects["correct_vs_candidate_binding_shuffle"] = _paired(
        correct, binding_condition, CONTROL_SEED + 4
    )

    control_names = (
        "candidate_binding_shuffle",
        "wrong_scene_1",
        "wrong_scene_2",
        "wrong_scene_3",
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
    report = {
        "schema": "nav3r-frozen-ptv3-mtu3d-complementarity-diagnostic/v35",
        "status": "complete",
        "diagnostic_not_navigation_metric": True,
        "official_hm3d_train_only": True,
        "final_validation_touched": False,
        "architecture": (
            "frozen_mtu3d_ground_logits_plus_one_nonnegative_scalar_times_"
            "frozen_category_ptv3_candidate_score"
        ),
        "mtu3d_parameters_changed": False,
        "ptv3_or_probe_parameters_changed": False,
        "goal_coordinates_used": False,
        "official_object_category_used": True,
        "alpha_calibration": calibration,
        "probe_checkpoint": {
            "path": str(args.probe_checkpoint),
            "sha256": sha256_file(args.probe_checkpoint),
            "schema": probe_payload["schema"],
            "categories": categories,
        },
        "split": {
            "training_rows": len(training_rows),
            "selection_rows": len(selection_rows),
            "training_scene_count": len({row["scene_id"] for row in training_rows}),
            "selection_scene_count": len({row["scene_id"] for row in selection_rows}),
            "scene_overlap_count": 0,
        },
        "conditions": conditions,
        "paired_effects": effects,
        "frozen_prediction_overlap": overlap,
        "predeclared_gate": gate,
        "required_control_loss_margin": required_margin,
        "limitations": [
            "development diagnostic on train scenes, not final ObjectNav or VLN-CE",
            "candidate binding supplies geometry; pooled score is not separately sensitive to post-binding coordinate shuffle",
            "only a passed result justifies implementing this late-fusion policy",
        ],
    }
    output = args.output_dir / "complementarity_report.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
