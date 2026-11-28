#!/usr/bin/env python3
"""Audit whether frozen v140 scores can conservatively complement MTU3D.

This is an evaluation-only diagnostic over official HM3D train labels and the
scene-disjoint held-out-train split already used by v140/v159.  It never
optimizes or writes a checkpoint.  The script pairs cached frozen-MTU3D
predictions with freshly recomputed frozen-v140 correct/coordinate/PTv3-zero
outputs at the decision identity grain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

import numpy as np
import torch


CONTROL_SEED = 2026081902
BOOTSTRAP_SAMPLES = 5000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--ranker-checkpoint", type=Path, required=True)
    parser.add_argument("--ranker-report", type=Path, required=True)
    parser.add_argument("--mtu3d-causal-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(row: Mapping[str, Any]) -> str:
    return f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"


def top2_margin(logits: torch.Tensor, mask: torch.Tensor) -> float:
    values = logits[mask.bool()].detach().float().cpu()
    if values.numel() < 2:
        return float("inf")
    top = torch.topk(values, k=2).values
    return float((top[0] - top[1]).item())


def masked_prediction(logits: torch.Tensor, mask: torch.Tensor) -> int:
    if not bool(mask.bool().any()):
        return int(logits.argmax(-1).item())
    return int(logits.masked_fill(~mask.bool(), -torch.inf).argmax(-1).item())


def scene_bootstrap(values: list[dict[str, Any]], key: str) -> dict[str, Any]:
    by_scene: dict[str, list[float]] = {}
    for row in values:
        by_scene.setdefault(str(row["scene"]), []).append(float(row[key]))
    scenes = sorted(by_scene)
    scene_values = np.asarray(
        [np.mean(by_scene[scene]) for scene in scenes], dtype=np.float64
    )
    rng = np.random.default_rng(CONTROL_SEED)
    indices = rng.integers(
        0, len(scenes), size=(BOOTSTRAP_SAMPLES, len(scenes))
    )
    draws = scene_values[indices].mean(axis=1)
    return {
        "estimate_scene_mean": float(scene_values.mean()),
        "ci95": {
            "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)),
            "samples": BOOTSTRAP_SAMPLES,
            "unit": "scene_mean",
        },
        "scene_count": len(scenes),
    }


def summarize_binary(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def quantiles(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    return {
        f"p{int(q * 100):02d}": float(np.quantile(array, q))
        for q in (0.10, 0.25, 0.50, 0.75, 0.90)
    }


def conservative_cv_gate(
    rows: list[dict[str, Any]], *, folds: int
) -> dict[str, Any]:
    """Cross-fit a tiny deployable rule; labels are used only in train folds.

    The rule overrides baseline with v140 when v140 global confidence is high,
    baseline global confidence is low, point coverage is adequate, and the two
    global predictions disagree.  Threshold candidates are fixed quantiles of
    each training fold, not handcrafted episode identities.
    """

    scenes = sorted({str(row["scene"]) for row in rows})
    if folds < 2 or folds > len(scenes):
        raise ValueError("cv folds must be between two and the scene count")
    fold_for_scene = {
        scene: int(
            hashlib.sha256(f"v161|{scene}".encode()).hexdigest(), 16
        )
        % folds
        for scene in scenes
    }
    predicted: dict[str, dict[str, Any]] = {}
    fold_reports = []
    for fold in range(folds):
        train = [row for row in rows if fold_for_scene[str(row["scene"])] != fold]
        test = [row for row in rows if fold_for_scene[str(row["scene"])] == fold]
        if not train or not test:
            raise RuntimeError("empty scene cross-validation fold")
        v140_grid = sorted(
            set(
                float(np.quantile([row["v140_global_margin"] for row in train], q))
                for q in (0.25, 0.50, 0.65, 0.75, 0.85, 0.90)
            )
        )
        baseline_grid = sorted(
            set(
                float(np.quantile([row["baseline_global_margin"] for row in train], q))
                for q in (0.10, 0.25, 0.40, 0.50, 0.65, 0.75)
            )
        )
        coverage_grid = sorted(
            set(
                float(np.quantile([row["point_coverage"] for row in train], q))
                for q in (0.10, 0.25, 0.50)
            )
        )
        candidates = []
        for v140_min in v140_grid:
            for baseline_max in baseline_grid:
                for coverage_min in coverage_grid:
                    active = [
                        row
                        for row in train
                        if row["v140_global_margin"] >= v140_min
                        and row["baseline_global_margin"] <= baseline_max
                        and row["point_coverage"] >= coverage_min
                        and row["v140_global_prediction"]
                        != row["baseline_global_prediction"]
                    ]
                    rescue = sum(
                        (not row["baseline_ground_correct"])
                        and row["v140_ground_correct"]
                        for row in active
                    )
                    harm = sum(
                        row["baseline_ground_correct"]
                        and (not row["v140_ground_correct"])
                        for row in active
                    )
                    net = rescue - harm
                    # Conservative: require non-negative calibration-fold net
                    # and avoid rules covering only a handful of decisions.
                    qualified = net >= 0 and len(active) >= max(20, len(train) // 100)
                    candidates.append(
                        (
                            int(qualified),
                            net,
                            -harm,
                            rescue,
                            -len(active),
                            v140_min,
                            baseline_max,
                            coverage_min,
                        )
                    )
        best = max(candidates)
        qualified, _, _, _, _, v140_min, baseline_max, coverage_min = best
        # If no candidate is qualified, the safe action is exact abstention.
        for row in test:
            active = bool(
                qualified
                and row["v140_global_margin"] >= v140_min
                and row["baseline_global_margin"] <= baseline_max
                and row["point_coverage"] >= coverage_min
                and row["v140_global_prediction"]
                != row["baseline_global_prediction"]
            )
            predicted[row["identity"]] = {
                "active": active,
                "ground_correct": int(
                    row["v140_ground_correct"]
                    if active
                    else row["baseline_ground_correct"]
                ),
                "joint_correct": int(
                    row["v140_joint_correct"]
                    if active
                    else row["baseline_joint_correct"]
                ),
            }
        fold_reports.append(
            {
                "fold": fold,
                "train_scene_count": len(
                    {str(row["scene"]) for row in train}
                ),
                "test_scene_count": len({str(row["scene"]) for row in test}),
                "qualified": bool(qualified),
                "v140_global_margin_min": v140_min,
                "baseline_global_margin_max": baseline_max,
                "point_coverage_min": coverage_min,
            }
        )
    if set(predicted) != {row["identity"] for row in rows}:
        raise RuntimeError("cross-fitted gate did not cover every identity")
    baseline_ground = summarize_binary(rows, "baseline_ground_correct")
    baseline_joint = summarize_binary(rows, "baseline_joint_correct")
    gated_ground = float(np.mean([value["ground_correct"] for value in predicted.values()]))
    gated_joint = float(np.mean([value["joint_correct"] for value in predicted.values()]))
    active_count = sum(value["active"] for value in predicted.values())
    active_rows = [
        row for row in rows if predicted[row["identity"]]["active"]
    ]
    return {
        "schema": "nav3r-v161-deployable-threshold-feasibility-crossfit/v1",
        "features": [
            "v140_global_margin",
            "baseline_global_margin",
            "point_coverage",
            "v140_global_prediction_disagrees_with_baseline",
        ],
        "teacher_label_used_as_gate_feature": False,
        "fold_assignment": "sha256(v161|scene) modulo folds",
        "folds": fold_reports,
        "coverage": active_count / len(rows),
        "active_count": active_count,
        "baseline_ground_accuracy": baseline_ground,
        "cross_fitted_ground_accuracy": gated_ground,
        "cross_fitted_ground_gain": gated_ground - baseline_ground,
        "baseline_joint_accuracy": baseline_joint,
        "cross_fitted_joint_accuracy": gated_joint,
        "cross_fitted_joint_gain": gated_joint - baseline_joint,
        "active_rescue_count": sum(
            (not row["baseline_ground_correct"])
            and row["v140_ground_correct"]
            for row in active_rows
        ),
        "active_harm_count": sum(
            row["baseline_ground_correct"]
            and (not row["v140_ground_correct"])
            for row in active_rows
        ),
    }


def main() -> None:
    args = parse_args()
    for name in (
        "project_root",
        "label",
        "ranker_checkpoint",
        "ranker_report",
        "mtu3d_causal_records",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    sys.path.insert(0, str(args.project_root))

    from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
        CandidateLocalPTV3GeometricShellRankerV140,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        choose_scene_split,
        load_payload,
        nested_to,
        read_labels,
        shuffle_coordinates,
        zero_ptv3_backbone,
    )
    from scripts.train_ptv3_candidate_token_ranker_v43 import (
        cap_rows_per_scene_episode_balanced,
        positive_mask_tensor,
        state_dict_sha256,
    )

    report = json.loads(args.ranker_report.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        args.ranker_checkpoint, map_location="cpu", weights_only=False
    )
    if checkpoint.get("ranker_variant") != "v140_geometric_shell_hierarchical":
        raise RuntimeError("checkpoint is not v140")
    audit = checkpoint.get("model_audit") or {}
    model = CandidateLocalPTV3GeometricShellRankerV140(
        categories=checkpoint["categories"],
        rank=int(checkpoint["rank"]),
        num_heads=int(checkpoint["heads"]),
        geometry_rank=int(audit.get("geometry_rank", 0)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    if state_dict_sha256(model.state_dict()) != report.get(
        "selected_ranker_state_sha256_after_training"
    ):
        raise RuntimeError("v140 checkpoint/report tensor hash mismatch")

    rows = cap_rows_per_scene_episode_balanced(
        read_labels([args.label]), args.maximum_decisions_per_scene
    )
    _, selection_rows = choose_scene_split(rows, args.selection_scene_count)
    baseline_records: dict[str, dict[str, Any]] = {}
    with args.mtu3d_causal_records.open(encoding="utf-8") as stream:
        for line in stream:
            value = json.loads(line)
            if value.get("condition") == "baseline":
                baseline_records[str(value["identity"])] = value
    expected_ids = {identity(row) for row in selection_rows}
    if set(baseline_records) != expected_ids:
        raise RuntimeError("v140 selection and v159 baseline identities differ")

    category_to_index = model.category_to_index
    records: list[dict[str, Any]] = []
    zero_logits_exact = 0
    zero_type_exact = 0
    with torch.no_grad():
        for row in selection_rows:
            row_id = identity(row)
            cached = baseline_records[row_id]
            payload = load_payload(row)
            local = nested_to(payload["local_memory"], device)
            candidate_is_object = payload["batch"].get("real_obj_pad_masks")
            if not torch.is_tensor(candidate_is_object):
                raise RuntimeError("candidate type topology missing")
            local["candidate_is_object"] = candidate_is_object.to(
                device=device, dtype=torch.bool
            )
            goal = torch.tensor(
                [category_to_index[str(row["object_category"])]],
                dtype=torch.long,
                device=device,
            )
            outputs = {
                "correct": model(local, goal, return_attention=True),
                "coordinate": model(
                    shuffle_coordinates(local), goal, return_attention=True
                ),
                "zero": model(
                    zero_ptv3_backbone(local), goal, return_attention=True
                ),
            }
            valid = local["query_valid"].bool()
            if valid.shape[0] != 1:
                raise RuntimeError("only batch size one is supported")
            positive = positive_mask_tensor(row, local).bool()
            teacher_class = (
                local["candidate_is_object"].bool()
                if int(row["decision_label"]) == 1
                else (~local["candidate_is_object"].bool() & valid)
            )
            baseline_logits = torch.full_like(
                outputs["correct"]["logits"], -torch.inf
            )
            valid_indices = valid[0].nonzero(as_tuple=False).flatten()
            values = torch.tensor(
                cached["valid_ground_logits"], dtype=torch.float32, device=device
            )
            if values.numel() != valid_indices.numel():
                raise RuntimeError("cached baseline candidate count drift")
            baseline_logits[0, valid_indices] = values
            baseline_decision_logits = torch.tensor(
                cached["decision_logits"], dtype=torch.float32, device=device
            ).reshape(1, -1)
            baseline_type = int(baseline_decision_logits.argmax(-1).item())
            baseline_predicted_class = (
                local["candidate_is_object"].bool()
                if baseline_type == 1
                else (~local["candidate_is_object"].bool() & valid)
            )
            correct_logits = outputs["correct"]["logits"]
            coordinate_logits = outputs["coordinate"]["logits"]
            v140_type = int(
                outputs["correct"]["candidate_type_logits"].argmax(-1).item()
            )
            v140_predicted_class = (
                local["candidate_is_object"].bool()
                if v140_type == 1
                else (~local["candidate_is_object"].bool() & valid)
            )
            baseline_teacher_prediction = masked_prediction(
                baseline_logits, teacher_class
            )
            v140_teacher_prediction = masked_prediction(
                correct_logits, teacher_class
            )
            coordinate_teacher_prediction = masked_prediction(
                coordinate_logits, teacher_class
            )
            baseline_global_prediction = masked_prediction(baseline_logits, valid)
            v140_global_prediction = masked_prediction(correct_logits, valid)
            point_mask = local["local_point_mask"].bool()
            point_confidence = local["local_confidence"].float().squeeze(-1)
            mean_confidence = float(
                point_confidence[point_mask].mean().item()
            ) if bool(point_mask.any()) else 0.0
            ground_correct = int(bool(positive[0, v140_teacher_prediction]))
            coordinate_ground_correct = int(
                bool(positive[0, coordinate_teacher_prediction])
            )
            type_correct = int(v140_type == int(row["decision_label"]))
            zero_logits = outputs["zero"]["logits"]
            zero_types = outputs["zero"]["candidate_type_logits"]
            zero_logits_exact += int(
                torch.equal(zero_logits[valid], torch.zeros_like(zero_logits[valid]))
            )
            zero_type_exact += int(
                torch.equal(zero_types, torch.zeros_like(zero_types))
            )
            geometry_delta = (
                outputs["correct"]["geometry_score_residual"]
                - outputs["coordinate"]["geometry_score_residual"]
            )[valid]
            records.append(
                {
                    "identity": row_id,
                    "scene": str(row["scene_id"]),
                    "decision_label": int(row["decision_label"]),
                    "candidate_count": int(valid.sum().item()),
                    "point_coverage": float(
                        local["local_has_evidence"][valid].float().mean().item()
                    ),
                    "mean_point_confidence": mean_confidence,
                    "mean_semantic_coverage": float(
                        local["local_semantic_coverage"][valid].float().mean().item()
                    ),
                    "baseline_ground_correct": int(cached["ground_correct"]),
                    "baseline_joint_correct": int(cached["joint_correct"]),
                    "baseline_decision_correct": int(cached["decision_correct"]),
                    "baseline_global_prediction": baseline_global_prediction,
                    "baseline_teacher_prediction": baseline_teacher_prediction,
                    "baseline_global_margin": top2_margin(baseline_logits, valid),
                    "baseline_predicted_class_margin": top2_margin(
                        baseline_logits, baseline_predicted_class
                    ),
                    "baseline_decision_margin": top2_margin(
                        baseline_decision_logits,
                        torch.ones_like(baseline_decision_logits, dtype=torch.bool),
                    ),
                    "v140_ground_correct": ground_correct,
                    "v140_type_correct": type_correct,
                    "v140_joint_correct": int(ground_correct and type_correct),
                    "v140_global_prediction": v140_global_prediction,
                    "v140_teacher_prediction": v140_teacher_prediction,
                    "v140_global_margin": top2_margin(correct_logits, valid),
                    "v140_predicted_class_margin": top2_margin(
                        correct_logits, v140_predicted_class
                    ),
                    "v140_type_margin": top2_margin(
                        outputs["correct"]["candidate_type_logits"],
                        torch.ones_like(
                            outputs["correct"]["candidate_type_logits"],
                            dtype=torch.bool,
                        ),
                    ),
                    "coordinate_ground_correct": coordinate_ground_correct,
                    "coordinate_prediction": coordinate_teacher_prediction,
                    "coordinate_prediction_changed": int(
                        coordinate_teacher_prediction != v140_teacher_prediction
                    ),
                    "correct_coordinate_logit_delta_max_abs": float(
                        (correct_logits - coordinate_logits)[valid]
                        .abs()
                        .max()
                        .item()
                    ),
                    "correct_coordinate_type_logit_delta_max_abs": float(
                        (
                            outputs["correct"]["candidate_type_logits"]
                            - outputs["coordinate"]["candidate_type_logits"]
                        )
                        .abs()
                        .max()
                        .item()
                    ),
                    "correct_coordinate_geometry_residual_delta_max_abs": float(
                        geometry_delta.abs().max().item()
                    ),
                }
            )

    baseline_ground = summarize_binary(records, "baseline_ground_correct")
    v140_ground = summarize_binary(records, "v140_ground_correct")
    coordinate_ground = summarize_binary(records, "coordinate_ground_correct")
    baseline_joint = summarize_binary(records, "baseline_joint_correct")
    v140_joint = summarize_binary(records, "v140_joint_correct")
    ground_rescue = sum(
        (not row["baseline_ground_correct"]) and row["v140_ground_correct"]
        for row in records
    )
    ground_harm = sum(
        row["baseline_ground_correct"] and (not row["v140_ground_correct"])
        for row in records
    )
    joint_rescue = sum(
        (not row["baseline_joint_correct"]) and row["v140_joint_correct"]
        for row in records
    )
    joint_harm = sum(
        row["baseline_joint_correct"] and (not row["v140_joint_correct"])
        for row in records
    )
    for row in records:
        row["oracle_union_ground_correct"] = int(
            row["baseline_ground_correct"] or row["v140_ground_correct"]
        )
        row["oracle_union_joint_correct"] = int(
            row["baseline_joint_correct"] or row["v140_joint_correct"]
        )
        row["v140_minus_baseline_ground"] = int(
            row["v140_ground_correct"] - row["baseline_ground_correct"]
        )
        row["v140_minus_coordinate_ground"] = int(
            row["v140_ground_correct"] - row["coordinate_ground_correct"]
        )

    result = {
        "schema": "nav3r-v140-mtu3d-complementarity-audit/v161",
        "status": "complete",
        "evaluation_only": True,
        "checkpoint_written_or_optimized": False,
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "grain": "paired_decision_identity",
        "record_count": len(records),
        "scene_count": len({row["scene"] for row in records}),
        "source_sha256": {
            "label": sha256_file(args.label),
            "ranker_checkpoint": sha256_file(args.ranker_checkpoint),
            "ranker_report": sha256_file(args.ranker_report),
            "mtu3d_causal_records": sha256_file(args.mtu3d_causal_records),
        },
        "metrics": {
            "baseline_ground_accuracy": baseline_ground,
            "v140_ground_accuracy": v140_ground,
            "v140_minus_baseline_ground": v140_ground - baseline_ground,
            "coordinate_ground_accuracy": coordinate_ground,
            "v140_minus_coordinate_ground": v140_ground - coordinate_ground,
            "baseline_joint_accuracy": baseline_joint,
            "v140_joint_accuracy": v140_joint,
            "v140_minus_baseline_joint": v140_joint - baseline_joint,
            "oracle_union_ground_accuracy": summarize_binary(
                records, "oracle_union_ground_correct"
            ),
            "oracle_union_joint_accuracy": summarize_binary(
                records, "oracle_union_joint_correct"
            ),
            "ground_rescue_count": ground_rescue,
            "ground_harm_count": ground_harm,
            "joint_rescue_count": joint_rescue,
            "joint_harm_count": joint_harm,
            "coordinate_prediction_change_rate": summarize_binary(
                records, "coordinate_prediction_changed"
            ),
        },
        "scene_bootstrap": {
            "v140_minus_baseline_ground": scene_bootstrap(
                records, "v140_minus_baseline_ground"
            ),
            "v140_minus_coordinate_ground": scene_bootstrap(
                records, "v140_minus_coordinate_ground"
            ),
        },
        "final_score_output_audit": {
            "ptv3_zero_ground_logits_exact_every_record": (
                zero_logits_exact == len(records)
            ),
            "ptv3_zero_type_logits_exact_every_record": (
                zero_type_exact == len(records)
            ),
            "ptv3_zero_ground_exact_count": zero_logits_exact,
            "ptv3_zero_type_exact_count": zero_type_exact,
            "coordinate_ground_logit_delta_max_abs_quantiles": quantiles(
                row["correct_coordinate_logit_delta_max_abs"] for row in records
            ),
            "coordinate_type_logit_delta_max_abs_quantiles": quantiles(
                row["correct_coordinate_type_logit_delta_max_abs"] for row in records
            ),
            "coordinate_geometry_residual_delta_max_abs_quantiles": quantiles(
                row["correct_coordinate_geometry_residual_delta_max_abs"]
                for row in records
            ),
        },
        "deployable_feature_distributions": {
            name: quantiles(row[name] for row in records)
            for name in (
                "baseline_global_margin",
                "baseline_predicted_class_margin",
                "baseline_decision_margin",
                "v140_global_margin",
                "v140_predicted_class_margin",
                "v140_type_margin",
                "point_coverage",
                "mean_point_confidence",
                "mean_semantic_coverage",
            )
        },
        "deployable_gate_crossfit": conservative_cv_gate(
            records, folds=args.cv_folds
        ),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "output": str(args.output)}))


if __name__ == "__main__":
    main()
