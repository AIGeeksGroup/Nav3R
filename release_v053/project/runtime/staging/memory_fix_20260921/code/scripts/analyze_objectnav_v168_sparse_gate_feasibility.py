#!/usr/bin/env python3
"""Cross-fitted mechanism screen for a sparse, harm-aware ObjectNav point gate.

This script consumes only the 5-fold x 3-seed official-HM3D-train OOF records
produced by v166.  It does not inspect HM3D validation or the online v166/v167
pilots.  For each seed and held-out source fold, a tiny weighted ridge reward
model and its activation threshold are selected using scenes from the other
source folds.  The held-out source fold is opened only once for reporting.

The result is a mechanism screen, not formal efficacy evidence: base models
used to generate different source-fold OOF records are not nested again inside
this second-stage cross-fit.  A passing result must therefore be followed by a
strict source-model inner-selection -> external-fold evaluation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


SEEDS = (42, 123, 777)
FOLDS = tuple(range(5))
REQUIRED_CONDITIONS = (
    "baseline",
    "correct",
    "coordinate_shuffle",
    "ptv3_backbone_zero",
)
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0)
HARM_WEIGHT_GRID = (2.0, 4.0, 8.0)
ACTIVATION_TARGET_GRID = (0.025, 0.05, 0.075, 0.10, 0.15)
INNER_SELECTION_FRACTION = 0.20
BOOTSTRAP_SAMPLES = 20000
CONTROL_SEED = 2026082008
FEATURE_NAMES = (
    "baseline_margin",
    "baseline_normalized_entropy",
    "point_margin",
    "point_normalized_entropy",
    "point_minus_baseline_margin",
    "point_minus_baseline_entropy",
    "residual_mean_abs",
    "residual_rms",
    "residual_max_abs",
    "residual_span",
    "residual_at_baseline_choice",
    "residual_at_point_choice",
    "baseline_decision_margin",
    "log_valid_candidate_count",
    "log_active_candidate_count",
    "forced_frontier",
    "normalized_decision_index",
    "candidate_prediction_changed",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument(
        "--source-kind",
        choices=("v166_fused", "v140_raw"),
        default="v166_fused",
    )
    parser.add_argument(
        "--gate-model",
        choices=("ridge", "histgb"),
        default="ridge",
    )
    parser.add_argument(
        "--v161-source-root",
        type=Path,
        help="Root containing fold-specific v140/external_records.jsonl files",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(rows: Iterable[dict[str, Any]], condition: str) -> dict[str, dict[str, Any]]:
    result = {
        str(row["identity"]): row
        for row in rows
        if row.get("condition") == condition
    }
    if not result:
        raise RuntimeError(f"condition is empty: {condition}")
    return result


def indexed_any(
    rows: Iterable[dict[str, Any]], conditions: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    values = list(rows)
    for condition in conditions:
        selected = {
            str(row["identity"]): row
            for row in values
            if row.get("condition") == condition
        }
        if selected:
            return selected
    raise RuntimeError(f"none of the conditions is present: {conditions}")


def top2_margin(values: np.ndarray) -> float:
    if values.size < 2:
        return 50.0
    top = np.partition(values, -2)[-2:]
    return float(top.max() - top.min())


def normalized_entropy(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    shifted = values - float(values.max())
    probabilities = np.exp(np.clip(shifted, -80.0, 0.0))
    probabilities /= probabilities.sum()
    entropy = -float(np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12))))
    return entropy / math.log(values.size)


def decision_index(identity: str) -> int:
    return int(identity.rsplit(":", 1)[1])


def feature_vector(
    baseline: Mapping[str, Any],
    condition: Mapping[str, Any],
    *,
    active_indices: np.ndarray,
    point_prediction: int,
) -> np.ndarray:
    baseline_logits_full = np.asarray(
        baseline["valid_ground_logits"], dtype=np.float64
    )
    point_logits_full = np.asarray(
        condition["valid_ground_logits"], dtype=np.float64
    )
    baseline_logits = baseline_logits_full[active_indices]
    point_logits = point_logits_full[active_indices]
    if baseline_logits.shape != point_logits.shape or baseline_logits.ndim != 1:
        raise RuntimeError("paired candidate logits drifted")
    residual = point_logits - baseline_logits
    baseline_prediction = int(baseline["online_candidate_prediction"])
    if not (0 <= baseline_prediction < baseline_logits_full.size):
        raise RuntimeError("baseline candidate prediction is outside valid logits")
    if not (0 <= point_prediction < point_logits_full.size):
        raise RuntimeError("point candidate prediction is outside valid logits")
    active_lookup = {int(value): index for index, value in enumerate(active_indices)}
    if baseline_prediction not in active_lookup or point_prediction not in active_lookup:
        raise RuntimeError("candidate-only prediction is outside baseline active class")
    baseline_decision = np.asarray(baseline["decision_logits"], dtype=np.float64)
    index = decision_index(str(baseline["identity"]))
    baseline_entropy = normalized_entropy(baseline_logits)
    point_entropy = normalized_entropy(point_logits)
    baseline_margin = top2_margin(baseline_logits)
    point_margin = top2_margin(point_logits)
    return np.asarray(
        [
            baseline_margin,
            baseline_entropy,
            point_margin,
            point_entropy,
            point_margin - baseline_margin,
            point_entropy - baseline_entropy,
            float(np.mean(np.abs(residual))),
            float(np.sqrt(np.mean(np.square(residual)))),
            float(np.max(np.abs(residual))),
            float(residual.max() - residual.min()),
            float(residual[active_lookup[baseline_prediction]]),
            float(residual[active_lookup[point_prediction]]),
            top2_margin(baseline_decision),
            math.log1p(baseline_logits_full.size),
            math.log1p(int(condition["online_active_candidate_count"])),
            float(bool(condition["online_forced_frontier"])),
            min(index, 63) / 63.0,
            float(point_prediction != baseline_prediction),
        ],
        dtype=np.float64,
    )


def paired_examples(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    fold: int,
    positives: Mapping[str, frozenset[int]],
    point_source_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    panel = {condition: indexed(rows, condition) for condition in REQUIRED_CONDITIONS}
    if point_source_rows is None:
        point_panel = panel["correct"]
        coordinate_panel = panel["coordinate_shuffle"]
    else:
        point_panel = indexed_any(point_source_rows, ("correct",))
        coordinate_panel = indexed_any(
            point_source_rows, ("coordinate_shuffle", "coordinate")
        )
    identities = set(panel["baseline"])
    if any(set(values) != identities for values in panel.values()):
        raise RuntimeError("condition identities are not paired")
    if set(point_panel) != identities or set(coordinate_panel) != identities:
        raise RuntimeError("point source identities do not match MTU3D baseline")
    result = []
    for identity in sorted(identities):
        baseline = panel["baseline"][identity]
        correct_source = point_panel[identity]
        coordinate_source = coordinate_panel[identity]
        zero = panel["ptv3_backbone_zero"][identity]
        scenes = {
            str(value["scene"])
            for value in (baseline, correct_source, coordinate_source, zero)
        }
        if len(scenes) != 1:
            raise RuntimeError("paired scenes drifted")
        correct = {
            "valid_ground_logits": correct_source.get(
                "valid_ground_logits", correct_source.get("valid_logits")
            ),
            "online_active_candidate_count": baseline["online_active_candidate_count"],
            "online_forced_frontier": baseline["online_forced_frontier"],
        }
        coordinate = {
            "valid_ground_logits": coordinate_source.get(
                "valid_ground_logits", coordinate_source.get("valid_logits")
            ),
            "online_active_candidate_count": baseline["online_active_candidate_count"],
            "online_forced_frontier": baseline["online_forced_frontier"],
        }
        if correct["valid_ground_logits"] is None or coordinate["valid_ground_logits"] is None:
            raise RuntimeError("point source lacks valid candidate logits")
        candidate_count = len(baseline["valid_ground_logits"])
        active_count = int(baseline["online_active_candidate_count"])
        baseline_decision = int(baseline["online_decision_prediction"])
        if not (1 <= active_count <= candidate_count):
            raise RuntimeError("invalid baseline active candidate count")
        # Official HM3D-online concatenates all real-object candidates first
        # and all frontier candidates afterwards (data_utils.py).  V168 keeps
        # the frozen baseline decision class exactly and only reranks within
        # that class, so the active indices are recoverable without loading
        # the large point cache.
        active_indices = (
            np.arange(0, active_count, dtype=np.int64)
            if baseline_decision == 1
            else np.arange(candidate_count - active_count, candidate_count, dtype=np.int64)
        )

        def candidate_only_prediction(value: Mapping[str, Any]) -> int:
            logits = np.asarray(value["valid_ground_logits"], dtype=np.float64)
            return int(active_indices[int(np.argmax(logits[active_indices]))])

        baseline_prediction = candidate_only_prediction(baseline)
        if baseline_prediction != int(baseline["online_candidate_prediction"]):
            raise RuntimeError("official object/frontier candidate ordering drifted")
        point_prediction = candidate_only_prediction(correct)
        coordinate_prediction = candidate_only_prediction(coordinate)
        zero_prediction = candidate_only_prediction(zero)
        if identity not in positives:
            raise RuntimeError("OOF identity is missing from official teacher labels")
        positive = positives[identity]
        baseline_candidate_correct = int(baseline_prediction in positive)
        point_candidate_correct = int(point_prediction in positive)
        coordinate_candidate_correct = int(coordinate_prediction in positive)
        baseline_action_correct = int(
            bool(baseline["online_decision_correct"]) and baseline_candidate_correct
        )
        point_action_correct = int(
            bool(baseline["online_decision_correct"]) and point_candidate_correct
        )
        coordinate_action_correct = int(
            bool(baseline["online_decision_correct"]) and coordinate_candidate_correct
        )
        if baseline_action_correct != int(baseline["online_action_correct"]):
            raise RuntimeError("reconstructed baseline action correctness drifted")
        zero_exact = bool(
            zero.get("ground_logits_exact_baseline") is True
            and zero.get("decision_logits_exact_baseline") is True
            and zero_prediction == baseline_prediction
        )
        result.append(
            {
                "identity": identity,
                "scene": scenes.pop(),
                "seed": seed,
                "source_fold": fold,
                "baseline_correct": baseline_action_correct,
                "point_correct": point_action_correct,
                "coordinate_correct": coordinate_action_correct,
                "reward": point_action_correct - baseline_action_correct,
                "point_changed": point_prediction != baseline_prediction,
                "coordinate_changed": coordinate_prediction != baseline_prediction,
                "point_features": feature_vector(
                    baseline,
                    correct,
                    active_indices=active_indices,
                    point_prediction=point_prediction,
                ),
                "coordinate_features": feature_vector(
                    baseline,
                    coordinate,
                    active_indices=active_indices,
                    point_prediction=coordinate_prediction,
                ),
                "decision_logits_exact_baseline": True,
                "ptv3_zero_exact_baseline": zero_exact,
            }
        )
    return result


def split_inner_scenes(
    rows: list[dict[str, Any]], *, seed: int, outer_fold: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenes = sorted({str(row["scene"]) for row in rows})
    ranked = sorted(
        scenes,
        key=lambda scene: hashlib.sha256(
            f"v168|{seed}|{outer_fold}|{scene}".encode("utf-8")
        ).hexdigest(),
    )
    selection_count = max(1, round(len(ranked) * INNER_SELECTION_FRACTION))
    selection_scenes = set(ranked[:selection_count])
    fit = [row for row in rows if str(row["scene"]) not in selection_scenes]
    selection = [row for row in rows if str(row["scene"]) in selection_scenes]
    if not fit or not selection:
        raise RuntimeError("empty inner fit/selection split")
    return fit, selection


def fit_reward_model(
    rows: list[dict[str, Any]],
    *,
    gate_model: str,
    ridge: float,
    harm_weight: float,
) -> dict[str, Any]:
    x = np.stack([row["point_features"] for row in rows])
    y = np.asarray([row["reward"] for row in rows], dtype=np.float64)
    weights = np.where(y > 0, 1.0, np.where(y < 0, harm_weight, 0.25))
    if gate_model == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        changed = np.asarray([row["point_changed"] for row in rows], dtype=bool)
        if changed.sum() < 100 or len(set(y[changed].tolist())) < 3:
            raise RuntimeError("histgb fit split lacks changed rescue/harm/neutral rows")
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=CONTROL_SEED,
        )
        estimator.fit(x[changed], y[changed].astype(np.int64), sample_weight=weights[changed])
        return {
            "kind": "histgb",
            "estimator": estimator,
            "harm_score_weight": float(harm_weight),
        }
    if gate_model != "ridge":
        raise ValueError(gate_model)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    design = np.concatenate([np.ones((z.shape[0], 1)), z], axis=1)
    weighted = design * weights[:, None]
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ weighted + penalty, weighted.T @ y)
    return {"kind": "ridge", "mean": mean, "scale": scale, "beta": beta}


def predict_score(model: Mapping[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    values = np.atleast_2d(features)
    if model["kind"] == "histgb":
        estimator = model["estimator"]
        probabilities = estimator.predict_proba(values)
        class_to_index = {
            int(value): index for index, value in enumerate(estimator.classes_)
        }
        rescue = probabilities[:, class_to_index[1]]
        harm = probabilities[:, class_to_index[-1]]
        return rescue - float(model["harm_score_weight"]) * harm
    if model["kind"] != "ridge":
        raise ValueError(model["kind"])
    z = (values - model["mean"]) / model["scale"]
    design = np.concatenate([np.ones((z.shape[0], 1)), z], axis=1)
    return design @ model["beta"]


def threshold_for_target(
    model: Mapping[str, np.ndarray], rows: list[dict[str, Any]], target: float
) -> float:
    changed = [row for row in rows if row["point_changed"]]
    if not changed:
        return float("inf")
    scores = predict_score(model, np.stack([row["point_features"] for row in changed]))
    return float(np.quantile(scores, 1.0 - target, method="higher"))


def apply_gate(
    rows: list[dict[str, Any]],
    model: Mapping[str, np.ndarray],
    threshold: float,
    *,
    condition: str,
) -> list[dict[str, Any]]:
    if condition not in {"point", "coordinate"}:
        raise ValueError(condition)
    feature_key = f"{condition}_features"
    changed_key = f"{condition}_changed"
    correct_key = f"{condition}_correct"
    features = np.stack([row[feature_key] for row in rows])
    scores = predict_score(model, features)
    output = []
    for row, score in zip(rows, scores):
        active = bool(row[changed_key] and float(score) >= threshold)
        output.append(
            {
                "identity": row["identity"],
                "scene": row["scene"],
                "active": active,
                "score": float(score),
                "baseline_correct": int(row["baseline_correct"]),
                "condition_correct": int(row[correct_key]),
                "gated_correct": int(
                    row[correct_key] if active else row["baseline_correct"]
                ),
            }
        )
    return output


def summarize_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    active = [row for row in rows if row["active"]]
    rescue = sum(
        row["baseline_correct"] == 0 and row["condition_correct"] == 1
        for row in active
    )
    harm = sum(
        row["baseline_correct"] == 1 and row["condition_correct"] == 0
        for row in active
    )
    return {
        "row_count": len(rows),
        "active_count": len(active),
        "coverage": len(active) / len(rows),
        "baseline_accuracy": float(np.mean([row["baseline_correct"] for row in rows])),
        "gated_accuracy": float(np.mean([row["gated_correct"] for row in rows])),
        "gain": float(
            np.mean([row["gated_correct"] - row["baseline_correct"] for row in rows])
        ),
        "rescue_count": int(rescue),
        "harm_count": int(harm),
        "net_rescue_count": int(rescue - harm),
    }


def summarize_raw_examples(
    rows: list[dict[str, Any]], *, condition: str
) -> dict[str, Any]:
    if condition not in {"point", "coordinate"}:
        raise ValueError(condition)
    correct_key = f"{condition}_correct"
    changed_key = f"{condition}_changed"
    rescue = sum(
        row["baseline_correct"] == 0 and row[correct_key] == 1 for row in rows
    )
    harm = sum(
        row["baseline_correct"] == 1 and row[correct_key] == 0 for row in rows
    )
    row_count = len(rows)
    baseline_accuracy = float(np.mean([row["baseline_correct"] for row in rows]))
    accuracy = float(np.mean([row[correct_key] for row in rows]))
    return {
        "row_count": row_count,
        "baseline_accuracy": baseline_accuracy,
        "condition_accuracy": accuracy,
        "condition_minus_baseline": accuracy - baseline_accuracy,
        "candidate_prediction_change_rate": float(
            np.mean([row[changed_key] for row in rows])
        ),
        "rescue_count": int(rescue),
        "harm_count": int(harm),
        "net_rescue_count": int(rescue - harm),
        "perfect_rescue_only_gate_upper_bound_gain": rescue / row_count,
    }


def select_hyperparameters(
    fit: list[dict[str, Any]],
    selection: list[dict[str, Any]],
    *,
    gate_model: str,
) -> dict[str, Any] | None:
    candidates = []
    ridge_grid = RIDGE_GRID if gate_model == "ridge" else (5.0,)
    harm_grid = HARM_WEIGHT_GRID if gate_model == "ridge" else (4.0,)
    for ridge in ridge_grid:
        for harm_weight in harm_grid:
            model = fit_reward_model(
                fit,
                gate_model=gate_model,
                ridge=ridge,
                harm_weight=harm_weight,
            )
            for target in ACTIVATION_TARGET_GRID:
                threshold = threshold_for_target(model, fit, target)
                point = apply_gate(selection, model, threshold, condition="point")
                coordinate = apply_gate(
                    selection, model, threshold, condition="coordinate"
                )
                point_summary = summarize_gate(point)
                coordinate_summary = summarize_gate(coordinate)
                point_minus_coordinate = point_summary["gated_accuracy"] - coordinate_summary["gated_accuracy"]
                qualified = bool(
                    point_summary["active_count"] >= max(5, len(selection) // 200)
                    and 0.005 <= point_summary["coverage"] <= 0.18
                    and point_summary["rescue_count"] > point_summary["harm_count"]
                    and point_minus_coordinate > 0.0
                )
                candidates.append(
                    {
                        "qualified": qualified,
                        "ridge": ridge,
                        "harm_weight": harm_weight,
                        "gate_model": gate_model,
                        "activation_target": target,
                        "threshold": threshold,
                        "selection_point": point_summary,
                        "selection_coordinate": coordinate_summary,
                        "selection_correct_minus_coordinate": point_minus_coordinate,
                        "selection_key": (
                            int(qualified),
                            point_summary["net_rescue_count"] - point_summary["harm_count"],
                            point_minus_coordinate,
                            -point_summary["harm_count"],
                            -point_summary["coverage"],
                            -ridge,
                            -harm_weight,
                            -target,
                        ),
                    }
                )
    best = max(candidates, key=lambda row: row["selection_key"])
    return best if best["qualified"] else None


def scene_bootstrap(
    rows: list[dict[str, Any]], *, first: str, second: str, samples: int, seed: int
) -> dict[str, Any]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_scene[str(row["scene"])].append(float(row[first] - row[second]))
    scenes = sorted(by_scene)
    values = np.asarray([np.mean(by_scene[scene]) for scene in scenes], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    draws = values[indices].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "scene_count": len(scenes),
        "samples": samples,
    }


def main() -> None:
    args = parse_args()
    args.experiment_root = args.experiment_root.resolve()
    args.label = args.label.resolve()
    args.output = args.output.resolve()
    if args.source_kind == "v140_raw":
        if args.v161_source_root is None:
            raise ValueError("--v161-source-root is required for v140_raw")
        args.v161_source_root = args.v161_source_root.resolve()
    positives: dict[str, frozenset[int]] = {}
    with args.label.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            identity = (
                f"{row['episode_identity_sha256']}:"
                f"{int(row['decision_index'])}"
            )
            values = row.get("target_candidate_indices")
            if not values:
                values = [int(row["target_candidate_index"])]
            current = frozenset(int(value) for value in values)
            if identity in positives and positives[identity] != current:
                raise RuntimeError("duplicate teacher identity has different positives")
            positives[identity] = current
    all_examples: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    source_reports = []
    for seed in SEEDS:
        for fold in FOLDS:
            directory = args.experiment_root / (
                f"objectnav_v166_joint_action_e2e_oof_seed{seed}_fold{fold}_20260819"
            )
            records_path = directory / "final_causal_records.jsonl"
            report_path = directory / "training_report.json"
            if not records_path.is_file() or not report_path.is_file():
                raise FileNotFoundError(directory)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            split = report.get("split_protocol") or {}
            if int(report.get("seed", -1)) != seed:
                raise RuntimeError("source seed drifted")
            if int(split.get("fold_index", -1)) != fold or int(split.get("fold_count", -1)) != 5:
                raise RuntimeError("source fold drifted")
            if report.get("formal_hm3d_validation_touched") is not False:
                raise RuntimeError("formal HM3D validation was touched")
            source_rows = None
            source_records_path = None
            if args.source_kind == "v140_raw":
                source_records_path = args.v161_source_root / (
                    f"objectnav_v161_online_action_aligned_e2e_oof_seed{seed}_"
                    f"fold{fold}_20260819/v140/external_records.jsonl"
                )
                if not source_records_path.is_file():
                    raise FileNotFoundError(source_records_path)
                source_rows = read_jsonl(source_records_path)
            examples = paired_examples(
                read_jsonl(records_path),
                seed=seed,
                fold=fold,
                positives=positives,
                point_source_rows=source_rows,
            )
            all_examples[seed][fold] = examples
            source_reports.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "rows": len(examples),
                    "scenes": len({row["scene"] for row in examples}),
                    "records": str(records_path),
                    "point_source_records": (
                        None if source_records_path is None else str(source_records_path)
                    ),
                }
            )

    fold_reports = []
    final_rows: list[dict[str, Any]] = []
    seed_reports = {}
    all_checks_exact = True
    for seed in SEEDS:
        seed_source_examples = [
            row for fold in FOLDS for row in all_examples[seed][fold]
        ]
        seed_outputs = []
        for outer_fold in FOLDS:
            train_pool = [
                row
                for fold in FOLDS
                if fold != outer_fold
                for row in all_examples[seed][fold]
            ]
            test = all_examples[seed][outer_fold]
            fit, selection = split_inner_scenes(
                train_pool, seed=seed, outer_fold=outer_fold
            )
            chosen = select_hyperparameters(
                fit, selection, gate_model=args.gate_model
            )
            if chosen is None:
                model = None
                threshold = float("inf")
                point_test = [
                    {
                        "identity": row["identity"],
                        "scene": row["scene"],
                        "active": False,
                        "score": float("-inf"),
                        "baseline_correct": row["baseline_correct"],
                        "condition_correct": row["point_correct"],
                        "gated_correct": row["baseline_correct"],
                    }
                    for row in test
                ]
                coordinate_test = [
                    {
                        "identity": row["identity"],
                        "scene": row["scene"],
                        "active": False,
                        "score": float("-inf"),
                        "baseline_correct": row["baseline_correct"],
                        "condition_correct": row["coordinate_correct"],
                        "gated_correct": row["baseline_correct"],
                    }
                    for row in test
                ]
            else:
                model = fit_reward_model(
                    train_pool,
                    gate_model=args.gate_model,
                    ridge=float(chosen["ridge"]),
                    harm_weight=float(chosen["harm_weight"]),
                )
                threshold = threshold_for_target(
                    model, train_pool, float(chosen["activation_target"])
                )
                point_test = apply_gate(test, model, threshold, condition="point")
                coordinate_test = apply_gate(
                    test, model, threshold, condition="coordinate"
                )
            point_summary = summarize_gate(point_test)
            coordinate_summary = summarize_gate(coordinate_test)
            coordinate_by_id = {row["identity"]: row for row in coordinate_test}
            source_by_id = {row["identity"]: row for row in test}
            for point_row in point_test:
                coord = coordinate_by_id[point_row["identity"]]
                source = source_by_id[point_row["identity"]]
                output = {
                    "identity": point_row["identity"],
                    "scene": point_row["scene"],
                    "seed": seed,
                    "source_fold": outer_fold,
                    "baseline_correct": point_row["baseline_correct"],
                    "correct_gated": point_row["gated_correct"],
                    "coordinate_gated": coord["gated_correct"],
                    "correct_active": point_row["active"],
                    "coordinate_active": coord["active"],
                }
                final_rows.append(output)
                seed_outputs.append(output)
                all_checks_exact &= bool(
                    source["decision_logits_exact_baseline"]
                    and source["ptv3_zero_exact_baseline"]
                )
            fold_reports.append(
                {
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "train_scene_count": len({row["scene"] for row in train_pool}),
                    "inner_fit_scene_count": len({row["scene"] for row in fit}),
                    "inner_selection_scene_count": len({row["scene"] for row in selection}),
                    "external_scene_count": len({row["scene"] for row in test}),
                    "selected": None if chosen is None else {
                        key: value
                        for key, value in chosen.items()
                        if key != "selection_key"
                    },
                    "refit_threshold": threshold,
                    "external_point": point_summary,
                    "external_coordinate": coordinate_summary,
                    "external_correct_minus_coordinate": (
                        point_summary["gated_accuracy"]
                        - coordinate_summary["gated_accuracy"]
                    ),
                }
            )
        point_rows = [
            {
                "baseline_correct": row["baseline_correct"],
                "condition_correct": row["correct_gated"],
                "gated_correct": row["correct_gated"],
                "active": row["correct_active"],
            }
            for row in seed_outputs
        ]
        coordinate_rows = [
            {
                "baseline_correct": row["baseline_correct"],
                "condition_correct": row["coordinate_gated"],
                "gated_correct": row["coordinate_gated"],
                "active": row["coordinate_active"],
            }
            for row in seed_outputs
        ]
        seed_reports[str(seed)] = {
            "raw_candidate_only_source": {
                "correct": summarize_raw_examples(
                    seed_source_examples, condition="point"
                ),
                "coordinate": summarize_raw_examples(
                    seed_source_examples, condition="coordinate"
                ),
            },
            "correct": summarize_gate(point_rows),
            "coordinate": summarize_gate(coordinate_rows),
            "correct_minus_coordinate": float(
                np.mean(
                    [row["correct_gated"] - row["coordinate_gated"] for row in seed_outputs]
                )
            ),
        }

    cb = scene_bootstrap(
        final_rows,
        first="correct_gated",
        second="baseline_correct",
        samples=args.bootstrap_samples,
        seed=CONTROL_SEED,
    )
    cc = scene_bootstrap(
        final_rows,
        first="correct_gated",
        second="coordinate_gated",
        samples=args.bootstrap_samples,
        seed=CONTROL_SEED + 1,
    )
    total_rescue = sum(seed_reports[str(seed)]["correct"]["rescue_count"] for seed in SEEDS)
    total_harm = sum(seed_reports[str(seed)]["correct"]["harm_count"] for seed in SEEDS)
    qualified_folds = sum(row["selected"] is not None for row in fold_reports)
    gates = {
        "complete_15_source_folds": len(fold_reports) == 15,
        "every_seed_correct_minus_baseline_positive": all(
            seed_reports[str(seed)]["correct"]["gain"] > 0.0 for seed in SEEDS
        ),
        "aggregate_correct_minus_baseline_at_least_1pp": cb["estimate"] >= 0.01,
        "aggregate_correct_minus_baseline_ci_low_positive": cb["ci95_low"] > 0.0,
        "aggregate_correct_minus_coordinate_at_least_1pp": cc["estimate"] >= 0.01,
        "aggregate_correct_minus_coordinate_ci_low_positive": cc["ci95_low"] > 0.0,
        "aggregate_rescue_exceeds_harm": total_rescue > total_harm,
        "every_seed_rescue_exceeds_harm": all(
            seed_reports[str(seed)]["correct"]["rescue_count"]
            > seed_reports[str(seed)]["correct"]["harm_count"]
            for seed in SEEDS
        ),
        "every_seed_activation_between_half_and_18pct": all(
            0.005 <= seed_reports[str(seed)]["correct"]["coverage"] <= 0.18
            for seed in SEEDS
        ),
        "at_least_12_of_15_outer_gates_qualified": qualified_folds >= 12,
        "decision_and_ptv3_zero_exact_baseline": all_checks_exact,
    }
    payload = {
        "schema": "nav3r-objectnav-v168-sparse-harm-aware-gate-feasibility/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "passed": all(gates.values()),
        "role": "official_hm3d_train_oof_mechanism_screen_not_formal_efficacy",
        "point_source_kind": args.source_kind,
        "gate_model": args.gate_model,
        "formal_hm3d_validation_touched": False,
        "online_v166_v167_pilot_used_for_training_or_threshold_selection": False,
        "limitation": (
            "Second-stage source-fold cross-fit is a mechanism screen. A passing "
            "result still requires source-model-specific inner-selection gate "
            "training followed by untouched external-fold evaluation."
        ),
        "feature_names": list(FEATURE_NAMES),
        "teacher_features_at_deployment": False,
        "candidate_only_reconstruction": {
            "decision_source": "frozen MTU3D baseline decision logits",
            "point_decision_residual_used": False,
            "candidate_order": "official HM3D-online real objects first then frontiers",
            "teacher_positive_indices_used_only_for_offline_scoring": True,
        },
        "hyperparameter_grid": {
            "ridge": (
                list(RIDGE_GRID) if args.gate_model == "ridge" else [5.0]
            ),
            "harm_weight": (
                list(HARM_WEIGHT_GRID) if args.gate_model == "ridge" else [4.0]
            ),
            "activation_target": list(ACTIVATION_TARGET_GRID),
            "inner_selection_fraction": INNER_SELECTION_FRACTION,
            "histgb_fixed_if_selected": {
                "learning_rate": 0.05,
                "max_iter": 200,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
                "l2_regularization": 5.0,
                "early_stopping": False
            },
        },
        "gates": gates,
        "aggregate": {
            "correct_minus_baseline": cb,
            "correct_minus_coordinate": cc,
            "rescue_count": total_rescue,
            "harm_count": total_harm,
            "net_rescue_count": total_rescue - total_harm,
            "qualified_fold_count": qualified_folds,
        },
        "per_seed": seed_reports,
        "fold_reports": fold_reports,
        "source_reports": source_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": payload["status"],
                "aggregate": payload["aggregate"],
                "gates": gates,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
