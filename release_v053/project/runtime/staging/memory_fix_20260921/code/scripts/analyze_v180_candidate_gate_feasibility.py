#!/usr/bin/env python3
"""Audit whether deployment-visible candidate evidence can abstain v171 harm.

This is a train-only mechanism audit.  It pairs the frozen v171 source panel
with the v177 causal quality caches, then performs scene-grouped out-of-fold
classification of source rescue / harm / neutral states.  It does not touch
HM3D validation data and it never uses teacher information as an input feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


QUALITY_NAMES = (
    "mean_point_confidence",
    "std_point_confidence",
    "mean_log_observation_count",
    "repeated_observation_fraction",
    "mean_point_freshness",
    "local_evidence_fraction",
    "same_source_semantic_fraction",
    "near_shell_fraction",
    "middle_shell_fraction",
    "far_shell_fraction",
    "mean_normalized_distance",
    "std_normalized_distance",
    "candidate_is_object",
    "relative_mean_point_confidence",
    "relative_std_point_confidence",
    "relative_mean_log_observation_count",
    "relative_repeated_observation_fraction",
    "relative_mean_point_freshness",
    "relative_local_evidence_fraction",
    "relative_same_source_semantic_fraction",
    "relative_near_shell_fraction",
    "relative_middle_shell_fraction",
    "relative_far_shell_fraction",
    "relative_mean_normalized_distance",
    "relative_std_normalized_distance",
    "reconstruction_acceptance_rate",
    "reconstruction_median_depth_quality",
    "reconstruction_p90_depth_quality",
    "reconstruction_trusted_voxel_mass",
    "reconstruction_cumulative_point_mass",
    "reconstruction_scale_match_mass",
    "reconstruction_quality_available",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260822)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def identity(row: Mapping[str, Any]) -> str:
    return f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"


def masked_moments(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weight = valid.astype(np.float64)
    count = np.maximum(weight.sum(axis=-1), 1.0)
    mean = (values * weight).sum(axis=-1) / count
    var = (((values - mean[..., None]) ** 2) * weight).sum(axis=-1) / count
    return mean, np.sqrt(np.maximum(var, 0.0))


def reconstruction_features(snapshot: Any) -> np.ndarray:
    if not isinstance(snapshot, Mapping):
        return np.zeros(7, dtype=np.float64)
    accepted = snapshot.get("last_accepted")
    if not isinstance(accepted, Mapping):
        accepted = {}

    def finite(mapping: Mapping[str, Any], key: str, default: float = 0.0) -> float:
        try:
            value = float(mapping.get(key, default))
        except (TypeError, ValueError):
            value = default
        return value if math.isfinite(value) else default

    acceptance = min(max(finite(snapshot, "acceptance_rate"), 0.0), 1.0)
    median = max(finite(accepted, "metric_depth_error_median_m"), 0.0)
    p90 = max(finite(accepted, "metric_depth_error_p90_m"), 0.0)

    def mass(key: str, reference: float) -> float:
        value = max(finite(accepted, key), 0.0)
        return min(max(math.log1p(value) / math.log1p(reference), 0.0), 1.0)

    return np.asarray(
        [
            acceptance,
            math.exp(-median / 0.10),
            math.exp(-p90 / 0.25),
            mass("ptv3_trusted_voxels", 131072.0),
            mass("cumulative_points", 131072.0),
            mass("scale_match_count", 65536.0),
            1.0,
        ],
        dtype=np.float64,
    )


def quality_features(payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    memory = payload["local_memory"]
    points = torch.as_tensor(memory["local_point_mask"]).bool().numpy()[0]
    queries = torch.as_tensor(memory["query_valid"]).bool().numpy()[0]
    active = queries & points.any(axis=-1)
    distance = np.nan_to_num(
        torch.as_tensor(memory["local_point_distance"]).float().numpy()[0]
    )

    def scalar(key: str) -> np.ndarray:
        value = np.nan_to_num(torch.as_tensor(memory[key]).float().numpy()[0])
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[..., 0]
        if value.shape != distance.shape:
            raise ValueError(f"{key} shape {value.shape} != {distance.shape}")
        return value

    confidence = np.clip(scalar("local_confidence"), 0.0, 1.0)
    observations = np.log1p(np.maximum(scalar("local_observation_count"), 0.0))
    age = np.abs(scalar("local_age"))
    age_scale = max(float(age[points].max()) if points.any() else 1.0, 1.0)
    freshness = np.exp(-age / age_scale)
    confidence_mean, confidence_std = masked_moments(confidence, points)
    observation_mean, _ = masked_moments(observations, points)
    freshness_mean, _ = masked_moments(freshness, points)
    normalized_distance = np.clip(distance / 3.0, 0.0, 4.0)
    distance_mean, distance_std = masked_moments(normalized_distance, points)
    point_count = np.maximum(points.sum(axis=-1), 1)
    evidence_fraction = points.mean(axis=-1)
    repeated_fraction = ((observations >= math.log(3.0)) & points).sum(axis=-1) / point_count
    semantic = torch.as_tensor(memory["local_semantic_mask"]).bool().numpy()[0] & points
    semantic_fraction = semantic.sum(axis=-1) / point_count
    shell = torch.as_tensor(memory["local_shell_index"]).long().numpy()[0]
    shell_fraction = [((shell == index) & points).sum(axis=-1) / point_count for index in range(3)]
    candidate_is_object = (
        torch.as_tensor(memory["candidate_is_object"]).bool().numpy()[0].astype(np.float64)
    )
    absolute = np.stack(
        [
            confidence_mean,
            confidence_std,
            np.tanh(observation_mean),
            repeated_fraction,
            freshness_mean,
            evidence_fraction,
            semantic_fraction,
            *shell_fraction,
            distance_mean,
            distance_std,
            candidate_is_object,
        ],
        axis=-1,
    )
    relative_source = absolute[:, :-1]
    relative_mean = (
        relative_source[active].mean(axis=0, keepdims=True)
        if active.any()
        else np.zeros((1, relative_source.shape[-1]), dtype=np.float64)
    )
    relative = relative_source - relative_mean
    reconstruction = reconstruction_features(payload.get("reconstruction_quality"))
    reconstruction = np.repeat(reconstruction[None, :], absolute.shape[0], axis=0)
    output = np.concatenate([absolute, relative, reconstruction], axis=-1)
    if output.shape[-1] != len(QUALITY_NAMES):
        raise RuntimeError(f"quality feature count {output.shape[-1]} != {len(QUALITY_NAMES)}")
    output[~queries] = 0.0
    return output, active


def top2_margin(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return 0.0
    top = np.partition(finite, -2)[-2:]
    return float(top.max() - top.min())


def softmax2(values: np.ndarray) -> np.ndarray:
    clean = values - np.max(values)
    exp = np.exp(clean)
    return exp / exp.sum()


def make_row_features(
    payload: Mapping[str, Any], baseline: Mapping[str, Any], source: Mapping[str, Any]
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    quality, evidence_active = quality_features(payload)
    valid = torch.as_tensor(payload["batch"]["query_pad_masks"]).bool().numpy()[0]
    is_object = torch.as_tensor(payload["batch"]["real_obj_pad_masks"]).bool().numpy()[0]
    valid_count = int(valid.sum())
    baseline_logits = np.asarray(baseline["valid_ground_logits"], dtype=np.float64)
    source_logits = np.asarray(source["valid_ground_logits"], dtype=np.float64)
    if len(baseline_logits) != valid_count or len(source_logits) != valid_count:
        raise RuntimeError("record/cache candidate count mismatch")
    baseline_pred = int(baseline["online_candidate_prediction"])
    source_pred = int(source["online_candidate_prediction"])
    if not valid[baseline_pred] or not valid[source_pred]:
        raise RuntimeError("online prediction points at an invalid candidate")
    decision_index = int(payload["decision_index"])
    choose_object = bool(int(baseline["online_decision_prediction"]) == 1)
    if decision_index <= 3 and bool(is_object.any()):
        choose_object = False
    active = valid & (is_object if choose_object else ~is_object)
    if int(active.sum()) != int(baseline["online_active_candidate_count"]):
        raise RuntimeError("active candidate count does not reproduce the record")
    if not active[baseline_pred] or not active[source_pred]:
        raise RuntimeError("online candidate prediction is outside the deployed class")
    base_full = np.full(valid.shape, -np.inf, dtype=np.float64)
    source_full = np.full(valid.shape, -np.inf, dtype=np.float64)
    base_full[valid] = baseline_logits
    source_full[valid] = source_logits
    delta = source_full - base_full
    finite_delta = delta[active]
    decision_probability = softmax2(np.asarray(baseline["decision_logits"], dtype=np.float64))
    row_tail = np.asarray(
        [
            delta[source_pred],
            delta[baseline_pred],
            float(np.max(finite_delta)),
            float(np.min(finite_delta)),
            float(np.mean(finite_delta)),
            float(np.std(finite_delta)),
            top2_margin(base_full[active]),
            top2_margin(source_full[active]),
            float(decision_probability[0]),
            float(abs(decision_probability[0] - decision_probability[1])),
            float(min(decision_index, 20) / 20.0),
            float(active.sum() / max(valid.sum(), 1)),
            float(source_pred != baseline_pred),
            float(evidence_active[source_pred]),
            float(evidence_active[baseline_pred]),
        ],
        dtype=np.float64,
    )
    names = (
        [f"source_candidate.{name}" for name in QUALITY_NAMES]
        + [f"baseline_candidate.{name}" for name in QUALITY_NAMES]
        + [f"source_minus_baseline_candidate.{name}" for name in QUALITY_NAMES]
        + [
            "source_logit_delta_at_source_prediction",
            "source_logit_delta_at_baseline_prediction",
            "active_source_logit_delta_max",
            "active_source_logit_delta_min",
            "active_source_logit_delta_mean",
            "active_source_logit_delta_std",
            "baseline_active_top2_margin",
            "source_active_top2_margin",
            "frozen_frontier_probability",
            "frozen_decision_probability_margin",
            "normalized_decision_index",
            "active_candidate_fraction",
            "source_changes_candidate",
            "source_prediction_has_local_evidence",
            "baseline_prediction_has_local_evidence",
        ]
    )
    features = np.concatenate(
        [
            quality[source_pred],
            quality[baseline_pred],
            quality[source_pred] - quality[baseline_pred],
            row_tail,
        ]
    )
    meta = {
        "baseline_prediction": baseline_pred,
        "source_prediction": source_pred,
        "valid_candidate_count": int(valid.sum()),
        "active_candidate_count": int(active.sum()),
    }
    return np.nan_to_num(features), names, meta


def choose_gate_rule(
    probability: np.ndarray,
    baseline_correct: np.ndarray,
    source_correct: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    best: tuple[tuple[float, float, float], float, float, dict[str, Any]] | None = None
    for harm_weight in (1.0, 2.0, 4.0):
        score = probability[:, 1] - harm_weight * probability[:, 2]
        thresholds = np.unique(
            np.concatenate(
                ([np.inf], np.quantile(score, np.linspace(0.0, 1.0, 101)), [-np.inf])
            )
        )
        for threshold in thresholds:
            opened = score >= threshold
            final = np.where(opened, source_correct, baseline_correct)
            rescue = int((~baseline_correct & final).sum())
            harm = int((baseline_correct & ~final).sum())
            gain = float(final.mean() - baseline_correct.mean())
            # Prefer net action gain, then fewer harms, then lower coverage.
            key = (gain, float(rescue - harm), -float(opened.mean()))
            record = {
                "gain": gain,
                "rescue": rescue,
                "harm": harm,
                "net_rescue": rescue - harm,
                "open_rate": float(opened.mean()),
            }
            if best is None or key > best[0]:
                best = (key, harm_weight, float(threshold), record)
    assert best is not None
    return best[1], best[2], best[3]


def scene_bootstrap_gain(
    scenes: np.ndarray,
    baseline: np.ndarray,
    final: np.ndarray,
    *,
    seed: int,
    replicates: int,
) -> tuple[float, float]:
    unique = np.unique(scenes)
    by_scene = {
        scene: np.flatnonzero(scenes == scene)
        for scene in unique
    }
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        selected = np.concatenate([by_scene[scene] for scene in sampled])
        draws[index] = final[selected].mean() - baseline[selected].mean()
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    labels = {identity(row): row for row in read_jsonl(args.labels)}
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for row in read_jsonl(args.records):
        if row["condition"] not in {"baseline", "correct"}:
            continue
        records.setdefault(row["identity"], {})[row["condition"]] = row
    paired = {
        key: value
        for key, value in records.items()
        if set(value) == {"baseline", "correct"}
    }
    if not paired:
        raise RuntimeError("no paired baseline/correct source records")

    matrix: list[np.ndarray] = []
    outcomes: list[int] = []
    baseline_correct: list[bool] = []
    source_correct: list[bool] = []
    scenes: list[str] = []
    identities: list[str] = []
    feature_names: list[str] | None = None
    candidate_changed: list[bool] = []
    for index, key in enumerate(sorted(paired)):
        label = labels.get(key)
        if label is None:
            raise KeyError(f"missing teacher/cache row for {key}")
        cache_path = Path(label["training_cache_path"])
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if identity(label) != key:
            raise RuntimeError("teacher/cache identity drift")
        baseline = paired[key]["baseline"]
        source = paired[key]["correct"]
        features, names, meta = make_row_features(payload, baseline, source)
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise RuntimeError("feature topology drift")
        base_ok = bool(baseline["online_action_correct"])
        source_ok = bool(source["online_action_correct"])
        outcome = 1 if (not base_ok and source_ok) else (2 if (base_ok and not source_ok) else 0)
        matrix.append(features)
        outcomes.append(outcome)
        baseline_correct.append(base_ok)
        source_correct.append(source_ok)
        scenes.append(str(label["scene_id"]))
        identities.append(key)
        candidate_changed.append(meta["source_prediction"] != meta["baseline_prediction"])
        del payload
        if (index + 1) % 100 == 0:
            print(json.dumps({"loaded": index + 1, "total": len(paired)}), flush=True)

    assert feature_names is not None
    x = np.stack(matrix)
    y = np.asarray(outcomes, dtype=np.int64)
    base = np.asarray(baseline_correct, dtype=bool)
    source = np.asarray(source_correct, dtype=bool)
    group = np.asarray(scenes)
    if len(np.unique(group)) < args.folds:
        raise RuntimeError("too few scenes for grouped OOF")
    classes = np.asarray([0, 1, 2], dtype=np.int64)
    probability = np.zeros((len(y), len(classes)), dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    for fold, (train_index, test_index) in enumerate(
        GroupKFold(args.folds).split(x, y, groups=group)
    ):
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=args.seed + fold,
                    ),
                ),
            ]
        )
        model.fit(x[train_index], y[train_index])
        local_probability = model.predict_proba(x[test_index])
        model_classes = model.named_steps["model"].classes_
        for column, label in enumerate(model_classes):
            probability[test_index, int(label)] = local_probability[:, column]
        harm_weight, threshold, train_gate = choose_gate_rule(
            model.predict_proba(x[train_index]),
            base[train_index],
            source[train_index],
        )
        # Reorder train probabilities if sklearn emitted a different class order.
        train_probability = np.zeros((len(train_index), 3), dtype=np.float64)
        for column, label in enumerate(model_classes):
            train_probability[:, int(label)] = model.predict_proba(x[train_index])[:, column]
        harm_weight, threshold, train_gate = choose_gate_rule(
            train_probability, base[train_index], source[train_index]
        )
        score = probability[test_index, 1] - harm_weight * probability[test_index, 2]
        opened = score >= threshold
        final = np.where(opened, source[test_index], base[test_index])
        fold_records.append(
            {
                "fold": fold,
                "train_scene_count": int(len(np.unique(group[train_index]))),
                "test_scene_count": int(len(np.unique(group[test_index]))),
                "test_row_count": int(len(test_index)),
                "harm_weight": harm_weight,
                "threshold": threshold,
                "train_gate": train_gate,
                "test_baseline_accuracy": float(base[test_index].mean()),
                "test_source_accuracy": float(source[test_index].mean()),
                "test_gated_accuracy": float(final.mean()),
                "test_gain": float(final.mean() - base[test_index].mean()),
                "test_open_rate": float(opened.mean()),
                "test_rescue": int((~base[test_index] & final).sum()),
                "test_harm": int((base[test_index] & ~final).sum()),
                "test_indices": test_index.tolist(),
                "test_open": opened.tolist(),
            }
        )

    oof_open = np.zeros(len(y), dtype=bool)
    for fold in fold_records:
        oof_open[np.asarray(fold.pop("test_indices"), dtype=np.int64)] = np.asarray(
            fold.pop("test_open"), dtype=bool
        )
    final = np.where(oof_open, source, base)
    rescue_harm_mask = y != 0
    rescue_auc = (
        float(roc_auc_score((y[rescue_harm_mask] == 1).astype(int), probability[rescue_harm_mask, 1]))
        if int(rescue_harm_mask.sum()) and len(np.unique(y[rescue_harm_mask])) == 2
        else None
    )
    harm_auc = (
        float(roc_auc_score((y[rescue_harm_mask] == 2).astype(int), probability[rescue_harm_mask, 2]))
        if int(rescue_harm_mask.sum()) and len(np.unique(y[rescue_harm_mask])) == 2
        else None
    )
    gain = float(final.mean() - base.mean())
    ci_low, ci_high = scene_bootstrap_gain(
        group, base, final, seed=args.seed, replicates=args.bootstrap_replicates
    )
    effect = []
    rescue_rows = x[y == 1]
    harm_rows = x[y == 2]
    if len(rescue_rows) and len(harm_rows):
        pooled = np.sqrt((rescue_rows.var(axis=0) + harm_rows.var(axis=0)) / 2.0 + 1.0e-12)
        standardized = (rescue_rows.mean(axis=0) - harm_rows.mean(axis=0)) / pooled
        for index in np.argsort(np.abs(standardized))[::-1][:20]:
            effect.append(
                {
                    "feature": feature_names[index],
                    "rescue_minus_harm_standardized_difference": float(standardized[index]),
                    "rescue_mean": float(rescue_rows[:, index].mean()),
                    "harm_mean": float(harm_rows[:, index].mean()),
                }
            )

    payload = {
        "schema": "nav3r-v180-candidate-abstention-feasibility/v1",
        "status": "passed",
        "role": "official_hm3d_train_scene_grouped_mechanism_audit",
        "formal_hm3d_validation_touched": False,
        "teacher_features_used_at_deployment": False,
        "source": "frozen_v171_embedded_in_v178_step0_source_panel",
        "labels_sha256": sha256_file(args.labels),
        "records_sha256": sha256_file(args.records),
        "row_count": int(len(y)),
        "scene_count": int(len(np.unique(group))),
        "feature_count": int(x.shape[1]),
        "feature_names": feature_names,
        "class_counts": {
            "neutral": int((y == 0).sum()),
            "rescue": int((y == 1).sum()),
            "harm": int((y == 2).sum()),
        },
        "raw_source": {
            "baseline_online_action_accuracy": float(base.mean()),
            "source_online_action_accuracy": float(source.mean()),
            "source_minus_baseline": float(source.mean() - base.mean()),
            "rescue": int((~base & source).sum()),
            "harm": int((base & ~source).sum()),
            "candidate_change_rate": float(np.mean(candidate_changed)),
        },
        "scene_grouped_oof_gate": {
            "online_action_accuracy": float(final.mean()),
            "gain_over_baseline": gain,
            "gain_scene_cluster_bootstrap_95ci": [ci_low, ci_high],
            "rescue": int((~base & final).sum()),
            "harm": int((base & ~final).sum()),
            "net_rescue": int((~base & final).sum() - (base & ~final).sum()),
            "open_rate": float(oof_open.mean()),
            "rescue_vs_harm_auc": rescue_auc,
            "harm_vs_rescue_auc": harm_auc,
            "folds": fold_records,
        },
        "largest_rescue_harm_feature_differences": effect,
        "interpretation_gate": {
            "oof_gain_positive": gain > 0.0,
            "oof_rescue_exceeds_harm": int((~base & final).sum()) > int((base & ~final).sum()),
            "scene_ci_low_positive": ci_low > 0.0,
            "rescue_harm_auc_above_0_6": rescue_auc is not None and rescue_auc > 0.60,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["scene_grouped_oof_gate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
