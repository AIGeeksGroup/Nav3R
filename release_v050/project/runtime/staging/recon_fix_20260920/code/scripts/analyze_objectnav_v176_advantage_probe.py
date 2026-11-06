#!/usr/bin/env python3
"""Train-only OOF probe for a deployment-visible v176 safe intervention gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CONTROL_SEED = 2026082118
FOLD_COUNT = 5
ENSEMBLE_SEEDS = (42, 123, 777)


def scene_fold(scene: str) -> int:
    digest = hashlib.sha256(f"{CONTROL_SEED}|{scene}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % FOLD_COUNT


def extract(panel: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rows = panel.get("v172_advantage_probe_records") or []
    if not rows:
        raise RuntimeError("advantage probe records are absent")
    names = list(rows[0].get("v172_advantage_probe_feature_names") or [])
    if len(names) != 19:
        raise RuntimeError("advantage feature topology drifted")
    features = []
    labels = []
    scenes = []
    identities = []
    for row in rows:
        if list(row.get("v172_advantage_probe_feature_names") or []) != names:
            raise RuntimeError("advantage feature names drifted across rows")
        rescue = bool(row.get("v172_rescue_label"))
        harm = bool(row.get("v172_harm_label"))
        if rescue and harm:
            raise RuntimeError("a row cannot be both rescue and harm")
        vector = np.asarray(row["v172_advantage_probe_features"], dtype=np.float64)
        if vector.shape != (19,) or not np.isfinite(vector).all():
            raise RuntimeError("invalid advantage feature vector")
        features.append(vector)
        labels.append(1 if rescue else (-1 if harm else 0))
        scenes.append(str(row["scene"]))
        identities.append(str(row["identity"]))
    return (
        np.stack(features),
        np.asarray(labels, dtype=np.int64),
        scenes,
        identities,
    )


class LinearGate(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.output = nn.Linear(width, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(inputs).squeeze(-1)


class MLPGate(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.down = nn.Linear(width, 16)
        self.output = nn.Linear(16, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(F.gelu(self.down(inputs))).squeeze(-1)


def normalize_fit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1.0e-6] = 1.0
    return center, scale


def fit_gate(
    kind: str,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    if not ({-1, 0, 1} >= set(labels.tolist())):
        raise RuntimeError("invalid advantage labels")
    if sum(labels == 1) < 2 or sum(labels == -1) < 2:
        raise RuntimeError("fit split lacks rescue or harm examples")
    center, scale = normalize_fit(features)
    x = torch.as_tensor((features - center) / scale, dtype=torch.float32)
    y = torch.as_tensor(labels == 1, dtype=torch.float32)
    counts = {value: max(int(sum(labels == value)), 1) for value in (-1, 0, 1)}
    weights = np.asarray(
        [
            1.0 / counts[1]
            if value == 1
            else (2.0 / counts[-1] if value == -1 else 0.05 / counts[0])
            for value in labels
        ],
        dtype=np.float32,
    )
    weights *= len(weights) / weights.sum()
    w = torch.as_tensor(weights)
    torch.manual_seed(seed)
    model: nn.Module = LinearGate(x.shape[1]) if kind == "linear" else MLPGate(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1.0e-3)
    model.train()
    for _ in range(1200):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, weight=w)
        loss.backward()
        optimizer.step()
    return model.eval(), center, scale


@torch.no_grad()
def probabilities(
    model: nn.Module, features: np.ndarray, center: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    x = torch.as_tensor((features - center) / scale, dtype=torch.float32)
    return torch.sigmoid(model(x)).cpu().numpy().astype(np.float64)


def threshold_report(probability: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    active = probability >= threshold
    rescue = int(sum(active & (labels == 1)))
    harm = int(sum(active & (labels == -1)))
    neutral = int(sum(active & (labels == 0)))
    return {
        "threshold": float(threshold),
        "activated": int(active.sum()),
        "rescue": rescue,
        "harm": harm,
        "neutral": neutral,
        "net_rescue_minus_harm": rescue - harm,
        "accuracy_gain": (rescue - harm) / len(labels),
    }


def choose_threshold(probability: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    candidates = np.unique(
        np.concatenate((np.linspace(0.01, 0.99, 99), probability))
    )
    reports = [threshold_report(probability, labels, value) for value in candidates]
    best = max(
        reports,
        key=lambda item: (
            item["net_rescue_minus_harm"],
            item["rescue"],
            -item["harm"],
            -item["neutral"],
            item["threshold"],
        ),
    )
    best["selected_using_train_scene_oof_only"] = True
    return best


def oof_candidate(
    name: str,
    kind: str,
    feature_indices: list[int],
    feature_names: list[str],
    features: np.ndarray,
    labels: np.ndarray,
    scenes: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    selected_features = features[:, feature_indices]
    fold_ids = np.asarray([scene_fold(scene) for scene in scenes], dtype=np.int64)
    prediction = np.full(len(labels), np.nan, dtype=np.float64)
    fold_reports = []
    for fold in range(FOLD_COUNT):
        fit = fold_ids != fold
        holdout = ~fit
        if not holdout.any():
            raise RuntimeError(f"empty train-only probe fold {fold}")
        ensemble = []
        for seed in ENSEMBLE_SEEDS:
            model, center, scale = fit_gate(
                kind, selected_features[fit], labels[fit], seed=seed
            )
            ensemble.append(
                probabilities(model, selected_features[holdout], center, scale)
            )
        prediction[holdout] = np.mean(np.stack(ensemble), axis=0)
        fold_reports.append(
            {
                "fold": fold,
                "fit_rows": int(fit.sum()),
                "holdout_rows": int(holdout.sum()),
                "holdout_rescue": int(sum(labels[holdout] == 1)),
                "holdout_harm": int(sum(labels[holdout] == -1)),
            }
        )
    if not np.isfinite(prediction).all():
        raise RuntimeError("incomplete OOF prediction")
    selected = choose_threshold(prediction, labels)
    return prediction, {
        "name": name,
        "kind": kind,
        "feature_names": [feature_names[index] for index in feature_indices],
        "threshold_selection": selected,
        "folds": fold_reports,
    }


def fit_full_ensemble(
    kind: str,
    feature_indices: list[int],
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
) -> np.ndarray:
    outputs = []
    for seed in ENSEMBLE_SEEDS:
        model, center, scale = fit_gate(
            kind, train_x[:, feature_indices], train_y, seed=seed
        )
        outputs.append(
            probabilities(model, test_x[:, feature_indices], center, scale)
        )
    return np.mean(np.stack(outputs), axis=0)


def clustered_bootstrap(
    probability: np.ndarray,
    labels: np.ndarray,
    scenes: list[str],
    threshold: float,
) -> dict[str, Any]:
    unique = sorted(set(scenes))
    by_scene = {
        scene: np.flatnonzero(np.asarray(scenes, dtype=object) == scene)
        for scene in unique
    }
    rng = np.random.default_rng(CONTROL_SEED)
    draws = []
    effects = np.where(labels == 1, 1.0, np.where(labels == -1, -1.0, 0.0))
    active = probability >= threshold
    for _ in range(10000):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_scene[str(scene)] for scene in sampled])
        draws.append(float(np.mean(effects[indices] * active[indices])))
    low, high = np.quantile(np.asarray(draws), (0.025, 0.975))
    return {
        "unit": "scene",
        "draws": 10000,
        "accuracy_gain_ci95": [float(low), float(high)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        prereg.get("schema") == "nav3r-objectnav-v176-advantage-probe-preregistration/v1"
        and prereg.get("created_before_probe_results") is True
        and prereg.get("candidate_models")
        == ["confidence_linear", "quality_linear", "full_linear", "full_mlp16"]
        and report.get("schema") == "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172"
        and report.get("formal_hm3d_validation_touched") is False
        and report.get("official_hm3d_train_only") is True
        and report.get("v172_onpolicy_label_acceptance", {}).get("passed") is True
    ):
        raise RuntimeError("v176 advantage probe provenance failed")
    train_panel = report.get("v172_always_open_bounded_source_training_probe") or {}
    selection_panel = report.get("v172_always_open_bounded_source_selection") or {}
    train_x, train_y, train_scenes, train_ids = extract(train_panel)
    selection_x, selection_y, selection_scenes, selection_ids = extract(selection_panel)
    names = list(
        train_panel["v172_advantage_probe_records"][0][
            "v172_advantage_probe_feature_names"
        ]
    )
    selection_names = list(
        selection_panel["v172_advantage_probe_records"][0][
            "v172_advantage_probe_feature_names"
        ]
    )
    if selection_names != names:
        raise RuntimeError("train/heldout-train advantage feature names drifted")
    if set(train_ids) & set(selection_ids):
        raise RuntimeError("train/heldout-train probe identity overlap")
    if set(train_scenes) & set(selection_scenes):
        raise RuntimeError("train/heldout-train probe scene overlap")

    index = {name: position for position, name in enumerate(names)}
    confidence_features = [
        index["active_mean_confidence"],
        index["confidence_at_baseline_choice"],
        index["confidence_at_early_choice"],
    ]
    quality_features = [
        index[name]
        for name in (
            "active_evidence_fraction",
            "active_mean_confidence",
            "active_mean_semantic_fraction",
            "point_fraction_at_baseline_choice",
            "point_fraction_at_early_choice",
            "confidence_at_baseline_choice",
            "confidence_at_early_choice",
            "semantic_fraction_at_baseline_choice",
            "semantic_fraction_at_early_choice",
        )
    ]
    specifications = [
        ("confidence_linear", "linear", confidence_features),
        ("quality_linear", "linear", quality_features),
        ("full_linear", "linear", list(range(len(names)))),
        ("full_mlp16", "mlp", list(range(len(names)))),
    ]
    candidates = []
    oof_probabilities: dict[str, np.ndarray] = {}
    feature_indices: dict[str, list[int]] = {}
    for name, kind, indices in specifications:
        oof, candidate = oof_candidate(
            name, kind, indices, names, train_x, train_y, train_scenes
        )
        candidates.append(candidate)
        oof_probabilities[name] = oof
        feature_indices[name] = indices
    selected = max(
        candidates,
        key=lambda item: (
            item["threshold_selection"]["net_rescue_minus_harm"],
            item["threshold_selection"]["rescue"],
            -item["threshold_selection"]["harm"],
            -item["threshold_selection"]["neutral"],
            item["name"],
        ),
    )
    selected_name = selected["name"]
    threshold = float(selected["threshold_selection"]["threshold"])
    selection_probability = fit_full_ensemble(
        selected["kind"],
        feature_indices[selected_name],
        train_x,
        train_y,
        selection_x,
    )
    heldout = threshold_report(selection_probability, selection_y, threshold)
    heldout["scene_cluster_bootstrap"] = clustered_bootstrap(
        selection_probability, selection_y, selection_scenes, threshold
    )
    feasible = bool(
        selected["threshold_selection"]["net_rescue_minus_harm"] > 0
        and heldout["net_rescue_minus_harm"] > 0
        and heldout["rescue"] > heldout["harm"]
    )
    output = {
        "schema": "nav3r-objectnav-v176-advantage-separability-probe/v1",
        "status": "passed",
        "role": "train_and_scene_disjoint_heldout_train_feasibility_not_navigation_evidence",
        "feature_names": list(train_panel["v172_advantage_probe_records"][0]["v172_advantage_probe_feature_names"]),
        "deployment_inputs_only": True,
        "teacher_labels_used_only_for_train_probe_targets": True,
        "teacher_labels_used_at_deployment": False,
        "formal_hm3d_validation_touched": False,
        "train": {
            "rows": len(train_y),
            "scenes": len(set(train_scenes)),
            "rescue": int(sum(train_y == 1)),
            "harm": int(sum(train_y == -1)),
            "neutral": int(sum(train_y == 0)),
        },
        "heldout_train": {
            "rows": len(selection_y),
            "scenes": len(set(selection_scenes)),
            "rescue": int(sum(selection_y == 1)),
            "harm": int(sum(selection_y == -1)),
            "neutral": int(sum(selection_y == 0)),
        },
        "train_scene_oof_candidates": candidates,
        "selected_candidate_from_train_scene_oof_only": selected_name,
        "selected_threshold_from_train_scene_oof_only": threshold,
        "heldout_train_single_evaluation": heldout,
        "deployable_rescue_harm_separability_candidate": feasible,
        "next_action": (
            "collect bounded-source official-train on-policy states before v176 training"
            if feasible
            else "do not train v176 gate; enrich the point/MTU3D interaction features first"
        ),
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
