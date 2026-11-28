#!/usr/bin/env python3
"""Post-hoc diagnosis of v176 without selecting another model or threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_objectnav_v176_advantage_probe import (
    extract,
    fit_full_ensemble,
    threshold_report,
)


def distribution(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p10": float(np.quantile(values, 0.10)),
        "median": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
    }


def standardized_difference(positive: np.ndarray, negative: np.ndarray) -> float:
    pooled = np.sqrt((positive.var() + negative.var()) / 2.0)
    if pooled < 1.0e-12:
        return 0.0
    return float((positive.mean() - negative.mean()) / pooled)


def panel_feature_diagnosis(
    features: np.ndarray, labels: np.ndarray, names: list[str]
) -> dict[str, Any]:
    output = {}
    for index, name in enumerate(names):
        rescue = features[labels == 1, index]
        harm = features[labels == -1, index]
        neutral = features[labels == 0, index]
        output[name] = {
            "rescue": distribution(rescue),
            "harm": distribution(harm),
            "neutral": distribution(neutral),
            "rescue_minus_harm_standardized": standardized_difference(
                rescue, harm
            ),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    if not (
        report.get("schema") == "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172"
        and analysis.get("schema")
        == "nav3r-objectnav-v176-advantage-separability-probe/v1"
        and report.get("formal_hm3d_validation_touched") is False
        and analysis.get("formal_hm3d_validation_touched") is False
    ):
        raise RuntimeError("v176 post-hoc diagnosis provenance failed")

    train_panel = report["v172_always_open_bounded_source_training_probe"]
    heldout_panel = report["v172_always_open_bounded_source_selection"]
    train_x, train_y, train_scenes, train_ids = extract(train_panel)
    heldout_x, heldout_y, heldout_scenes, heldout_ids = extract(heldout_panel)
    if set(train_ids) & set(heldout_ids) or set(train_scenes) & set(heldout_scenes):
        raise RuntimeError("v176 post-hoc train/heldout separation failed")
    names = list(analysis["feature_names"])
    name_to_index = {name: index for index, name in enumerate(names)}

    candidate_reports = {}
    for candidate in analysis["train_scene_oof_candidates"]:
        indices = [name_to_index[name] for name in candidate["feature_names"]]
        probability = fit_full_ensemble(
            candidate["kind"], indices, train_x, train_y, heldout_x
        )
        threshold = float(candidate["threshold_selection"]["threshold"])
        candidate_reports[candidate["name"]] = threshold_report(
            probability, heldout_y, threshold
        )

    raw_train = {
        "activated": int(len(train_y)),
        "rescue": int(sum(train_y == 1)),
        "harm": int(sum(train_y == -1)),
        "neutral": int(sum(train_y == 0)),
        "net_rescue_minus_harm": int(sum(train_y == 1) - sum(train_y == -1)),
        "accuracy_gain": float((sum(train_y == 1) - sum(train_y == -1)) / len(train_y)),
    }
    raw_heldout = {
        "activated": int(len(heldout_y)),
        "rescue": int(sum(heldout_y == 1)),
        "harm": int(sum(heldout_y == -1)),
        "neutral": int(sum(heldout_y == 0)),
        "net_rescue_minus_harm": int(
            sum(heldout_y == 1) - sum(heldout_y == -1)
        ),
        "accuracy_gain": float(
            (sum(heldout_y == 1) - sum(heldout_y == -1)) / len(heldout_y)
        ),
    }
    selected_name = analysis["selected_candidate_from_train_scene_oof_only"]
    selected_heldout = candidate_reports[selected_name]
    selected_improves_raw = bool(
        selected_heldout["net_rescue_minus_harm"]
        > raw_heldout["net_rescue_minus_harm"]
        and selected_heldout["harm"] < raw_heldout["harm"]
    )
    confidence_heldout = candidate_reports["confidence_linear"]
    confidence_abstains_usefully = bool(
        confidence_heldout["net_rescue_minus_harm"]
        > raw_heldout["net_rescue_minus_harm"]
        and confidence_heldout["harm"] < raw_heldout["harm"]
    )
    output = {
        "schema": "nav3r-objectnav-v176-advantage-probe-failure-diagnosis/v1",
        "status": "complete",
        "role": "posthoc_descriptive_failure_diagnosis_not_model_or_threshold_selection",
        "formal_hm3d_validation_touched": False,
        "teacher_labels_used_only_for_retrospective_rescue_harm_diagnosis": True,
        "raw_always_open": {"train": raw_train, "heldout_train": raw_heldout},
        "fixed_train_oof_candidates_on_heldout_train": candidate_reports,
        "selected_candidate_improves_over_always_open_on_heldout_train": selected_improves_raw,
        "confidence_features_abstain_usefully_on_heldout_train": confidence_abstains_usefully,
        "train_feature_distributions": panel_feature_diagnosis(
            train_x, train_y, names
        ),
        "heldout_train_feature_distributions": panel_feature_diagnosis(
            heldout_x, heldout_y, names
        ),
        "root_cause": (
            "The exported confidence/coverage statistics do not provide an "
            "out-of-scene abstention advantage over the always-open bounded "
            "source. The original feasibility boolean admitted the always-open "
            "null and therefore is insufficient to approve gate training."
        ),
        "next_required_evidence": [
            "candidate-local observation count and recency",
            "cross-view semantic agreement and reconstruction uncertainty",
            "agreement between point support and the proposed candidate residual",
            "bounded-source on-policy official-train states rather than frozen-v171 states",
        ],
        "v176_gate_training_approved": False,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
