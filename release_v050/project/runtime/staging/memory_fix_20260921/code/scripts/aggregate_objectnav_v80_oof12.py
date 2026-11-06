#!/usr/bin/env python3
"""Aggregate the untouched folds 1-4 of the two-stage ObjectNav v80 bridge."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


SEEDS = (42, 123, 777)
FOLDS = (1, 2, 3, 4)
BOOTSTRAP_SAMPLES = 5000
CONTROL_SEED = 2026081702
CONDITIONS = (
    "baseline",
    "correct",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
)
PRIMARY_CONTROLS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
)
PHASE1_HYPERPARAMETERS = {
    "steps": 1500,
    "selection_interval": 125,
    "selection_scene_count": 29,
    "maximum_decisions_per_scene": 5,
    "bridge_learning_rate": 2e-4,
    "gate_learning_rate": 1e-3,
    "ranking_weight": 0.5,
    "ranking_margin": 0.20,
    "point_aux_weight": 1.0,
    "semantic_aux_weight": 1.0,
    "ground_loss_weight": 1.0,
    "decision_loss_weight": 1.0,
    "checkpoint_selection": "joint_ground_loss",
    "defer_external_causal_evaluation": True,
}
PHASE2_HYPERPARAMETERS = {
    "steps": 750,
    "selection_interval": 50,
    "selection_scene_count": 29,
    "maximum_decisions_per_scene": 5,
    "bridge_learning_rate": 5e-3,
    "gate_learning_rate": 5e-4,
    "ranking_weight": 1.0,
    "ranking_margin": 0.20,
    "point_aux_weight": 0.0,
    "semantic_aux_weight": 0.0,
    "ground_loss_weight": 1.0,
    "decision_loss_weight": 1.0,
    "checkpoint_selection": "joint_ground_loss",
    "defer_external_causal_evaluation": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_equal(actual: Mapping[str, Any], expected: Mapping[str, Any], name: str) -> None:
    for key, value in expected.items():
        if actual.get(key) != value:
            raise RuntimeError(
                f"{name} hyperparameter drift: {key}={actual.get(key)!r}, "
                f"expected {value!r}"
            )


def interval(values: np.ndarray, seed: int) -> dict[str, Any]:
    if values.ndim != 1 or not len(values):
        raise ValueError("scene-bootstrap input must be a nonempty vector")
    generator = np.random.default_rng(seed)
    indices = generator.integers(
        0, len(values), size=(BOOTSTRAP_SAMPLES, len(values))
    )
    samples = values[indices].mean(axis=1)
    low, high = np.percentile(samples, (2.5, 97.5))
    return {
        "low": float(low),
        "high": float(high),
        "samples": BOOTSTRAP_SAMPLES,
        "unit": "scene_mean",
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    output = {
        "record_count": len(records),
        "scene_count": len({str(row["scene"]) for row in records}),
        "mean_loss": float(np.mean([float(row["loss"]) for row in records])),
        "ground_accuracy": float(
            np.mean([float(row["ground_correct"]) for row in records])
        ),
        "decision_accuracy": float(
            np.mean([float(row["decision_correct"]) for row in records])
        ),
        "joint_accuracy": float(
            np.mean([float(row["joint_correct"]) for row in records])
        ),
    }
    semantic = [row for row in records if "semantic_aux_ground_correct" in row]
    if semantic:
        output.update(
            {
                "semantic_aux_object_sample_count": len(semantic),
                "semantic_aux_object_ground_accuracy": float(
                    np.mean(
                        [float(row["semantic_aux_ground_correct"]) for row in semantic]
                    )
                ),
                "semantic_aux_object_ground_loss": float(
                    np.mean([float(row["semantic_aux_ground_loss"]) for row in semantic])
                ),
            }
        )
    return output


def paired_effect(
    correct: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    if len({str(row["identity"]) for row in correct}) != len(correct):
        raise RuntimeError("correct OOF records contain duplicate identities")
    if len({str(row["identity"]) for row in comparison}) != len(comparison):
        raise RuntimeError("comparison OOF records contain duplicate identities")
    good = {str(row["identity"]): row for row in correct}
    bad = {str(row["identity"]): row for row in comparison}
    if set(good) != set(bad):
        raise RuntimeError("OOF causal conditions have different identities")
    by_scene: dict[str, list[tuple[float, float, float, float]]] = {}
    for identity in sorted(good):
        first, second = good[identity], bad[identity]
        if first["scene"] != second["scene"]:
            raise RuntimeError("paired OOF records have different scenes")
        by_scene.setdefault(str(first["scene"]), []).append(
            (
                float(second["loss"] - first["loss"]),
                float(first["ground_correct"] - second["ground_correct"]),
                float(first["joint_correct"] - second["joint_correct"]),
                float(
                    first["ground_prediction"] != second["ground_prediction"]
                    or first["decision_prediction"] != second["decision_prediction"]
                ),
            )
        )
    values = np.asarray(
        [
            np.asarray(by_scene[scene], dtype=np.float64).mean(axis=0)
            for scene in sorted(by_scene)
        ],
        dtype=np.float64,
    )
    return {
        "scene_count": len(values),
        "loss_advantage": float(values[:, 0].mean()),
        "loss_advantage_scene_bootstrap_ci95": interval(values[:, 0], seed),
        "ground_gain": float(values[:, 1].mean()),
        "ground_gain_scene_bootstrap_ci95": interval(values[:, 1], seed + 1),
        "joint_gain": float(values[:, 2].mean()),
        "joint_gain_scene_bootstrap_ci95": interval(values[:, 2], seed + 2),
        "prediction_change_rate": float(values[:, 3].mean()),
        "prediction_change_scene_bootstrap_ci95": interval(values[:, 3], seed + 3),
    }


def _load_records(
    phase2: Path, report: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    declared = report.get("final_causal_records")
    if not isinstance(declared, dict):
        raise RuntimeError("phase2 report lacks final causal records")
    path = Path(str(declared["path"]))
    if not path.is_file():
        path = phase2 / "final_causal_records.jsonl"
    if sha256_file(path) != declared.get("sha256"):
        raise RuntimeError("phase2 causal-record SHA drifted")
    records = {condition: [] for condition in CONDITIONS}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            condition = str(row.pop("condition"))
            if condition not in records:
                raise RuntimeError(f"unknown v80 causal condition: {condition}")
            records[condition].append(row)
    expected_count = int(report["external_rows"])
    external_scenes = {str(scene) for scene in report["external_scenes"]}
    identity_reference: set[str] | None = None
    for condition, values in records.items():
        if len(values) != expected_count:
            raise RuntimeError(f"{condition} external record count drifted")
        identities = {str(row["identity"]) for row in values}
        if len(identities) != len(values):
            raise RuntimeError(f"{condition} contains duplicate identities")
        if {str(row["scene"]) for row in values} != external_scenes:
            raise RuntimeError(f"{condition} record/external scene mismatch")
        if identity_reference is None:
            identity_reference = identities
        elif identities != identity_reference:
            raise RuntimeError("causal conditions have different identities")
    return records


def load_fold(root: Path, seed: int, fold: int) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    phase1 = root / f"phase1_v77_seed{seed}_fold{fold}"
    phase2 = root / f"phase2_v80_seed{seed}_fold{fold}"
    source_path = phase1 / "training_report.json"
    report_path = phase2 / "training_report.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if source.get("schema") != (
        "nav3r-mtu3d-ptv3-object-aware-semantic-attention-training/v77"
    ) or source.get("fusion_mode") != "objectnav_v77":
        raise RuntimeError("phase1 is not the fixed v77 bridge")
    if source.get("status") != "phase1_ready":
        raise RuntimeError("phase1 did not finish in phase1_ready state")
    for key, expected in {
        "controls_evaluated": False,
        "external_causal_evaluation_deferred": True,
        "external_fold_evaluated": False,
        "final_causal_evaluation": None,
        "final_causal_records": None,
    }.items():
        if source.get(key) != expected:
            raise RuntimeError(f"phase1 external isolation failed: {key}")
    _require_equal(
        source.get("training_hyperparameters", {}),
        PHASE1_HYPERPARAMETERS,
        "phase1",
    )
    source_adapter = phase1 / "best_adapter_v77.pt"
    if source.get("adapter_checkpoint_sha256") != sha256_file(source_adapter):
        raise RuntimeError("phase1 adapter/report SHA mismatch")

    if report.get("schema") != (
        "nav3r-mtu3d-ptv3-frozen-v77-semantic-channel-gate-training/v80"
    ) or report.get("fusion_mode") != "objectnav_v80":
        raise RuntimeError("phase2 is not the fixed v80 bridge")
    if report.get("status") not in {"pass", "fail"}:
        raise RuntimeError("phase2 did not complete its causal evaluation")
    if report.get("formal_hm3d_validation_touched") is not False:
        raise RuntimeError("phase2 touched formal HM3D validation")
    if report.get("controls_evaluated") is not True:
        raise RuntimeError("phase2 did not evaluate the fixed controls")
    if report.get("external_fold_evaluated") is not True:
        raise RuntimeError("phase2 did not evaluate its OOF external fold")
    if report.get("external_causal_evaluation_deferred") is not False:
        raise RuntimeError("phase2 incorrectly deferred its final evaluation")
    if report.get("final_causal_evaluation_role") != "external_scene_fold":
        raise RuntimeError("phase2 final role is not the external fold")
    if report.get("v80_step0_exact_selected_v77") is not True:
        raise RuntimeError("phase2 step0 did not exactly reproduce phase1")
    if report.get("v80_frozen_v77_source_report_sha256") != sha256_file(source_path):
        raise RuntimeError("phase2 source-report SHA mismatch")
    if report.get("v80_frozen_v77_source_adapter_sha256") != sha256_file(
        source_adapter
    ):
        raise RuntimeError("phase2 source-adapter SHA mismatch")
    _require_equal(
        report.get("training_hyperparameters", {}),
        PHASE2_HYPERPARAMETERS,
        "phase2",
    )
    protocol = report.get("split_protocol", {})
    if int(protocol.get("fold_count", -1)) != 5 or int(
        protocol.get("fold_index", -1)
    ) != fold:
        raise RuntimeError("phase2 fold protocol drifted")
    if report.get("split_protocol") != source.get("split_protocol"):
        raise RuntimeError("phase1/phase2 fold protocol differs")
    frozen = report.get("frozen_integrity", {})
    for key in (
        "mtu3d_state_unchanged",
        "point_ranker_state_unchanged_or_absent",
        "shared_point_free_task_adapter_state_unchanged",
        "v80_frozen_v77_base_state_unchanged_or_absent",
        "optimizer_steps_positive",
        "nonzero_bridge_gradient_steps_positive",
    ):
        if frozen.get(key) is not True:
            raise RuntimeError(f"phase2 frozen/optimization invariant failed: {key}")
    selected_trainable_change = frozen.get("trainable_bridge_state_changed")
    if selected_trainable_change is not (int(report["best_step"]) > 0):
        raise RuntimeError("phase2 selected-step/trainable-state provenance drifted")
    for key in (
        "cached_baseline_exact_on_selection",
        "controls_not_used_for_training_or_checkpoint_selection",
        "external_not_used_for_training_or_checkpoint_selection",
        "v80_step0_exact_selected_v77_or_not_applicable",
    ):
        if report.get("overall_gates", {}).get(key) is not True:
            raise RuntimeError(f"phase2 invariant failed: {key}")
    records = _load_records(phase2, report)
    audit = {
        "seed": seed,
        "fold": fold,
        "phase1_status": source["status"],
        "phase2_status": report["status"],
        "phase2_fold_causal_gate": bool(
            report["final_causal_evaluation"]["strict_bridge_gate"]["passed"]
        ),
        "phase2_trainable_update_selected": bool(selected_trainable_change),
        "phase1_report_sha256": sha256_file(source_path),
        "phase2_report_sha256": sha256_file(report_path),
        "phase2_adapter_sha256": report["adapter_checkpoint_sha256"],
    }
    return report, records, audit


def aggregate_seed(root: Path, seed: int) -> dict[str, Any]:
    combined = {condition: [] for condition in CONDITIONS}
    universe: set[str] | None = None
    external_sets: list[set[str]] = []
    fold_audits = []
    identity_by_fold: dict[str, list[str]] = {}
    for fold in FOLDS:
        report, records, audit = load_fold(root, seed, fold)
        current_universe = (
            set(map(str, report["training_scenes"]))
            | set(map(str, report["selection_scenes"]))
            | set(map(str, report["external_scenes"]))
        )
        if universe is None:
            universe = current_universe
        elif current_universe != universe:
            raise RuntimeError("formal folds use different scene universes")
        external = set(map(str, report["external_scenes"]))
        external_sets.append(external)
        identity_by_fold[str(fold)] = sorted(
            str(row["identity"]) for row in records["correct"]
        )
        for condition in CONDITIONS:
            combined[condition].extend(records[condition])
        fold_audits.append(audit)
    assert universe is not None
    external_union = set().union(*external_sets)
    excluded_development_scenes = universe - external_union
    formal_folds_disjoint = sum(map(len, external_sets)) == len(external_union)
    for condition, values in combined.items():
        if len({str(row["identity"]) for row in values}) != len(values):
            raise RuntimeError(f"{condition} repeats an identity across formal folds")
    conditions = {
        condition: summarize(values) for condition, values in combined.items()
    }
    paired = {
        condition: paired_effect(
            combined["correct"],
            combined[condition],
            seed=CONTROL_SEED + seed * 100 + index * 10,
        )
        for index, condition in enumerate(
            ("baseline", *CONDITIONS[2:]), start=1
        )
    }
    baseline_by_id = {
        str(row["identity"]): row for row in combined["baseline"]
    }
    ptv3_zero_exact = all(
        np.array_equal(
            np.asarray(row["valid_ground_logits"]),
            np.asarray(baseline_by_id[str(row["identity"])]["valid_ground_logits"]),
        )
        and np.array_equal(
            np.asarray(row["decision_logits"]),
            np.asarray(baseline_by_id[str(row["identity"])]["decision_logits"]),
        )
        for row in combined["ptv3_backbone_zero"]
    )
    correct = conditions["correct"]
    baseline = conditions["baseline"]
    gates = {
        "formal_folds_1_to_4_scene_disjoint": formal_folds_disjoint,
        "development_fold0_excluded_and_nonempty": bool(
            excluded_development_scenes
        ),
        "all_phase1_phase2_integrity_audits_passed": len(fold_audits) == 4,
        "correct_ground_gain_at_least_1pp_over_baseline": (
            correct["ground_accuracy"] - baseline["ground_accuracy"] >= 0.01
        ),
        "correct_joint_gain_at_least_half_pp_over_baseline": (
            correct["joint_accuracy"] - baseline["joint_accuracy"] >= 0.005
        ),
        "correct_loss_advantage_ci_low_above_zero_vs_baseline": (
            paired["baseline"]["loss_advantage_scene_bootstrap_ci95"]["low"]
            > 0.0
        ),
        "correct_ground_gain_at_least_1pp_primary_controls": all(
            correct["ground_accuracy"] - conditions[name]["ground_accuracy"]
            >= 0.01
            for name in PRIMARY_CONTROLS
        ),
        "primary_loss_advantage_scene_ci_low_above_zero": all(
            paired[name]["loss_advantage_scene_bootstrap_ci95"]["low"] > 0.0
            for name in PRIMARY_CONTROLS
        ),
        "primary_prediction_change_at_least_5pct": all(
            paired[name]["prediction_change_rate"] >= 0.05
            for name in PRIMARY_CONTROLS
        ),
        "correct_ground_gain_at_least_half_pp_coordinate_semantic_shuffle": all(
            correct["ground_accuracy"] - conditions[name]["ground_accuracy"]
            >= 0.005
            for name in ("coordinate_shuffle", "semantic_shuffle")
        ),
        "coordinate_semantic_shuffle_loss_advantage_ci_low_above_zero": all(
            paired[name]["loss_advantage_scene_bootstrap_ci95"]["low"] > 0.0
            for name in ("coordinate_shuffle", "semantic_shuffle")
        ),
        "correct_better_than_semantic_zero_in_loss_and_not_worse_in_joint": (
            paired["semantic_zero"]["loss_advantage_scene_bootstrap_ci95"]["low"]
            > 0.0
            and paired["semantic_zero"]["joint_gain"] >= 0.0
        ),
        "semantic_aux_correct_above_semantic_shuffle_by_1pp": (
            correct["semantic_aux_object_ground_accuracy"]
            - conditions["semantic_shuffle"][
                "semantic_aux_object_ground_accuracy"
            ]
            >= 0.01
        ),
        "ptv3_zero_logits_exact_cached_baseline": ptv3_zero_exact,
    }
    return {
        "seed": seed,
        "status": "pass" if all(gates.values()) else "fail",
        "scene_universe_count": len(universe),
        "formal_external_scene_count": len(external_union),
        "excluded_development_fold0_scene_count": len(
            excluded_development_scenes
        ),
        "excluded_development_fold0_scenes": sorted(
            excluded_development_scenes
        ),
        "record_count": len(combined["correct"]),
        "conditions": conditions,
        "paired_causal_effects": paired,
        "gates": gates,
        "fold_audits": fold_audits,
        "identity_by_fold": identity_by_fold,
    }


def _seed_statistics(seeds: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for condition in CONDITIONS:
        output[condition] = {}
        for metric in ("mean_loss", "ground_accuracy", "decision_accuracy", "joint_accuracy"):
            values = np.asarray(
                [float(seed["conditions"][condition][metric]) for seed in seeds.values()],
                dtype=np.float64,
            )
            output[condition][metric] = {
                "mean": float(values.mean()),
                "sample_std": float(values.std(ddof=1)),
                "seed_count": len(values),
            }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = {str(seed): aggregate_seed(args.root, seed) for seed in SEEDS}
    identity_consistent = all(
        seeds[str(seed)]["identity_by_fold"] == seeds[str(SEEDS[0])]["identity_by_fold"]
        for seed in SEEDS[1:]
    )
    gates = {
        "exact_predeclared_seeds_42_123_777": sorted(map(int, seeds))
        == list(SEEDS),
        "same_external_identities_across_seeds": identity_consistent,
        "every_seed_passed_aggregated_oof_causal_gate": all(
            value["status"] == "pass" for value in seeds.values()
        ),
    }
    output = {
        "schema": "nav3r-objectnav-v80-two-stage-train-oof12/v81",
        "status": "pass" if all(gates.values()) else "fail",
        "role": (
            "official_HM3D_train_scene_OOF_causal_evidence; not final Habitat "
            "ObjectNav SR/SPL evaluation"
        ),
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "development_fold0_excluded": True,
        "phase1_external_evaluation_deferred_until_phase2": True,
        "seeds": seeds,
        "seed_statistics": _seed_statistics(seeds),
        "gates": gates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
