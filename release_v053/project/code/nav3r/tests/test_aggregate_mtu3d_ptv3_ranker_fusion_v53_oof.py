from __future__ import annotations

import json
from pathlib import Path

from scripts.aggregate_mtu3d_ptv3_ranker_fusion_v53_oof import (
    CONDITIONS,
    aggregate_seed,
)


def record(condition: str, fold: int) -> dict[str, object]:
    correct = condition == "correct"
    baseline_like = condition in {"baseline", "ptv3_backbone_zero"}
    return {
        "condition": condition,
        "identity": f"episode-{fold}:0",
        "scene": f"scene-{fold}",
        "loss": 0.1 if correct else 1.0,
        "ground_prediction": 1 if correct else 0,
        "decision_prediction": 1 if correct else 0,
        "ground_correct": int(correct),
        "decision_correct": int(correct),
        "joint_correct": int(correct),
        "valid_ground_logits": (
            [0.0, 1.0] if correct else [1.0, 0.0]
        ),
        "decision_logits": [1.0, 0.0] if baseline_like else [0.0, 1.0],
    }


def write_fold(root: Path, fold: int) -> None:
    path = root / "seed42" / f"fold{fold}"
    path.mkdir(parents=True)
    external = [f"scene-{fold}"]
    selection = [f"scene-{(fold + 1) % 5}"]
    training = [
        f"scene-{index}"
        for index in range(5)
        if index not in {fold, (fold + 1) % 5}
    ]
    records_path = path / "final_causal_records.jsonl"
    records_path.write_text(
        "".join(
            json.dumps(record(condition, fold)) + "\n"
            for condition in CONDITIONS
        ),
        encoding="utf-8",
    )
    report = {
        "status": "pass",
        "split_protocol": {"fold_index": fold},
        "training_scenes": training,
        "selection_scenes": selection,
        "external_scenes": external,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "frozen_integrity": {
            "mtu3d_state_unchanged": True,
            "point_ranker_state_unchanged": True,
            "trainable_bridge_state_changed": True,
            "optimizer_steps_positive": True,
            "nonzero_bridge_gradient_steps_positive": True,
        },
        "final_causal_evaluation_role": "external_scene_fold",
        "final_causal_evaluation": {
            "strict_bridge_gate": {"passed": True}
        },
        "final_causal_records": {"path": str(records_path)},
    }
    (path / "training_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )


def test_v53_aggregates_disjoint_external_folds_and_exact_zero(tmp_path: Path) -> None:
    for fold in range(5):
        write_fold(tmp_path, fold)
    output = aggregate_seed(tmp_path, 42, 5)
    assert output["status"] == "pass"
    assert output["scene_count"] == 5
    assert output["record_count"] == 5
    assert output["gates"]["ptv3_zero_logits_exact_cached_baseline"] is True
    assert output["gates"][
        "five_external_folds_scene_disjoint_and_exhaustive"
    ] is True
