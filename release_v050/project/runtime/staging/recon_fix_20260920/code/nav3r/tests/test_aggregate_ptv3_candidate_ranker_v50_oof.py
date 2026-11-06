from __future__ import annotations

from scripts.aggregate_ptv3_candidate_ranker_v50_oof import paired_effect


def row(identity: str, scene: str, *, loss: float, correct: int, prediction: int):
    return {
        "identity": identity,
        "scene": scene,
        "loss": loss,
        "correct": correct,
        "prediction": prediction,
        "target": 0,
        "valid_logits": [1.0, 0.0],
    }


def test_oof_pairing_is_scene_clustered_and_reports_causal_change() -> None:
    correct = [
        row("a", "s1", loss=0.1, correct=1, prediction=0),
        row("b", "s2", loss=0.2, correct=1, prediction=0),
    ]
    control = [
        row("a", "s1", loss=0.5, correct=0, prediction=1),
        row("b", "s2", loss=0.6, correct=0, prediction=1),
    ]
    for value in control:
        value["valid_logits"] = [0.0, 1.0]

    result = paired_effect(correct, control, seed=7)

    assert result["scene_count"] == 2
    assert result["loss_margin"] > 0.0
    assert result["top1_gain"] == 1.0
    assert result["prediction_change_rate"] == 1.0
    assert result["mean_paired_max_abs_logit_delta"] == 1.0
