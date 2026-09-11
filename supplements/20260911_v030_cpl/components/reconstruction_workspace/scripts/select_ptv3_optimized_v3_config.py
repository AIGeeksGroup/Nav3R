#!/usr/bin/env python3
"""Select one optimized-v3 adapter configuration before multi-seed confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = (
    "mean_loss",
    "ground_accuracy",
    "decision_accuracy",
    "joint_accuracy",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("runtime/ptv3/optimized_v3_trials"),
    )
    parser.add_argument(
        "--status-root", type=Path, default=Path("runtime/ptv3/status")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/ptv3/status/optimized_v3_selected_config.json"),
    )
    parser.add_argument("--trial", action="append", default=[])
    args = parser.parse_args()

    trial_names = args.trial or [
        "gate35_aux1",
        "gate35_aux05",
        "gate20_aux1",
        "gate50_aux1",
        "gate75_aux1",
        "gate20_aux1_2ep",
        "gate20_aux0",
    ]
    candidates = []
    baseline = None
    for trial in trial_names:
        result_path = args.experiment_root / trial / "result.json"
        summary_path = args.status_root / f"optimized_v3_trial_{trial}.json"
        if not result_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"Incomplete optimized-v3 trial: {trial}")
        result = json.loads(result_path.read_text())
        trial_summary = json.loads(summary_path.read_text())
        if result["status"] != "passed" or trial_summary["status"] != "complete":
            raise RuntimeError(f"Trial did not pass: {trial}")
        current_baseline = result["best_validation"]["aggregate"]["baseline"]
        if baseline is None:
            baseline = current_baseline
        elif any(baseline[key] != current_baseline[key] for key in METRICS):
            raise RuntimeError("Trial baselines are not identical")

        learned = result["best_validation"]["aggregate"]["fused"]
        candidates.append(
            {
                "trial": trial,
                "scale_source": "learned_checkpoint_gate",
                "scale": None,
                "metrics": learned,
                "hyperparameters": trial_summary["hyperparameters"],
                "result": str(result_path),
            }
        )
        for scale, evaluation in result["fusion_scale_sweep"].items():
            candidates.append(
                {
                    "trial": trial,
                    "scale_source": "fixed_evaluation_scale",
                    "scale": float(scale),
                    "metrics": evaluation["aggregate"]["fused"],
                    "hyperparameters": trial_summary["hyperparameters"],
                    "result": str(result_path),
                }
            )

    assert baseline is not None
    # Require the calibrated candidate not to sacrifice loss, then select by
    # the task metrics in the same priority order used by checkpoint selection.
    non_regressing = [
        candidate
        for candidate in candidates
        if candidate["metrics"]["mean_loss"] <= baseline["mean_loss"]
    ]
    if not non_regressing:
        raise RuntimeError("Every optimized-v3 candidate regressed held-out loss")
    winner = max(
        non_regressing,
        key=lambda candidate: (
            candidate["metrics"]["joint_accuracy"],
            candidate["metrics"]["ground_accuracy"],
            candidate["metrics"]["decision_accuracy"],
            -candidate["metrics"]["mean_loss"],
        ),
    )
    if winner["scale"] is None:
        # A reproducible formal run needs an explicit inference scale.  Fall
        # back to the trial's starting scale when the learned-gate row wins.
        calibrated_scale = float(
            winner["hyperparameters"]["initial_fusion_scale"]
        )
    else:
        calibrated_scale = float(winner["scale"])

    deltas = {
        key: winner["metrics"][key] - baseline[key]
        for key in METRICS
    }
    formal_allowed = (
        deltas["joint_accuracy"] >= 3 / 320
        and deltas["mean_loss"] < 0
    )
    ranked = sorted(
        non_regressing,
        key=lambda candidate: (
            candidate["metrics"]["joint_accuracy"],
            candidate["metrics"]["ground_accuracy"],
            candidate["metrics"]["decision_accuracy"],
            -candidate["metrics"]["mean_loss"],
        ),
        reverse=True,
    )
    hp = winner["hyperparameters"]
    payload = {
        "schema": "nav3r-ptv3-optimized-v3-selection/v1",
        "status": "selected" if formal_allowed else "insufficient_improvement",
        "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
        "selected_trial": winner["trial"],
        "selected_scale_source": winner["scale_source"],
        "baseline": baseline,
        "selected_metrics": winner["metrics"],
        "selected_minus_baseline": deltas,
        "initial_fusion_scale": hp["initial_fusion_scale"],
        "calibrated_fusion_scale": calibrated_scale,
        "raw_fused_aux_loss_weight": hp["raw_fused_aux_loss_weight"],
        "adapter_lr": hp["adapter_lr"],
        "gate_lr": hp["gate_lr"],
        "steps": hp["steps"],
        "eval_every": 272,
        "train_decisions_per_scene": 64,
        "validation_decisions": 64,
        "formal_multiseed_allowed": formal_allowed,
        "top_candidates": ranked[:10],
        "selection_bias_note": (
            "The same five-scene held-out panel was used for this configuration "
            "selection. Multi-seed confirmation measures seed stability but is "
            "not a fresh hyperparameter-blind test set."
        ),
        "closed_loop_navigation_claim_allowed": False,
        "sr_spl_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
