from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any


LOWER_IS_BETTER = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
HIGHER_IS_BETTER = ("raw_nc", "metric_nc")


def _step(name: str) -> int:
    match = re.fullmatch(r"step(\d+)", name)
    if match is None:
        raise ValueError(f"candidate name must be step<N>, got {name!r}")
    return int(match.group(1))


def _candidates(report: dict[str, Any]) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for candidate in report.get("candidates", []):
        step = _step(str(candidate["name"]))
        if step in result:
            raise ValueError(f"duplicate candidate step{step}")
        metrics = candidate.get("metrics", {})
        required = set(LOWER_IS_BETTER) | set(HIGHER_IS_BETTER)
        missing = sorted(required - set(metrics))
        if missing:
            raise ValueError(f"step{step} is missing metrics: {missing}")
        result[step] = {key: float(metrics[key]) for key in required}
    if not result:
        raise ValueError("report has no candidates")
    return result


def _relative_improvement(reference: float, changed: float, *, higher: bool) -> float:
    denominator = max(abs(reference), 1e-12)
    return (changed - reference) / denominator if higher else (reference - changed) / denominator


def diagnose(
    reference_report: dict[str, Any],
    changed_report: dict[str, Any],
    *,
    reference_weight: float,
    changed_weight: float,
) -> dict[str, Any]:
    if changed_weight <= reference_weight:
        raise ValueError("changed_weight must be greater than reference_weight")
    reference = _candidates(reference_report)
    changed = _candidates(changed_report)
    if set(reference) != set(changed):
        raise ValueError(
            "reports must contain the same checkpoint grid: "
            f"reference={sorted(reference)}, changed={sorted(changed)}"
        )

    paired: list[dict[str, Any]] = []
    improvements: dict[str, list[float]] = {
        key: [] for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER)
    }
    for step in sorted(reference):
        per_metric: dict[str, float] = {}
        for key in LOWER_IS_BETTER:
            value = _relative_improvement(reference[step][key], changed[step][key], higher=False)
            improvements[key].append(value)
            per_metric[key] = value
        for key in HIGHER_IS_BETTER:
            value = _relative_improvement(reference[step][key], changed[step][key], higher=True)
            improvements[key].append(value)
            per_metric[key] = value
        paired.append(
            {
                "step": step,
                "relative_improvement": per_metric,
                "raw_nc_reference": reference[step]["raw_nc"],
                "raw_nc_changed": changed[step]["raw_nc"],
            }
        )

    summary: dict[str, Any] = {}
    for key, values in improvements.items():
        summary[key] = {
            "mean_relative_improvement": statistics.fmean(values),
            "median_relative_improvement": statistics.median(values),
            "improved_checkpoint_count": sum(value > 0.0 for value in values),
            "matched_checkpoint_count": len(values),
        }

    raw_nc = summary["raw_nc"]
    raw_acc = summary["raw_acc"]
    raw_comp = summary["raw_comp"]
    eligible_count = sum(
        bool(candidate.get("eligible"))
        for candidate in changed_report.get("candidates", [])
    )
    negative_alignment = (
        raw_nc["mean_relative_improvement"] < 0.0
        and raw_nc["improved_checkpoint_count"] <= len(paired) / 2
    )
    accuracy_tradeoff = (
        changed_report.get("selected") is None
        and eligible_count == 0
        and raw_acc["improved_checkpoint_count"] == 0
        and raw_comp["improved_checkpoint_count"] == len(paired)
        and raw_nc["mean_relative_improvement"] > 0.0
    )
    if negative_alignment:
        conclusion = "training_proxy_misaligned_with_evaluator_raw_nc"
        recommendation = (
            "Do not increase the scalar normal weight again. Replace the corresponding-pixel "
            "normal proxy with an evaluator-aligned objective."
        )
    elif accuracy_tradeoff:
        conclusion = "scalar_normal_weight_trades_away_raw_accuracy_without_gate_pass"
        recommendation = (
            "Do not increase the scalar normal weight again. Restore the reference normal weight "
            "and change the one-sided coverage term to a bidirectional Chamfer term so the next "
            "single-variable pilot directly optimizes both prioritized Raw Accuracy and Raw Completeness."
        )
    else:
        conclusion = "alignment_not_disproved"
        recommendation = (
            "Keep the current objective and use other gate evidence to choose the next single variable."
        )
    return {
        "status": "complete",
        "comparison": {
            "reference_surface_normal_weight": reference_weight,
            "changed_surface_normal_weight": changed_weight,
            "only_intended_change": "surface_normal_weight",
            "matched_checkpoint_steps": sorted(reference),
        },
        "paired_checkpoints": paired,
        "summary": summary,
        "changed_report_gate_result": {
            "selected": changed_report.get("selected"),
            "eligible_candidate_count": eligible_count,
        },
        "conclusion": conclusion,
        "recommendation": recommendation,
        "official_test_set_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose whether a stronger training normal proxy improves evaluator NC."
    )
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--changed-report", type=Path, required=True)
    parser.add_argument("--reference-weight", type=float, required=True)
    parser.add_argument("--changed-weight", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(
        json.loads(args.reference_report.read_text(encoding="utf-8")),
        json.loads(args.changed_report.read_text(encoding="utf-8")),
        reference_weight=args.reference_weight,
        changed_weight=args.changed_weight,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
