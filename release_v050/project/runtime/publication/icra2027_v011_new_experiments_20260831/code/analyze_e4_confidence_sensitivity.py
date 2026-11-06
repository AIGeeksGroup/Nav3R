#!/usr/bin/env python3
"""Audit and summarize the preregistered E4 confidence-channel intervention."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Iterable


ARMS = ("natural", "valid_one", "global_constant", "valid_shuffle")
DATASETS = {
    "HM3D": ("hm3d/HM3D/metrics.json", "hm3d/confidence_audit.jsonl", 6),
    "7scenes": ("external/7scenes/metrics.json", "external/confidence_audit.jsonl", 18),
    "NRGBD": ("external/NRGBD/metrics.json", "external/confidence_audit.jsonl", 9),
}
METRICS = ("raw_acc", "raw_comp", "metric_acc", "metric_comp", "raw_nc", "metric_nc")
ERROR_METRICS = {"raw_acc", "raw_comp", "metric_acc", "metric_comp"}
REFERENCE_TOLERANCE = 1.0e-3
BOOTSTRAP_SEED = 20260831
BOOTSTRAP_REPLICATES = 10000
SMOKE_COUNTS = {"HM3D": 1, "7scenes": 1, "NRGBD": 1}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(payload: dict[str, Any], dataset: str) -> list[dict[str, Any]]:
    result = payload.get("scenes") if dataset == "HM3D" else payload.get("per_scene")
    if not isinstance(result, list):
        raise RuntimeError(f"{dataset}: missing per-sequence records")
    return result


def index_rows(payload: dict[str, Any], dataset: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows(payload, dataset):
        identity = str(row["scene_id"])
        if identity in indexed:
            raise RuntimeError(f"{dataset}: duplicate scene_id {identity}")
        indexed[identity] = row
    return indexed


def percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_bootstrap_ci(values: list[float]) -> list[float]:
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(values)
    samples = [
        statistics.fmean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(BOOTSTRAP_REPLICATES)
    ]
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def read_audit(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                row["_line_number"] = line_number
                records.append(row)
    return records


def audit_gate(
    arm: str,
    records: list[dict[str, Any]],
    expected_count: int,
) -> dict[str, Any]:
    expected_intervention = "none" if arm == "natural" else arm
    changed = [float(row["valid_changed_fraction"]) for row in records]
    gates = {
        "record_count_exact": len(records) == expected_count,
        "intervention_exact": all(
            row.get("intervention") == expected_intervention for row in records
        ),
        "valid_support_nonempty": all(int(row.get("valid_count", 0)) > 0 for row in records),
        "invalid_support_zero": all(
            float(row.get("invalid_max_abs_after", float("inf"))) == 0.0
            for row in records
        ),
    }
    if arm == "natural":
        gates["natural_exact"] = all(value == 0.0 for value in changed) and all(
            float(row["valid_mean_before"]) == float(row["valid_mean_after"])
            for row in records
        )
    elif arm == "valid_one":
        gates["valid_values_exact"] = all(
            float(row["valid_mean_after"]) == 1.0 for row in records
        )
        gates["intervention_realized"] = any(value > 0.0 for value in changed)
    elif arm == "global_constant":
        gates["constant_exact"] = all(
            float(row["global_constant"]) == 0.5
            and float(row["valid_mean_after"]) == 0.5
            for row in records
        )
        gates["intervention_realized"] = any(value > 0.0 for value in changed)
    else:
        gates["shuffle_seed_exact"] = all(
            int(row["shuffle_seed"]) == BOOTSTRAP_SEED for row in records
        )
        gates["shuffle_multiset_preserved"] = all(
            int(row["shuffle_multiset_preserved"]) == 1 for row in records
        )
        gates["shuffle_mean_preserved"] = all(
            abs(float(row["valid_mean_before"]) - float(row["valid_mean_after"]))
            <= 1.0e-6
            for row in records
        )
        gates["intervention_realized"] = any(value > 0.0 for value in changed)
    return {
        "gates": gates,
        "mean_valid_changed_fraction": statistics.fmean(changed) if changed else None,
        "minimum_valid_changed_fraction": min(changed) if changed else None,
        "maximum_valid_changed_fraction": max(changed) if changed else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scope", choices=("smoke", "formal"), required=True)
    parser.add_argument("--reference-hm3d", type=Path, required=True)
    parser.add_argument("--reference-7scenes", type=Path, required=True)
    parser.add_argument("--reference-nrgbd", type=Path, required=True)
    parser.add_argument("--expected-weight-sha256", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    references = {
        "HM3D": args.reference_hm3d,
        "7scenes": args.reference_7scenes,
        "NRGBD": args.reference_nrgbd,
    }
    expected_counts = (
        SMOKE_COUNTS
        if args.scope == "smoke"
        else {key: value[2] for key, value in DATASETS.items()}
    )
    loaded: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ARMS}
    file_hashes: dict[str, str] = {}
    gates: dict[str, bool] = {}
    audit_results: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}

    for arm in ARMS:
        for dataset, (metrics_rel, audit_rel, _) in DATASETS.items():
            expected_count = expected_counts[dataset]
            metrics_path = args.root / arm / metrics_rel
            payload = read_json(metrics_path)
            indexed = index_rows(payload, dataset)
            loaded[arm][dataset] = indexed
            file_hashes[str(metrics_path)] = sha256(metrics_path)
            gates[f"{arm}_{dataset}_count_exact"] = len(indexed) == expected_count
            if dataset != "HM3D":
                gates[f"{arm}_{dataset}_weight_exact"] = (
                    payload.get("weights_sha256") == args.expected_weight_sha256
                )

        hm3d_audit = read_audit(args.root / arm / DATASETS["HM3D"][1])
        external_audit_all = read_audit(args.root / arm / DATASETS["7scenes"][1])
        seven_count = expected_counts["7scenes"]
        nrgbd_count = expected_counts["NRGBD"]
        if len(external_audit_all) != seven_count + nrgbd_count:
            external_7scenes: list[dict[str, Any]] = []
            external_nrgbd: list[dict[str, Any]] = []
        else:
            external_7scenes = external_audit_all[:seven_count]
            external_nrgbd = external_audit_all[seven_count:]
        for dataset, audit_rows in (
            ("HM3D", hm3d_audit),
            ("7scenes", external_7scenes),
            ("NRGBD", external_nrgbd),
        ):
            audit = audit_gate(arm, audit_rows, expected_counts[dataset])
            audit_results[arm][dataset] = audit
            gates[f"{arm}_{dataset}_audit"] = all(audit["gates"].values())

    natural_support: dict[str, list[int]] = {}
    natural_means: dict[str, list[float]] = {}
    for dataset in DATASETS:
        source = (
            read_audit(args.root / "natural" / DATASETS["HM3D"][1])
            if dataset == "HM3D"
            else read_audit(args.root / "natural" / DATASETS["7scenes"][1])
        )
        if dataset == "7scenes":
            source = source[: expected_counts["7scenes"]]
        elif dataset == "NRGBD":
            source = source[expected_counts["7scenes"] :]
        natural_support[dataset] = [int(row["valid_count"]) for row in source]
        natural_means[dataset] = [float(row["valid_mean_before"]) for row in source]
        for arm in ARMS[1:]:
            arm_source = (
                read_audit(args.root / arm / DATASETS["HM3D"][1])
                if dataset == "HM3D"
                else read_audit(args.root / arm / DATASETS["7scenes"][1])
            )
            if dataset == "7scenes":
                arm_source = arm_source[: expected_counts["7scenes"]]
            elif dataset == "NRGBD":
                arm_source = arm_source[expected_counts["7scenes"] :]
            gates[f"{arm}_{dataset}_support_matches_natural"] = (
                [int(row["valid_count"]) for row in arm_source]
                == natural_support[dataset]
            )
            gates[f"{arm}_{dataset}_before_mean_matches_natural"] = all(
                abs(float(row["valid_mean_before"]) - expected) <= 1.0e-6
                for row, expected in zip(arm_source, natural_means[dataset])
            ) and len(arm_source) == len(natural_means[dataset])

    reference_audit: dict[str, Any] = {}
    for dataset, path in references.items():
        reference = index_rows(read_json(path), dataset)
        natural = loaded["natural"][dataset]
        if args.scope == "formal":
            identity_gate = set(reference) == set(natural)
            identity_policy = "exact_full_panel"
        else:
            identity_gate = set(natural).issubset(reference)
            identity_policy = "smoke_subset_of_frozen_full_panel"
        deviations = [
            abs(float(natural[identity][metric]) - float(reference[identity][metric]))
            for identity in sorted(set(reference) & set(natural))
            for metric in METRICS
        ]
        max_abs = max(deviations) if deviations else float("inf")
        reference_audit[dataset] = {
            "path": str(path),
            "sha256": sha256(path),
            "identity_policy": identity_policy,
            "identity_gate": identity_gate,
            "natural_identity_count": len(natural),
            "reference_identity_count": len(reference),
            "maximum_absolute_metric_drift": max_abs,
            "tolerance": REFERENCE_TOLERANCE,
        }
        gates[f"natural_{dataset}_reproduces_archived"] = (
            identity_gate and max_abs <= REFERENCE_TOLERANCE
        )

    comparisons: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for arm in ARMS[1:]:
        comparisons[arm] = {}
        for dataset in DATASETS:
            natural = loaded["natural"][dataset]
            treated = loaded[arm][dataset]
            identity_exact = set(natural) == set(treated)
            gates[f"{arm}_{dataset}_identity_exact"] = identity_exact
            metric_summary: dict[str, Any] = {}
            for metric in METRICS:
                deltas = [
                    float(treated[identity][metric]) - float(natural[identity][metric])
                    for identity in sorted(natural)
                ]
                summary = {
                    "count": len(deltas),
                    "signed_mean_delta": statistics.fmean(deltas),
                    "mean_absolute_delta": statistics.fmean(abs(value) for value in deltas),
                    "median_delta": statistics.median(deltas),
                    "maximum_absolute_delta": max(abs(value) for value in deltas),
                    "changed_count_at_1e-12": sum(abs(value) > 1.0e-12 for value in deltas),
                    "paired_bootstrap_95ci_signed_mean": paired_bootstrap_ci(deltas),
                    "lower_is_better": metric in ERROR_METRICS,
                }
                metric_summary[metric] = summary
                csv_rows.append({"arm": arm, "dataset": dataset, "metric": metric, **summary})
            comparisons[arm][dataset] = {
                "identity_exact": identity_exact,
                "metrics": metric_summary,
            }

    output = {
        "schema": "nav3r-icra2027-v011-e4-confidence-sensitivity/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "scope": args.scope,
        "interpretation": (
            "Frozen-model inference sensitivity only: differences show dependence on the "
            "continuous confidence channel, not a matched-training causal performance gain."
        ),
        "fixed": {
            "arms": list(ARMS),
            "datasets": expected_counts,
            "weight_sha256": args.expected_weight_sha256,
            "global_constant": 0.5,
            "shuffle_seed": BOOTSTRAP_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "reference_tolerance": REFERENCE_TOLERANCE,
        },
        "gates": gates,
        "reference_natural_reproduction": reference_audit,
        "confidence_input_audits": audit_results,
        "comparisons_to_natural": comparisons,
        "input_metric_sha256s": file_hashes,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = [
        "# E4 六通道连续置信度输入干预结果",
        "",
        f"完整性状态：`{output['status']}`。本实验只解释冻结模型的输入敏感性。",
        "",
        "| 干预 | 数据集 | Raw Acc Δ | Raw Comp Δ | Metric Acc Δ | Metric Comp Δ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS[1:]:
        for dataset in DATASETS:
            metrics = comparisons[arm][dataset]["metrics"]
            lines.append(
                f"| {arm} | {dataset} | {metrics['raw_acc']['signed_mean_delta']:+.6f} "
                f"| {metrics['raw_comp']['signed_mean_delta']:+.6f} "
                f"| {metrics['metric_acc']['signed_mean_delta']:+.6f} "
                f"| {metrics['metric_comp']['signed_mean_delta']:+.6f} |"
            )
    lines.extend(
        [
            "",
            "说明：误差指标越低越好；表中是干预组减自然置信度组。即使出现改善，",
            "也不能解释为该干预优于原模型，因为权重是在自然连续置信度下训练的，",
            "本实验没有 matched retraining。",
            "",
        ]
    )
    args.output_markdown.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": output["status"], "failed_gates": [k for k, v in gates.items() if not v]}))
    if output["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
