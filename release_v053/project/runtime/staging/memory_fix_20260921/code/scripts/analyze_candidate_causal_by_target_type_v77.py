#!/usr/bin/env python3
"""Stratify frozen candidate-control results by object/frontier teacher type."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def analyze(
    records: list[dict[str, Any]], labels: list[dict[str, Any]]
) -> dict[str, Any]:
    label_by_identity = {
        f"{row['episode_identity_sha256']}:{int(row['decision_index'])}": row
        for row in labels
    }
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    by_condition: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        identity = str(record["identity"])
        if identity not in label_by_identity:
            raise RuntimeError(f"causal record lacks a teacher label: {identity}")
        condition = str(record["condition"])
        target_type = (
            "object"
            if int(label_by_identity[identity]["decision_label"]) == 1
            else "frontier"
        )
        slot = grouped.setdefault(condition, {}).setdefault(
            target_type,
            {"loss": [], "ground": [], "decision": [], "joint": [], "rows": {}},
        )
        if identity in slot["rows"]:
            raise RuntimeError(f"duplicate condition/identity: {condition}/{identity}")
        slot["loss"].append(float(record["loss"]))
        slot["ground"].append(int(record["ground_correct"]))
        slot["decision"].append(int(record["decision_correct"]))
        slot["joint"].append(int(record["joint_correct"]))
        slot["rows"][identity] = record

    for condition, targets in grouped.items():
        by_condition[condition] = {}
        for target_type, values in targets.items():
            summary = {
                "sample_count": len(values["loss"]),
                "mean_loss": float(np.mean(values["loss"])),
                "ground_accuracy": float(np.mean(values["ground"])),
                "decision_accuracy": float(np.mean(values["decision"])),
                "joint_accuracy": float(np.mean(values["joint"])),
            }
            semantic = [
                int(row["semantic_aux_ground_correct"])
                for row in values["rows"].values()
                if "semantic_aux_ground_correct" in row
            ]
            if semantic:
                summary["semantic_aux_ground_accuracy"] = float(np.mean(semantic))
                summary["semantic_aux_sample_count"] = len(semantic)
            by_condition[condition][target_type] = summary

    if "correct" not in grouped:
        raise RuntimeError("causal panel lacks the correct condition")
    paired: dict[str, dict[str, Any]] = {}
    for condition, targets in grouped.items():
        if condition == "correct":
            continue
        paired[condition] = {}
        for target_type in ("object", "frontier"):
            correct_rows = grouped["correct"].get(target_type, {}).get("rows", {})
            control_rows = targets.get(target_type, {}).get("rows", {})
            if set(correct_rows) != set(control_rows):
                raise RuntimeError(
                    f"paired identities drift for {condition}/{target_type}"
                )
            transitions = {
                "both_ground_correct": 0,
                "correct_only_ground_correct": 0,
                "control_only_ground_correct": 0,
                "neither_ground_correct": 0,
            }
            loss_advantages = []
            for identity in sorted(correct_rows):
                correct = correct_rows[identity]
                control = control_rows[identity]
                first = bool(correct["ground_correct"])
                second = bool(control["ground_correct"])
                key = (
                    "both_ground_correct"
                    if first and second
                    else "correct_only_ground_correct"
                    if first
                    else "control_only_ground_correct"
                    if second
                    else "neither_ground_correct"
                )
                transitions[key] += 1
                loss_advantages.append(float(control["loss"]) - float(correct["loss"]))
            paired[condition][target_type] = {
                "sample_count": len(correct_rows),
                **transitions,
                "net_ground_corrections": (
                    transitions["correct_only_ground_correct"]
                    - transitions["control_only_ground_correct"]
                ),
                "mean_correct_loss_advantage": float(np.mean(loss_advantages)),
            }

    return {
        "schema": "nav3r-candidate-causal-by-target-type/v77",
        "status": "pass",
        "conditions": by_condition,
        "paired_vs_correct": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(read_jsonl(args.records), read_jsonl(args.labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "pass", "output": str(args.output)}))


if __name__ == "__main__":
    main()

