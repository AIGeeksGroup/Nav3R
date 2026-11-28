#!/usr/bin/env python3
"""Fail-closed audit for the short v49 PTv3-only ranker smoke run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    gates = {
        "official_hm3d_train_only": report.get("official_hm3d_train_only") is True,
        "formal_validation_untouched": report.get("formal_hm3d_validation_touched") is False,
        "mtu3d_not_loaded_or_trained": report.get("mtu3d_loaded_or_trained") is False,
        "ptv3_backbone_not_loaded_or_trained": (
            report.get("ptv3_backbone_loaded_or_trained") is False
        ),
        "cached_frozen_ptv3_read_only": (
            report.get("frozen_cached_ptv3_features_read_only") is True
        ),
        "ranker_parameters_changed": (
            report.get("selected_ranker_state_changed_from_initialization") is True
        ),
        "optimizer_and_nonzero_gradients_present": (
            int(report.get("optimizer_steps", 0)) > 0
            and int(report.get("nonzero_ranker_gradient_steps", 0)) > 0
        ),
        "checkpoint_selection_did_not_use_controls": (
            report.get("checkpoint_selection_uses_controls") is False
        ),
        "strict_scene_disjoint_information_gate_passed": bool(
            report["best_selection"]["strict_information_gate"]["passed"]
        ),
    }
    output = {
        "schema": "nav3r-ptv3-ranker-smoke-audit/v49",
        "status": "pass" if all(gates.values()) else "fail",
        "report": str(args.report.resolve()),
        "best_step": int(report["best_step"]),
        "selection_conditions": report["best_selection"]["conditions"],
        "paired_causal_effects": report["best_selection"]["paired_causal_effects"],
        "gates": gates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
