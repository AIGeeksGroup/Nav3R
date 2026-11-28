#!/usr/bin/env python3
"""Fail-closed audit for the first real v44 MTU3D bridge run."""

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
        "training_report_passed": report.get("status") == "pass",
        "official_train_only": report.get("official_hm3d_train_only") is True,
        "formal_validation_untouched": (
            report.get("formal_hm3d_validation_touched") is False
        ),
        "controls_not_trained_or_selected": (
            report.get("controls_used_for_training") is False
            and report.get("controls_used_for_checkpoint_selection") is False
        ),
        "external_not_trained_or_selected": (
            report.get("external_used_for_training_or_checkpoint_selection")
            is False
        ),
        "frozen_integrity": all(report["frozen_integrity"].values()),
        "strict_bridge_gate": bool(
            report["final_causal_evaluation"]["strict_bridge_gate"]["passed"]
        ),
        "ptv3_zero_exact_baseline": bool(
            report["final_causal_evaluation"]["strict_bridge_gate"][
                "ptv3_zero_exact_cached_baseline_every_record"
            ]
        ),
    }
    output = {
        "schema": "nav3r-mtu3d-ptv3-ranker-bridge-smoke-audit/v52",
        "status": "pass" if all(gates.values()) else "fail",
        "report": str(args.report.resolve()),
        "best_step": report["best_step"],
        "final_causal_evaluation": report["final_causal_evaluation"],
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
