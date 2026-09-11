#!/usr/bin/env python3
"""Panel-stratified baseline/correct meta-analysis fixed before v187 inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_objectnav_v183_v184_disjoint_meta import (
    METRICS,
    normalize_pairs,
    summarize,
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v183-main", type=Path, required=True)
    parser.add_argument("--v184", type=Path, required=True)
    parser.add_argument("--v187", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v183 = load(args.v183_main)
    v184 = load(args.v184)
    v187 = load(args.v187)
    prereg = load(args.preregistration)
    if not (
        v183.get("schema") == "nav3r-objectnav-v183-identity-fresh66-analysis/v1"
        and v184.get("schema") == "nav3r-objectnav-v184-confirmatory66-analysis/v1"
        and v187.get("schema") == "nav3r-objectnav-v187-state-synced-confirmatory66-analysis/v1"
        and v187.get("status") == "passed"
        and prereg.get("schema") == "nav3r-objectnav-v183-v184-v187-meta-preregistration/v1"
        and prereg.get("created_before_v187_results_were_inspected") is True
    ):
        raise RuntimeError("v183/v184/v187 meta-analysis source or protocol drifted")
    rows = (
        normalize_pairs(v183["pairs"], "v183")
        + normalize_pairs(v184["pairs"]["correct_vs_baseline"], "v184")
        + normalize_pairs(v187["pairs"], "v187")
    )
    identities = [row["identity_sha256"] for row in rows]
    if len(rows) != 198 or len(set(identities)) != 198:
        raise RuntimeError("three panels are not 198 episode-identity-disjoint rows")
    if {row["panel"] for row in rows} != {"v183", "v184", "v187"}:
        raise RuntimeError("three-panel identity labels drifted")
    output = {
        "schema": "nav3r-objectnav-v183-v184-v187-disjoint-panel-meta-analysis/v1",
        "status": "prospectively_fixed_before_v187_inspection_with_two_historical_panels",
        "panel_count": 3,
        "episode_count": 198,
        "episode_identity_sets_disjoint": True,
        "scene_count": len({row["scene_id"] for row in rows}),
        "panel_roles": {
            "v183": "historical first identity-fresh development panel",
            "v184": "historical second identity-fresh confirmatory panel",
            "v187": "third identity-fresh state-synchronized confirmation",
        },
        "source_status": {
            "v183_positive_small_gain": bool(v183["positive_small_gain_gate"]["passed"]),
            "v184_status": str(v184["status"]),
            "v184_failed_gates": list(v184["failed_gates"]),
            "v187_status": str(v187["status"]),
        },
        "correct_vs_baseline": {metric: summarize(rows, metric) for metric in METRICS},
        "interpretation": (
            "The v187 contribution and the three-panel analysis rule were fixed before "
            "v187 results were inspected. v183 and v184 remain historical panels, so this "
            "meta-analysis complements rather than replaces each panel's own gate status."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
