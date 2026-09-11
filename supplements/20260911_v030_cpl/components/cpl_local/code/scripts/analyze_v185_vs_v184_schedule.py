#!/usr/bin/env python3
"""Pair the v185 translation schedule with historical v184 on identical episodes.

This is a post-hoc mechanism audit only.  It never selects a navigation model,
threshold, or episode from validation outcomes.  In particular, the
hypothetical translation cutoffs below are diagnostics and are not evaluation
settings.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from summarize_zplusm_runtime_v26 import runtimes


METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)


def load_records(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = str(row["identity_sha256"])
                if identity in rows:
                    raise RuntimeError(f"duplicate identity {identity} under {root}")
                rows[identity] = row
    if not rows:
        raise FileNotFoundError(f"no records found below {root}")
    return rows


def mean_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    values = list(rows)
    return {
        key: float(np.mean([float(row[key]) for row in values]))
        for key in METRICS
    }


def acceptance(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    updates = [update for row in rows for update in runtimes(row)]
    valid = [
        update
        for update in updates
        if update.get("zplusm_update_accepted") is not None
    ]
    phases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for update in valid:
        phases[str(update.get("_phase", "unknown"))].append(update)

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        accepted = sum(bool(item["zplusm_update_accepted"]) for item in group)
        return {
            "accepted": accepted,
            "rejected": len(group) - accepted,
            "attempted": len(group),
            "acceptance_rate": accepted / max(len(group), 1),
        }

    translation_bins = {
        "[0.00,0.05)": (0.00, 0.05),
        "[0.05,0.10)": (0.05, 0.10),
        "[0.10,0.20)": (0.10, 0.20),
        "[0.20,0.24)": (0.20, 0.24),
        "[0.24,0.26)": (0.24, 0.26),
        "[0.26,inf)": (0.26, float("inf")),
    }
    binned: dict[str, Any] = {}
    for name, (low, high) in translation_bins.items():
        group = [
            item
            for item in valid
            if low
            <= float(item.get("reconstruction_input_translation_m", 0.0))
            < high
        ]
        binned[name] = summarize(group)

    hypothetical: dict[str, Any] = {}
    for threshold in (0.05, 0.10, 0.15, 0.20, 0.24):
        navigation = [
            item
            for item in valid
            if item.get("_phase") == "navigation"
            and float(item.get("reconstruction_input_translation_m", 0.0))
            >= threshold
        ]
        hypothetical[f"translation_ge_{threshold:.2f}m"] = summarize(navigation)

    return {
        "combined": summarize(valid),
        "by_phase": {name: summarize(group) for name, group in sorted(phases.items())},
        "by_translation_bin": binned,
        "hypothetical_navigation_only": hypothetical,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v184-correct-root", type=Path, required=True)
    parser.add_argument("--v185-correct-root", type=Path, required=True)
    parser.add_argument("--v185-analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    analysis = json.loads(args.v185_analysis.read_text(encoding="utf-8"))
    identities = [str(row["identity_sha256"]) for row in analysis["pairs"]]
    if len(identities) != 24 or len(set(identities)) != 24:
        raise RuntimeError("v185 analysis must contain exactly 24 unique identities")

    v184_all = load_records(args.v184_correct_root)
    v185_all = load_records(args.v185_correct_root)
    missing = {
        "v184": sorted(set(identities) - set(v184_all)),
        "v185": sorted(set(identities) - set(v185_all)),
    }
    if any(missing.values()):
        raise RuntimeError(f"missing paired identities: {missing}")
    v184 = [v184_all[identity] for identity in identities]
    v185 = [v185_all[identity] for identity in identities]
    metrics184 = mean_metrics(v184)
    metrics185 = mean_metrics(v185)

    pairs = []
    # The Habitat driver environment is Python 3.9, before ``zip(strict=...)``.
    for identity, old, new in zip(identities, v184, v185):
        old_updates = acceptance([old])["combined"]
        new_updates = acceptance([new])["combined"]
        pairs.append(
            {
                "identity_sha256": identity,
                "scene_id": str(new["scene_id"]),
                "object_category": str(new["object_category"]),
                "v184_acceptance_rate": old_updates["acceptance_rate"],
                "v185_acceptance_rate": new_updates["acceptance_rate"],
                "v184_success_025m": float(old["success_025m"]),
                "v185_success_025m": float(new["success_025m"]),
                "v184_spl_025m": float(old["spl_025m"]),
                "v185_spl_025m": float(new["spl_025m"]),
                "v184_final_dtg_m": float(old["final_dtg_m"]),
                "v185_final_dtg_m": float(new["final_dtg_m"]),
            }
        )

    report = {
        "schema": "nav3r-v185-v184-identical-episode-schedule-audit/v1",
        "status": "passed",
        "role": "posthoc_mechanism_audit_not_model_or_threshold_selection",
        "episode_count": len(identities),
        "identity_sets_exact": True,
        "v184_metrics": metrics184,
        "v185_metrics": metrics185,
        "v185_minus_v184": {
            key: metrics185[key] - metrics184[key] for key in METRICS
        },
        "v184_reconstruction_acceptance": acceptance(v184),
        "v185_reconstruction_acceptance": acceptance(v185),
        "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
