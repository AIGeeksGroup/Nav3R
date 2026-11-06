#!/usr/bin/env python3
"""Compare a preserved ObjectNav rollout with a clean evidence-video replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status") != "complete":
                continue
            identity = str(record["identity_sha256"])
            if identity in records:
                raise RuntimeError(f"duplicate identity in {path}: {identity}")
            records[identity] = record
    return records


def max_abs_delta(left: list[Any], right: list[Any]) -> float | None:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return None
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preserved", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    preserved = read_records(args.preserved)
    replay = read_records(args.replay)
    if set(preserved) != set(replay):
        raise RuntimeError("preserved/replay identity sets differ")

    numeric_keys = (
        "success_010m",
        "spl_010m",
        "success_025m",
        "spl_025m",
        "soft_spl",
        "final_dtg_m",
        "path_length_m",
        "steps",
        "collisions",
    )
    comparisons: list[dict[str, Any]] = []
    for identity in sorted(preserved):
        old = preserved[identity]
        new = replay[identity]
        old_actions = [str(item["action"]) for item in old["action_trace"]]
        new_actions = [str(item["action"]) for item in new["action_trace"]]
        old_decisions = old["decision_trace"]
        new_decisions = new["decision_trace"]
        decision_logits_delta: float | None = None
        ground_logits_delta: float | None = None
        if len(old_decisions) == len(new_decisions):
            decision_logits_delta = max_abs_delta(
                [item["details"]["decision_logits"] for item in old_decisions],
                [item["details"]["decision_logits"] for item in new_decisions],
            )
            old_ground = [item["details"]["ground_logits"] for item in old_decisions]
            new_ground = [item["details"]["ground_logits"] for item in new_decisions]
            if all(len(a) == len(b) for a, b in zip(old_ground, new_ground)):
                ground_logits_delta = max(
                    max_abs_delta(a, b) or 0.0 for a, b in zip(old_ground, new_ground)
                )
        comparisons.append(
            {
                "identity_sha256": identity,
                "action_sequence_exact": old_actions == new_actions,
                "preserved_decision_count": len(old_decisions),
                "replay_decision_count": len(new_decisions),
                "decision_logits_max_abs_delta": decision_logits_delta,
                "ground_logits_max_abs_delta": ground_logits_delta,
                "numeric_deltas_replay_minus_preserved": {
                    key: float(new[key]) - float(old[key]) for key in numeric_keys
                },
                "preserved_video": old["video"],
                "replay_video": new["video"],
            }
        )

    report = {
        "schema": "nav3r-objectnav-rollout-replay-comparison/v150",
        "status": "compared",
        "purpose": "artifact-integrity repair only; replay is not a model change",
        "identity_set_exact": True,
        "episode_count": len(comparisons),
        "all_action_sequences_exact": all(
            item["action_sequence_exact"] for item in comparisons
        ),
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
