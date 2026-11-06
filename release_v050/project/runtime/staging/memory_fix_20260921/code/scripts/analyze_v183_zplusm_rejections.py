#!/usr/bin/env python3
"""Describe ZPlusM update rejections in completed ObjectNav records."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any


def rows_under(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]


def reason_group(reason: Any) -> str:
    text = str(reason or "accepted")
    if "metric residual gate failed" in text:
        return "metric_residual_gate_failed"
    if "insufficient_scale_matches" in text:
        return "insufficient_scale_matches"
    if text.startswith("ValueError"):
        return "other_value_error"
    return text[:160]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = rows_under(args.records_root)
    accepted = 0
    rejected = 0
    by_phase: dict[str, Counter[str]] = defaultdict(Counter)
    by_action: dict[str, Counter[str]] = defaultdict(Counter)
    by_episode: list[dict[str, Any]] = []
    rejection_examples: dict[str, dict[str, Any]] = {}
    rejection_streaks: Counter[int] = Counter()
    for row in rows:
        episode_accepted = 0
        episode_rejected = 0
        current_streak = 0
        for action in row.get("action_trace") or []:
            response = (
                action.get("scan_update")
                if action.get("phase") == "initial_scan"
                else action.get("navigation_point_update")
            ) or {}
            runtime = response.get("zplusm_runtime") or {}
            flag = runtime.get("zplusm_update_accepted")
            if flag is None:
                continue
            group = reason_group(runtime.get("zplusm_update_rejected_reason"))
            phase = str(action.get("phase"))
            action_name = str(action.get("action"))
            if bool(flag):
                accepted += 1
                episode_accepted += 1
                by_phase[phase]["accepted"] += 1
                by_action[action_name]["accepted"] += 1
                if current_streak:
                    rejection_streaks[current_streak] += 1
                    current_streak = 0
            else:
                rejected += 1
                episode_rejected += 1
                current_streak += 1
                by_phase[phase][group] += 1
                by_action[action_name][group] += 1
                rejection_examples.setdefault(
                    group,
                    {
                        "identity_sha256": row.get("identity_sha256"),
                        "step": action.get("step"),
                        "phase": phase,
                        "action": action_name,
                        "runtime": runtime,
                    },
                )
        if current_streak:
            rejection_streaks[current_streak] += 1
        by_episode.append(
            {
                "identity_sha256": row.get("identity_sha256"),
                "accepted": episode_accepted,
                "rejected": episode_rejected,
                "rate": episode_accepted / max(1, episode_accepted + episode_rejected),
            }
        )
    total = accepted + rejected
    output = {
        "schema": "nav3r-v183-zplusm-rejection-diagnostic/v1",
        "episode_count": len(rows),
        "accepted": accepted,
        "rejected": rejected,
        "valid_attempts": total,
        "acceptance_rate": accepted / max(1, total),
        "by_phase": {key: dict(value) for key, value in sorted(by_phase.items())},
        "by_action": {key: dict(value) for key, value in sorted(by_action.items())},
        "rejection_streak_histogram": {
            str(key): value for key, value in sorted(rejection_streaks.items())
        },
        "minimum_episode_rate": min(row["rate"] for row in by_episode),
        "median_episode_rate": sorted(row["rate"] for row in by_episode)[len(by_episode) // 2],
        "episodes_below_090": sum(row["rate"] < 0.90 for row in by_episode),
        "rejection_examples": rejection_examples,
        "per_episode": by_episode,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
