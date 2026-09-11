#!/usr/bin/env python3
"""Read-only post-hoc diagnosis for the frozen Habitat v5 policy panel."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SEEDS = ("seed42", "seed123", "seed777")


def iter_plan_episodes(plan: dict[str, Any]):
    for scene in plan["scenes"]:
        yield from scene["episodes"]


def identity_key(episode: dict[str, Any]) -> tuple[Any, ...]:
    return (
        episode["scene_id"],
        episode.get("annotation_episode_id"),
        episode.get("sub_episode_id"),
        episode.get("time_step"),
        episode.get("stable_observation_index"),
        episode.get("object_category"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    episodes = {identity_key(item): item for item in iter_plan_episodes(plan)}
    records = [
        json.loads(line)
        for line in args.records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_identity: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        by_identity[record["logged_decision_identity_sha256"]][record["policy"]] = record

    agreement = Counter()
    ensemble_equals = Counter()
    corrections = Counter()
    majority_success = 0
    confidence_success = 0
    majority_ground_correct = 0
    confidence_ground_correct = 0
    all_different = 0
    details = []
    for episode in episodes.values():
        policy = episode["policy"]
        seed_candidates = [int(policy[name]["candidate_id"]) for name in SEEDS]
        counts = Counter(seed_candidates)
        count_shape = tuple(sorted(counts.values(), reverse=True))
        agreement[str(count_shape)] += 1
        ensemble_candidate = int(policy["ensemble"]["candidate_id"])
        for name in SEEDS:
            if ensemble_candidate == int(policy[name]["candidate_id"]):
                ensemble_equals[name] += 1

        identity_sha = next(
            digest
            for digest, group in by_identity.items()
            if json.loads(group["baseline"]["logged_decision_identity"])
            == {
                "annotation_episode_id": episode.get("annotation_episode_id"),
                "object_category": episode.get("object_category"),
                "scene_id": episode["scene_id"],
                "stable_observation_index": episode.get("stable_observation_index"),
                "sub_episode_id": episode.get("sub_episode_id"),
                "time_step": episode.get("time_step"),
            }
        )
        group = by_identity[identity_sha]
        baseline_success = int(group["baseline"]["success"])
        ensemble_success = int(group["ensemble"]["success"])
        for name in SEEDS:
            seed_success = int(group[name]["success"])
            if seed_success > baseline_success:
                corrections[f"{name}_corrects_baseline"] += 1
            if seed_success < baseline_success:
                corrections[f"{name}_breaks_baseline"] += 1
        if ensemble_success > baseline_success:
            corrections["ensemble_corrects_baseline"] += 1
        if ensemble_success < baseline_success:
            corrections["ensemble_breaks_baseline"] += 1

        top_count = max(counts.values())
        if top_count >= 2:
            selected_candidate = min(
                candidate for candidate, count in counts.items() if count == top_count
            )
            selected_seed = next(
                name
                for name in SEEDS
                if int(policy[name]["candidate_id"]) == selected_candidate
            )
        else:
            all_different += 1
            selected_seed = max(
                SEEDS,
                key=lambda name: (float(policy[name]["ground_margin"]), name),
            )
        confidence_seed = max(
            SEEDS,
            key=lambda name: (float(policy[name]["ground_margin"]), name),
        )
        majority_success += int(group[selected_seed]["success"])
        confidence_success += int(group[confidence_seed]["success"])
        majority_ground_correct += int(policy[selected_seed]["ground_correct"])
        confidence_ground_correct += int(policy[confidence_seed]["ground_correct"])
        details.append(
            {
                "identity_sha256": identity_sha,
                "seed_candidates": dict(zip(SEEDS, seed_candidates)),
                "ensemble_candidate": ensemble_candidate,
                "majority_or_confidence_seed": selected_seed,
                "highest_margin_seed": confidence_seed,
            }
        )

    sample_count = len(episodes)
    payload = {
        "schema": "nav3r-habitat-ensemble-diagnosis/v1",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "post_hoc_only": True,
        "independent_confirmation": False,
        "warning": (
            "These counterfactuals use the completed v5 panel only for diagnosis; "
            "they must not be reported as an independent acceptance result."
        ),
        "sample_count": sample_count,
        "seed_candidate_agreement_count": dict(agreement),
        "all_three_seed_candidates_different_count": all_different,
        "ensemble_candidate_equals_seed_count": dict(ensemble_equals),
        "success_corrections_vs_baseline": dict(corrections),
        "diagnostic_counterfactual": {
            "majority_then_highest_margin_sr": majority_success / sample_count,
            "majority_then_highest_margin_ground_accuracy": majority_ground_correct
            / sample_count,
            "highest_margin_seed_sr": confidence_success / sample_count,
            "highest_margin_seed_ground_accuracy": confidence_ground_correct
            / sample_count,
        },
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "details"}))


if __name__ == "__main__":
    main()
