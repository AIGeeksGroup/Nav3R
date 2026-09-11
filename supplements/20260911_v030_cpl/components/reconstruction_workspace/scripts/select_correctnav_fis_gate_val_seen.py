#!/usr/bin/env python3
"""Select the RGB geometry-gate margin on strictly paired val_seen episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.summarize_correctnav_fis_multiseed import (
    load_records,
    metrics,
    validate_evaluation_attestation,
    validate_evaluation_seed,
)

SELECTION_RULE = (
    "lexicographic G1: maximize SR, maximize SPL, minimize collision-per-step, "
    "minimize NE, maximize nDTW"
)
PLAN_SCHEMA = "nav3r-correctnav-fis-preregistered-val-seen-candidates/v1"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl_evidence(paths: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "path": str(Path(value).resolve()),
            "sha256": file_sha(Path(value)),
            "bytes": Path(value).stat().st_size,
        }
        for value in paths
    ]


def _verify_jsonl_evidence(
    paths: list[str], evidence: list[dict[str, Any]]
) -> None:
    if len(paths) != len(evidence):
        raise RuntimeError("gate source JSONL evidence count changed")
    for value, record in zip(paths, evidence):
        path = Path(value).resolve()
        if (
            str(path) != record.get("path")
            or not path.is_file()
            or path.stat().st_size != int(record.get("bytes", -1))
            or file_sha(path) != record.get("sha256")
        ):
            raise RuntimeError(f"gate source JSONL evidence changed: {path}")


def _load_preregistered_plan(spec: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    record = spec.get("preregistered_plan", {})
    path = Path(str(record.get("path", ""))).resolve()
    if not path.is_file() or file_sha(path) != record.get("sha256"):
        raise RuntimeError("gate preregistered candidate plan changed")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if (
        plan.get("schema") != PLAN_SCHEMA
        or plan.get("selection_split") != "val_seen"
        or plan.get("val_unseen_loaded") is not False
        or int(plan.get("fixed_protocol", {}).get("evaluation_seed", -1))
        != int(spec.get("evaluation_seed", -1))
    ):
        raise RuntimeError("gate preregistered candidate plan is invalid")
    expected = [
        {
            "name": str(candidate["name"]),
            "safety_margin_m": float(candidate["safety_margin_m"]),
        }
        for candidate in plan.get("gate_candidates", [])
    ]
    actual = [
        {
            "name": str(candidate["name"]),
            "safety_margin_m": float(candidate["safety_margin_m"]),
        }
        for candidate in spec.get("candidates", [])
    ]
    if actual != expected:
        raise RuntimeError("gate candidates differ from the preregistered plan")
    return path, plan


def validate_gate_selection_source_replay(
    payload: dict[str, Any], *, expected_episodes: int
) -> dict[str, Any]:
    if (
        int(payload.get("expected_episodes", -1)) != expected_episodes
        or payload.get("selection_split") != "val_seen"
        or payload.get("val_unseen_loaded") is not False
    ):
        raise RuntimeError("gate selection replay contract is invalid")
    source = payload.get("source_specification", {})
    source_path = Path(str(source.get("path", ""))).resolve()
    if (
        not source_path.is_file()
        or file_sha(source_path) != source.get("sha256")
    ):
        raise RuntimeError("gate source specification changed")
    spec = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        spec.get("schema")
        != "nav3r-correctnav-fis-val-seen-candidate-specification/v1"
        or spec.get("kind") != "geometry_gate"
        or spec.get("split") != "val_seen"
        or spec.get("val_unseen_loaded") is not False
        or int(spec.get("evaluation_seed", -1)) != int(payload["evaluation_seed"])
        or int(spec.get("num_shards", -1)) != int(payload["num_shards"])
    ):
        raise RuntimeError("replayed gate source specification is invalid")
    if payload.get("g0") != spec.get("g0"):
        raise RuntimeError("replayed gate G0 definition changed")
    plan_path, _ = _load_preregistered_plan(spec)
    _verify_jsonl_evidence(spec["g0"], payload.get("g0_source_jsonl", []))
    g0 = load_records([Path(path) for path in spec["g0"]], require_video=False)
    if len(g0) != expected_episodes:
        raise RuntimeError("replayed gate G0 episode count changed")
    reference = set(g0)
    g0_audit = validate_evaluation_attestation(
        g0, label="replayed val_seen G0", split="val_seen",
        policy_mode="single1", group_label="G0", model_seed=42,
        evaluation_seed=int(payload["evaluation_seed"]), fis_ablation="full",
        num_shards=int(payload["num_shards"]),
    )
    if g0_audit != payload.get("g0_evaluation_protocol_audit"):
        raise RuntimeError("replayed gate G0 protocol audit drifted")
    source_candidates = {
        str(candidate["name"]): candidate for candidate in spec["candidates"]
    }
    if set(source_candidates) != {
        str(candidate["name"]) for candidate in payload["candidates"]
    }:
        raise RuntimeError("replayed gate candidate set changed")
    for candidate in payload["candidates"]:
        original = source_candidates[str(candidate["name"])]
        if (
            float(candidate["safety_margin_m"])
            != float(original["safety_margin_m"])
            or candidate["g1"] != original["g1"]
        ):
            raise RuntimeError("replayed gate candidate definition changed")
        _verify_jsonl_evidence(original["g1"], candidate["source_jsonl"])
        records = load_records(
            [Path(path) for path in original["g1"]], require_video=False
        )
        if len(records) != expected_episodes or set(records) != reference:
            raise RuntimeError("replayed gate candidate is not fully paired")
        values = metrics(records)
        if set(values) != set(candidate["metrics"]) or any(
            (values[key] is None) != (candidate["metrics"][key] is None)
            or (
                values[key] is not None
                and not math.isclose(
                    float(values[key]), float(candidate["metrics"][key]),
                    rel_tol=0.0, abs_tol=1.0e-12,
                )
            )
            for key in values
        ):
            raise RuntimeError("replayed gate candidate metrics drifted")
        audit = validate_evaluation_attestation(
            records, label=f"replayed val_seen {candidate['name']}",
            split="val_seen", policy_mode="single1_zplusm",
            group_label=f"G1_{candidate['name']}", model_seed=42,
            evaluation_seed=int(payload["evaluation_seed"]),
            fis_ablation="full", num_shards=int(payload["num_shards"]),
        )
        if audit != candidate["evaluation_protocol_audit"]:
            raise RuntimeError("replayed gate candidate protocol audit drifted")
    ranking = validate_gate_selection_ranking(payload)
    return {
        "status": "passed",
        "candidate_count": ranking["candidate_count"],
        "episode_count": expected_episodes,
        "logical_shards": int(payload["num_shards"]),
        "source_jsonl_file_count": int(payload["num_shards"])
        * (1 + len(payload["candidates"])),
        "selected_candidate_name": ranking["selected_candidate_name"],
        "preregistered_plan_sha256": file_sha(plan_path),
    }


def gate_score(values: dict[str, Any]) -> list[float]:
    return [
        float(values["sr"]),
        float(values["spl"]),
        -float(values["collision_per_step_rate"]),
        -float(values["ne"]),
        float(values["ndtw"]),
    ]


def validate_gate_selection_ranking(payload: dict[str, Any]) -> dict[str, Any]:
    if (
        payload.get("schema")
        != "nav3r-correctnav-fis-val-seen-gate-selection/v1"
        or payload.get("selection_rule") != SELECTION_RULE
    ):
        raise RuntimeError("gate selection ranking contract is invalid")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError("gate selection has no candidates")
    names = [str(candidate.get("name", "")) for candidate in candidates]
    margins = [float(candidate["safety_margin_m"]) for candidate in candidates]
    if (
        "" in names or len(set(names)) != len(names)
        or len(set(margins)) != len(margins)
    ):
        raise RuntimeError("gate selection candidates are not unique")
    for candidate in candidates:
        score = gate_score(candidate["metrics"])
        recorded = candidate.get("selection_score")
        if (
            not isinstance(recorded, list)
            or len(recorded) != len(score)
            or any(
                not math.isclose(float(left), right, rel_tol=0.0, abs_tol=1.0e-12)
                for left, right in zip(recorded, score)
            )
        ):
            raise RuntimeError("gate candidate selection score drifted")
    expected = max(candidates, key=lambda row: tuple(row["selection_score"]))
    if payload.get("selected_candidate") != expected:
        raise RuntimeError("selected gate margin is not the ranking maximum")
    return {
        "status": "passed",
        "candidate_count": len(candidates),
        "selected_candidate_name": expected["name"],
        "selected_safety_margin_m": expected["safety_margin_m"],
        "selected_score": expected["selection_score"],
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specification", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=778)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.specification.read_text(encoding="utf-8"))
    if spec.get("split") != "val_seen" or spec.get("val_unseen_loaded") is not False:
        raise RuntimeError("gate selection must be isolated to val_seen")
    evaluation_seed = int(spec["evaluation_seed"])
    num_shards = int(spec["num_shards"])
    g0 = load_records([Path(path) for path in spec["g0"]], require_video=False)
    if len(g0) != args.expected_episodes:
        raise RuntimeError("G0 does not cover full val_seen")
    reference = set(g0)
    validate_evaluation_seed(g0, expected=evaluation_seed, label="val_seen G0")
    g0_protocol = validate_evaluation_attestation(
        g0, label="val_seen G0", split="val_seen", policy_mode="single1",
        group_label="G0", model_seed=42, evaluation_seed=evaluation_seed,
        fis_ablation="full", num_shards=num_shards,
    )
    rows = []
    for candidate in spec["candidates"]:
        records = load_records(
            [Path(path) for path in candidate["g1"]], require_video=False
        )
        if set(records) != reference:
            raise RuntimeError(
                f"gate margin {candidate['safety_margin_m']} is not strictly paired"
            )
        validate_evaluation_seed(
            records,
            expected=evaluation_seed,
            label=f"val_seen gate margin {candidate['safety_margin_m']}",
        )
        candidate_name = str(candidate["name"])
        protocol_audit = validate_evaluation_attestation(
            records, label=f"val_seen {candidate_name}", split="val_seen",
            policy_mode="single1_zplusm", group_label=f"G1_{candidate_name}",
            model_seed=42, evaluation_seed=evaluation_seed,
            fis_ablation="full", num_shards=num_shards,
        )
        values = metrics(records)
        score = gate_score(values)
        rows.append(
            {
                "name": candidate_name,
                "safety_margin_m": float(candidate["safety_margin_m"]),
                "metrics": values,
                "selection_score": score,
                "g1": candidate["g1"],
                "source_jsonl": jsonl_evidence(candidate["g1"]),
                "evaluation_protocol_audit": protocol_audit,
            }
        )
    if not rows:
        raise RuntimeError("gate specification contains no candidates")
    selected = max(rows, key=lambda row: tuple(row["selection_score"]))
    payload = {
        "schema": "nav3r-correctnav-fis-val-seen-gate-selection/v1",
        "status": "complete",
        "selection_split": "val_seen",
        "val_unseen_loaded": False,
        "evaluation_seed": evaluation_seed,
        "expected_episodes": args.expected_episodes,
        "strictly_paired": True,
        "num_shards": num_shards,
        "g0_evaluation_protocol_audit": g0_protocol,
        "selection_rule": SELECTION_RULE,
        "g0": spec["g0"],
        "g0_source_jsonl": jsonl_evidence(spec["g0"]),
        "selected_candidate": selected,
        "candidates": rows,
        "source_specification": {
            "path": str(args.specification.resolve()),
            "sha256": file_sha(args.specification),
        },
    }
    payload["selection_ranking_audit"] = validate_gate_selection_ranking(payload)
    payload["selection_source_replay_audit"] = (
        validate_gate_selection_source_replay(
            payload, expected_episodes=args.expected_episodes
        )
    )
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
