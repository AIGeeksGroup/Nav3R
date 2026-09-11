#!/usr/bin/env python3
"""Strict three-seed A0-A7 supplemental ablations on val_seen only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.summarize_correctnav_fis_multiseed import (
    load_records,
    metrics,
    validate_evaluation_attestation,
)


SEEDS = (42, 123, 777)
ABLATIONS = tuple(f"A{index}" for index in range(8))
DEFINITIONS = {
    "A0": "CorrectNav RGB-only",
    "A1": "selected FIS checkpoint with depth only, slow_interval=1",
    "A2": "selected FIS checkpoint with point only, slow_interval=1",
    "A3": (
        "selected FIS checkpoint with depth+point refreshed every step "
        "(single-system diagnostic)"
    ),
    "A4": "selected complete Fast-in-Slow checkpoint with geometry gate",
    "A5": "pre-flywheel Fast-in-Slow checkpoint with geometry gate",
    "A6": (
        "selected complete Fast-in-Slow checkpoint with geometry gate disabled"
    ),
    "A7": (
        "selected complete Fast-in-Slow checkpoint with point tokens "
        "zero-masked and geometry gate retained"
    ),
}


def expected_protocol_contracts(
    *, selected_round: int, scheduler_name: str,
    selected_settings: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    if selected_round not in {0, 1} or not scheduler_name:
        raise RuntimeError("A0-A7 selected scheduler/flywheel metadata is invalid")
    selected_g2 = (
        "G2_flywheel1" if selected_round == 1 else f"G2_sft_{scheduler_name}"
    )
    selected_g3 = (
        "G3_flywheel1" if selected_round == 1 else f"G3_sft_{scheduler_name}"
    )
    required_settings = {
        "slow_interval", "confidence_threshold", "max_point_age",
        "safety_margin_m",
    }
    if set(selected_settings) != required_settings:
        raise RuntimeError("A0-A7 selected settings contract is incomplete")
    selected_slow = int(selected_settings["slow_interval"])
    selected_confidence = float(selected_settings["confidence_threshold"])
    selected_age = int(selected_settings["max_point_age"])
    selected_margin = float(selected_settings["safety_margin_m"])
    result = {name: {} for name in ABLATIONS}
    for seed in SEEDS:
        result["A0"][str(seed)] = {
            "policy_mode": "single1", "group_label": "G0",
            "model_seed": 42, "fis_ablation": "full",
        }
        result["A1"][str(seed)] = {
            "policy_mode": "fis_single1", "group_label": "A1_depth_only",
            "model_seed": seed, "fis_ablation": "depth_only",
        }
        result["A2"][str(seed)] = {
            "policy_mode": "fis_single1", "group_label": "A2_point_only",
            "model_seed": seed, "fis_ablation": "point_only",
        }
        result["A3"][str(seed)] = {
            "policy_mode": "fis_single1", "group_label": "A3_single_system",
            "model_seed": seed, "fis_ablation": "single_system",
        }
        result["A4"][str(seed)] = {
            "policy_mode": "fis_single1_zplusm", "group_label": selected_g3,
            "model_seed": seed, "fis_ablation": "full",
        }
        result["A5"][str(seed)] = {
            "policy_mode": "fis_single1_zplusm",
            "group_label": f"G3_sft_{scheduler_name}",
            "model_seed": seed, "fis_ablation": "full",
        }
        result["A6"][str(seed)] = {
            "policy_mode": "fis_single1", "group_label": selected_g2,
            "model_seed": seed, "fis_ablation": "full",
        }
        result["A7"][str(seed)] = {
            "policy_mode": "fis_single1_zplusm", "group_label": "A7_zero_point",
            "model_seed": seed, "fis_ablation": "zero_point",
        }
        for name, contract in result.items():
            row = contract[str(seed)]
            row.update(
                {
                    "slow_interval": (
                        4 if name == "A0" else 1
                        if name in {"A1", "A2", "A3"}
                        else selected_slow
                    ),
                    "confidence_threshold": (
                        0.45 if name == "A0" else selected_confidence
                    ),
                    "max_point_age": 8 if name == "A0" else selected_age,
                    "safety_margin_m": 0.20 if name == "A0" else selected_margin,
                }
            )
    return result


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    specification = json.loads(args.specification.read_text(encoding="utf-8"))
    if (
        specification.get("split") != "val_seen"
        or specification.get("val_unseen_loaded") is not False
        or specification.get("seeds") != list(SEEDS)
        or specification.get("definitions") != DEFINITIONS
        or set(specification.get("ablations", {})) != set(ABLATIONS)
        or set(specification.get("protocol_contracts", {})) != set(ABLATIONS)
    ):
        raise RuntimeError("A0-A7 specification is not a complete val_seen-only panel")
    evaluation_seed = int(specification.get("evaluation_seed", -1))
    if evaluation_seed != 42:
        raise RuntimeError("A0-A7 must use the paired evaluation seed 42")
    num_shards = int(specification.get("num_shards", 0))
    if num_shards < 1:
        raise RuntimeError("A0-A7 specification has no logical shard count")
    selected_round = int(specification.get("selected_flywheel_round", -1))
    scheduler_name = str(specification.get("selected_scheduler_name") or "")
    selected_settings = specification.get("selected_settings")
    if not isinstance(selected_settings, dict):
        raise RuntimeError("A0-A7 selected settings are missing")
    expected_contracts = expected_protocol_contracts(
        selected_round=selected_round, scheduler_name=scheduler_name,
        selected_settings=selected_settings,
    )
    if specification["protocol_contracts"] != expected_contracts:
        raise RuntimeError("A0-A7 protocol contracts do not match their definitions")
    loaded: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    reference: set[str] | None = None
    source_jsonl: dict[str, dict[str, list[dict[str, Any]]]] = {}
    protocol_audits: dict[str, dict[str, dict[str, Any]]] = {}
    for ablation in ABLATIONS:
        loaded[ablation] = {}
        source_jsonl[ablation] = {}
        protocol_audits[ablation] = {}
        for seed in SEEDS:
            paths = [Path(value) for value in specification["ablations"][ablation][str(seed)]]
            records = load_records(paths, require_video=False)
            if len(records) != args.expected_episodes:
                raise RuntimeError(
                    f"{ablation} seed{seed} has {len(records)}/{args.expected_episodes} episodes"
                )
            identities = set(records)
            if reference is None:
                reference = identities
            elif identities != reference:
                raise RuntimeError(f"{ablation} seed{seed} is not strictly paired")
            for identity, record in records.items():
                if int(record.get("evaluation_seed", -1)) != evaluation_seed:
                    raise RuntimeError(f"{ablation} seed{seed} evaluation seed mismatch: {identity}")
                if int(
                    record.get("model_seed", record.get("evaluation_seed", -1))
                ) != (42 if ablation == "A0" else seed):
                    raise RuntimeError(f"{ablation} seed{seed} model seed mismatch: {identity}")
            contract = specification["protocol_contracts"][ablation][str(seed)]
            protocol_audits[ablation][str(seed)] = validate_evaluation_attestation(
                records,
                label=f"{ablation} seed{seed}",
                split="val_seen",
                policy_mode=str(contract["policy_mode"]),
                group_label=str(contract["group_label"]),
                model_seed=int(contract["model_seed"]),
                evaluation_seed=evaluation_seed,
                fis_ablation=str(contract["fis_ablation"]),
                num_shards=num_shards,
            )
            setting_mismatch = {
                key: {"expected": contract[key], "recorded": protocol_audits[ablation][str(seed)].get(key)}
                for key in (
                    "slow_interval", "confidence_threshold", "max_point_age",
                    "safety_margin_m",
                )
                if protocol_audits[ablation][str(seed)].get(key) != contract[key]
            }
            if setting_mismatch:
                raise RuntimeError(
                    f"{ablation} seed{seed} selected setting mismatch: {setting_mismatch}"
                )
            loaded[ablation][seed] = records
            source_jsonl[ablation][str(seed)] = [
                {"path": str(path.resolve()), "sha256": file_sha(path)} for path in paths
            ]
    per_seed = {
        ablation: {
            str(seed): metrics(loaded[ablation][seed]) for seed in SEEDS
        }
        for ablation in ABLATIONS
    }
    arithmetic_mean = {}
    standard_deviation = {}
    for ablation in ABLATIONS:
        keys = per_seed[ablation][str(SEEDS[0])]
        arithmetic_mean[ablation] = {}
        standard_deviation[ablation] = {}
        for key in keys:
            values = [per_seed[ablation][str(seed)][key] for seed in SEEDS]
            if any(value is None for value in values):
                arithmetic_mean[ablation][key] = None
                standard_deviation[ablation][key] = None
            else:
                numbers = [float(value) for value in values]
                arithmetic_mean[ablation][key] = float(np.mean(numbers))
                standard_deviation[ablation][key] = float(np.std(numbers, ddof=1))
    payload = {
        "schema": "nav3r-correctnav-fis-a0-a7-val-seen/v1",
        "status": "complete",
        "split": "val_seen",
        "val_unseen_loaded": False,
        "selection_or_formal_claim": False,
        "strictly_paired": True,
        "episode_count_per_trial": len(reference or ()),
        "evaluation_seed": evaluation_seed,
        "seeds": list(SEEDS),
        "definitions": specification["definitions"],
        "selected_flywheel_round": selected_round,
        "flywheel_stopped_by_val_seen": selected_round == 0,
        "a4_equals_a5_when_flywheel_stopped": selected_round == 0,
        "selected_scheduler_name": scheduler_name,
        "selected_settings": selected_settings,
        "protocol_contracts": specification["protocol_contracts"],
        "evaluation_protocol_audits": protocol_audits,
        "per_seed_metrics": per_seed,
        "arithmetic_mean": arithmetic_mean,
        "sample_standard_deviation": standard_deviation,
        "source_jsonl": source_jsonl,
        "specification": {
            "path": str(args.specification.resolve()),
            "sha256": file_sha(args.specification),
        },
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
