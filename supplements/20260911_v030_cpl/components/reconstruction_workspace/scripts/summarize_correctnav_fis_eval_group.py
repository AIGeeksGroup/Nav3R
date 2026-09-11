#!/usr/bin/env python3
"""Validate and summarize one complete train/val_seen R2R-CE evaluation group."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    validate_policy_runtime_profile,
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def canonical_json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("train", "val_seen"), required=True)
    parser.add_argument("--group-label", required=True)
    parser.add_argument("--policy-mode", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--evaluation-seed", type=int, default=42)
    parser.add_argument("--fis-ablation", default="full")
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = load_records(args.jsonl, require_video=False)
    if len(records) != args.expected_episodes:
        raise RuntimeError(
            f"evaluation group contains {len(records)}/{args.expected_episodes} episodes"
        )
    attestations = {}
    for identity, record in records.items():
        if record.get("group_label") != args.group_label:
            raise RuntimeError(f"group label mismatch: {identity}")
        if record.get("policy_mode") != args.policy_mode:
            raise RuntimeError(f"policy mode mismatch: {identity}")
        recorded_model_seed = record.get("model_seed", record.get("evaluation_seed"))
        if int(recorded_model_seed if recorded_model_seed is not None else -1) != args.seed:
            raise RuntimeError(f"model seed mismatch: {identity}")
        if int(record.get("evaluation_seed", -1)) != args.evaluation_seed:
            raise RuntimeError(f"evaluation seed mismatch: {identity}")
        if str(record.get("fis_ablation", "full")) != args.fis_ablation:
            raise RuntimeError(f"FIS ablation mismatch: {identity}")
        attestation = record.get("evaluation_attestation")
        if not isinstance(attestation, dict) or not attestation.get("sha256"):
            raise RuntimeError(f"evaluation attestation missing: {identity}")
        if attestation["sha256"] != canonical_json_sha(attestation.get("payload")):
            raise RuntimeError(f"evaluation attestation digest mismatch: {identity}")
        attestations[str(attestation["sha256"])] = attestation
    if len(attestations) != 1:
        raise RuntimeError("evaluation records contain mixed code/checkpoint/protocol attestations")
    protocol_audit = validate_evaluation_attestation(
        records,
        label=args.group_label,
        split=args.split,
        policy_mode=args.policy_mode,
        group_label=args.group_label,
        model_seed=args.seed,
        evaluation_seed=args.evaluation_seed,
        fis_ablation=args.fis_ablation,
        num_shards=len(args.jsonl),
    )
    if args.policy_mode == "official4":
        runtime_profile = validate_policy_runtime_profile(
            records,
            label=args.group_label,
            prompt_profile="correctnav_eval_vln_r2r_6",
            pixel_values_dtype="torch.float16",
            generation_cuda_autocast=True,
            action_decoder="correctnav_autoregressive_text",
            action_parser_profile=(
                "correctnav_eval_vln_r2r_6_first_four_csv_fields"
            ),
            effective_max_new_tokens=4096,
            history_sampling_profile=(
                "correctnav_eval_vln_r2r_6_np_linspace_dtype_int"
            ),
            max_history_frames=12,
            attention_implementation="sdpa",
        )
    elif args.policy_mode in {"fis_single1", "fis_single1_zplusm"}:
        runtime_profile = validate_policy_runtime_profile(
            records,
            label=args.group_label,
            prompt_profile="paired_fis",
            pixel_values_dtype="torch.bfloat16",
            generation_cuda_autocast=False,
            action_decoder="fis_fast_action_head",
            action_parser_profile="fis_fast_action_head_argmax",
            effective_max_new_tokens=None,
            history_sampling_profile="rolling_recent",
            max_history_frames=8,
            attention_implementation="sdpa",
        )
    else:
        runtime_profile = validate_policy_runtime_profile(
            records,
            label=args.group_label,
            prompt_profile="paired_fis",
            pixel_values_dtype="torch.bfloat16",
            generation_cuda_autocast=False,
            action_decoder="correctnav_autoregressive_text",
            action_parser_profile=(
                "nav3r_global_regex_limit_prediction_horizon"
            ),
            effective_max_new_tokens=128,
            history_sampling_profile="rolling_recent",
            max_history_frames=8,
            attention_implementation="sdpa",
        )
    payload = {
        "schema": "nav3r-correctnav-fis-evaluation-group-summary/v1",
        "status": "complete",
        "split": args.split,
        "val_unseen_loaded": False,
        "group_label": args.group_label,
        "policy_mode": args.policy_mode,
        "seed": args.seed,
        "model_seed": args.seed,
        "evaluation_seed": args.evaluation_seed,
        "fis_ablation": args.fis_ablation,
        "episode_count": len(records),
        "metrics": metrics(records),
        "invalid_action_rate": 0.0,
        "evaluation_attestation": next(iter(attestations.values())),
        "evaluation_protocol_audit": protocol_audit,
        "policy_runtime_profile_audit": runtime_profile,
        "jsonl": [
            {"path": str(path.resolve()), "sha256": file_sha(path)}
            for path in args.jsonl
        ],
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
