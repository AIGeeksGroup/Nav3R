#!/usr/bin/env python3
"""Audit the first deterministic v99 training cache without moving its data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    choose_scene_oof_split,
    read_labels,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
)


def tensor_stats(value: torch.Tensor) -> dict[str, Any]:
    flat = value.detach().cpu()
    result: dict[str, Any] = {
        "shape": list(flat.shape),
        "dtype": str(flat.dtype),
        "elements": int(flat.numel()),
    }
    if flat.is_floating_point():
        finite = torch.isfinite(flat)
        result.update(
            {
                "finite": int(finite.sum().item()),
                "nan": int(torch.isnan(flat).sum().item()),
                "posinf": int(torch.isposinf(flat).sum().item()),
                "neginf": int(torch.isneginf(flat).sum().item()),
            }
        )
        if bool(finite.any()):
            valid = flat[finite].float()
            result.update(
                {
                    "finite_min": float(valid.min().item()),
                    "finite_max": float(valid.max().item()),
                    "finite_abs_max": float(valid.abs().max().item()),
                }
            )
    elif flat.dtype == torch.bool:
        result["true"] = int(flat.sum().item())
    return result


def visit(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if torch.is_tensor(value):
        output[prefix] = tensor_stats(value)
    elif isinstance(value, dict):
        for key in sorted(value):
            visit(f"{prefix}.{key}" if prefix else str(key), value[key], output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    args = parser.parse_args()

    rows = cap_rows_per_scene_episode_balanced(
        read_labels([args.label]), args.maximum_decisions_per_scene
    )
    training, selection, external, protocol = choose_scene_oof_split(
        rows, args.fold_count, args.fold_index
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    first_index = int(
        torch.randperm(len(training), generator=generator)[0].item()
    )
    row = training[first_index]
    cache_path = Path(str(row["training_cache_path"]))
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    stats: dict[str, Any] = {}
    visit("", payload, stats)

    local = payload.get("local_memory", {})
    masked: dict[str, Any] = {}
    point_mask = local.get("local_point_mask")
    for key in (
        "local_backbone_features",
        "local_point_locs",
        "local_point_distance",
        "local_semantic_features",
    ):
        value = local.get(key)
        if not torch.is_tensor(value) or not torch.is_tensor(point_mask):
            continue
        expanded = point_mask.bool()
        while expanded.ndim < value.ndim:
            expanded = expanded.unsqueeze(-1)
        expanded = expanded.expand_as(value)
        masked[key] = tensor_stats(value[expanded])

    report = {
        "schema": "nav3r-objectnav-v99-first-training-row-audit/v1",
        "seed": args.seed,
        "split_protocol": protocol,
        "training_rows": len(training),
        "selection_rows": len(selection),
        "external_rows": len(external),
        "first_training_row_index": first_index,
        "scene_id": row["scene_id"],
        "episode_identity_sha256": row["episode_identity_sha256"],
        "decision_index": row["decision_index"],
        "candidate_count": row["candidate_count"],
        "training_cache_path": str(cache_path),
        "masked_local_tensor_stats": masked,
        "all_tensor_stats": stats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
