#!/usr/bin/env python3
"""Audit MTU3D pretrain/OVON checkpoints and Nav3R adapter provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch


OVON_TEXT_ONLY_MISSING_KEYS = {
    "image_encoder.input_feat_proj.0.bias",
    "image_encoder.input_feat_proj.0.weight",
    "image_encoder.input_feat_proj.1.bias",
    "image_encoder.input_feat_proj.1.weight",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    payload: Any = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError(f"{path} is not a mapping")
    for key in ("model_state_dict", "state_dict", "model", "module"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping) and candidate:
            payload = candidate
            break
    if not payload or not all(torch.is_tensor(value) for value in payload.values()):
        raise TypeError(f"{path} does not resolve to a tensor state_dict")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--ovon", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.pretrain, args.ovon, *args.adapter):
        if not path.is_file():
            raise FileNotFoundError(path)

    pretrain = state_dict(args.pretrain)
    ovon = state_dict(args.ovon)
    pretrain_keys = set(pretrain)
    ovon_keys = set(ovon)
    missing = sorted(pretrain_keys - ovon_keys)
    extra = sorted(ovon_keys - pretrain_keys)
    shape_mismatch = sorted(
        key
        for key in pretrain_keys & ovon_keys
        if tuple(pretrain[key].shape) != tuple(ovon[key].shape)
    )
    if set(missing) != OVON_TEXT_ONLY_MISSING_KEYS or extra or shape_mismatch:
        raise RuntimeError(
            "OVON checkpoint architecture mismatch: "
            f"missing={missing}, extra={extra}, shape_mismatch={shape_mismatch}"
        )

    changed_tensors = 0
    unchanged_tensors = 0
    changed_parameters = 0
    common_parameters = 0
    squared_delta = 0.0
    squared_pretrain = 0.0
    maximum_abs_delta = 0.0
    for key in sorted(pretrain_keys & ovon_keys):
        left = pretrain[key]
        right = ovon[key]
        common_parameters += left.numel()
        if torch.equal(left, right):
            unchanged_tensors += 1
            continue
        changed_tensors += 1
        changed_parameters += left.numel()
        left_float = left.float()
        delta = right.float() - left_float
        squared_delta += float(torch.sum(delta * delta).item())
        squared_pretrain += float(torch.sum(left_float * left_float).item())
        maximum_abs_delta = max(maximum_abs_delta, float(delta.abs().max().item()))

    expected_architecture = {
        "point_token_count": 256,
        "global_semantic_bottleneck_size": 64,
        "point_memory_append_enabled": False,
        "global_semantic_ground_only": True,
        "global_semantic_residual_enabled": True,
        "spatial_residual_enabled": False,
    }
    adapter_reports = []
    for path in args.adapter:
        payload: Any = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise TypeError(f"adapter {path} is not a mapping")
        architecture = {key: payload.get(key) for key in expected_architecture}
        if architecture != expected_architecture:
            raise RuntimeError(
                f"adapter architecture mismatch in {path}: {architecture}"
            )
        state = payload.get("state_dict", payload)
        if not isinstance(state, Mapping) or not state:
            raise TypeError(f"adapter {path} has no state_dict")
        adapter_reports.append(
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "seed": payload.get("seed"),
                "best_step": payload.get("best_step"),
                "state_tensor_count": len(state),
                "state_parameter_count": sum(
                    value.numel() for value in state.values() if torch.is_tensor(value)
                ),
                "architecture": architecture,
                "logit_calibration": payload.get("logit_calibration"),
                "declared_base_checkpoint": payload.get("base_mtu3d_checkpoint"),
                "declared_base_checkpoint_sha256": payload.get(
                    "base_mtu3d_checkpoint_sha256"
                ),
                "top_level_keys": sorted(str(key) for key in payload),
            }
        )

    report = {
        "schema": "nav3r-mtu3d-checkpoint-alignment-audit/v1",
        "status": "passed",
        "pretrain": {
            "path": str(args.pretrain.resolve()),
            "bytes": args.pretrain.stat().st_size,
            "sha256": sha256_file(args.pretrain),
            "tensor_count": len(pretrain),
            "parameter_count": sum(value.numel() for value in pretrain.values()),
        },
        "ovon_finetune": {
            "path": str(args.ovon.resolve()),
            "bytes": args.ovon.stat().st_size,
            "sha256": sha256_file(args.ovon),
            "tensor_count": len(ovon),
            "parameter_count": sum(value.numel() for value in ovon.values()),
            "common_key_shapes_equal_to_pretrain": True,
            "missing_keys": missing,
            "allowed_text_only_missing_keys": sorted(OVON_TEXT_ONLY_MISSING_KEYS),
            "unexpected_keys": extra,
            "shape_mismatches": shape_mismatch,
            "text_prompt_path_has_strict_original_coverage": True,
            "image_prompt_path_coverage": False,
        },
        "finetune_delta": {
            "changed_tensor_count": changed_tensors,
            "unchanged_tensor_count": unchanged_tensors,
            "changed_parameter_count": changed_parameters,
            "common_parameter_count": common_parameters,
            "relative_l2_delta": (
                (squared_delta / squared_pretrain) ** 0.5
                if squared_pretrain > 0
                else None
            ),
            "maximum_abs_delta": maximum_abs_delta,
        },
        "adapters": adapter_reports,
        "compatibility_conclusion": (
            "The OVON checkpoint is architecture-compatible, but the released "
            "Nav3R adapters were validated against the pretrain checkpoint. "
            "Architecture compatibility alone does not establish statistical "
            "calibration or causal validity on the OVON-finetuned base."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
