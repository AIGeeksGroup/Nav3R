#!/usr/bin/env python3
"""Persistent Sonata/PTv3 worker for online ObjectNav point clouds.

The Habitat/CorrectNav process uses Python 3.9, while the frozen Sonata stack
uses Python 3.10 and sparse CUDA wheels.  A newline-delimited JSON protocol
keeps both verified environments isolated and loads the backbone only once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sonata-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--point-token-count", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.sonata_checkpoint.resolve()
    observed_sha = sha256_file(checkpoint)
    if observed_sha != args.expected_sonata_sha256:
        raise RuntimeError(
            f"Sonata SHA256 mismatch: {observed_sha} != {args.expected_sonata_sha256}"
        )

    import torch
    from nav3r.integration.ptv3_token_encoder import (
        PTV3TokenEncoder,
        numpy_ptv3_to_torch,
    )

    device = torch.device(args.device)
    load_started = time.perf_counter()
    encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(checkpoint),
        download_root=str(checkpoint.parent),
        hidden_size=32,
        num_tokens=int(args.point_token_count),
        freeze_backbone=True,
        enable_flash=False,
        shuffle_orders=False,
        deterministic_inference_seed=20260814,
    ).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    emit(
        {
            "type": "ready",
            "status": "complete",
            "sonata_sha256": observed_sha,
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "load_seconds": time.perf_counter() - load_started,
            "goal_coordinates_supported": False,
        }
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request: dict[str, Any] = {}
        try:
            request = json.loads(line)
            request_id = str(request["id"])
            input_path = Path(request["input_npz"]).resolve()
            started = time.perf_counter()
            with np.load(input_path, allow_pickle=False) as payload:
                point_numpy = {
                    key: np.asarray(payload[key])
                    for key in (
                        "coord",
                        "grid_coord",
                        "feat",
                        "batch",
                        "offset",
                        "confidence",
                        "agent_coord",
                    )
                }
            point_input = numpy_ptv3_to_torch(point_numpy, device=device)
            point_input["agent_coord"] = torch.as_tensor(
                point_numpy["agent_coord"], dtype=torch.float32, device=device
            )
            with torch.inference_mode():
                output = encoder.encode_frozen_backbone(point_input)
            mask = output["point_token_mask"][0].bool()
            features = output["pooled_backbone_features"][0][mask]
            locations = output["point_token_locs"][0][mask]
            if not len(features):
                raise RuntimeError("PTv3 produced no valid pooled token")
            global_feature = features.float().mean(dim=0)
            global_feature = global_feature / global_feature.norm().clamp_min(1e-8)
            emit(
                {
                    "type": "result",
                    "id": request_id,
                    "status": "complete",
                    "valid": True,
                    "input_voxels": int(len(point_numpy["coord"])),
                    "encoded_point_count": int(
                        output["encoded_point_count"][0].detach().cpu()
                    ),
                    "token_count": int(mask.sum().detach().cpu()),
                    "backbone_feature_dim": int(output["backbone_feature_dim"]),
                    "hierarchy_levels_restored": int(
                        output["hierarchy_levels_restored"]
                    ),
                    "global_feature": global_feature.detach().cpu().tolist(),
                    "token_locs_agent_xyz": locations.float().detach().cpu().tolist(),
                    "runtime_seconds": time.perf_counter() - started,
                    "peak_cuda_memory_allocated_mib": float(
                        torch.cuda.max_memory_allocated(device) / (1024**2)
                    ),
                    "goal_coordinates_used": False,
                }
            )
        except Exception as error:
            emit(
                {
                    "type": "result",
                    "id": str(request.get("id", "unknown")),
                    "status": "error",
                    "valid": False,
                    "error": f"{type(error).__name__}: {error}",
                    "goal_coordinates_used": False,
                }
            )


if __name__ == "__main__":
    main()

