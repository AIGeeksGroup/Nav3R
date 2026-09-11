#!/usr/bin/env python3
"""Run pretrained Sonata PTv3 on a real zplusm Nav-R1 scene package."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
from nav3r.integration.sonata_bridge import prepare_sonata_from_navr1_package


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-package", required=True)
    parser.add_argument("--checkpoint", default="sonata")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-points", type=int, default=32768)
    parser.add_argument("--num-tokens", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    package_path = Path(args.scene_package).resolve()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    output_path = Path(args.output).resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires CUDA")

    with np.load(package_path, allow_pickle=False) as package:
        prepared = prepare_sonata_from_navr1_package(
            package,
            config=PTV3PreprocessConfig(
                grid_size_m=0.02,
                max_points=args.max_points,
            ),
        )
    device = torch.device("cuda:0")
    point_input = numpy_ptv3_to_torch(prepared, device=device)
    torch.manual_seed(42)
    encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=args.checkpoint,
        download_root=checkpoint_dir,
        hidden_size=args.hidden_size,
        num_tokens=args.num_tokens,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
    ).to(device).eval()

    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        _ = encoder(point_input)
        torch.cuda.synchronize(device)
        elapsed = []
        output = None
        for _ in range(args.repeats):
            start = time.perf_counter()
            output = encoder(point_input)
            torch.cuda.synchronize(device)
            elapsed.append(time.perf_counter() - start)
    assert output is not None
    tokens = output["point_tokens"]
    checkpoint_path = (
        Path(args.checkpoint).resolve()
        if Path(args.checkpoint).is_file()
        else checkpoint_dir / f"{args.checkpoint}.pth"
    )
    result = {
        "schema": "nav3r-sonata-real-zplusm-smoke/v1",
        "status": "passed" if torch.isfinite(tokens).all().item() else "failed_non_finite",
        "claims_navigation_quality": False,
        "backbone_initialization": "facebook/sonata self-supervised pretrained PTv3",
        "navigation_adapter_initialization": "random_untrained_smoke_only",
        "scene_package": str(package_path),
        "scene_package_sha256": _sha256(package_path),
        "sonata_checkpoint": str(checkpoint_path),
        "sonata_checkpoint_sha256": _sha256(checkpoint_path),
        "preprocess": prepared["metadata"],
        "backbone_input_shape": list(point_input["feat"].shape),
        "point_tokens_shape": list(tokens.shape),
        "valid_point_tokens": int(output["point_token_mask"].sum().item()),
        "encoded_point_count": output["encoded_point_count"].cpu().tolist(),
        "latency_seconds": elapsed,
        "latency_median_seconds": float(np.median(elapsed)),
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / (1024**2)),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

