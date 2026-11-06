#!/usr/bin/env python3
"""Inspect the frozen ZPlusM/Stream3R checkpoint loading contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import random

import numpy as np
import torch


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--mvsplat-checkpoint", required=True)
    parser.add_argument("--mvsplat-config", required=True)
    parser.add_argument("--seed", type=int, default=20260805)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider

    provider = ZPlusMGeometryProvider(
        weights_path=args.weights,
        mvsplat_checkpoint=args.mvsplat_checkpoint,
        mvsplat_encoder_config=args.mvsplat_config,
        device="cuda:0",
        image_width=518,
        image_height=392,
        max_pairs=6,
        min_opacity=0.2,
        max_points=120_000,
        outlier_quantile=0.99,
        sensor_hfov_deg=42.0,
    )
    state = provider.model.state_dict()
    missing = sorted(provider.load_message.missing_keys)
    unexpected = sorted(provider.load_message.unexpected_keys)
    missing_state = {
        key: {
            "shape": list(state[key].shape),
            "dtype": str(state[key].dtype),
            "sha256": tensor_sha256(state[key]),
        }
        for key in missing
        if key in state
    }
    print(
        json.dumps(
            {
                "seed": args.seed,
                "load_prefix": provider.load_prefix,
                "missing_key_count": len(missing),
                "unexpected_key_count": len(unexpected),
                "missing_keys": missing,
                "unexpected_keys": unexpected,
                "missing_parameter_state": missing_state,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
