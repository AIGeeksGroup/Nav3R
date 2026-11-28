#!/usr/bin/env python3
"""Print only causal reconstruction-quality metadata from one v177 cache."""

from __future__ import annotations

import argparse
import glob
import json

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cache_glob")
    args = parser.parse_args()
    paths = sorted(glob.glob(args.cache_glob))
    if not paths:
        raise RuntimeError("no v177 cache matched")
    payload = torch.load(paths[0], map_location="cpu", weights_only=False)
    frozen_v171 = payload.get("frozen_v171_early_token_source")
    print(
        json.dumps(
            {
                "path": paths[0],
                "top_level_keys": sorted(payload),
                "reconstruction_quality": payload.get("reconstruction_quality"),
                "reconstruction_quality_snapshot": payload.get(
                    "reconstruction_quality_snapshot"
                ),
                "schema": payload.get("schema"),
                "frozen_v171_source_keys": (
                    sorted(frozen_v171) if isinstance(frozen_v171, dict) else None
                ),
                "frozen_v171_state_tensor_count": (
                    len(frozen_v171.get("state_dict", {}))
                    if isinstance(frozen_v171, dict)
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
