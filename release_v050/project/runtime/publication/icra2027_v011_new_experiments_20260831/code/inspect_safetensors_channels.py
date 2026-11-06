#!/usr/bin/env python3
"""Print metadata and convolution-like tensors that expose a requested channel."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors import safe_open


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--channel", type=int, default=6)
    args = parser.parse_args()
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as handle:
        print({"metadata": handle.metadata(), "checkpoint": str(args.checkpoint)})
        matches = []
        for key in handle.keys():
            shape = tuple(handle.get_slice(key).get_shape())
            if len(shape) == 4 and int(args.channel) in shape:
                matches.append((key, shape))
        print({"four_dimensional_channel_matches": matches})


if __name__ == "__main__":
    main()
