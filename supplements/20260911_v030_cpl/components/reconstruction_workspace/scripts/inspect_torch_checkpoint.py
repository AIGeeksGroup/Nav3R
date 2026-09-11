#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else None
    report = {
        "path": str(args.checkpoint.resolve()),
        "bytes": args.checkpoint.stat().st_size,
        "payload_type": type(payload).__name__,
        "top_level_keys": sorted(str(key) for key in payload) if isinstance(payload, dict) else None,
        "state_entry_count": len(state) if isinstance(state, dict) else None,
        "state_key_head": list(state)[:30] if isinstance(state, dict) else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
