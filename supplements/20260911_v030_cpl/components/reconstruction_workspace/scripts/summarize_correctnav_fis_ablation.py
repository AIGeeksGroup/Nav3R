#!/usr/bin/env python3
"""Audit the paired G0/G1/G2/G3 geometry-gate ablation panel."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def load_records(path: Path, require_video: bool) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status") != "complete":
                continue
            identity = str(record["episode_id"])
            if identity in records:
                raise RuntimeError(f"duplicate episode identity in {path}: {identity}")
            if require_video:
                video = Path(str(record.get("video_path") or ""))
                if not video.is_file() or video.stat().st_size <= 0:
                    raise RuntimeError(f"missing/empty paired video for {identity}: {video}")
            records[identity] = record
    if not records:
        raise RuntimeError(f"no complete records: {path}")
    return records


def metrics(records: dict[str, dict[str, Any]]) -> dict[str, float]:
    values = list(records.values())
    return {
        "sr": float(np.mean([float(item["success"]) for item in values])),
        "spl": float(np.mean([float(item["spl"]) for item in values])),
        "ndtw": float(np.mean([float(item.get("ndtw", 0.0)) for item in values])),
        "sdtw": float(np.mean([float(item.get("sdtw", 0.0)) for item in values])),
        "ne": float(np.mean([float(item["distance_to_goal"]) for item in values])),
        "os": float(np.mean([float(item["oracle_success"]) for item in values])),
        "collisions": float(np.mean([float(item.get("collision_count", 0)) for item in values])),
    }


def subtract(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {name: float(left[name] - right[name]) for name in left}


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    for group in ("g0", "g1", "g2", "g3"):
        parser.add_argument(f"--{group}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-video", action="store_true")
    args = parser.parse_args()

    paths = {name: getattr(args, name) for name in ("g0", "g1", "g2", "g3")}
    records = {name: load_records(path, args.require_video) for name, path in paths.items()}
    identities = {name: set(group) for name, group in records.items()}
    reference = identities["g0"]
    mismatches = {name: sorted(values ^ reference) for name, values in identities.items() if values != reference}
    if mismatches:
        raise RuntimeError(f"ablation episode identities are not strictly paired: {mismatches}")
    summaries = {name: metrics(group) for name, group in records.items()}
    model_effect = subtract(summaries["g2"], summaries["g0"])
    gate_on_rgb = subtract(summaries["g1"], summaries["g0"])
    gate_on_fis = subtract(summaries["g3"], summaries["g2"])
    interaction = subtract(gate_on_fis, gate_on_rgb)
    payload = {
        "schema": "nav3r-correctnav-fis-geometry-ablation/v1",
        "status": "complete",
        "strictly_paired": True,
        "episode_count": len(reference),
        "require_video": bool(args.require_video),
        "groups": {
            "g0": "CorrectNav RGB-only without geometry safety gate",
            "g1": "CorrectNav RGB-only with geometry safety gate",
            "g2": "full Fast-in-Slow without geometry safety gate",
            "g3": "full Fast-in-Slow with geometry safety gate",
        },
        "metrics": summaries,
        "effects": {
            "fis_model_g2_minus_g0": model_effect,
            "gate_on_rgb_g1_minus_g0": gate_on_rgb,
            "gate_on_fis_g3_minus_g2": gate_on_fis,
            "interaction": interaction,
        },
        "source_jsonl": {name: str(path.resolve()) for name, path in paths.items()},
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
