#!/usr/bin/env python3
"""Validate navigation videos against rollout records, including encoded geometry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import imageio.v2 as imageio
import numpy as np


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def audit_video(record: dict[str, Any]) -> dict[str, Any]:
    identity = str(record["identity_sha256"])
    video = Path(record["video"])
    if not video.is_file() or video.stat().st_size <= 1000:
        raise RuntimeError(f"{identity}: missing or truncated video: {video}")
    expected_height, expected_width = [int(v) for v in record["sensor_resolution"]]
    expected_frames = int(record["steps"])
    reader = imageio.get_reader(video)
    try:
        metadata = reader.get_meta_data()
        encoded_width, encoded_height = [int(v) for v in metadata["size"]]
        if (encoded_height, encoded_width) != (expected_height, expected_width):
            raise RuntimeError(
                f"{identity}: encoded video is {encoded_width}x{encoded_height}, "
                f"expected {expected_width}x{expected_height}"
            )
        frame_count = int(reader.count_frames())
        if frame_count != expected_frames:
            raise RuntimeError(
                f"{identity}: video frames {frame_count} != actions {expected_frames}"
            )
        sample_indices = sorted({0, frame_count // 2, frame_count - 1})
        frames = [np.asarray(reader.get_data(index), dtype=np.float32) for index in sample_indices]
    finally:
        reader.close()
    if any(frame.shape[:2] != (expected_height, expected_width) for frame in frames):
        raise RuntimeError(f"{identity}: decoded frame geometry drift")
    spatial_std = [float(frame.std()) for frame in frames]
    if min(spatial_std) < 3.0:
        raise RuntimeError(f"{identity}: blank/near-blank sampled frame")
    temporal_deltas = [
        float(np.mean(np.abs(right - left)))
        for left, right in zip(frames, frames[1:])
    ]
    if temporal_deltas and max(temporal_deltas) < 0.25:
        raise RuntimeError(f"{identity}: sampled video appears frozen")
    fps = float(metadata.get("fps", 0.0))
    if not math.isfinite(fps) or fps <= 0.0:
        raise RuntimeError(f"{identity}: invalid encoded FPS")
    return {
        "identity_sha256": identity,
        "path": str(video.resolve()),
        "bytes": int(video.stat().st_size),
        "encoded_width": encoded_width,
        "encoded_height": encoded_height,
        "frame_count": frame_count,
        "action_count": expected_frames,
        "fps": fps,
        "sample_indices": sample_indices,
        "sample_spatial_std": spatial_std,
        "sample_temporal_mean_abs_delta": temporal_deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = read_jsonl(args.record)
    if not records:
        raise RuntimeError("no rollout records")
    identities = [str(record.get("identity_sha256", "")) for record in records]
    if len(identities) != len(set(identities)):
        raise RuntimeError("duplicate rollout identities in video audit")
    audited = [audit_video(record) for record in records]
    report = {
        "schema": "nav3r-navigation-video-audit/v30",
        "status": "passed",
        "video_count": len(audited),
        "encoded_resolution_exact": True,
        "frame_count_equals_recorded_action_count": True,
        "sampled_frames_nonblank": True,
        "sampled_video_not_frozen": True,
        "videos": audited,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
