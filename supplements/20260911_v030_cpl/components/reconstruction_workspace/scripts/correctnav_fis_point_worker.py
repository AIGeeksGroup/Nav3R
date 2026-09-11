#!/usr/bin/env python3
"""Persistent PTv3-environment worker for causal FIS point-token requests."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_npz(path: Path, **payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    np.savez_compressed(temporary, **payload)
    produced = Path(str(temporary) + ".npz") if not temporary.exists() else temporary
    os.replace(produced, path)


def parent_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-root", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--zplusm-weights", type=Path, required=True)
    parser.add_argument("--zplusm-weights-sha256", required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-window-frames", type=int, default=8)
    parser.add_argument("--poll-seconds", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.request_root.mkdir(parents=True, exist_ok=True)
    from nav3r.navigation.correctnav_fis_policy import OnlinePointTokenEncoder

    started = time.perf_counter()
    encoder = OnlinePointTokenEncoder(
        zplusm_weights=args.zplusm_weights,
        expected_zplusm_sha256=args.zplusm_weights_sha256,
        sonata_checkpoint=args.sonata_checkpoint,
        expected_sonata_sha256=args.sonata_checkpoint_sha256,
        device=args.device,
        max_window_frames=args.max_window_frames,
    )
    atomic_json(
        args.request_root / "ready.json",
        {
            "schema": "nav3r-correctnav-fis-point-worker/v1",
            "status": "ready",
            "pid": os.getpid(),
            "parent_pid": args.parent_pid,
            "load_seconds": float(time.perf_counter() - started),
        },
    )
    handled: set[str] = set()
    while parent_alive(args.parent_pid):
        if (args.request_root / "shutdown.json").is_file():
            break
        requests = sorted(args.request_root.glob("request_*.json"))
        pending = [path for path in requests if path.stem not in handled]
        if not pending:
            time.sleep(args.poll_seconds)
            continue
        for request_path in pending:
            handled.add(request_path.stem)
            request_id = request_path.stem.removeprefix("request_")
            response_path = args.request_root / f"response_{request_id}.json"
            try:
                request = json.loads(request_path.read_text(encoding="utf-8"))
                input_path = Path(request["input_npz"])
                output_path = Path(request["output_npz"])
                with np.load(input_path, allow_pickle=False) as payload:
                    images = np.asarray(payload["images_rgb"], dtype=np.uint8)
                    poses = np.asarray(payload["poses_c2w"], dtype=np.float32)
                result = encoder.encode(images, poses)
                if result is None:
                    atomic_json(
                        response_path,
                        {
                            "schema": "nav3r-correctnav-fis-point-response/v1",
                            "status": "unavailable",
                            "request_id": request_id,
                            "reason": "fewer_than_three_frames_degenerate_causal_sim3_or_insufficient_trusted_voxels",
                        },
                    )
                    continue
                atomic_npz(
                    output_path,
                    tokens=result["tokens"].detach().float().cpu().numpy(),
                    valid_mask=result["valid_mask"].detach().bool().cpu().numpy(),
                    reference_pose=result["reference_pose"],
                )
                atomic_json(
                    response_path,
                    {
                        "schema": "nav3r-correctnav-fis-point-response/v1",
                        "status": "complete",
                        "request_id": request_id,
                        "output_npz": str(output_path),
                        "runtime": result["runtime"],
                    },
                )
            except Exception as error:
                atomic_json(
                    response_path,
                    {
                        "schema": "nav3r-correctnav-fis-point-response/v1",
                        "status": "error",
                        "request_id": request_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    },
                )
    atomic_json(
        args.request_root / "stopped.json",
        {
            "schema": "nav3r-correctnav-fis-point-worker/v1",
            "status": "stopped",
            "pid": os.getpid(),
            "parent_alive": parent_alive(args.parent_pid),
        },
    )


if __name__ == "__main__":
    main()
