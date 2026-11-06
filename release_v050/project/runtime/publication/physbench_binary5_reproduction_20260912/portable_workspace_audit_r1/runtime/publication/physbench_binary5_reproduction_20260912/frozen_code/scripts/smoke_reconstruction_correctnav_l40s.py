#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nav3r.integration.correctnav_bridge import review_first_action
from nav3r.navigation.correctnav_policy import CorrectNavPolicy
from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one real zplusm -> CorrectNav -> geometry-gate smoke test."
    )
    parser.add_argument("--image", action="append", type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--zplusm-weights", type=Path, required=True)
    parser.add_argument("--mvsplat-checkpoint", type=Path, required=True)
    parser.add_argument("--mvsplat-config", type=Path, required=True)
    parser.add_argument("--correctnav-root", type=Path, required=True)
    parser.add_argument("--correctnav-model", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def _load_images(paths: list[Path]) -> np.ndarray:
    images = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if len(images) < 2:
        raise ValueError("At least two images are required for the MVSplat smoke test")
    height = min(image.shape[0] for image in images)
    width = min(image.shape[1] for image in images)
    return np.stack(
        [
            cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            for image in images
        ],
        axis=0,
    )


def main() -> None:
    args = _parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    started = time.perf_counter()
    images = _load_images(args.image)

    geometry_provider = ZPlusMGeometryProvider(
        weights_path=args.zplusm_weights,
        mvsplat_checkpoint=args.mvsplat_checkpoint,
        mvsplat_encoder_config=args.mvsplat_config,
        device="cuda:0",
        max_pairs=1,
    )
    geometry = geometry_provider.reconstruct(images)

    policy = CorrectNavPolicy(
        correctnav_root=args.correctnav_root,
        model_path=args.correctnav_model,
        device_map="auto",
        max_new_tokens=128,
    )
    policy_result = policy.predict(
        images_rgb=images,
        instruction=args.instruction,
        prediction_horizon=6,
    )
    actions = list(policy_result.get("actions", []))
    policy_review = review_first_action(
        actions=actions,
        current_points_camera=np.asarray(geometry["current_points_camera"]),
        current_confidence=np.asarray(geometry["current_confidence"]),
    )
    forward_review = review_first_action(
        actions=["MOVE_FORWARD"],
        current_points_camera=np.asarray(geometry["current_points_camera"]),
        current_confidence=np.asarray(geometry["current_confidence"]),
    )

    payload = {
        "schema": "nav3r-reconstruction-correctnav-smoke/v1",
        "status": "complete",
        "images": [str(path.resolve()) for path in args.image],
        "instruction": args.instruction,
        "image_batch_shape": list(images.shape),
        "geometry_runtime": geometry.get("runtime", {}),
        "point_map_shape": list(
            np.asarray(geometry["current_points_camera"]).shape
        ),
        "confidence_shape": list(
            np.asarray(geometry["current_confidence"]).shape
        ),
        "correctnav": {
            "text": policy_result.get("text", ""),
            "actions": actions,
            "runtime": policy_result.get("runtime", {}),
        },
        "policy_first_action_review": policy_review,
        "real_geometry_forward_review": forward_review,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_json.with_suffix(args.output_json.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output_json)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "actions": actions,
                "approved_action": policy_review["approved_action"],
                "forward_gate": forward_review["decision"],
                "elapsed_seconds": payload["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
