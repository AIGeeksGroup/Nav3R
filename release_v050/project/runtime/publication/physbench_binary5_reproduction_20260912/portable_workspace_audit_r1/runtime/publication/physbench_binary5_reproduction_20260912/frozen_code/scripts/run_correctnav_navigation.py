#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from nav3r.integration.correctnav_bridge import build_reviewed_correctnav_plan


def _load_correctnav(correctnav_root: Path):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(correctnav_root))

    import torch
    from CorrectNav.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from CorrectNav.conversation import conv_templates
    from CorrectNav.mm_utils import tokenizer_image_token
    from CorrectNav.model.builder import load_pretrained_model

    return {
        "torch": torch,
        "default_image_token": DEFAULT_IMAGE_TOKEN,
        "image_token_index": IMAGE_TOKEN_INDEX,
        "conv_templates": conv_templates,
        "tokenizer_image_token": tokenizer_image_token,
        "load_pretrained_model": load_pretrained_model,
    }


def _prompt(instruction: str, frame_count: int, prediction_horizon: int) -> str:
    timestamps = ",".join(f"{index:.2f}s" for index in range(frame_count))
    return (
        f"The video lasts for {max(frame_count - 1, 0):.2f} seconds, and "
        f"{frame_count} frames are uniformly sampled from it. These frames are "
        f"located at {timestamps}. Please answer the following question related "
        "to this video.\n"
        f"You are navigating in an indoor environment given the instruction: "
        f"{instruction};\n"
        "You are given the observation history of previous steps you have taken.\n"
        "You should: 1) evaluate the history to decide which step of the "
        f"instruction you are at; 2) predict actions for the next "
        f"{prediction_horizon} steps to follow the instruction until you reach "
        "the goal.\n"
        "You can only choose Move forward, Turn left, Turn right, or Stop. Move "
        "forward is 0.25 meters; each turn is 30 degrees. If you have reached "
        "the target or are caught by obstacles, choose Stop.\n"
        f"Final Answer: Your predicted actions for the next {prediction_horizon} steps"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CorrectNav and gate its first action with zplusm geometry"
    )
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--correctnav-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prediction-horizon", type=int, default=6)
    parser.add_argument("--execution-chunk", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    modules = _load_correctnav(args.correctnav_root)
    torch = modules["torch"]
    started = time.perf_counter()
    tokenizer, model, image_processor, context_length = modules[
        "load_pretrained_model"
    ](
        str(args.model_path),
        None,
        "correctnav",
        torch_dtype="bfloat16",
        device_map=args.device_map,
        attn_implementation="sdpa",
    )
    model.eval()
    load_seconds = time.perf_counter() - started

    scene = np.load(args.scene, allow_pickle=False)
    images = scene["images_uint8"]
    pixels = image_processor.preprocess(images, return_tensors="pt")["pixel_values"]
    vision_tower = model.get_vision_tower()
    pixels = pixels.to(device=vision_tower.device, dtype=vision_tower.dtype)
    video = [pixels]

    user_prompt = (
        modules["default_image_token"]
        + "\n"
        + _prompt(
            instruction=args.instruction,
            frame_count=len(images),
            prediction_horizon=int(args.prediction_horizon),
        )
    )
    conversation = copy.deepcopy(modules["conv_templates"]["qwen_1_5"])
    conversation.append_message(conversation.roles[0], user_prompt)
    conversation.append_message(conversation.roles[1], None)
    prompt = conversation.get_prompt()
    input_ids = modules["tokenizer_image_token"](
        prompt,
        tokenizer,
        modules["image_token_index"],
        return_tensors="pt",
    ).unsqueeze(0)
    language_device = next(model.parameters()).device
    input_ids = input_ids.to(language_device)

    inference_started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            input_ids,
            images=video,
            modalities=["video"],
            do_sample=False,
            temperature=0,
            max_new_tokens=int(args.max_new_tokens),
        )
    inference_seconds = time.perf_counter() - inference_started
    new_tokens = generated[:, input_ids.shape[1] :]
    text = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    if not text:
        text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    plan = build_reviewed_correctnav_plan(
        model_text=text,
        instruction=args.instruction,
        current_points_camera=scene["current_points_camera"],
        current_confidence=scene["current_confidence"],
        action_limit=int(args.execution_chunk),
        model_path=str(args.model_path),
    )
    plan["runtime"] = {
        "torch_version": torch.__version__,
        "context_length": int(context_length),
        "frames": int(len(images)),
        "pixel_values_shape": list(pixels.shape),
        "model_load_seconds": float(load_seconds),
        "inference_seconds": float(inference_seconds),
        "device_map": args.device_map,
        "attention_implementation": "sdpa",
        "torch_dtype": "bfloat16",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
