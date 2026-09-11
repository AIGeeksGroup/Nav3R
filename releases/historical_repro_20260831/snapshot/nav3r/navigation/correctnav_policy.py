from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from nav3r.integration.correctnav_bridge import parse_correctnav_actions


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
        f"Final Answer: Your predicted actions for the next "
        f"{prediction_horizon} steps"
    )


class CorrectNavPolicy:
    """Single-process CorrectNav policy that keeps the 8B model on one GPU."""

    def __init__(
        self,
        *,
        correctnav_root: Path,
        model_path: Path,
        device_map: str = "auto",
        max_new_tokens: int = 128,
    ) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        root = str(Path(correctnav_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)

        import torch
        from CorrectNav.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from CorrectNav.conversation import conv_templates
        from CorrectNav.mm_utils import tokenizer_image_token
        from CorrectNav.model.builder import load_pretrained_model

        self.torch = torch
        self.default_image_token = DEFAULT_IMAGE_TOKEN
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.conv_templates = conv_templates
        self.tokenizer_image_token = tokenizer_image_token
        self.max_new_tokens = int(max_new_tokens)
        self.model_path = str(Path(model_path).resolve())

        started = time.perf_counter()
        (
            self.tokenizer,
            self.model,
            self.image_processor,
            self.context_length,
        ) = load_pretrained_model(
            self.model_path,
            None,
            "correctnav",
            torch_dtype="bfloat16",
            device_map=device_map,
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        self.device_map = device_map

    def predict(
        self,
        images_rgb: np.ndarray,
        instruction: str,
        prediction_horizon: int,
    ) -> Dict[str, Any]:
        images = np.asarray(images_rgb, dtype=np.uint8)
        pixels = self.image_processor.preprocess(
            images,
            return_tensors="pt",
        )["pixel_values"]
        vision_tower = self.model.get_vision_tower()
        pixels = pixels.to(
            device=vision_tower.device,
            dtype=vision_tower.dtype,
        )

        user_prompt = (
            self.default_image_token
            + "\n"
            + _prompt(
                instruction=instruction,
                frame_count=len(images),
                prediction_horizon=int(prediction_horizon),
            )
        )
        conversation = copy.deepcopy(self.conv_templates["qwen_1_5"])
        conversation.append_message(conversation.roles[0], user_prompt)
        conversation.append_message(conversation.roles[1], None)
        prompt = conversation.get_prompt()
        input_ids = self.tokenizer_image_token(
            prompt,
            self.tokenizer,
            self.image_token_index,
            return_tensors="pt",
        ).unsqueeze(0)
        input_ids = input_ids.to(next(self.model.parameters()).device)

        started = time.perf_counter()
        with self.torch.inference_mode():
            generated = self.model.generate(
                input_ids,
                images=[pixels],
                modalities=["video"],
                do_sample=False,
                temperature=0,
                max_new_tokens=self.max_new_tokens,
            )
        inference_seconds = time.perf_counter() - started
        new_tokens = generated[:, input_ids.shape[1] :]
        text = self.tokenizer.batch_decode(
            new_tokens,
            skip_special_tokens=True,
        )[0].strip()
        if not text:
            text = self.tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
            )[0].strip()

        return {
            "text": text,
            "actions": parse_correctnav_actions(
                text,
                limit=int(prediction_horizon),
            ),
            "runtime": {
                "inference_seconds": float(inference_seconds),
                "frames": int(len(images)),
                "pixel_values_shape": list(pixels.shape),
                "model_load_seconds": float(self.load_seconds),
                "device_map": self.device_map,
                "attention_implementation": "sdpa",
                "torch_dtype": "bfloat16",
            },
        }
