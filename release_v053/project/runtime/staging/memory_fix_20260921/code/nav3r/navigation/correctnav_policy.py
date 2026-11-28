from __future__ import annotations

import copy
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict

import numpy as np

from nav3r.integration.correctnav_bridge import (
    parse_correctnav_actions,
    parse_correctnav_official_four_actions,
)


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


def _official_r2r_prompt(
    instruction: str,
    frame_count: int,
    prediction_horizon: int,
    *,
    frame_timestamps_seconds: list[float] | None = None,
    video_duration_seconds: float | None = None,
) -> str:
    """Reproduce the public ``eval_vln_r2r_6.py`` user prompt."""

    timestamps = (
        [float(value) for value in frame_timestamps_seconds]
        if frame_timestamps_seconds is not None
        else [float(index) for index in range(frame_count)]
    )
    if len(timestamps) != frame_count:
        raise ValueError("official prompt timestamps must match the RGB frame count")
    frame_time = ",".join(f"{value:.2f}s" for value in timestamps)
    video_duration = (
        float(video_duration_seconds)
        if video_duration_seconds is not None
        else float(frame_count)
    )
    multi_step_prompt = f""" You are navigating in an indoor environment given the instruction: {instruction};
        You are given the observation history of previous steps you have taken;
        You should:
        1) evaluate the history to decide which step of instruction you are at.
        2) Predict actions for the next {prediction_horizon} steps to follow up the given instruction until you reach the goal;
        Notice that:
        1) You can only choose from the following four actions: Move forward, Turn left, Turn right, Stop;
        2) Move forward means to move 0.25 meters straight ahead, and turning left or right is a 30-degree turn.
        3) If you believe you have reached the target or caught in obstacles, you should choose the stop action.
        ----
        Starting below, you should strictly follow this format:
        Final Answer: Your predicted actions for the next {prediction_horizon} steps"""
    time_instruction = (
        f"The video lasts for {video_duration:.2f} seconds, and {frame_count} "
        f"frames are uniformly sampled from it. These frames are located at "
        f"{frame_time}.Please answer the following questions related to this video."
    )
    return time_instruction + "\n" + multi_step_prompt


def align_frozen_vision_tower_to_rgb_projector(
    vision_tower: Any, rgb_projector: Any
) -> Dict[str, Any]:
    """Align the frozen RGB encoder to the loaded learned projector."""

    projector_parameters = list(rgb_projector.parameters())
    vision_parameters = list(vision_tower.parameters())
    if not projector_parameters or not vision_parameters:
        raise RuntimeError("vision tower/projector runtime alignment needs parameters")
    reference = projector_parameters[0]
    if not reference.is_floating_point():
        raise RuntimeError("RGB projector reference parameter is not floating point")
    vision_tower.to(device=reference.device, dtype=reference.dtype)
    for parameter in vision_tower.parameters():
        parameter.requires_grad_(False)
    vision_tower.eval()
    vision_parameters = list(vision_tower.parameters())
    vision_devices = {str(parameter.device) for parameter in vision_parameters}
    vision_dtypes = {
        str(parameter.dtype)
        for parameter in vision_parameters
        if parameter.is_floating_point()
    }
    projector_devices = {
        str(parameter.device) for parameter in rgb_projector.parameters()
    }
    projector_dtypes = {
        str(parameter.dtype)
        for parameter in rgb_projector.parameters()
        if parameter.is_floating_point()
    }
    expected_device = str(reference.device)
    expected_dtype = str(reference.dtype)
    audit = {
        "status": "passed",
        "vision_device": expected_device,
        "vision_dtype": expected_dtype,
        "rgb_projector_device": expected_device,
        "rgb_projector_dtype": expected_dtype,
        "input_device": expected_device,
        "input_dtype": expected_dtype,
        "device_matches_rgb_projector": vision_devices == {expected_device},
        "dtype_matches_rgb_projector": vision_dtypes == {expected_dtype},
        "rgb_projector_device_is_uniform": projector_devices
        == {expected_device},
        "rgb_projector_dtype_is_uniform": projector_dtypes == {expected_dtype},
        "vision_parameter_count": sum(
            int(parameter.numel()) for parameter in vision_parameters
        ),
        "vision_parameters_frozen": not any(
            parameter.requires_grad for parameter in vision_parameters
        ),
        "vision_tower_eval_mode": not vision_tower.training,
    }
    if not all(
        (
            audit["device_matches_rgb_projector"],
            audit["dtype_matches_rgb_projector"],
            audit["rgb_projector_device_is_uniform"],
            audit["rgb_projector_dtype_is_uniform"],
            audit["vision_parameters_frozen"],
            audit["vision_tower_eval_mode"],
            audit["vision_parameter_count"] > 0,
        )
    ):
        raise RuntimeError("vision tower/projector runtime alignment audit failed")
    return audit


class CorrectNavPolicy:
    """Single-process CorrectNav policy that keeps the 8B model on one GPU."""

    def __init__(
        self,
        *,
        correctnav_root: Path,
        model_path: Path,
        vision_tower_path: Path | None = None,
        device_map: str = "auto",
        max_new_tokens: int = 128,
        prompt_profile: str = "paired_fis",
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
        if prompt_profile not in {"paired_fis", "correctnav_eval_vln_r2r_6"}:
            raise ValueError(f"unsupported CorrectNav prompt profile: {prompt_profile}")
        self.prompt_profile = prompt_profile
        self.model_path = str(Path(model_path).resolve())
        self.vision_tower_path = (
            str(Path(vision_tower_path).resolve())
            if vision_tower_path is not None
            else None
        )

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
            overwrite_config=(
                {"mm_vision_tower": self.vision_tower_path}
                if self.vision_tower_path is not None
                else None
            ),
        )
        self.model.eval()
        model_meta_parameters = [
            name for name, parameter in self.model.named_parameters() if parameter.is_meta
        ]
        vision_tower = self.model.get_vision_tower()
        vision_meta_parameters = [
            name for name, parameter in vision_tower.named_parameters() if parameter.is_meta
        ]
        if model_meta_parameters or vision_meta_parameters:
            raise RuntimeError(
                "CorrectNav loaded with unresolved meta parameters: "
                f"model={model_meta_parameters[:8]}, vision={vision_meta_parameters[:8]}"
            )
        correctnav_vision_runtime_audit = (
            align_frozen_vision_tower_to_rgb_projector(
                vision_tower, self.model.get_model().mm_projector
            )
        )
        if correctnav_vision_runtime_audit["vision_dtype"] != "torch.bfloat16":
            raise RuntimeError(
                "CorrectNav RGB inference requires the configured BF16 vision/projector path"
            )
        self.parameter_audit = {
            "model_parameter_count": sum(
                int(parameter.numel()) for parameter in self.model.parameters()
            ),
            "vision_parameter_count": sum(
                int(parameter.numel()) for parameter in vision_tower.parameters()
            ),
            "model_meta_parameter_count": 0,
            "vision_meta_parameter_count": 0,
            "correctnav_vision_projector_runtime_alignment": (
                correctnav_vision_runtime_audit
            ),
        }
        self.load_seconds = time.perf_counter() - started
        self.device_map = device_map

    def predict(
        self,
        images_rgb: np.ndarray,
        instruction: str,
        prediction_horizon: int,
        frame_timestamps_seconds: list[float] | None = None,
        video_duration_seconds: float | None = None,
        **_: Any,
    ) -> Dict[str, Any]:
        images = np.asarray(images_rgb, dtype=np.uint8)
        pixels = self.image_processor.preprocess(
            images,
            return_tensors="pt",
        )["pixel_values"]
        vision_tower = self.model.get_vision_tower()
        official_runtime = self.prompt_profile == "correctnav_eval_vln_r2r_6"
        pixels = pixels.to(
            device=vision_tower.device,
            dtype=(self.torch.float16 if official_runtime else vision_tower.dtype),
        )

        if self.prompt_profile == "correctnav_eval_vln_r2r_6":
            prompt_text = _official_r2r_prompt(
                instruction=instruction,
                frame_count=len(images),
                prediction_horizon=int(prediction_horizon),
                frame_timestamps_seconds=frame_timestamps_seconds,
                video_duration_seconds=video_duration_seconds,
            )
        else:
            prompt_text = _prompt(
                instruction=instruction,
                frame_count=len(images),
                prediction_horizon=int(prediction_horizon),
            )
        user_prompt = self.default_image_token + "\n" + prompt_text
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
        autocast_context = (
            self.torch.amp.autocast(device_type="cuda")
            if official_runtime and pixels.device.type == "cuda"
            else nullcontext()
        )
        with self.torch.inference_mode(), autocast_context:
            generated = self.model.generate(
                input_ids,
                images=[pixels],
                modalities=["video"],
                do_sample=False,
                temperature=0,
                max_new_tokens=self.max_new_tokens,
            )
        inference_seconds = time.perf_counter() - started
        if official_runtime:
            text = self.tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
            )[0].strip()
        else:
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

        actions = (
            parse_correctnav_official_four_actions(text)
            if official_runtime
            else parse_correctnav_actions(text, limit=int(prediction_horizon))
        )
        return {
            "text": text,
            "actions": actions,
            "runtime": {
                "inference_seconds": float(inference_seconds),
                "frames": int(len(images)),
                "pixel_values_shape": list(pixels.shape),
                "model_load_seconds": float(self.load_seconds),
                "device_map": self.device_map,
                "attention_implementation": "sdpa",
                "torch_dtype": "bfloat16",
                "prompt_profile": self.prompt_profile,
                "max_new_tokens": self.max_new_tokens,
                "pixel_values_dtype": str(pixels.dtype),
                "generation_cuda_autocast": official_runtime,
                "action_decoder": "correctnav_autoregressive_text",
                "action_parser_profile": (
                    "correctnav_eval_vln_r2r_6_first_four_csv_fields"
                    if official_runtime
                    else "nav3r_global_regex_limit_prediction_horizon"
                ),
                "effective_max_new_tokens": self.max_new_tokens,
                "vision_tower_path": self.vision_tower_path,
                "parameter_audit": self.parameter_audit,
                "peak_cuda_memory_allocated_mib": (
                    float(self.torch.cuda.max_memory_allocated() / (1024**2))
                    if self.torch.cuda.is_available()
                    else None
                ),
            },
        }
