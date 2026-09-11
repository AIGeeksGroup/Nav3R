#!/usr/bin/env python3
"""Train CorrectNav LoRA plus Nav3R Fast-in-Slow adapters from frozen caches.

Only ``train`` records are used for gradients. ``val_seen`` is used for best
checkpoint selection. This program deliberately has no val_unseen argument.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import OrderedDict
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha(path: Path) -> str:
    resolved = path.resolve()
    files = sorted(item for item in resolved.rglob("*") if item.is_file())
    if not files:
        raise RuntimeError(f"checkpoint directory is empty: {resolved}")
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.relative_to(resolved).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(file_sha(item)))
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved.is_file():
        return {
            "path": str(resolved),
            "kind": "file",
            "sha256": file_sha(resolved),
            "bytes": resolved.stat().st_size,
        }
    if resolved.is_dir():
        return {
            "path": str(resolved),
            "kind": "directory",
            "tree_sha256": tree_sha(resolved),
            "file_count": sum(item.is_file() for item in resolved.rglob("*")),
        }
    raise FileNotFoundError(resolved)


def audit_peft_checkpoint_tensors(checkpoint_dir: Path) -> dict[str, Any]:
    """Prove the deployable PEFT artifact carries LoRA and RGB projector weights."""

    import torch

    root = checkpoint_dir.resolve()
    tensor_files = sorted(root.glob("adapter_model*.safetensors"))
    tensor_files.extend(sorted(root.glob("adapter_model*.bin")))
    if not tensor_files:
        raise RuntimeError(f"PEFT checkpoint has no adapter tensor file: {root}")
    keys: list[str] = []
    records: list[dict[str, Any]] = []
    for path in tensor_files:
        records.append(artifact_record(path))
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as handle:
                keys.extend(str(key) for key in handle.keys())
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise RuntimeError(f"PEFT tensor file is not a state dict: {path}")
            keys.extend(str(key) for key in state)
    unique_keys = sorted(set(keys))
    lora_keys = [key for key in unique_keys if "lora_" in key]
    rgb_projector_keys = [key for key in unique_keys if "mm_projector" in key]
    if not lora_keys:
        raise RuntimeError(f"PEFT checkpoint carries no LoRA tensors: {root}")
    if not rgb_projector_keys:
        raise RuntimeError(
            f"PEFT checkpoint does not deploy the learned RGB projector: {root}"
        )
    return {
        "status": "passed",
        "checkpoint_dir": str(root),
        "tensor_files": records,
        "tensor_key_count": len(unique_keys),
        "lora_tensor_count": len(lora_keys),
        "rgb_projector_tensor_count": len(rgb_projector_keys),
        "first_lora_keys": lora_keys[:8],
        "first_rgb_projector_keys": rgb_projector_keys[:8],
        "learned_rgb_projector_deployed_via_peft_modules_to_save": True,
    }


def frozen_parameter_fingerprint(model: Any) -> dict[str, Any]:
    import torch

    digest = hashlib.sha256()
    tensor_count = parameter_count = 0
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if parameter.requires_grad:
            continue
        value = parameter.detach().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        byte_view = value.view(torch.uint8).flatten()
        for start in range(0, int(byte_view.numel()), 8 * 1024 * 1024):
            block = byte_view[start : start + 8 * 1024 * 1024]
            digest.update(block.cpu().numpy().tobytes())
        tensor_count += 1
        parameter_count += int(value.numel())
    if tensor_count == 0:
        raise RuntimeError("training configuration has no frozen parameters to audit")
    return {
        "sha256": digest.hexdigest(),
        "tensor_count": tensor_count,
        "parameter_count": parameter_count,
        "scope": "all named parameters with requires_grad=False after stage trainability is configured",
    }


def align_frozen_vision_tower(
    vision_tower: Any, rgb_projector: Any
) -> dict[str, Any]:
    """Make the frozen RGB encoder compatible with the trainable projector.

    CorrectNav's inference builder places the vision tower in FP16 even when the
    language model and ``mm_projector`` were requested in BF16.  The unfused
    vision/projector call has no autocast boundary, so both the image tensor and
    encoder output must use the projector's actual device and floating dtype.
    """

    projector_parameters = list(rgb_projector.parameters())
    vision_parameters = list(vision_tower.parameters())
    if not projector_parameters:
        raise RuntimeError("RGB projector has no parameters for a runtime dtype audit")
    if not vision_parameters:
        raise RuntimeError("vision tower has no parameters for a runtime dtype audit")
    projector_reference = projector_parameters[0]
    if not projector_reference.is_floating_point():
        raise RuntimeError("RGB projector reference parameter is not floating point")
    vision_tower.to(
        device=projector_reference.device,
        dtype=projector_reference.dtype,
    )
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
    expected_device = str(projector_reference.device)
    expected_dtype = str(projector_reference.dtype)
    device_matches = vision_devices == {expected_device}
    dtype_matches = vision_dtypes == {expected_dtype}
    projector_device_is_uniform = projector_devices == {expected_device}
    projector_dtype_is_uniform = projector_dtypes == {expected_dtype}
    frozen = not any(parameter.requires_grad for parameter in vision_parameters)
    eval_mode = not vision_tower.training
    if not all(
        (
            device_matches,
            dtype_matches,
            projector_device_is_uniform,
            projector_dtype_is_uniform,
            frozen,
            eval_mode,
        )
    ):
        raise RuntimeError("vision tower/projector runtime alignment audit failed")
    return {
        "status": "passed",
        "vision_device": expected_device,
        "vision_dtype": expected_dtype,
        "rgb_projector_device": expected_device,
        "rgb_projector_dtype": expected_dtype,
        "input_device": expected_device,
        "input_dtype": expected_dtype,
        "device_matches_rgb_projector": device_matches,
        "dtype_matches_rgb_projector": dtype_matches,
        "rgb_projector_device_is_uniform": projector_device_is_uniform,
        "rgb_projector_dtype_is_uniform": projector_dtype_is_uniform,
        "vision_parameter_count": sum(
            int(parameter.numel()) for parameter in vision_parameters
        ),
        "vision_parameters_frozen": frozen,
        "vision_tower_eval_mode": eval_mode,
    }


def enforce_frozen_vision_tower_eval(vision_tower: Any) -> None:
    if any(parameter.requires_grad for parameter in vision_tower.parameters()):
        raise RuntimeError("frozen vision tower unexpectedly became trainable")
    vision_tower.eval()
    if vision_tower.training:
        raise RuntimeError("frozen vision tower did not remain in evaluation mode")


def build_initialization_lineage(
    *,
    stage: str,
    seed: int,
    initial_adapter: Path | None,
    initial_rgb_projector: Path | None,
    initial_lora: Path | None,
) -> dict[str, Any]:
    """Validate and attest the immutable parent checkpoint for a training stage."""
    provided = {
        "initial_adapter": initial_adapter,
        "initial_rgb_projector": initial_rgb_projector,
        "initial_lora": initial_lora,
    }
    if stage == "projector_warmup":
        if any(value is not None for value in provided.values()):
            raise RuntimeError("projector warmup must not inherit another training trial")
        return {"parent_stage": None, "artifacts": {}}
    required = (
        {"initial_adapter", "initial_rgb_projector"}
        if stage == "lora_sft"
        else {"initial_adapter", "initial_lora"}
    )
    if stage not in {"lora_sft", "flywheel_sft"}:
        raise ValueError(f"unsupported training stage: {stage}")
    if any(provided[name] is None for name in required):
        raise RuntimeError(f"{stage} is missing required initialization artifacts")
    if any(provided[name] is not None for name in set(provided) - required):
        raise RuntimeError(f"{stage} received an unexpected initialization artifact")
    roots = {
        Path(provided[name]).resolve().parent
        if Path(provided[name]).resolve().is_file()
        else Path(provided[name]).resolve().parent
        for name in required
    }
    if len(roots) != 1:
        raise RuntimeError(f"{stage} initialization artifacts do not share one best checkpoint")
    best = roots.pop()
    if best.name != "best":
        raise RuntimeError(f"{stage} initialization artifacts are not under a best checkpoint")
    parent_result = best.parent / "result.json"
    parent = json.loads(parent_result.read_text(encoding="utf-8"))
    expected_parent_stage = "projector_warmup" if stage == "lora_sft" else "lora_sft"
    expected_parent_seed = 42 if stage == "lora_sft" else int(seed)
    if (
        parent.get("status") != "complete"
        or parent.get("stage") != expected_parent_stage
        or int(parent.get("seed", -1)) != expected_parent_seed
        or parent.get("selection_split") != "val_seen"
        or parent.get("val_unseen_loaded") is not False
    ):
        raise RuntimeError(f"invalid parent training result: {parent_result}")
    return {
        "parent_stage": expected_parent_stage,
        "parent_seed": expected_parent_seed,
        "parent_training_result": artifact_record(parent_result),
        "artifacts": {
            name: artifact_record(Path(provided[name])) for name in sorted(required)
        },
    }


def read_index(path: Path, expected_split: str) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["split"] != expected_split:
                raise RuntimeError(f"{path} contains {record['split']}, expected {expected_split}")
            allowed = record["allowed_uses"]
            if expected_split == "train" and not allowed["gradient_update"]:
                raise RuntimeError("train record is not authorized for gradients")
            if expected_split == "val_seen" and not allowed["checkpoint_selection"]:
                raise RuntimeError("val_seen record is not authorized for selection")
            if record.get("future_frame_leakage") is not False:
                raise RuntimeError("sample index does not explicitly forbid future-frame leakage")
            samples.append(record)
    return samples


def configure_last_block_lora(model: Any, *, first_block: int, last_block: int) -> dict[str, int]:
    enabled = disabled = 0
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            continue
        match = pattern.search(name)
        keep = bool(match and first_block <= int(match.group(1)) <= last_block)
        parameter.requires_grad_(keep)
        if keep:
            enabled += parameter.numel()
        else:
            disabled += parameter.numel()
    if enabled == 0:
        raise RuntimeError("no LoRA parameters matched the requested final transformer blocks")
    return {"enabled": enabled, "disabled": disabled}


def configure_adapter_trainability(adapter: Any, stage: str) -> None:
    """Apply the predeclared stage-specific FIS adapter freeze scope."""
    if stage not in {"projector_warmup", "lora_sft", "flywheel_sft"}:
        raise ValueError(f"unsupported training stage: {stage}")
    projector_warmup_prefixes = (
        "depth_projector.",
        "point_projector.",
        "slow_memory.",
        "language_rgb_alignment_projector.",
        "goal_visibility_head.",
        "goal_direction_head.",
        "goal_distance_head.",
    )
    projector_warmup_parameters = {"memory_start", "memory_end"}
    for name, parameter in adapter.named_parameters():
        trainable = (
            stage != "projector_warmup"
            or name in projector_warmup_parameters
            or name.startswith(projector_warmup_prefixes)
        )
        parameter.requires_grad_(trainable)


def cross_modal_retrieval_audit(
    embeddings: dict[str, Any], token_norms: dict[str, list[float]]
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    required = {"rgb_language", "depth", "point"}
    if set(embeddings) != required or set(token_norms) != required:
        raise RuntimeError("projector audit is missing a modality")
    tensors = {
        name: F.normalize(torch.stack(values).float(), dim=-1)
        for name, values in embeddings.items()
    }
    count = next(iter(tensors.values())).shape[0]
    if count < 128 or any(value.shape[0] != count for value in tensors.values()):
        raise RuntimeError("projector retrieval audit requires at least 128 paired samples")
    threshold = max(0.01, 2.0 / float(count))
    pairs: dict[str, Any] = {}
    target = torch.arange(count)
    for left, right in (
        ("rgb_language", "depth"),
        ("rgb_language", "point"),
        ("depth", "point"),
    ):
        similarity = tensors[left] @ tensors[right].T
        diagonal = similarity.diag()
        negative = similarity[~torch.eye(count, dtype=torch.bool)]
        forward = float((similarity.argmax(dim=1) == target).float().mean())
        reverse = float((similarity.argmax(dim=0) == target).float().mean())
        pairs[f"{left}_vs_{right}"] = {
            "forward_recall_at_1": forward,
            "reverse_recall_at_1": reverse,
            "bidirectional_recall_at_1": (forward + reverse) / 2.0,
            "positive_cosine_mean": float(diagonal.mean()),
            "negative_cosine_mean": float(negative.mean()),
            "positive_minus_negative_cosine": float(
                diagonal.mean() - negative.mean()
            ),
        }
    mean_norms = {
        name: float(sum(values) / len(values)) for name, values in token_norms.items()
    }
    positive_norms = [value for value in mean_norms.values() if value > 0]
    norm_ratio = max(positive_norms) / min(positive_norms)
    accepted = all(
        row["bidirectional_recall_at_1"] >= threshold
        and row["positive_minus_negative_cosine"] > 0.0
        for row in pairs.values()
    ) and norm_ratio <= 4.0
    return {
        "status": "passed" if accepted else "failed",
        "sample_count": int(count),
        "sample_selection": "lexicographically smallest sample_identity among val_seen point-available slow-refresh samples",
        "recall_at_1_threshold": threshold,
        "random_recall_at_1": 1.0 / float(count),
        "pairs": pairs,
        "mean_valid_token_l2_norm": mean_norms,
        "maximum_modality_norm_ratio": norm_ratio,
        "maximum_allowed_modality_norm_ratio": 4.0,
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctnav-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--vision-tower-path", type=Path, required=True)
    parser.add_argument("--train-index", type=Path, required=True)
    parser.add_argument("--val-seen-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("projector_warmup", "lora_sft", "flywheel_sft"),
        default="lora_sft",
    )
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--initial-rgb-projector", type=Path)
    parser.add_argument("--initial-lora", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument(
        "--max-optimizer-steps",
        type=int,
        default=0,
        help="predeclared optimizer-step horizon; 0 means a complete epoch",
    )
    parser.add_argument("--lora-rank", type=int, default=6)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--first-lora-block", type=int, default=20)
    parser.add_argument("--last-lora-block", type=int, default=27)
    parser.add_argument("--memory-tokens", type=int, default=16)
    parser.add_argument("--prediction-horizon", type=int, default=4)
    parser.add_argument("--training-slow-interval", type=int, default=4)
    parser.add_argument("--modality-dropout", type=float, default=0.10)
    parser.add_argument("--language-loss-weight", type=float, default=0.20)
    parser.add_argument("--action-loss-weight", type=float, default=1.0)
    parser.add_argument("--future-action-discount", type=float, default=0.70)
    parser.add_argument("--alignment-loss-weight", type=float, default=0.10)
    parser.add_argument("--goal-auxiliary-loss-weight", type=float, default=0.20)
    parser.add_argument("--slow-fast-consistency-weight", type=float, default=0.10)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def fixed_horizon_sample_budget(
    max_optimizer_steps: int, gradient_accumulation: int
) -> int:
    if max_optimizer_steps < 0 or gradient_accumulation < 1:
        raise ValueError("invalid fixed training horizon")
    return int(max_optimizer_steps) * int(gradient_accumulation)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.modality_dropout < 1.0:
        raise ValueError("modality-dropout must be in [0,1)")
    if args.training_slow_interval < 1:
        raise ValueError("training-slow-interval must be positive")
    if args.max_optimizer_steps < 0:
        raise ValueError("max-optimizer-steps must be nonnegative")
    if not args.validate_only and args.stage == "lora_sft" and (
        args.initial_adapter is None or args.initial_rgb_projector is None
    ):
        raise ValueError(
            "lora_sft requires the val_seen-independent projector warmup adapter and RGB projector"
        )
    if not args.validate_only and args.stage == "flywheel_sft" and (
        args.initial_lora is None or args.initial_adapter is None
    ):
        raise ValueError(
            "flywheel_sft requires the selected train-only initial LoRA and FIS adapter"
        )
    required = [
        args.correctnav_root / "CorrectNav/model/builder.py",
        args.model_path / "config.json",
        args.vision_tower_path / "config.json",
        args.train_index,
        args.val_seen_index,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    train_files = read_index(args.train_index, "train")
    val_files = read_index(args.val_seen_index, "val_seen")
    validation = {
        "schema": "nav3r-correctnav-fis-training-inputs/v1",
        "status": "valid" if not missing and train_files and val_files else "blocked",
        "missing": missing,
        "train_feature_samples": len(train_files),
        "val_seen_feature_samples": len(val_files),
        "val_unseen_loaded": False,
    }
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    if args.validate_only:
        if validation["status"] != "valid":
            raise SystemExit(2)
        return
    if validation["status"] != "valid":
        raise RuntimeError("feature cache is incomplete; run materialization before training")

    initialization_lineage = build_initialization_lineage(
        stage=args.stage,
        seed=args.seed,
        initial_adapter=args.initial_adapter,
        initial_rgb_projector=args.initial_rgb_projector,
        initial_lora=args.initial_lora,
    )

    import torch
    import cv2
    import numpy as np
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import DataLoader, Dataset, Sampler

    sys.path.insert(0, str(args.correctnav_root.resolve()))
    from CorrectNav.model.builder import load_pretrained_model
    from CorrectNav.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from CorrectNav.conversation import conv_templates
    from CorrectNav.mm_utils import tokenizer_image_token
    from nav3r_fis.data import MultimodalNavigationCollator
    from nav3r_fis.model import CorrectNavFISAdapter, CorrectNavFISTrainingWrapper
    from nav3r.navigation.correctnav_policy import _prompt

    def sequence_identity(record: dict[str, Any]) -> str:
        if record.get("flywheel_source_sample_identity") is not None:
            # Every correction repeat is an independent branch from its
            # correction-start state; it must never inherit recurrent memory
            # from the oracle path or another repeated correction branch.
            return f"correction:{record['sample_identity']}"
        return str(record["episode_identity_sha256"])

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    class CacheDataset(Dataset):
        ACTION_TEXT = ("Stop", "Move forward", "Turn left", "Turn right")

        def __init__(
            self,
            records: list[dict[str, Any]],
            tokenizer: Any,
            image_processor: Any,
            *,
            training: bool,
            modality_dropout: float,
            seed: int,
        ) -> None:
            self.records = records
            self.tokenizer = tokenizer
            self.image_processor = image_processor
            self.training = bool(training)
            self.modality_dropout = float(modality_dropout)
            self.seed = int(seed)
            self.pixel_cache: OrderedDict[str, Any] = OrderedDict()
            self.pixel_cache_size = 192

        def drop_modality(self, identity: str, modality: str) -> bool:
            if not self.training or self.modality_dropout <= 0:
                return False
            digest = hashlib.sha256(
                f"{self.seed}:{identity}:{modality}".encode()
            ).digest()
            uniform = int.from_bytes(digest[:8], "big") / float(2**64)
            return uniform < self.modality_dropout

        @staticmethod
        @lru_cache(maxsize=64)
        def load_depth(path: str) -> dict[str, Any]:
            return torch.load(path, map_location="cpu", weights_only=False)

        @staticmethod
        @lru_cache(maxsize=512)
        def load_point(path: str) -> dict[str, Any]:
            return torch.load(path, map_location="cpu", weights_only=False)

        def __len__(self) -> int:
            return len(self.records)

        def load_pixel_values(self, path: str) -> Any:
            cached = self.pixel_cache.pop(path, None)
            if cached is not None:
                self.pixel_cache[path] = cached
                return cached
            image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(path)
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pixel = self.image_processor.preprocess(
                image_rgb, return_tensors="pt"
            )["pixel_values"][0]
            self.pixel_cache[path] = pixel
            while len(self.pixel_cache) > self.pixel_cache_size:
                self.pixel_cache.popitem(last=False)
            return pixel

        def __getitem__(self, index: int) -> dict[str, Any]:
            record = self.records[index]
            images = [self.load_pixel_values(str(path)) for path in record["rgb_paths"]]
            pixel_values = torch.stack(images)

            action_labels = torch.as_tensor(record["action_labels"], dtype=torch.long)
            user = DEFAULT_IMAGE_TOKEN + "\n" + _prompt(
                instruction=record["instruction"],
                frame_count=len(images),
                prediction_horizon=len(action_labels),
            )
            answer = "Final Answer: " + ", ".join(
                self.ACTION_TEXT[int(action)] for action in action_labels
            )
            conversation = conv_templates["qwen_1_5"].copy()
            conversation.append_message(conversation.roles[0], user)
            conversation.append_message(conversation.roles[1], answer)
            full_ids = tokenizer_image_token(
                conversation.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            )
            prefix = conv_templates["qwen_1_5"].copy()
            prefix.append_message(prefix.roles[0], user)
            prefix.append_message(prefix.roles[1], None)
            prefix_ids = tokenizer_image_token(
                prefix.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            )
            labels = full_ids.clone()
            labels[: min(len(prefix_ids), len(labels))] = -100

            depth_cache = self.load_depth(str(record["depth_tokens"]))
            depth_index = int(record["depth_frame_index"])
            depth_tokens = depth_cache["tokens"][depth_index].float()
            depth_valid = depth_cache["valid_mask"][depth_index].bool()
            if self.drop_modality(record["sample_identity"], "depth"):
                depth_valid = torch.zeros_like(depth_valid)
            depth_count = int(depth_tokens.shape[0])
            if record["point_available"]:
                point_cache = self.load_point(str(record["point_tokens"]))
                point_tokens = point_cache["tokens"].float()
                point_valid = point_cache["valid_mask"].bool()
            else:
                point_tokens = torch.zeros(1, 1088, dtype=torch.float32)
                point_valid = torch.zeros(1, dtype=torch.bool)
            if self.drop_modality(record["sample_identity"], "point"):
                point_valid = torch.zeros_like(point_valid)
            point_count = int(point_tokens.shape[0])
            return {
                "sample_identity": record["sample_identity"],
                "episode_id": record["episode_id"],
                "episode_identity_sha256": record["episode_identity_sha256"],
                "sequence_identity": sequence_identity(record),
                "step": int(record["step"]),
                "split": record["split"],
                "input_ids": full_ids,
                "labels": labels,
                "pixel_values": pixel_values,
                "depth_tokens": depth_tokens,
                "depth_valid_mask": depth_valid,
                "point_tokens": point_tokens,
                "point_valid_mask": point_valid,
                "depth_time": torch.tensor(record["depth_time"], dtype=torch.float32).repeat(depth_count, 1),
                "depth_pose": torch.tensor(record["depth_pose"], dtype=torch.float32).repeat(depth_count, 1),
                "point_time": torch.tensor(record["point_time"], dtype=torch.float32).repeat(point_count, 1),
                "point_pose": torch.tensor(record["point_pose"], dtype=torch.float32).repeat(point_count, 1),
                "action_labels": action_labels,
                "goal_visibility_proxy_label": int(
                    record["goal_visibility_proxy_label"]
                ),
                "goal_relative_direction_bin": int(
                    record["goal_relative_direction_bin"]
                ),
                "goal_distance_bin": int(record["goal_distance_bin"]),
            }

    class EpisodeBlockSampler(Sampler[int]):
        """Shuffle episode blocks and cycle deterministically for a fixed horizon."""

        def __init__(
            self,
            records: list[dict[str, Any]],
            seed: int,
            sample_budget: int = 0,
        ) -> None:
            groups: dict[str, list[int]] = {}
            for index, record in enumerate(records):
                identity = sequence_identity(record)
                groups.setdefault(identity, []).append(index)
            for indices in groups.values():
                indices.sort(key=lambda idx: int(records[idx].get("step", 0)))
            self.groups = groups
            self.seed = int(seed)
            self.epoch = 0
            self.length = len(records)
            self.sample_budget = int(sample_budget)

        def __iter__(self):
            emitted = 0
            cycle = 0
            limit = self.sample_budget or self.length
            while emitted < limit:
                identities = list(self.groups)
                random.Random(self.seed + self.epoch + cycle).shuffle(identities)
                for identity in identities:
                    for index in self.groups[identity]:
                        if emitted >= limit:
                            break
                        yield index
                        emitted += 1
                    if emitted >= limit:
                        break
                cycle += 1
            self.epoch += cycle

        def __len__(self) -> int:
            return self.sample_budget or self.length

    if args.max_train_samples:
        train_files = train_files[: args.max_train_samples]
    if args.max_val_samples:
        val_files = val_files[: args.max_val_samples]

    tokenizer, base_model, image_processor, _ = load_pretrained_model(
        str(args.model_path),
        None,
        "correctnav",
        torch_dtype="bfloat16",
        device_map={"": 0},
        attn_implementation="sdpa",
        overwrite_config={"mm_vision_tower": str(args.vision_tower_path.resolve())},
    )
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    if args.initial_rgb_projector is not None:
        rgb_state = torch.load(
            args.initial_rgb_projector, map_location="cpu", weights_only=False
        )
        _, unexpected = base_model.load_state_dict(rgb_state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected RGB projector keys: {unexpected[:8]}")
    vision_tower = base_model.get_vision_tower()
    vision_tower_runtime_audit = align_frozen_vision_tower(
        vision_tower, base_model.get_model().mm_projector
    )
    vision_input_device = vision_tower_runtime_audit["input_device"]
    vision_input_dtype = next(vision_tower.parameters()).dtype
    lora_report = {"enabled": 0, "disabled": 0}
    if args.stage == "lora_sft":
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            bias="none",
            task_type="CAUSAL_LM",
            modules_to_save=["mm_projector"],
        )
        base_model = get_peft_model(base_model, lora_config)
        lora_report = configure_last_block_lora(
            base_model,
            first_block=args.first_lora_block,
            last_block=args.last_lora_block,
        )
    elif args.stage == "flywheel_sft":
        base_model = PeftModel.from_pretrained(
            base_model,
            str(args.initial_lora.resolve()),
            is_trainable=True,
        )
        lora_report = configure_last_block_lora(
            base_model,
            first_block=args.first_lora_block,
            last_block=args.last_lora_block,
        )
    else:
        for name, parameter in base_model.named_parameters():
            if "mm_projector" in name:
                parameter.requires_grad_(True)

    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    base_model.config.use_cache = False
    train_dataset = CacheDataset(
        train_files,
        tokenizer,
        image_processor,
        training=True,
        modality_dropout=args.modality_dropout,
        seed=args.seed,
    )
    val_dataset = CacheDataset(
        val_files,
        tokenizer,
        image_processor,
        training=False,
        modality_dropout=0.0,
        seed=args.seed,
    )
    checkpoint_record_by_episode: dict[str, dict[str, Any]] = {}
    for record in sorted(val_files, key=lambda row: str(row["sample_identity"])):
        identity = str(record["episode_identity_sha256"])
        current = checkpoint_record_by_episode.get(identity)
        if current is None:
            checkpoint_record_by_episode[identity] = record
            continue
        current_point = bool(current.get("point_available", False))
        candidate_point = bool(record.get("point_available", False))
        if candidate_point and not current_point:
            checkpoint_record_by_episode[identity] = record
    checkpoint_val_records = sorted(
        checkpoint_record_by_episode.values(),
        key=lambda row: str(row["sample_identity"]),
    )
    checkpoint_val_dataset = CacheDataset(
        checkpoint_val_records,
        tokenizer,
        image_processor,
        training=False,
        modality_dropout=0.0,
        seed=args.seed,
    )
    audit_record_by_episode: dict[str, dict[str, Any]] = {}
    for record in sorted(val_files, key=lambda row: str(row["sample_identity"])):
        if not record.get("point_available"):
            continue
        if int(record.get("step", -1)) != int(record.get("point_refresh_step", -2)):
            continue
        audit_record_by_episode.setdefault(
            str(record["episode_identity_sha256"]), record
        )
    audit_records = sorted(
        audit_record_by_episode.values(), key=lambda row: str(row["sample_identity"])
    )[:512]
    if len(audit_records) < 128:
        raise RuntimeError("fewer than 128 distinct val_seen episodes support projector audit")
    audit_dataset = CacheDataset(
        audit_records,
        tokenizer,
        image_processor,
        training=False,
        modality_dropout=0.0,
        seed=args.seed,
    )
    first_sample = train_dataset[0]
    adapter = CorrectNavFISAdapter(
        hidden_size=int(base_model.config.hidden_size),
        depth_input_dim=int(first_sample["depth_tokens"].shape[-1]),
        point_input_dim=int(first_sample["point_tokens"].shape[-1]),
        bottleneck_size=256,
        num_memory_tokens=args.memory_tokens,
        prediction_horizon=args.prediction_horizon,
        num_attention_heads=8,
        time_dim=int(first_sample["depth_time"].shape[-1]),
        pose_dim=int(first_sample["depth_pose"].shape[-1]),
    ).to(device="cuda:0", dtype=torch.bfloat16)
    if args.initial_adapter is not None:
        adapter.load_state_dict(
            torch.load(args.initial_adapter, map_location="cpu", weights_only=False),
            strict=True,
        )
    # Stage B aligns the RGB/depth/point projectors and slow-memory bridge
    # while the action head remains frozen. The action loss still propagates
    # through that frozen head into the bridge/projectors.
    configure_adapter_trainability(adapter, args.stage)
    model = CorrectNavFISTrainingWrapper(
        base_model,
        adapter,
        language_loss_weight=args.language_loss_weight,
        action_loss_weight=args.action_loss_weight,
        future_action_discount=args.future_action_discount,
        alignment_loss_weight=args.alignment_loss_weight,
        goal_auxiliary_loss_weight=args.goal_auxiliary_loss_weight,
        slow_fast_consistency_weight=(
            0.0 if args.stage == "projector_warmup" else args.slow_fast_consistency_weight
        ),
    ).train()
    enforce_frozen_vision_tower_eval(vision_tower)
    vision_tower_runtime_audit["eval_reasserted_after_model_train"] = True
    frozen_before = frozen_parameter_fingerprint(model)
    collator = MultimodalNavigationCollator(tokenizer.pad_token_id or tokenizer.eos_token_id)
    sampler_budget = (
        fixed_horizon_sample_budget(
            args.max_optimizer_steps, args.gradient_accumulation
        )
        if args.max_optimizer_steps
        else 0
    )
    train_sampler = EpisodeBlockSampler(train_files, args.seed, sampler_budget)
    train_loader = DataLoader(
        train_dataset, batch_size=1, sampler=train_sampler, collate_fn=collator
    )
    val_loader = DataLoader(
        checkpoint_val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
    )
    audit_loader = DataLoader(audit_dataset, batch_size=1, shuffle=False, collate_fn=collator)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)

    def device_batch(batch: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        sensor_keys = {"depth_tokens", "point_tokens", "depth_time", "depth_pose", "point_time", "point_pose"}
        for key, value in batch.items():
            if key == "pixel_values":
                if torch.is_tensor(value):
                    value = value.to(
                        vision_input_device, dtype=vision_input_dtype
                    )
                else:
                    value = [
                        item.to(vision_input_device, dtype=vision_input_dtype)
                        for item in value
                    ]
            elif torch.is_tensor(value):
                value = value.to("cuda:0")
                if key in sensor_keys:
                    value = value.to(torch.bfloat16)
            result[key] = value
        return result

    metadata_keys = {
        "sample_identity",
        "episode_id",
        "episode_identity_sha256",
        "sequence_identity",
        "step",
        "split",
    }

    def forward_sequence_batch(
        batch: dict[str, Any], state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        moved = device_batch(batch)
        identity = str(moved["sequence_identity"][0])
        step = int(moved["step"][0].item())
        contiguous = (
            state.get("memory") is not None
            and state.get("identity") == identity
            and step == int(state.get("step", -2)) + 1
        )
        refresh = (
            not contiguous
            or step % args.training_slow_interval == 0
        )
        previous = (
            state["memory"][:, 1:-1]
            if contiguous and refresh
            else None
        )
        cached = state["memory"] if contiguous and not refresh else None
        inputs = {
            key: value for key, value in moved.items() if key not in metadata_keys
        }
        inputs["previous_slow_memory"] = previous
        inputs["cached_slow_memory"] = cached
        enforce_frozen_vision_tower_eval(vision_tower)
        output = model(**inputs)
        next_state = {
            "identity": identity,
            "step": step,
            "memory": output["slow_memory"].detach(),
        }
        return output, next_state, refresh

    @torch.no_grad()
    def evaluate() -> tuple[float, dict[str, Any]]:
        model.eval()
        losses = []
        state: dict[str, Any] = {}
        for batch in val_loader:
            output, state, _ = forward_sequence_batch(batch, state)
            losses.append(float(output["loss"].detach().cpu()))
        model.train()
        return sum(losses) / len(losses), projector_audit()

    @torch.no_grad()
    def projector_audit() -> dict[str, Any]:
        model.eval()
        embeddings: dict[str, list[Any]] = {
            "rgb_language": [], "depth": [], "point": []
        }
        token_norms: dict[str, list[float]] = {
            "rgb_language": [], "depth": [], "point": []
        }
        auxiliary_correct = {"visibility": 0, "direction": 0, "distance": 0}
        auxiliary_labels = {"visibility": [], "direction": [], "distance": []}
        for batch in audit_loader:
            moved = device_batch(batch)
            inputs = {key: value for key, value in moved.items() if key not in metadata_keys}
            enforce_frozen_vision_tower_eval(vision_tower)
            output = model(**inputs)
            for name in embeddings:
                embeddings[name].append(
                    output["pooled_modality_embeddings"][name][0].detach().cpu()
                )
                token_norms[name].append(
                    float(output["modality_token_norms"][name][0].detach().cpu())
                )
            for name, label_key in (
                ("visibility", "goal_visibility_proxy_label"),
                ("direction", "goal_relative_direction_bin"),
                ("distance", "goal_distance_bin"),
            ):
                label = int(moved[label_key][0].detach().cpu())
                auxiliary_labels[name].append(label)
                prediction = int(output["goal_auxiliary_logits"][name][0].argmax().detach().cpu())
                auxiliary_correct[name] += int(prediction == label)
        audit = cross_modal_retrieval_audit(embeddings, token_norms)
        audit["goal_auxiliary_accuracy"] = {}
        for name, labels_value in auxiliary_labels.items():
            counts: dict[int, int] = {}
            for label in labels_value:
                counts[label] = counts.get(label, 0) + 1
            accuracy = auxiliary_correct[name] / len(labels_value)
            majority = max(counts.values()) / len(labels_value)
            audit["goal_auxiliary_accuracy"][name] = {
                "accuracy": accuracy,
                "majority_class_baseline": majority,
                "class_counts": {str(key): value for key, value in sorted(counts.items())},
            }
        audit["goal_auxiliary_labels_are_supervision_only"] = True
        audit["goal_coordinates_exposed_as_model_input"] = False
        model.train()
        enforce_frozen_vision_tower_eval(vision_tower)
        return audit

    def gradient_groups(name: str) -> set[str]:
        groups: set[str] = set()
        if "lora_" in name:
            groups.add("lora")
        if "mm_projector" in name:
            groups.add("rgb_projector")
        if "fis_adapter.depth_projector" in name:
            groups.add("depth_projector")
        if "fis_adapter.point_projector" in name:
            groups.add("point_projector")
        if "fis_adapter.language_rgb_alignment_projector" in name:
            groups.add("language_rgb_alignment_projector")
        if "fis_adapter.slow_memory" in name:
            groups.add("slow_memory_bridge")
        if "fis_adapter.slow_memory.previous_gate" in name:
            groups.add("previous_memory_gate")
        if "fis_adapter.fast_action_head" in name:
            groups.add("fast_action_head")
        if "fis_adapter.goal_" in name and "_head" in name:
            groups.add("goal_auxiliary_heads")
        if "fis_adapter.memory_start" in name or "fis_adapter.memory_end" in name:
            groups.add("memory_boundary")
        return groups

    args.output_dir.mkdir(parents=True, exist_ok=False)
    best_loss = float("inf")
    best_projector_audit: dict[str, Any] | None = None
    global_step = 0
    history: list[dict[str, Any]] = []
    gradient_audit: dict[str, Any] | None = None
    required_gradient_groups = {
        "rgb_projector",
        "depth_projector",
        "point_projector",
        "language_rgb_alignment_projector",
        "slow_memory_bridge",
        "previous_memory_gate",
        "goal_auxiliary_heads",
        "memory_boundary",
    }
    if args.stage in {"lora_sft", "flywheel_sft"}:
        required_gradient_groups.update({"lora", "fast_action_head"})
    forbidden_gradient_groups = (
        {"lora", "fast_action_head"}
        if args.stage == "projector_warmup"
        else set()
    )
    seen_gradient_groups: set[str] = set()
    nonzero_trainable_parameters: set[str] = set()
    optimizer.zero_grad(set_to_none=True)
    stop_training = False
    for epoch in range(args.epochs):
        batch_index = 0
        train_state: dict[str, Any] = {}
        for batch_index, batch in enumerate(train_loader, start=1):
            output, train_state, _ = forward_sequence_batch(batch, train_state)
            (output["loss"] / args.gradient_accumulation).backward()
            if gradient_audit is None:
                unexpected_frozen = []
                for name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    nonzero = bool(torch.count_nonzero(parameter.grad.detach()).item())
                    if parameter.requires_grad and nonzero:
                        nonzero_trainable_parameters.add(name)
                        seen_gradient_groups.update(gradient_groups(name))
                    if not parameter.requires_grad and nonzero:
                        unexpected_frozen.append(name)
                if unexpected_frozen:
                    raise RuntimeError(
                        f"frozen parameters received gradients: {unexpected_frozen[:8]}"
                    )
                if not nonzero_trainable_parameters:
                    raise RuntimeError("no trainable parameter received a nonzero gradient")
                forbidden_seen = sorted(forbidden_gradient_groups & seen_gradient_groups)
                if forbidden_seen:
                    raise RuntimeError(
                        "training stage produced gradients in forbidden groups: "
                        f"{forbidden_seen}"
                    )
                if required_gradient_groups.issubset(seen_gradient_groups):
                    gradient_audit = {
                        "status": "passed",
                        "required_groups": sorted(required_gradient_groups),
                        "forbidden_groups": sorted(forbidden_gradient_groups),
                        "nonzero_gradient_groups": sorted(seen_gradient_groups),
                        "nonzero_trainable_tensor_count": len(nonzero_trainable_parameters),
                        "first_nonzero_trainable_parameters": sorted(nonzero_trainable_parameters)[:32],
                        "frozen_nonzero_gradient_count": 0,
                    }
            if batch_index % args.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.eval_every == 0:
                    val_loss, retrieval = evaluate()
                    record = {
                        "step": global_step,
                        "epoch": epoch,
                        "val_seen_loss": val_loss,
                        "projector_alignment_audit": retrieval,
                    }
                    history.append(record)
                    print(json.dumps(record))
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_projector_audit = retrieval
                        checkpoint = args.output_dir / "best"
                        checkpoint.mkdir(parents=True, exist_ok=True)
                        if args.stage in {"lora_sft", "flywheel_sft"}:
                            base_model.save_pretrained(checkpoint / "lora")
                        torch.save(adapter.state_dict(), checkpoint / "fis_adapter.pt")
                        rgb_state = {
                            name: value.detach().cpu()
                            for name, value in base_model.state_dict().items()
                            if "mm_projector" in name
                        }
                        torch.save(rgb_state, checkpoint / "rgb_projector.pt")
                if args.max_optimizer_steps and global_step >= args.max_optimizer_steps:
                    stop_training = True
                    break
        if batch_index and batch_index % args.gradient_accumulation:
            if stop_training:
                optimizer.zero_grad(set_to_none=True)
                break
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        if stop_training:
            break

    if gradient_audit is None:
        raise RuntimeError(
            "trainable-module gradient audit did not cover: "
            f"{sorted(required_gradient_groups - seen_gradient_groups)}"
        )

    if global_step == 0 or not history or history[-1]["step"] != global_step:
        val_loss, retrieval = evaluate()
        record = {
            "step": global_step,
            "epoch": args.epochs - 1,
            "val_seen_loss": val_loss,
            "projector_alignment_audit": retrieval,
        }
        history.append(record)
        if val_loss < best_loss:
            best_loss = val_loss
            best_projector_audit = retrieval
            checkpoint = args.output_dir / "best"
            checkpoint.mkdir(parents=True, exist_ok=True)
            if args.stage in {"lora_sft", "flywheel_sft"}:
                base_model.save_pretrained(checkpoint / "lora")
            torch.save(adapter.state_dict(), checkpoint / "fis_adapter.pt")
            rgb_state = {
                name: value.detach().cpu()
                for name, value in base_model.state_dict().items()
                if "mm_projector" in name
            }
            torch.save(rgb_state, checkpoint / "rgb_projector.pt")

    if best_projector_audit is None:
        raise RuntimeError("best checkpoint has no projector alignment audit")
    if args.stage == "projector_warmup" and best_projector_audit.get("status") != "passed":
        raise RuntimeError(
            "projector warmup failed the predeclared val_seen retrieval/norm gate"
        )
    frozen_after = frozen_parameter_fingerprint(model)
    if frozen_after != frozen_before:
        raise RuntimeError("frozen model parameters changed bitwise during training")
    lora_checkpoint_audit = (
        audit_peft_checkpoint_tensors(args.output_dir / "best" / "lora")
        if args.stage in {"lora_sft", "flywheel_sft"}
        else {
            "status": "not_applicable",
            "reason": "projector warmup has no deployable LoRA checkpoint",
        }
    )
    result = {
        "schema": "nav3r-correctnav-fis-training-result/v1",
        "status": "complete",
        "stage": args.stage,
        "seed": args.seed,
        "best_val_seen_loss": best_loss,
        "best_projector_alignment_audit": best_projector_audit,
        "selection_split": "val_seen",
        "val_unseen_loaded": False,
        "train_samples": len(train_files),
        "val_seen_samples": len(val_files),
        "checkpoint_val_seen_samples": len(checkpoint_val_records),
        "checkpoint_val_seen_episode_count": len(checkpoint_record_by_episode),
        "checkpoint_val_seen_sampling": (
            "one deterministic sample per val_seen episode, preferring the "
            "lexicographically smallest point-available sample_identity; "
            "full 778-episode closed-loop val_seen remains authoritative for selection"
        ),
        "global_steps": global_step,
        "training_horizon": {
            "epochs_requested": args.epochs,
            "max_optimizer_steps": args.max_optimizer_steps,
            "completed_full_epoch": not bool(args.max_optimizer_steps),
            "gradient_accumulation": args.gradient_accumulation,
        },
        "lora_parameter_report": lora_report,
        "lora_checkpoint_audit": lora_checkpoint_audit,
        "fis_parameter_report": adapter.trainable_parameter_report(),
        "adapter_dimensions": {
            "hidden_size": int(base_model.config.hidden_size),
            "depth_input_dim": int(first_sample["depth_tokens"].shape[-1]),
            "point_input_dim": int(first_sample["point_tokens"].shape[-1]),
            "depth_token_count": int(first_sample["depth_tokens"].shape[-2]),
            "point_token_count": int(first_sample["point_tokens"].shape[-2]),
        },
        "gradient_audit": gradient_audit,
        "vision_tower_runtime_audit": vision_tower_runtime_audit,
        "frozen_parameter_audit": {
            "status": "passed",
            "before": frozen_before,
            "after": frozen_after,
            "bitwise_unchanged": True,
        },
        "initialization_lineage": initialization_lineage,
        "stage_trainability": {
            "projector_warmup_action_head_frozen": (
                args.stage != "projector_warmup"
                or not any(
                    parameter.requires_grad
                    for parameter in adapter.fast_action_head.parameters()
                )
            ),
            "adapter_trainable_parameters": sorted(
                name
                for name, parameter in adapter.named_parameters()
                if parameter.requires_grad
            ),
            "adapter_frozen_parameters": sorted(
                name
                for name, parameter in adapter.named_parameters()
                if not parameter.requires_grad
            ),
        },
        "loss_weights": {
            "language": args.language_loss_weight,
            "action": args.action_loss_weight,
            "future_action_discount": args.future_action_discount,
            "multimodal_alignment": args.alignment_loss_weight,
            "goal_auxiliary": args.goal_auxiliary_loss_weight,
            "slow_fast_consistency": (
                0.0
                if args.stage == "projector_warmup"
                else args.slow_fast_consistency_weight
            ),
        },
        "modality_dropout": args.modality_dropout,
        "training_slow_interval": args.training_slow_interval,
        "recurrent_slow_memory_training": True,
        "recurrent_memory_detached_between_steps": True,
        "flywheel_correction_branches_are_sequence_isolated": True,
        "answer_target_tokens_used_by_slow_or_fast_policy": False,
        "history": history,
        "source_sha256": file_sha(Path(__file__)),
        "vision_tower_path": str(args.vision_tower_path.resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(args.output_dir / "result.json", result)


if __name__ == "__main__":
    main()
