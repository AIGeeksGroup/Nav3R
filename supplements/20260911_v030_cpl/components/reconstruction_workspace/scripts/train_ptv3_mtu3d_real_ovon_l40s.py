#!/usr/bin/env python3
"""Train the frozen PTv3->MTU3D adapter with real OVON supervision.

The script intentionally bypasses MTU3D's full dataset stack, which also
requires the 154 GB Stage-1 source package. It reproduces the published Stage-2
fields from the verified feature/VLE bundles and evaluates on one held-out
scene. Results are offline grounding/decision metrics, never closed-loop SR/SPL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F


FEATURE_FIELDS = ("object_box", "object_feat", "object_open_vocab_feat")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def uniformly_limit(items: list[Any], limit: int) -> list[Any]:
    if limit <= 0 or len(items) <= limit:
        return items
    indices = np.linspace(0, len(items) - 1, limit).round().astype(int)
    return [items[int(index)] for index in sorted(set(indices.tolist()))]


def balanced_limit_decisions(
    decisions: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Uniformly sample while balancing object and frontier decisions."""

    if limit <= 0 or len(decisions) <= limit:
        return decisions
    indexed = list(enumerate(decisions))
    object_items = [item for item in indexed if item[1]["is_object_decision"]]
    frontier_items = [item for item in indexed if not item[1]["is_object_decision"]]
    object_target = min(len(object_items), (limit + 1) // 2)
    frontier_target = min(len(frontier_items), limit - object_target)
    remaining = limit - object_target - frontier_target
    if remaining:
        object_extra = min(len(object_items) - object_target, remaining)
        object_target += object_extra
        frontier_target += min(
            len(frontier_items) - frontier_target, remaining - object_extra
        )
    selected = uniformly_limit(object_items, object_target) + uniformly_limit(
        frontier_items, frontier_target
    )
    return [decision for _, decision in sorted(selected, key=lambda item: item[0])]


def load_feature_memory(paths: Iterable[Path]) -> dict[int, dict[str, list[Any]]]:
    """Merge MTU3D sub-scan feature files exactly like EmbodiedVLEBase."""

    merged: dict[int, dict[str, list[Any]]] = defaultdict(
        lambda: defaultdict(list)
    )
    path_count = 0
    for path in sorted(paths):
        path_count += 1
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError(f"Unexpected feature payload in {path}")
        for object_id, record in payload.items():
            for field in FEATURE_FIELDS:
                values = record.get(field)
                if values is None:
                    raise KeyError(f"{path}:{object_id} lacks {field}")
                if not isinstance(values, list):
                    values = [values]
                merged[int(object_id)][field].extend(values)
    if path_count == 0 or not merged:
        raise FileNotFoundError("No MTU3D feature files were loaded")
    return {key: dict(value) for key, value in merged.items()}


def load_ovon_decisions(
    path: Path,
    *,
    visible_feature_ids: set[int],
    limit: int,
) -> list[dict[str, Any]]:
    """Reproduce EmbodiedVLEOvon's deterministic, non-augmented records."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    decisions: list[dict[str, Any]] = []
    for episode_id in sorted(payload, key=lambda value: int(value)):
        for sub_episode_id, sub_episode in enumerate(payload[episode_id]):
            for decision in sub_episode["decision_list"]:
                object_ids = [
                    int(object_id) - 1
                    for object_id in decision["object_list"]
                    if int(object_id) != 0
                    and int(object_id) - 1 in visible_feature_ids
                ]
                if not object_ids or len(object_ids) > 300:
                    continue
                frontiers = [
                    [float(value[0]), float(value[2]), float(value[1])]
                    for value in decision["frontier_list"]
                ]
                is_object = bool(decision["is_object_decision"])
                if is_object:
                    target_object_ids = [
                        int(value.split("_")[1]) - 1
                        for value in decision["best_object_idx"]
                    ]
                    target_object_ids = [
                        value for value in target_object_ids if value in object_ids
                    ]
                    if not target_object_ids:
                        continue
                    target_frontier_index = None
                else:
                    target_frontier_index = int(decision["best_frontier_idx"])
                    if not 0 <= target_frontier_index < len(frontiers):
                        continue
                    target_object_ids = []
                decisions.append(
                    {
                        "episode_id": str(episode_id),
                        "sub_episode_id": int(sub_episode_id),
                        "time_step": int(decision["time_step"]),
                        "sentence": str(decision["sentence"]),
                        "object_ids": object_ids,
                        "frontiers_mtu3d_xzy": frontiers,
                        "is_object_decision": is_object,
                        "target_object_ids": target_object_ids,
                        "target_frontier_index": target_frontier_index,
                    }
                )
    return balanced_limit_decisions(decisions, limit)


def decision_identity(sample: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(sample["episode_id"]),
        int(sample["sub_episode_id"]),
        int(sample["time_step"]),
    )


def decision_identity_sha256(samples: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        [decision_identity(sample) for sample in samples],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def disjoint_balanced_decision_splits(
    decisions: list[dict[str, Any]],
    limits: tuple[int, ...],
) -> list[list[dict[str, Any]]]:
    """Create deterministic balanced splits with no decision reuse."""

    remaining = list(decisions)
    splits = []
    for limit in limits:
        if limit <= 0:
            splits.append([])
            continue
        selected = balanced_limit_decisions(remaining, limit)
        selected_ids = {decision_identity(sample) for sample in selected}
        splits.append(selected)
        remaining = [
            sample
            for sample in remaining
            if decision_identity(sample) not in selected_ids
        ]
    identities = [decision_identity(sample) for split in splits for sample in split]
    if len(identities) != len(set(identities)):
        raise RuntimeError("Decision split construction produced overlap")
    return splits


def checkpoint_improves(
    candidate: dict[str, float],
    best: dict[str, float],
    *,
    objective: str,
    loss_margin: float,
) -> bool:
    """Compare selection-split checkpoints without consulting final held-out data."""

    candidate_accuracy = (
        candidate["joint_accuracy"],
        candidate["ground_accuracy"],
        candidate["decision_accuracy"],
    )
    best_accuracy = (
        best["joint_accuracy"],
        best["ground_accuracy"],
        best["decision_accuracy"],
    )
    if objective == "loss_then_accuracy":
        if candidate["mean_loss"] < best["mean_loss"] - loss_margin:
            return True
        if abs(candidate["mean_loss"] - best["mean_loss"]) <= loss_margin:
            return candidate_accuracy > best_accuracy
        return False
    if objective != "accuracy_lexicographic":
        raise ValueError(f"Unknown checkpoint-selection objective: {objective}")
    if candidate_accuracy != best_accuracy:
        return candidate_accuracy > best_accuracy
    return candidate["mean_loss"] < best["mean_loss"] - loss_margin


def build_real_batch(
    sample: dict[str, Any],
    *,
    feature_memory: dict[int, dict[str, list[Any]]],
    tokenizer: Any,
    reference_pose_c2w_opengl: torch.Tensor,
    device: torch.device,
    observation_index: int,
    transform_locations: Any,
) -> dict[str, Any]:
    object_ids = sample["object_ids"]
    object_boxes = []
    object_features = []
    vocab_features = []
    for object_id in object_ids:
        record = feature_memory[object_id]
        choice = int(observation_index) % len(record["object_feat"])
        object_boxes.append(torch.as_tensor(record["object_box"][choice]).float())
        object_features.append(torch.as_tensor(record["object_feat"][choice]).float())
        vocab_features.append(
            torch.as_tensor(record["object_open_vocab_feat"][choice]).float()
        )
    boxes = torch.stack(object_boxes)
    mv = torch.stack(object_features)
    vocab = torch.stack(vocab_features)
    frontiers = torch.as_tensor(
        sample["frontiers_mtu3d_xzy"], dtype=torch.float32
    ).reshape(-1, 3)
    frontier_boxes = torch.cat((frontiers, torch.zeros_like(frontiers)), dim=-1)
    query_locs = torch.cat((boxes, frontier_boxes), dim=0)
    object_count = len(object_ids)
    query_count = len(query_locs)
    target = torch.zeros(query_count, dtype=torch.float32)
    if sample["is_object_decision"]:
        positions = [
            object_ids.index(object_id) for object_id in sample["target_object_ids"]
        ]
    else:
        positions = [object_count + int(sample["target_frontier_index"])]
    target[positions] = 1.0
    encoded = tokenizer(
        sample["sentence"],
        add_special_tokens=True,
        truncation=True,
        max_length=77,
    ).input_ids
    prompt = torch.as_tensor(encoded, dtype=torch.long, device=device)
    batch: dict[str, Any] = {
        "prompt": [prompt],
        "prompt_pad_masks": torch.ones(
            (1, len(prompt)), dtype=torch.bool, device=device
        ),
        "prompt_type": torch.ones(1, dtype=torch.long, device=device),
        "query_locs": query_locs.unsqueeze(0).to(device),
        "query_pad_masks": torch.ones(
            (1, query_count), dtype=torch.bool, device=device
        ),
        "real_obj_pad_masks": torch.cat(
            (
                torch.ones(object_count, dtype=torch.bool),
                torch.zeros(len(frontiers), dtype=torch.bool),
            )
        ).unsqueeze(0).to(device),
        "seg_center": boxes.unsqueeze(0).to(device),
        "mv_seg_fts": mv.unsqueeze(0).to(device),
        "mv_seg_pad_masks": torch.ones(
            (1, object_count), dtype=torch.bool, device=device
        ),
        "vocab_seg_fts": vocab.unsqueeze(0).to(device),
        "vocab_seg_pad_masks": torch.ones(
            (1, object_count), dtype=torch.bool, device=device
        ),
        "tgt_object_id": target.unsqueeze(0).to(device),
        "obj_labels": torch.full(
            (1, query_count), -100, dtype=torch.long, device=device
        ),
        "decision_label": torch.as_tensor(
            [1 if sample["is_object_decision"] else 0],
            dtype=torch.long,
            device=device,
        ),
    }
    transform_locations(batch, reference_pose_c2w_opengl)
    return batch


def supervised_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, Any],
    *,
    raw_fused_aux_weight: float = 0.0,
    ground_listwise_weight: float = 0.0,
    ground_bce_weight: float = 1.0,
    decision_loss_weight: float = 1.0,
) -> torch.Tensor:
    target = batch["tgt_object_id"]

    def listwise_positive_set_nll(logits: torch.Tensor) -> torch.Tensor:
        positive = target > 0
        if not bool(positive.any(dim=-1).all()):
            raise ValueError("Every grounding sample must have a positive target")
        log_probability = F.log_softmax(logits, dim=-1)
        positive_log_mass = torch.logsumexp(
            log_probability.masked_fill(positive.logical_not(), float("-inf")),
            dim=-1,
        )
        return -positive_log_mass.mean()

    loss = float(ground_bce_weight) * F.binary_cross_entropy_with_logits(
        output["ground_logits"], target
    ) + float(decision_loss_weight) * F.cross_entropy(
        output["decision_logits"], batch["decision_label"]
    )
    if ground_listwise_weight:
        loss = loss + float(ground_listwise_weight) * listwise_positive_set_nll(
            output["ground_logits"]
        )
    if raw_fused_aux_weight:
        raw_ground = output.get("ptv3_raw_ground_logits")
        raw_decision = output.get("ptv3_raw_decision_logits")
        if raw_ground is None or raw_decision is None:
            raise KeyError("Raw point-fused logits are required for auxiliary loss")
        raw_loss = float(ground_bce_weight) * F.binary_cross_entropy_with_logits(
            raw_ground, target
        ) + float(decision_loss_weight) * F.cross_entropy(
            raw_decision, batch["decision_label"]
        )
        if ground_listwise_weight:
            raw_loss = raw_loss + float(
                ground_listwise_weight
            ) * listwise_positive_set_nll(raw_ground)
        loss = loss + float(raw_fused_aux_weight) * raw_loss
    return loss


def adapter_state(system: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.named_parameters()
        if parameter.requires_grad
    }


def load_adapter_state(system: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    named = dict(system.named_parameters())
    if set(state) != {name for name, value in named.items() if value.requires_grad}:
        raise RuntimeError("Adapter state does not match current trainable parameters")
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device))


def fingerprint_module(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode("utf-8"))
        array = value.detach().cpu().contiguous().numpy()
        digest.update(array.tobytes())
    return digest.hexdigest()


def apply_point_cache_ablation(
    cache: dict[str, Any], *, mode: str, seed: int
) -> dict[str, Any]:
    """Apply one deterministic point-information ablation to a scene cache."""

    output = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in cache.items()
    }
    if mode == "full":
        return output
    if mode == "no_confidence":
        output.pop("pooled_confidence", None)
        output.pop("spatial_pooled_confidence", None)
        return output
    if mode == "geometry_only":
        for key in (
            "pooled_backbone_features",
            "spatial_pooled_backbone_features",
        ):
            value = output.get(key)
            if value is not None:
                output[key] = torch.zeros_like(value)
        output.pop("pooled_confidence", None)
        output.pop("spatial_pooled_confidence", None)
        return output
    if mode == "no_point_signal":
        for key in (
            "pooled_backbone_features",
            "pooled_agent_coord",
            "point_token_locs",
            "spatial_pooled_backbone_features",
            "spatial_pooled_agent_coord",
            "spatial_point_token_locs",
        ):
            value = output.get(key)
            if value is not None:
                output[key] = torch.zeros_like(value)
        output.pop("pooled_confidence", None)
        output.pop("spatial_pooled_confidence", None)
        output["point_token_mask"] = torch.zeros_like(output["point_token_mask"])
        if "spatial_point_token_mask" in output:
            output["spatial_point_token_mask"] = torch.zeros_like(
                output["spatial_point_token_mask"]
            )
        return output
    if mode != "shuffled_positions":
        raise ValueError(f"Unknown point ablation: {mode}")
    mask = output["point_token_mask"]
    if mask.ndim != 2 or mask.shape[0] != 1:
        raise ValueError("Position ablation expects one cached scene batch")
    valid_count = int(mask[0].sum().item())
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    permutation = torch.randperm(valid_count, generator=generator).to(mask.device)
    for key in ("point_token_locs", "pooled_agent_coord"):
        value = output.get(key)
        if value is None:
            continue
        shuffled = value.clone()
        shuffled[0, :valid_count] = value[0, permutation]
        output[key] = shuffled
    spatial_mask = output.get("spatial_point_token_mask")
    if spatial_mask is not None:
        spatial_valid_count = int(spatial_mask[0].sum().item())
        spatial_permutation = torch.randperm(
            spatial_valid_count, generator=generator
        ).to(spatial_mask.device)
        for key in ("spatial_point_token_locs", "spatial_pooled_agent_coord"):
            value = output.get(key)
            if value is None:
                continue
            shuffled = value.clone()
            shuffled[0, :spatial_valid_count] = value[0, spatial_permutation]
            output[key] = shuffled
    return output


def main() -> None:
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("/root/userdata/Nav3R"))
    parser.add_argument(
        "--mtu3d-root",
        type=Path,
        default=Path("/root/userdata/Nav3R/runtime/ptv3/MTU3D-src/MTU3D-main"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/root/userdata/Nav3R/Nav-R1/model_archive/extracted_7z/"
            "Nav-R1/pytorch_model.bin"
        ),
    )
    parser.add_argument(
        "--sonata-checkpoint",
        type=Path,
        default=Path("/root/userdata/Nav3R/runtime/ptv3/checkpoints/sonata.pth"),
    )
    parser.add_argument(
        "--alignment-manifest",
        type=Path,
        default=Path("runtime/ptv3/alignment_manifest_official_train.json"),
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("runtime/ptv3/data/extracted/embodied_scan_stage2_feat/HM3D"),
    )
    parser.add_argument(
        "--vle-root",
        type=Path,
        default=Path("runtime/ptv3/data/extracted/embodied_scan_vle_data/ovon"),
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("runtime/ptv3/data/processed_hm3d_official_train"),
    )
    parser.add_argument(
        "--reconstruction-root",
        type=Path,
        default=Path("runtime/ptv3/reconstructed_hm3d/scans_train"),
    )
    parser.add_argument(
        "--validation-reconstruction-root",
        type=Path,
        default=None,
        help="Optional separate root for held-out reconstruction packages.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("runtime/ptv3/tokenizers/clip-vit-large-patch14"),
    )
    parser.add_argument(
        "--validation-scene",
        action="append",
        default=None,
        help=(
            "Held-out scene ID; repeat for a multi-scene panel. If omitted, "
            "validation_scene_ids from the alignment manifest are used."
        ),
    )
    parser.add_argument("--train-decisions-per-scene", type=int, default=8)
    parser.add_argument(
        "--selection-decisions-per-scene",
        type=int,
        default=0,
        help=(
            "Disjoint decisions from training scenes used only for checkpoint "
            "selection. Zero preserves the legacy held-out selection behavior."
        ),
    )
    parser.add_argument(
        "--checkpoint-selection-objective",
        choices=("accuracy_lexicographic", "loss_then_accuracy"),
        default="accuracy_lexicographic",
        help=(
            "Objective applied only to the disjoint checkpoint-selection split. "
            "The loss-first option uses the lower-variance continuous metric "
            "before breaking a loss tie with discrete accuracies."
        ),
    )
    parser.add_argument(
        "--calibration-decisions-per-scene",
        type=int,
        default=0,
        help=(
            "Further disjoint training-scene decisions used to fit an "
            "argmax-preserving ground/decision logit calibrator."
        ),
    )
    parser.add_argument("--validation-decisions", type=int, default=16)
    parser.add_argument(
        "--validation-decision-offset",
        type=int,
        default=0,
        help=(
            "Reserve this many balanced validation decisions before selecting "
            "the reported held-out split. This supports a fresh confirmatory "
            "split after an earlier held-out panel has been used for diagnosis."
        ),
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adapter-lr", type=float, default=1.0e-4)
    parser.add_argument("--gate-lr", type=float, default=1.0e-3)
    parser.add_argument("--initial-fusion-scale", type=float, default=0.01)
    parser.add_argument(
        "--point-token-count",
        type=int,
        default=64,
        help="Number of deterministic spatial PTv3 tokens retained per scene.",
    )
    parser.add_argument(
        "--spatial-residual-token-count",
        type=int,
        default=0,
        help=(
            "Optional higher-resolution PTv3 stream used only by the "
            "candidate-local residual; zero reuses --point-token-count."
        ),
    )
    parser.add_argument(
        "--enable-spatial-residual",
        action="store_true",
        help=(
            "Train an explicit distance-conditioned PTv3-to-candidate residual "
            "head in addition to appending point tokens to MTU3D memory."
        ),
    )
    parser.add_argument(
        "--enable-global-semantic-residual",
        action="store_true",
        help=(
            "Train an explicit position-independent PTv3 scene-semantic "
            "cross-attention head over instruction-conditioned MTU3D queries."
        ),
    )
    parser.add_argument(
        "--global-semantic-ground-only",
        action="store_true",
        help=(
            "Allow PTv3/global-scene semantics to change grounding logits while "
            "keeping decision logits exactly equal to frozen MTU3D before "
            "argmax-preserving calibration."
        ),
    )
    parser.add_argument(
        "--global-semantic-bottleneck-size",
        type=int,
        default=128,
        help=(
            "Projection width of the explicit global scene-semantic adapter. "
            "Smaller widths provide a controlled cross-scene regularizer."
        ),
    )
    parser.add_argument(
        "--disable-point-memory-append",
        action="store_true",
        help=(
            "Do not append the low-resolution PTv3 tokens to MTU3D visual "
            "memory; use only the candidate-local high-resolution residual. "
            "This requires --enable-spatial-residual."
        ),
    )
    parser.add_argument(
        "--local-spatial-decision-only",
        action="store_true",
        help=(
            "Remove global scene-token features from the spatial decision "
            "residual and gate it by candidate coverage. This requires "
            "--enable-spatial-residual."
        ),
    )
    parser.add_argument(
        "--raw-fused-aux-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Directly supervise the unblended point-conditioned branch. This "
            "prevents a small safety gate from suppressing all adapter gradients."
        ),
    )
    parser.add_argument(
        "--ground-listwise-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for a positive-set listwise grounding loss that optimizes "
            "the probability mass assigned to any valid target candidate."
        ),
    )
    parser.add_argument(
        "--ground-bce-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Training-only weight for the dense binary grounding loss. Set to "
            "zero when using positive-set listwise supervision to avoid "
            "overweighting the many negative candidates."
        ),
    )
    parser.add_argument(
        "--decision-loss-weight",
        type=float,
        default=1.0,
        help="Training-only weight for object-versus-frontier decision CE.",
    )
    parser.add_argument(
        "--load-adapter",
        type=Path,
        default=None,
        help="Load a previously trained bridge adapter before evaluation/training.",
    )
    parser.add_argument(
        "--evaluation-fusion-scale",
        type=float,
        action="append",
        default=None,
        help=(
            "Temporarily override the final baseline/fused interpolation scale "
            "during an additional validation sweep; repeat for multiple scales."
        ),
    )
    parser.add_argument(
        "--point-ablation",
        choices=(
            "full",
            "no_confidence",
            "geometry_only",
            "no_point_signal",
            "shuffled_positions",
        ),
        default="full",
    )
    parser.add_argument(
        "--loss-selection-margin",
        type=float,
        default=1.0e-4,
        help=(
            "Minimum held-out loss reduction used to break an accuracy tie; "
            "prevents sparse-CUDA numerical jitter from selecting a checkpoint."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runtime/ptv3/real_ovon_adapter_seed42")
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    for field in (
        "alignment_manifest",
        "feature_root",
        "vle_root",
        "processed_root",
        "reconstruction_root",
        "tokenizer",
        "output_dir",
    ):
        value = getattr(args, field)
        if not value.is_absolute():
            setattr(args, field, (project_root / value).resolve())
    args.mtu3d_root = args.mtu3d_root.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.sonata_checkpoint = args.sonata_checkpoint.resolve()
    if args.load_adapter is not None:
        if not args.load_adapter.is_absolute():
            args.load_adapter = (project_root / args.load_adapter).resolve()
        else:
            args.load_adapter = args.load_adapter.resolve()
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.selection_decisions_per_scene < 0:
        raise ValueError("--selection-decisions-per-scene must be non-negative")
    if args.calibration_decisions_per_scene < 0:
        raise ValueError("--calibration-decisions-per-scene must be non-negative")
    if args.calibration_decisions_per_scene and not args.selection_decisions_per_scene:
        raise ValueError(
            "Post-hoc calibration requires a disjoint training-scene "
            "checkpoint-selection split"
        )
    if not 0.0 < args.initial_fusion_scale < 1.0:
        raise ValueError("--initial-fusion-scale must be strictly between 0 and 1")
    if args.point_token_count <= 0:
        raise ValueError("--point-token-count must be positive")
    if args.spatial_residual_token_count < 0:
        raise ValueError("--spatial-residual-token-count must be non-negative")
    if args.global_semantic_bottleneck_size <= 0:
        raise ValueError("--global-semantic-bottleneck-size must be positive")
    if (
        args.disable_point_memory_append
        and not args.enable_spatial_residual
        and not args.enable_global_semantic_residual
    ):
        raise ValueError(
            "--disable-point-memory-append requires a global-semantic or "
            "spatial point residual"
        )
    if args.local_spatial_decision_only and not args.enable_spatial_residual:
        raise ValueError(
            "--local-spatial-decision-only requires --enable-spatial-residual"
        )
    if args.raw_fused_aux_loss_weight < 0.0:
        raise ValueError("--raw-fused-aux-loss-weight must be non-negative")
    if args.ground_listwise_loss_weight < 0.0:
        raise ValueError("--ground-listwise-loss-weight must be non-negative")
    if args.ground_bce_loss_weight < 0.0:
        raise ValueError("--ground-bce-loss-weight must be non-negative")
    if args.decision_loss_weight < 0.0:
        raise ValueError("--decision-loss-weight must be non-negative")
    if (
        args.ground_bce_loss_weight == 0.0
        and args.ground_listwise_loss_weight == 0.0
        and args.decision_loss_weight == 0.0
    ):
        raise ValueError("At least one supervised loss term must be enabled")
    for scale in args.evaluation_fusion_scale or []:
        if not 0.0 < scale < 1.0:
            raise ValueError("--evaluation-fusion-scale values must be in (0, 1)")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [
        str(project_root),
        str(args.mtu3d_root),
        str(project_root / "runtime/ptv3/sonata"),
    ]
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3DPTV3System,
        adapter_optimizer_groups,
        configure_frozen_adapter_training,
        load_original_mtu3d_checkpoint,
        transform_mtu3d_hm3d_locations_to_agent_frame,
    )
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import (
        PTV3TokenEncoder,
        numpy_ptv3_to_torch,
    )
    from nav3r.integration.sonata_bridge import (
        prepare_sonata_from_sim3_aligned_navr1_package,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Real adapter training requires the L40S CUDA environment")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Sparse convolution kernels do not all provide deterministic CUDA
    # implementations.  Warn instead of aborting, while making every supported
    # operator deterministic so checkpoint selection is as stable as possible.
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    manifest = json.loads(args.alignment_manifest.read_text(encoding="utf-8"))
    if not manifest.get("leakage_check_passed"):
        raise RuntimeError("Training manifest failed leakage check")
    validation_scene_ids = (
        list(args.validation_scene)
        if args.validation_scene
        else list(manifest.get("validation_scene_ids", []))
    )
    if not validation_scene_ids:
        validation_scene_ids = ["wcojb4TFT35"]
    overlap = sorted(
        set(validation_scene_ids) & set(manifest["selected_train_scene_ids"])
    )
    if overlap:
        raise RuntimeError(f"Validation scenes leaked into training: {overlap}")
    manifest_validation = set(manifest.get("validation_scene_ids", []))
    if manifest_validation and not set(validation_scene_ids) <= manifest_validation:
        raise RuntimeError(
            "Requested validation scenes are not authorized by the manifest: "
            f"{sorted(set(validation_scene_ids) - manifest_validation)}"
        )

    def official_scene_id(scene_id: str, *, training: bool) -> str:
        if training:
            conversion = json.loads(
                (
                    args.processed_root
                    / "scans_train"
                    / f"hm3d-{scene_id}"
                    / "conversion_manifest.json"
                ).read_text(encoding="utf-8")
            )
            return conversion["source_official_scene_id"]
        matches = sorted(args.feature_root.glob(f"*-{scene_id}_*.pth"))
        if not matches:
            raise FileNotFoundError(f"No feature file for {scene_id}")
        return matches[0].name.split("_")[0]

    def load_scene(scene_id: str, *, training: bool) -> dict[str, Any]:
        official_id = official_scene_id(scene_id, training=training)
        features = sorted(args.feature_root.glob(f"{official_id}_*.pth"))
        memory = load_feature_memory(features)
        split = "train" if training else "val_seen"
        annotation = args.vle_root / split / f"{official_id}.json"
        all_samples = load_ovon_decisions(
            annotation, visible_feature_ids=set(memory), limit=0
        )
        if training:
            samples, selection_samples, calibration_samples = (
                disjoint_balanced_decision_splits(
                    all_samples,
                    (
                        args.train_decisions_per_scene,
                        args.selection_decisions_per_scene,
                        args.calibration_decisions_per_scene,
                    ),
                )
            )
        else:
            if args.validation_decision_offset < 0:
                raise ValueError("validation decision offset must be non-negative")
            if args.validation_decision_offset:
                _, samples = disjoint_balanced_decision_splits(
                    all_samples,
                    (
                        args.validation_decision_offset,
                        args.validation_decisions,
                    ),
                )
            else:
                samples = balanced_limit_decisions(
                    all_samples, args.validation_decisions
                )
            selection_samples = []
            calibration_samples = []
        if not samples:
            raise RuntimeError(f"No valid OVON decisions for {scene_id}")
        if training and args.selection_decisions_per_scene and not selection_samples:
            raise RuntimeError(f"No checkpoint-selection decisions for {scene_id}")
        if training and args.calibration_decisions_per_scene and not calibration_samples:
            raise RuntimeError(f"No calibration decisions for {scene_id}")
        expected_counts = (
            ("training", args.train_decisions_per_scene, samples),
            ("selection", args.selection_decisions_per_scene, selection_samples),
            ("calibration", args.calibration_decisions_per_scene, calibration_samples),
        )
        if training:
            for split_name, expected, split_samples in expected_counts:
                if expected > 0 and len(split_samples) != expected:
                    raise RuntimeError(
                        f"{scene_id} has {len(split_samples)} {split_name} "
                        f"decisions, expected {expected}"
                    )
        reconstruction_root = (
            args.reconstruction_root
            if training or args.validation_reconstruction_root is None
            else args.validation_reconstruction_root
        )
        root = reconstruction_root / scene_id
        alignment = json.loads((root / "sim3_alignment.json").read_text())
        reference = json.loads((root / "fixed_reference.json").read_text())
        if not alignment.get("training_alignment_allowed", True):
            raise RuntimeError(f"Alignment rejected for {scene_id}")
        if not reference.get("meets_minimum_trusted_voxels"):
            raise RuntimeError(f"Fixed reference rejected for {scene_id}")
        with np.load(root / "zplusm_scene_input.npz", allow_pickle=False) as package_file:
            package = {key: package_file[key] for key in package_file.files}
        prepared = prepare_sonata_from_sim3_aligned_navr1_package(
            package,
            sim3_reconstruction_to_habitat=np.asarray(alignment["sim3_matrix"]),
            reference_camera_c2w_opengl=np.asarray(
                reference["reference_camera_c2w_opengl"]
            ),
            config=PTV3PreprocessConfig(**reference["preprocess_config"]),
        )
        return {
            "scene_id": scene_id,
            "official_id": official_id,
            "feature_files": [str(path) for path in features],
            "memory": memory,
            "samples": samples,
            "selection_samples": selection_samples,
            "calibration_samples": calibration_samples,
            "sample_identity_sha256": decision_identity_sha256(samples),
            "reference_pose": torch.as_tensor(
                reference["reference_camera_c2w_opengl"],
                dtype=torch.float32,
                device=device,
            ),
            "point_input": numpy_ptv3_to_torch(prepared, device=device),
            "trusted_voxels": len(prepared["coord"]),
            "grid_size_m": reference["preprocess_config"]["grid_size_m"],
            "alignment_rmse_m": alignment["rmse_m"],
        }

    train_scenes = [
        load_scene(scene_id, training=True)
        for scene_id in manifest["selected_train_scene_ids"]
    ]
    validation_scenes = [
        load_scene(scene_id, training=False) for scene_id in validation_scene_ids
    ]

    cfg = OmegaConf.load(
        args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml"
    )
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model, args.checkpoint
    )
    navigation_model.eval().to(device)
    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(args.sonata_checkpoint),
        download_root=str(args.sonata_checkpoint.parent),
        hidden_size=768,
        num_tokens=args.point_token_count,
        spatial_residual_num_tokens=(
            args.spatial_residual_token_count or None
        ),
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
        initial_fusion_scale=args.initial_fusion_scale,
    ).to(device)
    system = MTU3DPTV3System(
        point_encoder,
        navigation_model,
        enable_spatial_residual=args.enable_spatial_residual,
        enable_global_semantic_residual=args.enable_global_semantic_residual,
        append_point_tokens=not args.disable_point_memory_append,
        point_decision_residual_enabled=not args.global_semantic_ground_only,
        local_spatial_decision_only=args.local_spatial_decision_only,
        global_semantic_bottleneck_size=args.global_semantic_bottleneck_size,
        initial_residual_fusion_scale=args.initial_fusion_scale,
    ).to(device)
    trainable_report = configure_frozen_adapter_training(system)
    loaded_adapter_report = None
    loaded_adapter_best_step = 0
    if args.load_adapter is not None:
        payload = torch.load(args.load_adapter, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload)
        if not isinstance(state, dict):
            raise TypeError("Loaded adapter must contain a state_dict mapping")
        load_adapter_state(system, state)
        loaded_calibration = payload.get("logit_calibration")
        if args.steps == 0 and isinstance(loaded_calibration, dict):
            system.configure_logit_calibration(
                enabled=bool(loaded_calibration.get("enabled", False)),
                ground_temperature=float(
                    loaded_calibration.get("ground_temperature", 1.0)
                ),
                ground_bias=float(loaded_calibration.get("ground_bias", 0.0)),
                decision_temperature=float(
                    loaded_calibration.get("decision_temperature", 1.0)
                ),
            )
        loaded_adapter_best_step = int(payload.get("best_step", 0))
        loaded_adapter_report = {
            "path": str(args.load_adapter),
            "sha256": sha256_file(args.load_adapter),
            "best_step": loaded_adapter_best_step,
            "logit_calibration": loaded_calibration,
        }
    system.point_encoder.backbone.eval()
    # Each scene uses one fixed synchronized reference cloud.  Cache the
    # frozen Sonata boundary once; trainable projection/confidence/location
    # layers and the safety gate are still recomputed on every step.
    with torch.no_grad():
        for scene_index, scene in enumerate([*train_scenes, *validation_scenes]):
            raw_cache = system.point_encoder.encode_frozen_backbone(
                scene["point_input"]
            )
            point_cache = {
                key: value.detach().clone() if torch.is_tensor(value) else value
                for key, value in raw_cache.items()
            }
            scene["point_cache"] = apply_point_cache_ablation(
                point_cache,
                mode=args.point_ablation,
                seed=args.seed * 1009 + scene_index,
            )
            del scene["point_input"]
    navigation_fingerprint_before = fingerprint_module(system.navigation_model)
    backbone_fingerprint_before = fingerprint_module(system.point_encoder.backbone)
    optimizer = torch.optim.AdamW(
        adapter_optimizer_groups(
            system, adapter_lr=args.adapter_lr, gate_lr=args.gate_lr
        ),
        weight_decay=0.0,
    )

    def make_batch(
        scene: dict[str, Any],
        sample_index: int,
        step: int,
        *,
        evaluation: bool = False,
        sample_field: str = "samples",
    ) -> dict[str, Any]:
        # Validation must be identical across training seeds.  Training still
        # cycles feature observations as augmentation, while evaluation uses a
        # fixed sample-index-derived observation for every seed and ablation.
        observation_index = (
            sample_index if evaluation else args.seed + step + sample_index
        )
        return build_real_batch(
            scene[sample_field][sample_index],
            feature_memory=scene["memory"],
            tokenizer=tokenizer,
            reference_pose_c2w_opengl=scene["reference_pose"],
            device=device,
            observation_index=observation_index,
            transform_locations=transform_mtu3d_hm3d_locations_to_agent_frame,
        )

    def new_metrics() -> dict[str, dict[str, Any]]:
        return {
            name: {
                "loss": [],
                "ground": 0,
                "ground_top5": 0,
                "decision": 0,
                "joint": 0,
                "decision_tp": 0,
                "decision_fp": 0,
                "decision_tn": 0,
                "decision_fn": 0,
            }
            for name in ("baseline", "fused")
        }

    def update_metrics(
        metrics: dict[str, dict[str, Any]],
        name: str,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> dict[str, Any]:
        ground_prediction = int(output["ground_logits"].argmax(dim=-1)[0])
        ground_correct = bool(
            batch["tgt_object_id"][0, ground_prediction].item() > 0.5
        )
        top_k = min(5, output["ground_logits"].shape[-1])
        top_indices = output["ground_logits"].topk(top_k, dim=-1).indices[0]
        ground_top5_correct = bool(
            batch["tgt_object_id"][0, top_indices].max().item() > 0.5
        )
        decision_prediction = int(
            output["decision_logits"].argmax(dim=-1)[0].item()
        )
        decision_label = int(batch["decision_label"][0].item())
        decision_correct = decision_prediction == decision_label
        loss_value = float(supervised_loss(output, batch).cpu())
        metrics[name]["loss"].append(loss_value)
        metrics[name]["ground"] += int(ground_correct)
        metrics[name]["ground_top5"] += int(ground_top5_correct)
        metrics[name]["decision"] += int(decision_correct)
        metrics[name]["joint"] += int(ground_correct and decision_correct)
        metrics[name]["decision_tp"] += int(
            decision_prediction == 1 and decision_label == 1
        )
        metrics[name]["decision_fp"] += int(
            decision_prediction == 1 and decision_label == 0
        )
        metrics[name]["decision_tn"] += int(
            decision_prediction == 0 and decision_label == 0
        )
        metrics[name]["decision_fn"] += int(
            decision_prediction == 0 and decision_label == 1
        )
        return {
            "loss": loss_value,
            "ground_prediction": ground_prediction,
            "ground_correct": ground_correct,
            "ground_top5_correct": ground_top5_correct,
            "decision_prediction": decision_prediction,
            "decision_label": decision_label,
            "decision_correct": decision_correct,
            "joint_correct": ground_correct and decision_correct,
        }

    def finalize_metrics(
        metrics: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for name, value in metrics.items():
            count = len(value["loss"])
            if count == 0:
                raise RuntimeError("Cannot finalize empty validation metrics")
            tp, fp = value["decision_tp"], value["decision_fp"]
            tn, fn = value["decision_tn"], value["decision_fn"]
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            specificity = tn / max(1, tn + fp)
            result[name] = {
                "mean_loss": float(np.mean(value["loss"])),
                "ground_accuracy": value["ground"] / count,
                "ground_top5_accuracy": value["ground_top5"] / count,
                "decision_accuracy": value["decision"] / count,
                "decision_balanced_accuracy": (recall + specificity) / 2,
                "decision_precision": precision,
                "decision_recall": recall,
                "decision_f1": (
                    2 * precision * recall / max(1.0e-12, precision + recall)
                ),
                "joint_accuracy": value["joint"] / count,
                "sample_count": count,
            }
        return result

    def evaluate(
        scenes: list[dict[str, Any]], *, sample_field: str = "samples"
    ) -> dict[str, Any]:
        system.eval()
        aggregate_metrics = new_metrics()
        per_scene = {}
        records = []
        with torch.inference_mode():
            for scene in scenes:
                scene_metrics = new_metrics()
                for sample_index in range(len(scene[sample_field])):
                    batch = make_batch(
                        scene,
                        sample_index,
                        0,
                        evaluation=True,
                        sample_field=sample_field,
                    )
                    baseline_output = system.navigation_model(dict(batch))
                    outputs = {
                        "baseline": baseline_output,
                        "fused": system.forward_from_point_cache(
                            dict(batch),
                            scene["point_cache"],
                            baseline_output=baseline_output,
                        ),
                    }
                    record = {
                        "scene_id": scene["scene_id"],
                        "sample_index": sample_index,
                        "episode_id": scene[sample_field][sample_index]["episode_id"],
                        "sub_episode_id": scene[sample_field][sample_index][
                            "sub_episode_id"
                        ],
                        "time_step": scene[sample_field][sample_index]["time_step"],
                        "is_object_decision": scene[sample_field][sample_index][
                            "is_object_decision"
                        ],
                    }
                    for name, output in outputs.items():
                        score = update_metrics(scene_metrics, name, output, batch)
                        update_metrics(aggregate_metrics, name, output, batch)
                        record[name] = score
                    records.append(record)
                per_scene[scene["scene_id"]] = finalize_metrics(scene_metrics)
        return {
            "aggregate": finalize_metrics(aggregate_metrics),
            "per_scene": per_scene,
            "records": records,
        }

    def fit_argmax_preserving_calibration(
        scenes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Fit three scalar calibration values on disjoint train decisions."""

        system.configure_logit_calibration(enabled=False)
        ground_logits = []
        ground_targets = []
        decision_logits = []
        decision_labels = []
        # Calibration parameters need gradients even though the cached model
        # outputs do not. ``inference_mode`` tensors cannot be saved by
        # autograd, so collect ordinary detached constants under ``no_grad``.
        with torch.no_grad():
            for scene in scenes:
                for sample_index in range(len(scene["calibration_samples"])):
                    batch = make_batch(
                        scene,
                        sample_index,
                        0,
                        evaluation=True,
                        sample_field="calibration_samples",
                    )
                    baseline_output = system.navigation_model(dict(batch))
                    output = system.forward_from_point_cache(
                        dict(batch),
                        scene["point_cache"],
                        baseline_output=baseline_output,
                    )
                    ground_logits.append(output["ground_logits"].detach().clone())
                    ground_targets.append(batch["tgt_object_id"].detach().clone())
                    decision_logits.append(output["decision_logits"].detach().clone())
                    decision_labels.append(batch["decision_label"].detach().clone())
        if not ground_logits:
            return {
                **system.logit_calibrator.report(),
                "source_split": "disabled",
                "sample_count": 0,
                "loss_before": None,
                "loss_after": None,
            }

        log_ground_temperature = torch.zeros((), device=device, requires_grad=True)
        ground_bias = torch.zeros((), device=device, requires_grad=True)
        log_decision_temperature = torch.zeros((), device=device, requires_grad=True)

        def calibration_loss() -> torch.Tensor:
            ground_temperature = log_ground_temperature.clamp(-3.0, 3.0).exp()
            decision_temperature = log_decision_temperature.clamp(-3.0, 3.0).exp()
            ground_loss = torch.stack(
                [
                    F.binary_cross_entropy_with_logits(
                        (logits + ground_bias.clamp(-10.0, 10.0))
                        / ground_temperature,
                        target,
                    )
                    for logits, target in zip(ground_logits, ground_targets)
                ]
            ).mean()
            decisions = torch.cat(decision_logits, dim=0) / decision_temperature
            labels = torch.cat(decision_labels, dim=0)
            return ground_loss + F.cross_entropy(decisions, labels)

        loss_before = float(calibration_loss().detach().cpu())
        calibration_optimizer = torch.optim.LBFGS(
            [
                log_ground_temperature,
                ground_bias,
                log_decision_temperature,
            ],
            lr=0.5,
            max_iter=100,
            tolerance_grad=1.0e-9,
            tolerance_change=1.0e-12,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            calibration_optimizer.zero_grad(set_to_none=True)
            objective = calibration_loss()
            objective.backward()
            return objective

        calibration_optimizer.step(closure)
        loss_after = float(calibration_loss().detach().cpu())
        if loss_after > loss_before + 1.0e-7:
            raise RuntimeError(
                "Post-hoc calibration increased its disjoint calibration loss"
            )
        fitted = {
            "ground_temperature": float(
                log_ground_temperature.detach().clamp(-3.0, 3.0).exp().cpu()
            ),
            "ground_bias": float(ground_bias.detach().clamp(-10.0, 10.0).cpu()),
            "decision_temperature": float(
                log_decision_temperature.detach().clamp(-3.0, 3.0).exp().cpu()
            ),
        }
        system.configure_logit_calibration(enabled=True, **fitted)
        return {
            **system.logit_calibrator.report(),
            "source_split": "disjoint_training_scene_calibration_decisions",
            "sample_count": len(ground_logits),
            "loss_before": loss_before,
            "loss_after": loss_after,
        }

    checkpoint_selection_uses_training_scenes = bool(
        args.selection_decisions_per_scene
    )
    checkpoint_selection_scenes = (
        train_scenes
        if checkpoint_selection_uses_training_scenes
        else validation_scenes
    )
    checkpoint_selection_field = (
        "selection_samples"
        if checkpoint_selection_uses_training_scenes
        else "samples"
    )
    initial_validation = evaluate(
        checkpoint_selection_scenes,
        sample_field=checkpoint_selection_field,
    )
    repeated_initial_validation = evaluate(
        checkpoint_selection_scenes,
        sample_field=checkpoint_selection_field,
    )
    repeat_differences = []
    for branch in ("baseline", "fused"):
        for metric in (
            "mean_loss",
            "ground_accuracy",
            "decision_accuracy",
            "joint_accuracy",
        ):
            repeat_differences.append(
                abs(
                    initial_validation["aggregate"][branch][metric]
                    - repeated_initial_validation["aggregate"][branch][metric]
                )
            )
    initial_repeat_max_abs_drift = max(repeat_differences, default=0.0)
    if initial_repeat_max_abs_drift > args.loss_selection_margin:
        raise RuntimeError(
            "Repeated initial validation drift exceeds the checkpoint-selection "
            f"margin: {initial_repeat_max_abs_drift:.8g} > "
            f"{args.loss_selection_margin:.8g}"
        )
    training_pairs = [
        (scene_index, sample_index)
        for scene_index, scene in enumerate(train_scenes)
        for sample_index in range(len(scene["samples"]))
    ]
    rng = random.Random(args.seed)
    rng.shuffle(training_pairs)
    losses = []
    gates = []
    evaluation_history = []
    best_state = adapter_state(system)
    initial_fused = initial_validation["aggregate"]["fused"]
    best_fused = dict(initial_fused)

    best_step = loaded_adapter_best_step if args.steps == 0 else 0
    frozen_gradient_seen = False
    for step in range(1, args.steps + 1):
        scene_index, sample_index = training_pairs[(step - 1) % len(training_pairs)]
        scene = train_scenes[scene_index]
        system.navigation_model.eval()
        system.point_encoder.backbone.eval()
        system.point_encoder.projector.train()
        system.point_encoder.confidence_projector.train()
        system.point_encoder.agent_coord_projector.train()
        batch = make_batch(scene, sample_index, step)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            baseline_output = system.navigation_model(dict(batch))
        output = system.forward_from_point_cache(
            batch,
            scene["point_cache"],
            baseline_output=baseline_output,
        )
        loss = supervised_loss(
            output,
            batch,
            raw_fused_aux_weight=args.raw_fused_aux_loss_weight,
            ground_listwise_weight=args.ground_listwise_loss_weight,
            ground_bce_weight=args.ground_bce_loss_weight,
            decision_loss_weight=args.decision_loss_weight,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        frozen_gradient_seen |= any(
            parameter.grad is not None
            for parameter in list(system.navigation_model.parameters())
            + list(system.point_encoder.backbone.parameters())
        )
        torch.nn.utils.clip_grad_norm_(
            [value for value in system.parameters() if value.requires_grad], 5.0
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        gates.append(
            float(torch.sigmoid(system.point_encoder.fusion_gate_logit).detach().cpu())
        )
        if step % args.eval_every == 0 or step == args.steps:
            validation = evaluate(
                checkpoint_selection_scenes,
                sample_field=checkpoint_selection_field,
            )
            fused = validation["aggregate"]["fused"]
            evaluation_history.append({"step": step, **validation})
            if checkpoint_improves(
                fused,
                best_fused,
                objective=args.checkpoint_selection_objective,
                loss_margin=args.loss_selection_margin,
            ):
                best_fused = dict(fused)
                best_step = step
                best_state = adapter_state(system)

    load_adapter_state(system, best_state)
    selected_fusion_gate = float(
        torch.sigmoid(system.point_encoder.fusion_gate_logit).detach().cpu()
    )
    spatial_residual_audit = None
    if system.spatial_residual is not None:
        spatial_residual_audit = {
            "architecture": (
                "candidate_local_strict_local_residual_only_v7"
                if (
                    args.disable_point_memory_append
                    and args.local_spatial_decision_only
                )
                else (
                    "candidate_local_residual_only_coverage_gated_v6"
                    if args.disable_point_memory_append
                    else "candidate_local_high_resolution_coverage_gated_v5"
                )
            ),
            "point_memory_append_enabled": not args.disable_point_memory_append,
            "local_spatial_decision_only": args.local_spatial_decision_only,
            "spatial_residual_token_count": (
                args.spatial_residual_token_count or args.point_token_count
            ),
            "radius_m": float(
                system.spatial_residual.log_radius_m.exp().detach().cpu()
            ),
            "semantic_attention_scale": float(
                system.spatial_residual.semantic_attention_scale.detach().cpu()
            ),
            "source_sha256": sha256_file(
                args.project_root
                / "nav3r"
                / "integration"
                / "mtu3d_ptv3_bridge.py"
            ),
        }
    global_semantic_residual_audit = None
    if system.global_semantic_residual is not None:
        global_semantic_residual_audit = {
            "architecture": "explicit_global_scene_semantic_query_attention_v1",
            "position_independent": True,
            "bottleneck_size": args.global_semantic_bottleneck_size,
            "fusion_scale": float(
                torch.sigmoid(
                    system.global_semantic_residual.fusion_gate_logit
                ).detach().cpu()
            ),
            "attention_temperature": float(
                system.global_semantic_residual.log_attention_temperature
                .exp().detach().cpu()
            ),
            "source_sha256": sha256_file(
                args.project_root
                / "nav3r"
                / "integration"
                / "mtu3d_ptv3_bridge.py"
            ),
        }
    if args.calibration_decisions_per_scene:
        system.configure_logit_calibration(enabled=False)
        uncalibrated_final_validation = evaluate(validation_scenes)
        logit_calibration = fit_argmax_preserving_calibration(train_scenes)
        final_validation = evaluate(validation_scenes)
        for uncalibrated, calibrated in zip(
            uncalibrated_final_validation["records"],
            final_validation["records"],
        ):
            for prediction in ("ground_prediction", "decision_prediction"):
                if (
                    uncalibrated["fused"][prediction]
                    != calibrated["fused"][prediction]
                ):
                    raise RuntimeError(
                        "Argmax-preserving calibration changed a discrete "
                        f"prediction: {prediction}"
                    )
    else:
        final_validation = evaluate(validation_scenes)
        uncalibrated_final_validation = final_validation
        logit_calibration = {
            **system.logit_calibrator.report(),
            "source_split": "loaded_adapter_or_disabled",
            "sample_count": 0,
            "loss_before": None,
            "loss_after": None,
        }
    fusion_scale_sweep = {}
    if args.evaluation_fusion_scale:
        sweep_gates = [system.point_encoder.fusion_gate_logit]
        if system.global_semantic_residual is not None:
            sweep_gates.append(
                system.global_semantic_residual.fusion_gate_logit
            )
        if system.spatial_fusion_gate_logit is not None:
            sweep_gates.append(system.spatial_fusion_gate_logit)
        original_gates = [gate.detach().clone() for gate in sweep_gates]
        for scale in args.evaluation_fusion_scale:
            with torch.no_grad():
                for gate in sweep_gates:
                    gate.copy_(torch.logit(gate.new_tensor(float(scale))))
            fusion_scale_sweep[f"{float(scale):.8g}"] = evaluate(validation_scenes)
        with torch.no_grad():
            for gate, original in zip(sweep_gates, original_gates):
                gate.copy_(original)
    navigation_fingerprint_after = fingerprint_module(system.navigation_model)
    backbone_fingerprint_after = fingerprint_module(system.point_encoder.backbone)
    decision_split_audit = {
        "training_per_scene": args.train_decisions_per_scene,
        "checkpoint_selection_per_scene": args.selection_decisions_per_scene,
        "calibration_per_scene": args.calibration_decisions_per_scene,
        "checkpoint_selection_source": (
            "disjoint_training_scene_decisions"
            if checkpoint_selection_uses_training_scenes
            else "legacy_heldout_validation_scenes"
        ),
        "checkpoint_selection_objective": args.checkpoint_selection_objective,
        "calibration_source": logit_calibration["source_split"],
        "final_heldout_used_for_checkpoint_selection": False
        if checkpoint_selection_uses_training_scenes
        else True,
        "final_heldout_used_for_calibration_fit": False,
        "within_training_scene_splits_disjoint": True,
    }
    adapter_path = args.output_dir / "best_adapter.pt"
    torch.save(
        {
            "schema": "nav3r-ptv3-mtu3d-real-ovon-adapter/v3",
            "seed": args.seed,
            "best_step": best_step,
            "state_dict": best_state,
            "train_scene_ids": [scene["scene_id"] for scene in train_scenes],
            "validation_scene_ids": [
                scene["scene_id"] for scene in validation_scenes
            ],
            "point_ablation": args.point_ablation,
            "spatial_residual_enabled": args.enable_spatial_residual,
            "global_semantic_residual_enabled": (
                args.enable_global_semantic_residual
            ),
            "global_semantic_ground_only": args.global_semantic_ground_only,
            "global_semantic_bottleneck_size": args.global_semantic_bottleneck_size,
            "point_memory_append_enabled": not args.disable_point_memory_append,
            "local_spatial_decision_only": args.local_spatial_decision_only,
            "spatial_residual_audit": spatial_residual_audit,
            "global_semantic_residual_audit": global_semantic_residual_audit,
            "point_token_count": args.point_token_count,
            "spatial_residual_token_count": (
                args.spatial_residual_token_count or args.point_token_count
            ),
            "ground_bce_loss_weight": args.ground_bce_loss_weight,
            "ground_listwise_loss_weight": args.ground_listwise_loss_weight,
            "decision_loss_weight": args.decision_loss_weight,
            "logit_calibration": logit_calibration,
            "decision_split_audit": decision_split_audit,
            "checkpoint_selection_objective": args.checkpoint_selection_objective,
        },
        adapter_path,
    )
    result = {
        "schema": "nav3r-ptv3-mtu3d-real-ovon-training/v3",
        "status": "passed",
        "metric_scope": "offline_heldout_ovon_grounding_and_decision_subset",
        "closed_loop_navigation_claim_allowed": False,
        "sr_spl_claim_allowed": False,
        "implementation": {
            "training_source_sha256": sha256_file(Path(__file__).resolve()),
            "bridge_source_sha256": sha256_file(
                args.project_root
                / "nav3r"
                / "integration"
                / "mtu3d_ptv3_bridge.py"
            ),
            "token_encoder_source_sha256": sha256_file(
                args.project_root
                / "nav3r"
                / "integration"
                / "ptv3_token_encoder.py"
            ),
            "mtu3d_query3d_source_sha256": sha256_file(
                args.mtu3d_root / "model" / "query3d_vle.py"
            ),
        },
        "seed": args.seed,
        "point_ablation": args.point_ablation,
        "alignment_manifest": {
            "path": str(args.alignment_manifest),
            "sha256": sha256_file(args.alignment_manifest),
        },
        "decision_sampling": "balanced_object_frontier_uniform_over_original_order",
        "decision_split_audit": decision_split_audit,
        "checkpoint_selection_objective": args.checkpoint_selection_objective,
        "validation_observation_policy": "fixed_sample_index_independent_of_training_seed",
        "train_reconstruction_root": str(args.reconstruction_root),
        "validation_reconstruction_root": str(
            args.validation_reconstruction_root or args.reconstruction_root
        ),
        "steps": args.steps,
        "point_token_count": args.point_token_count,
        "spatial_residual_token_count": (
            args.spatial_residual_token_count or args.point_token_count
        ),
        "best_step": best_step,
        "train_decision_count": len(training_pairs),
        "selection_decision_count": sum(
            len(scene["selection_samples"]) for scene in train_scenes
        ),
        "calibration_decision_count": sum(
            len(scene["calibration_samples"]) for scene in train_scenes
        ),
        "validation_decision_count": sum(
            len(scene["samples"]) for scene in validation_scenes
        ),
        "train_scenes": [
            {
                key: scene[key]
                for key in (
                    "scene_id",
                    "official_id",
                    "trusted_voxels",
                    "grid_size_m",
                    "alignment_rmse_m",
                    "sample_identity_sha256",
                )
            }
            for scene in train_scenes
        ],
        "validation_scenes": [
            {
                key: scene[key]
                for key in (
                    "scene_id",
                    "official_id",
                    "trusted_voxels",
                    "grid_size_m",
                    "alignment_rmse_m",
                    "sample_identity_sha256",
                )
            }
            for scene in validation_scenes
        ],
        "initial_validation": initial_validation,
        "repeated_initial_validation": repeated_initial_validation,
        "initial_repeat_max_abs_drift": initial_repeat_max_abs_drift,
        "loss_selection_margin": args.loss_selection_margin,
        "evaluation_history": evaluation_history,
        "best_validation": final_validation,
        "uncalibrated_final_validation": uncalibrated_final_validation,
        "logit_calibration": logit_calibration,
        "training_loss_first": losses[0] if losses else None,
        "training_loss_last": losses[-1] if losses else None,
        "training_losses": losses,
        "fusion_gate_first": gates[0] if gates else float(
            torch.sigmoid(system.point_encoder.fusion_gate_logit).detach().cpu()
        ),
        "fusion_gate_last": gates[-1] if gates else float(
            torch.sigmoid(system.point_encoder.fusion_gate_logit).detach().cpu()
        ),
        "fusion_gate_selected_checkpoint": selected_fusion_gate,
        "spatial_residual_enabled": args.enable_spatial_residual,
        "global_semantic_residual_enabled": args.enable_global_semantic_residual,
        "global_semantic_ground_only": args.global_semantic_ground_only,
        "global_semantic_bottleneck_size": args.global_semantic_bottleneck_size,
        "validation_decision_offset": args.validation_decision_offset,
        "validation_split_audit": {
            "balanced_prefix_reserved": args.validation_decision_offset,
            "reported_decisions_per_scene": args.validation_decisions,
            "preceding_diagnostic_split_disjoint": bool(
                args.validation_decision_offset
            ),
            "heldout_used_for_checkpoint_selection": False,
            "heldout_used_for_calibration_fit": False,
        },
        "point_memory_append_enabled": not args.disable_point_memory_append,
        "local_spatial_decision_only": args.local_spatial_decision_only,
        "spatial_residual_audit": spatial_residual_audit,
        "global_semantic_residual_audit": global_semantic_residual_audit,
        "semantic_fusion_gate_selected_checkpoint": (
            float(
                torch.sigmoid(
                    system.global_semantic_residual.fusion_gate_logit
                ).detach().cpu()
            )
            if system.global_semantic_residual is not None
            else None
        ),
        "spatial_fusion_gate_selected_checkpoint": (
            float(
                torch.sigmoid(system.spatial_fusion_gate_logit).detach().cpu()
            )
            if system.spatial_fusion_gate_logit is not None
            else None
        ),
        "raw_fused_aux_loss_weight": args.raw_fused_aux_loss_weight,
        "ground_listwise_loss_weight": args.ground_listwise_loss_weight,
        "ground_bce_loss_weight": args.ground_bce_loss_weight,
        "decision_loss_weight": args.decision_loss_weight,
        "fusion_scale_sweep": fusion_scale_sweep,
        "loaded_adapter": loaded_adapter_report,
        "frozen_gradient_seen": frozen_gradient_seen,
        "navigation_parameters_bitwise_unchanged": (
            navigation_fingerprint_before == navigation_fingerprint_after
        ),
        "sonata_backbone_parameters_bitwise_unchanged": (
            backbone_fingerprint_before == backbone_fingerprint_after
        ),
        "checkpoint": {
            **checkpoint_report,
            "path": str(args.checkpoint),
            "sha256": sha256_file(args.checkpoint),
        },
        "adapter": {
            "path": str(adapter_path),
            "sha256": sha256_file(adapter_path),
            "trainable_parameter_count": trainable_report[
                "trainable_parameter_count"
            ],
        },
        "tokenizer": str(args.tokenizer),
        "gpu": torch.cuda.get_device_name(device),
    }
    if frozen_gradient_seen or not result["navigation_parameters_bitwise_unchanged"]:
        raise RuntimeError("Original MTU3D parameters changed during adapter training")
    if not result["sonata_backbone_parameters_bitwise_unchanged"]:
        raise RuntimeError("Sonata backbone parameters changed during adapter training")
    output = args.output_dir / "result.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
