#!/usr/bin/env python3
"""Train the v25 candidate-local PTv3 -> frozen MTU3D adapter.

This entry point is deliberately narrower than the historical adapter trainer:

* only official OVON train annotations supervise optimization;
* checkpoint selection uses disjoint decisions from the same train scenes;
* the authorized validation scenes are evaluated exactly once after selection;
* correct, zero-content, spatial-shuffle and fixed wrong-scene conditions use
  one checkpoint and one MTU3D batch;
* counterfactual metrics are averaged, never cherry-picked;
* the result is an offline grounding/decision diagnostic, not SR/SPL evidence.

The final navigation claim must come from separate online closed-loop ObjectNav
and VLN-CE evaluation with the selected adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F


SCHEMA = "nav3r-candidate-local-ptv3-mtu3d-offline-training/v25"
CONTROL_MODES = ("ptv3_zero_content", "spatial_feature_shuffle", "wrong_scene")
CONTROL_SEED = 20260816


def clone_tensor_container(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tensor_container(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_tensor_container(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_tensor_container(item) for item in value)
    return value


def fixed_derangement(scene_ids: Iterable[str]) -> dict[str, str]:
    """Return a deterministic, seed-independent wrong-scene pairing."""

    ordered = sorted(str(value) for value in scene_ids)
    if len(ordered) < 2:
        raise ValueError("Wrong-scene control requires at least two scenes")
    return {scene_id: ordered[(index + 1) % len(ordered)] for index, scene_id in enumerate(ordered)}


def mean_control_value(values: Mapping[str, float]) -> float:
    missing = sorted(set(CONTROL_MODES).difference(values))
    if missing:
        raise KeyError(f"Counterfactual panel lacks fixed controls: {missing}")
    return float(np.mean([float(values[name]) for name in CONTROL_MODES]))


def causal_selection_objective(
    *,
    correct_loss: float,
    control_mean_loss: float,
    control_consistency: float,
    margin: float,
    consistency_weight: float,
    contrastive_weight: float,
) -> float:
    """Train-only checkpoint objective using the predeclared control average.

    The contrast term asks correct evidence to beat the *mean* fixed control.
    During optimization, the control loss is detached, so this never trains the
    model to make a counterfactual deliberately wrong.
    """

    contrast = max(float(correct_loss) - float(control_mean_loss) + float(margin), 0.0)
    return (
        float(correct_loss)
        + float(consistency_weight) * float(control_consistency)
        + float(contrastive_weight) * contrast
    )


def checkpoint_improves(
    candidate: Mapping[str, float],
    best: Mapping[str, float],
    *,
    tolerance: float,
) -> bool:
    if candidate["selection_objective"] < best["selection_objective"] - tolerance:
        return True
    if abs(candidate["selection_objective"] - best["selection_objective"]) > tolerance:
        return False
    candidate_accuracy = (
        candidate["correct_joint_accuracy"],
        candidate["correct_ground_accuracy"],
        candidate["correct_decision_accuracy"],
    )
    best_accuracy = (
        best["correct_joint_accuracy"],
        best["correct_ground_accuracy"],
        best["correct_decision_accuracy"],
    )
    return candidate_accuracy > best_accuracy


def cache_signature(cache: Mapping[str, Any]) -> dict[str, Any]:
    """Compact deterministic audit without copying an entire high-res cache."""

    digest = hashlib.sha256()
    fields = {}
    for key in (
        "highres_backbone_features",
        "highres_point_locs",
        "highres_point_batch",
        "highres_confidence",
        "highres_semantic_features",
        "highres_observation_count",
        "highres_age",
    ):
        value = cache.get(key)
        if value is None or not torch.is_tensor(value):
            continue
        tensor = value.detach()
        count = int(tensor.shape[0]) if tensor.ndim else 1
        indices = sorted(set([*range(min(count, 256)), *range(max(0, count - 256), count)]))
        sample = tensor if tensor.ndim == 0 else tensor[indices]
        sample_cpu = sample.float().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("utf-8"))
        digest.update(sample_cpu.numpy().tobytes())
        fields[key] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "finite": bool(torch.isfinite(sample_cpu).all()),
            "sample_mean": float(sample_cpu.mean()) if sample_cpu.numel() else None,
            "sample_std": float(sample_cpu.std(unbiased=False)) if sample_cpu.numel() else None,
        }
    return {"sampled_sha256": digest.hexdigest(), "fields": fields}


def _new_metrics() -> dict[str, float]:
    return {
        "count": 0.0,
        "loss_sum": 0.0,
        "ground_correct": 0.0,
        "decision_correct": 0.0,
        "joint_correct": 0.0,
        "coverage_sum": 0.0,
    }


def _update_metrics(
    metrics: dict[str, float],
    *,
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    loss: float,
    coverage: float,
) -> dict[str, bool]:
    target = batch["tgt_object_id"][0]
    ground_index = int(output["ground_logits"][0].argmax().item())
    ground_correct = bool(target[ground_index] > 0.5)
    decision_index = int(output["decision_logits"][0].argmax().item())
    decision_correct = decision_index == int(batch["decision_label"][0].item())
    metrics["count"] += 1.0
    metrics["loss_sum"] += float(loss)
    metrics["ground_correct"] += float(ground_correct)
    metrics["decision_correct"] += float(decision_correct)
    metrics["joint_correct"] += float(ground_correct and decision_correct)
    metrics["coverage_sum"] += float(coverage)
    return {
        "ground_correct": ground_correct,
        "decision_correct": decision_correct,
        "joint_correct": ground_correct and decision_correct,
    }


def _finalize_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    count = max(float(metrics["count"]), 1.0)
    return {
        "sample_count": int(metrics["count"]),
        "mean_loss": float(metrics["loss_sum"]) / count,
        "ground_accuracy": float(metrics["ground_correct"]) / count,
        "decision_accuracy": float(metrics["decision_correct"]) / count,
        "joint_accuracy": float(metrics["joint_correct"]) / count,
        "candidate_coverage_rate": float(metrics["coverage_sum"]) / count,
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-source", type=Path, required=True)
    parser.add_argument("--alignment-manifest", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--vle-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--train-reconstruction-root", type=Path, required=True)
    parser.add_argument("--validation-reconstruction-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-scene", action="append", default=None)
    parser.add_argument(
        "--max-train-scenes",
        type=int,
        default=0,
        help="Deterministic prefix limit for interface smoke tests; zero uses all scenes.",
    )
    parser.add_argument(
        "--max-validation-scenes",
        type=int,
        default=0,
        help="Deterministic prefix limit for interface smoke tests; zero uses all scenes.",
    )
    parser.add_argument("--train-decisions-per-scene", type=int, default=12)
    parser.add_argument("--selection-decisions-per-scene", type=int, default=4)
    parser.add_argument("--validation-decisions-per-scene", type=int, default=16)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adapter-lr", type=float, default=1.0e-4)
    parser.add_argument("--gate-lr", type=float, default=1.0e-3)
    parser.add_argument("--raw-aux-weight", type=float, default=0.5)
    parser.add_argument("--ground-bce-weight", type=float, default=1.0)
    parser.add_argument("--ground-listwise-weight", type=float, default=0.5)
    parser.add_argument("--decision-weight", type=float, default=1.0)
    parser.add_argument("--control-consistency-weight", type=float, default=0.25)
    parser.add_argument("--causal-contrast-weight", type=float, default=0.25)
    parser.add_argument("--causal-margin", type=float, default=0.02)
    parser.add_argument("--selection-tolerance", type=float, default=1.0e-5)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path_fields = (
        "project_root",
        "mtu3d_root",
        "stage2_checkpoint",
        "sonata_checkpoint",
        "sonata_source",
        "alignment_manifest",
        "feature_root",
        "vle_root",
        "processed_root",
        "train_reconstruction_root",
        "validation_reconstruction_root",
        "tokenizer",
        "output_dir",
    )
    for field in path_fields:
        setattr(args, field, getattr(args, field).resolve())
    if args.steps < 1 or args.eval_every < 1:
        raise ValueError("Training steps and evaluation interval must be positive")
    if min(
        args.train_decisions_per_scene,
        args.selection_decisions_per_scene,
        args.validation_decisions_per_scene,
    ) < 2:
        raise ValueError("Every scene split must contain at least two decisions")
    if min(
        args.adapter_lr,
        args.gate_lr,
        args.gradient_clip,
    ) <= 0:
        raise ValueError("Learning rates and gradient clip must be positive")
    for name in (
        "raw_aux_weight",
        "ground_bce_weight",
        "ground_listwise_weight",
        "decision_weight",
        "control_consistency_weight",
        "causal_contrast_weight",
        "causal_margin",
        "selection_tolerance",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [
        str(args.project_root),
        str(args.mtu3d_root),
        str(args.sonata_source),
        str(args.project_root / "scripts"),
    ]
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from model.build import build_model
    import train_ptv3_mtu3d_real_ovon_l40s as legacy
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
        transform_mtu3d_hm3d_locations_to_agent_frame,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory import (
        MTU3DPTV3CandidateMemorySystem,
        candidate_memory_optimizer_groups,
        configure_frozen_candidate_memory_training,
    )
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_causal_controls import make_highres_point_cache_control
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from nav3r.integration.sonata_bridge import (
        prepare_sonata_from_sim3_aligned_navr1_package,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("v25 training requires CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)

    manifest = json.loads(args.alignment_manifest.read_text(encoding="utf-8"))
    if not manifest.get("leakage_check_passed"):
        raise RuntimeError("Alignment manifest did not pass leakage checking")
    train_scene_ids = list(manifest["selected_train_scene_ids"])
    validation_scene_ids = list(
        args.validation_scene or manifest.get("validation_scene_ids", [])
    )
    if args.max_train_scenes < 0 or args.max_validation_scenes < 0:
        raise ValueError("Scene limits must be non-negative")
    if args.max_train_scenes:
        train_scene_ids = train_scene_ids[: args.max_train_scenes]
    if args.max_validation_scenes:
        validation_scene_ids = validation_scene_ids[: args.max_validation_scenes]
    if len(train_scene_ids) < 2 or len(validation_scene_ids) < 2:
        raise RuntimeError("Both train and validation panels need at least two scenes")
    overlap = sorted(set(train_scene_ids) & set(validation_scene_ids))
    if overlap:
        raise RuntimeError(f"Validation scenes leaked into training: {overlap}")
    authorized_validation = set(manifest.get("validation_scene_ids", []))
    if authorized_validation and not set(validation_scene_ids) <= authorized_validation:
        raise RuntimeError("Requested validation scenes are not authorized by the manifest")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cfg = OmegaConf.load(
        args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml"
    )
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
    )
    navigation_model.eval().to(device)
    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(args.sonata_checkpoint),
        download_root=str(args.sonata_checkpoint.parent),
        hidden_size=768,
        num_tokens=64,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
        shuffle_orders=False,
        deterministic_inference_seed=20260805,
        retain_high_resolution_cache=True,
    ).to(device).eval()
    system = MTU3DPTV3CandidateMemorySystem(
        point_encoder,
        navigation_model,
        point_feature_dim=1088,
        semantic_feature_dim=None,
        layer_index=2,
    ).to(device).eval()
    trainable_report = configure_frozen_candidate_memory_training(system)
    system.point_memory_adapter.train()

    def official_scene_id(scene_id: str, *, training: bool) -> str:
        if training:
            conversion_path = (
                args.processed_root
                / "scans_train"
                / f"hm3d-{scene_id}"
                / "conversion_manifest.json"
            )
            conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
            return str(conversion["source_official_scene_id"])
        matches = sorted(args.feature_root.glob(f"*-{scene_id}_*.pth"))
        if not matches:
            raise FileNotFoundError(f"No official MTU3D features for {scene_id}")
        return matches[0].name.split("_")[0]

    def load_scene(scene_id: str, *, training: bool) -> dict[str, Any]:
        official_id = official_scene_id(scene_id, training=training)
        feature_files = sorted(args.feature_root.glob(f"{official_id}_*.pth"))
        feature_memory = legacy.load_feature_memory(feature_files)
        annotation = args.vle_root / ("train" if training else "val_seen") / f"{official_id}.json"
        all_samples = legacy.load_ovon_decisions(
            annotation,
            visible_feature_ids=set(feature_memory),
            limit=0,
        )
        if training:
            train_samples, selection_samples = legacy.disjoint_balanced_decision_splits(
                all_samples,
                (args.train_decisions_per_scene, args.selection_decisions_per_scene),
            )
            legacy.require_two_decision_classes(
                train_samples, split_name=f"{scene_id}:train"
            )
            legacy.require_two_decision_classes(
                selection_samples, split_name=f"{scene_id}:selection"
            )
        else:
            train_samples = legacy.balanced_limit_decisions(
                all_samples, args.validation_decisions_per_scene
            )
            selection_samples = []
            legacy.require_two_decision_classes(
                train_samples, split_name=f"{scene_id}:validation"
            )
        reconstruction_root = (
            args.train_reconstruction_root
            if training
            else args.validation_reconstruction_root
        )
        scene_root = reconstruction_root / scene_id
        alignment_path = scene_root / "sim3_alignment.json"
        reference_path = scene_root / "fixed_reference.json"
        package_path = scene_root / "zplusm_scene_input.npz"
        alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if not alignment.get("training_alignment_allowed", True):
            raise RuntimeError(f"Alignment rejected for scene {scene_id}")
        if not reference.get("meets_minimum_trusted_voxels"):
            raise RuntimeError(f"Fixed reconstruction rejected for scene {scene_id}")
        with np.load(package_path, allow_pickle=False) as package_file:
            package = {key: package_file[key] for key in package_file.files}
        prepared = prepare_sonata_from_sim3_aligned_navr1_package(
            package,
            sim3_reconstruction_to_habitat=np.asarray(
                alignment["sim3_matrix"], dtype=np.float32
            ),
            reference_camera_c2w_opengl=np.asarray(
                reference["reference_camera_c2w_opengl"], dtype=np.float32
            ),
            config=PTV3PreprocessConfig(**reference["preprocess_config"]),
        )
        point_input = numpy_ptv3_to_torch(prepared, device=device)
        with torch.inference_mode():
            raw_cache = point_encoder.encode_frozen_backbone(point_input)
        point_cache = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in raw_cache.items()
        }
        highres = point_cache["highres_backbone_features"]
        if highres.ndim != 2 or highres.shape[1] != 1088:
            raise RuntimeError(f"Unexpected PTv3 high-resolution cache in {scene_id}")
        if not bool(torch.isfinite(highres).all()) or float(highres.float().std()) <= 1.0e-4:
            raise RuntimeError(f"Collapsed or non-finite PTv3 cache in {scene_id}")
        return {
            "scene_id": scene_id,
            "official_id": official_id,
            "training": training,
            "memory": feature_memory,
            "samples": train_samples,
            "selection_samples": selection_samples,
            "reference_pose": torch.as_tensor(
                reference["reference_camera_c2w_opengl"],
                dtype=torch.float32,
                device=device,
            ),
            "point_cache": point_cache,
            "point_cache_signature": cache_signature(point_cache),
            "trusted_voxels": int(len(prepared["coord"])),
            "alignment_rmse_m": float(alignment["rmse_m"]),
            "grid_size_m": float(reference["preprocess_config"]["grid_size_m"]),
            "train_identity_sha256": legacy.decision_identity_sha256(train_samples),
            "selection_identity_sha256": legacy.decision_identity_sha256(selection_samples),
            "source_files": {
                "package": {"path": str(package_path), "sha256": legacy.sha256_file(package_path)},
                "alignment": {"path": str(alignment_path), "sha256": legacy.sha256_file(alignment_path)},
                "reference": {"path": str(reference_path), "sha256": legacy.sha256_file(reference_path)},
            },
        }

    train_scenes = [load_scene(scene_id, training=True) for scene_id in train_scene_ids]
    validation_scenes = [
        load_scene(scene_id, training=False) for scene_id in validation_scene_ids
    ]
    torch.cuda.empty_cache()

    train_by_id = {scene["scene_id"]: scene for scene in train_scenes}
    validation_by_id = {scene["scene_id"]: scene for scene in validation_scenes}
    train_wrong_mapping = fixed_derangement(train_by_id)
    validation_wrong_mapping = fixed_derangement(validation_by_id)

    def attach_controls(
        scenes: list[dict[str, Any]],
        by_id: Mapping[str, dict[str, Any]],
        wrong_mapping: Mapping[str, str],
    ) -> None:
        for scene in scenes:
            identity = scene["scene_id"]
            correct = scene["point_cache"]
            scene["control_caches"] = {
                "ptv3_zero_content": make_highres_point_cache_control(
                    correct,
                    mode="ptv3_zero_content",
                    identity=identity,
                    seed=CONTROL_SEED,
                ),
                "spatial_feature_shuffle": make_highres_point_cache_control(
                    correct,
                    mode="spatial_feature_shuffle",
                    identity=identity,
                    seed=CONTROL_SEED,
                ),
                "wrong_scene": make_highres_point_cache_control(
                    correct,
                    mode="wrong_scene",
                    identity=identity,
                    seed=CONTROL_SEED,
                    wrong_scene_cache=by_id[wrong_mapping[identity]]["point_cache"],
                ),
            }

    attach_controls(train_scenes, train_by_id, train_wrong_mapping)
    attach_controls(validation_scenes, validation_by_id, validation_wrong_mapping)
    torch.cuda.empty_cache()

    def make_batch(
        scene: Mapping[str, Any],
        sample_index: int,
        *,
        sample_field: str,
        step: int,
        evaluation: bool,
    ) -> dict[str, Any]:
        observation_index = sample_index if evaluation else args.seed + step + sample_index
        batch = legacy.build_real_batch(
            scene[sample_field][sample_index],
            feature_memory=scene["memory"],
            tokenizer=tokenizer,
            reference_pose_c2w_opengl=scene["reference_pose"],
            device=device,
            observation_index=observation_index,
            transform_locations=None,
        )
        spatial_locations = {"query_locs": batch["query_locs"].clone()}
        transform_mtu3d_hm3d_locations_to_agent_frame(
            spatial_locations,
            scene["reference_pose"],
            keys=("query_locs",),
        )
        batch["ptv3_query_locs"] = spatial_locations["query_locs"]
        return batch

    def supervised(output: Mapping[str, torch.Tensor], batch: Mapping[str, Any], *, raw: float = 0.0) -> torch.Tensor:
        return legacy.supervised_loss(
            output,
            batch,
            raw_fused_aux_weight=raw,
            ground_listwise_weight=args.ground_listwise_weight,
            ground_bce_weight=args.ground_bce_weight,
            decision_loss_weight=args.decision_weight,
        )

    @torch.no_grad()
    def evaluate(
        scenes: list[dict[str, Any]],
        *,
        sample_field: str,
        include_records: bool,
    ) -> dict[str, Any]:
        system.eval()
        condition_metrics = {
            name: _new_metrics()
            for name in ("baseline", "correct", *CONTROL_MODES)
        }
        class_metrics = {
            condition: {"object": _new_metrics(), "frontier": _new_metrics()}
            for condition in condition_metrics
        }
        consistency_sums = {name: 0.0 for name in CONTROL_MODES}
        records = []
        for scene in scenes:
            for sample_index, sample in enumerate(scene[sample_field]):
                batch = make_batch(
                    scene,
                    sample_index,
                    sample_field=sample_field,
                    step=0,
                    evaluation=True,
                )
                baseline = navigation_model(clone_tensor_container(batch))
                outputs: dict[str, Mapping[str, torch.Tensor]] = {
                    "baseline": baseline,
                    "correct": system.forward_public_from_point_cache(
                        batch,
                        scene["point_cache"],
                        baseline_output=baseline,
                    ),
                }
                for mode in CONTROL_MODES:
                    outputs[mode] = system.forward_public_from_point_cache(
                        batch,
                        scene["control_caches"][mode],
                        baseline_output=baseline,
                    )
                    consistency_sums[mode] += float(
                        legacy.point_memory_baseline_consistency_loss(
                            baseline, outputs[mode]
                        ).cpu()
                    )
                class_name = "object" if sample["is_object_decision"] else "frontier"
                sample_record = {
                    "scene_id": scene["scene_id"],
                    "identity": list(legacy.decision_identity(sample)),
                    "class": class_name,
                    "conditions": {},
                }
                query_valid = batch["query_pad_masks"].bool()
                for condition, output in outputs.items():
                    if condition == "baseline":
                        coverage = 0.0
                    else:
                        local_has = output["ptv3_local_has_evidence"].bool()
                        coverage = float((local_has & query_valid).sum().item()) / max(
                            int(query_valid.sum().item()), 1
                        )
                    loss = float(supervised(output, batch).cpu())
                    correctness = _update_metrics(
                        condition_metrics[condition],
                        output=output,
                        batch=batch,
                        loss=loss,
                        coverage=coverage,
                    )
                    _update_metrics(
                        class_metrics[condition][class_name],
                        output=output,
                        batch=batch,
                        loss=loss,
                        coverage=coverage,
                    )
                    if include_records:
                        sample_record["conditions"][condition] = {
                            "loss": loss,
                            **correctness,
                        }
                if include_records:
                    records.append(sample_record)
        finalized = {
            condition: _finalize_metrics(value)
            for condition, value in condition_metrics.items()
        }
        finalized_by_class = {
            condition: {
                class_name: _finalize_metrics(value)
                for class_name, value in classes.items()
            }
            for condition, classes in class_metrics.items()
        }
        total = max(finalized["correct"]["sample_count"], 1)
        consistency = {
            name: consistency_sums[name] / total for name in CONTROL_MODES
        }
        control_mean = {
            key: mean_control_value(
                {name: finalized[name][key] for name in CONTROL_MODES}
            )
            for key in (
                "mean_loss",
                "ground_accuracy",
                "decision_accuracy",
                "joint_accuracy",
                "candidate_coverage_rate",
            )
        }
        control_mean_consistency = mean_control_value(consistency)
        selection_objective = causal_selection_objective(
            correct_loss=finalized["correct"]["mean_loss"],
            control_mean_loss=control_mean["mean_loss"],
            control_consistency=control_mean_consistency,
            margin=args.causal_margin,
            consistency_weight=args.control_consistency_weight,
            contrastive_weight=args.causal_contrast_weight,
        )
        summary = {
            "selection_objective": selection_objective,
            "correct_ground_accuracy": finalized["correct"]["ground_accuracy"],
            "correct_decision_accuracy": finalized["correct"]["decision_accuracy"],
            "correct_joint_accuracy": finalized["correct"]["joint_accuracy"],
            "correct_minus_baseline_joint_accuracy": (
                finalized["correct"]["joint_accuracy"]
                - finalized["baseline"]["joint_accuracy"]
            ),
            "correct_minus_control_mean_joint_accuracy": (
                finalized["correct"]["joint_accuracy"] - control_mean["joint_accuracy"]
            ),
            "control_mean_loss_minus_correct_loss": (
                control_mean["mean_loss"] - finalized["correct"]["mean_loss"]
            ),
            "control_mean_consistency_to_baseline": control_mean_consistency,
        }
        return {
            "conditions": finalized,
            "conditions_by_decision_class": finalized_by_class,
            "fixed_control_mean": control_mean,
            "control_consistency_to_baseline": consistency,
            "summary": summary,
            "records": records if include_records else None,
        }

    # Step-zero equality is checked on the train-only selection split.  No
    # validation prediction is inspected before the checkpoint is frozen.
    audit_scene = train_scenes[0]
    audit_batch = make_batch(
        audit_scene,
        0,
        sample_field="selection_samples",
        step=0,
        evaluation=True,
    )
    with torch.inference_mode():
        audit_baseline = navigation_model(clone_tensor_container(audit_batch))
        audit_public = system.forward_public_from_point_cache(
            audit_batch,
            audit_scene["point_cache"],
            baseline_output=audit_baseline,
        )
    step0_exact = all(
        torch.equal(audit_baseline[key], audit_public[key])
        for key in ("ground_logits", "decision_logits")
    )
    if not step0_exact:
        raise RuntimeError("Zero-initialized v25 gate is not exactly frozen MTU3D")

    navigation_fingerprint_before = legacy.fingerprint_module(navigation_model)
    backbone_fingerprint_before = legacy.fingerprint_module(point_encoder.backbone)
    optimizer = torch.optim.AdamW(
        candidate_memory_optimizer_groups(
            system,
            adapter_lr=args.adapter_lr,
            gate_lr=args.gate_lr,
        ),
        weight_decay=0.0,
    )
    training_pairs = [
        (scene, sample_index)
        for scene in train_scenes
        for sample_index in range(len(scene["samples"]))
    ]
    schedule_rng = random.Random(args.seed)
    schedule_rng.shuffle(training_pairs)

    initial_selection = evaluate(
        train_scenes,
        sample_field="selection_samples",
        include_records=False,
    )
    best_summary = dict(initial_selection["summary"])
    best_step = 0
    best_state = legacy.adapter_state(system)
    evaluation_history = [{"step": 0, **initial_selection}]
    training_history = []
    skipped_no_local_evidence = []
    frozen_gradient_seen = False

    optimizer_step = 0
    attempt = 0
    maximum_attempts = max(args.steps * 20, len(training_pairs) * 2)
    while optimizer_step < args.steps:
        attempt += 1
        if attempt > maximum_attempts:
            raise RuntimeError(
                "Could not collect enough point-covered training decisions: "
                f"{optimizer_step}/{args.steps} updates after {attempt - 1} attempts"
            )
        if (attempt - 1) % len(training_pairs) == 0 and attempt > 1:
            schedule_rng.shuffle(training_pairs)
        scene, sample_index = training_pairs[(attempt - 1) % len(training_pairs)]
        batch = make_batch(
            scene,
            sample_index,
            sample_field="samples",
            step=attempt,
            evaluation=False,
        )
        with torch.no_grad():
            baseline = navigation_model(clone_tensor_container(batch))
        optimizer.zero_grad(set_to_none=True)
        system.point_memory_adapter.train()
        correct = system.forward_from_point_cache(
            batch,
            scene["point_cache"],
            baseline_output=baseline,
        )
        correct_has_evidence = bool(
            (
                correct["ptv3_local_has_evidence"].bool()
                & batch["query_pad_masks"].bool()
            ).any()
        )
        if not correct_has_evidence:
            skipped_no_local_evidence.append(
                {
                    "attempt": attempt,
                    "scene_id": scene["scene_id"],
                    "sample_index": sample_index,
                    "identity": list(
                        legacy.decision_identity(scene["samples"][sample_index])
                    ),
                    "reason": "no_candidate_has_reconstructed_point_evidence",
                }
            )
            del correct, baseline, batch
            continue
        step = optimizer_step + 1
        correct_public_loss = supervised(correct, batch)
        correct_full_loss = supervised(correct, batch, raw=args.raw_aux_weight)
        control_mode = CONTROL_MODES[(step - 1) % len(CONTROL_MODES)]
        control = system.forward_public_from_point_cache(
            batch,
            scene["control_caches"][control_mode],
            baseline_output=baseline,
        )
        control_public_loss = supervised(control, batch)
        consistency_loss = legacy.point_memory_baseline_consistency_loss(
            baseline, control
        )
        # Detaching the control side is important: the contrast term can only
        # improve correct evidence, never make the control deliberately worse.
        contrast_loss = F.relu(
            correct_public_loss
            - control_public_loss.detach()
            + float(args.causal_margin)
        )
        loss = (
            correct_full_loss
            + float(args.control_consistency_weight) * consistency_loss
            + float(args.causal_contrast_weight) * contrast_loss
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite loss at step {step}")
        if not loss.requires_grad:
            raise RuntimeError(
                f"Point-covered decision unexpectedly lacks gradients at step {step}"
            )
        loss.backward()
        trainable_gradients = [
            parameter.grad
            for parameter in system.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if not trainable_gradients or not all(
            bool(torch.isfinite(value).all()) for value in trainable_gradients
        ):
            raise RuntimeError(f"Missing or non-finite adapter gradients at step {step}")
        frozen_gradient_seen |= any(
            parameter.grad is not None
            for module in (navigation_model, point_encoder)
            for parameter in module.parameters()
        )
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in system.parameters() if parameter.requires_grad],
            args.gradient_clip,
        )
        optimizer.step()
        optimizer_step = step
        training_history.append(
            {
                "step": step,
                "attempt": attempt,
                "scene_id": scene["scene_id"],
                "sample_index": sample_index,
                "control_mode": control_mode,
                "loss": float(loss.detach().cpu()),
                "correct_full_loss": float(correct_full_loss.detach().cpu()),
                "correct_public_loss": float(correct_public_loss.detach().cpu()),
                "control_public_loss": float(control_public_loss.detach().cpu()),
                "control_consistency": float(consistency_loss.detach().cpu()),
                "contrast_loss": float(contrast_loss.detach().cpu()),
                "public_gate": float(system.public_fusion_scale().detach().cpu()),
            }
        )
        if step % args.eval_every == 0 or step == args.steps:
            selection = evaluate(
                train_scenes,
                sample_field="selection_samples",
                include_records=False,
            )
            evaluation_history.append({"step": step, **selection})
            if checkpoint_improves(
                selection["summary"],
                best_summary,
                tolerance=args.selection_tolerance,
            ):
                best_summary = dict(selection["summary"])
                best_step = step
                best_state = legacy.adapter_state(system)

    legacy.load_adapter_state(system, best_state)
    system.eval()
    selected_selection = evaluate(
        train_scenes,
        sample_field="selection_samples",
        include_records=True,
    )
    # First and only adapter evaluation on the authorized held-out panel.
    final_validation = evaluate(
        validation_scenes,
        sample_field="samples",
        include_records=True,
    )
    navigation_fingerprint_after = legacy.fingerprint_module(navigation_model)
    backbone_fingerprint_after = legacy.fingerprint_module(point_encoder.backbone)
    if navigation_fingerprint_after != navigation_fingerprint_before:
        raise RuntimeError("Frozen MTU3D parameters changed during training")
    if backbone_fingerprint_after != backbone_fingerprint_before:
        raise RuntimeError("Frozen PTv3 parameters changed during training")
    if frozen_gradient_seen:
        raise RuntimeError("A frozen pretrained parameter received a gradient")

    adapter_path = args.output_dir / "best_adapter.pt"
    torch.save(
        {
            "schema": "nav3r-candidate-local-ptv3-mtu3d-adapter/v25",
            "seed": args.seed,
            "best_step": best_step,
            "state_dict": best_state,
            "architecture": system.point_memory_adapter.audit(),
            "train_scene_ids": train_scene_ids,
            "validation_scene_ids": validation_scene_ids,
            "control_modes": list(CONTROL_MODES),
            "control_seed": CONTROL_SEED,
            "train_wrong_scene_mapping": train_wrong_mapping,
            "validation_wrong_scene_mapping": validation_wrong_mapping,
            "checkpoint_selection_source": "disjoint_official_train_decisions_only",
            "final_validation_used_for_selection": False,
        },
        adapter_path,
    )

    def scene_audit(scene: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: scene[key]
            for key in (
                "scene_id",
                "official_id",
                "trusted_voxels",
                "alignment_rmse_m",
                "grid_size_m",
                "train_identity_sha256",
                "selection_identity_sha256",
                "point_cache_signature",
                "source_files",
            )
        }

    result = {
        "schema": SCHEMA,
        "status": "passed",
        "seed": args.seed,
        "metric_scope": "offline_official_ovon_grounding_and_decision_diagnostic",
        "closed_loop_navigation_claim_allowed": False,
        "sr_spl_claim_allowed": False,
        "offline_training_can_initialize_online_evaluation": True,
        "data_policy": {
            "optimization": "official_ovon_train_annotations_only",
            "checkpoint_selection": "disjoint_decisions_from_official_train_scenes",
            "final_validation_evaluated_after_checkpoint_frozen": True,
            "validation_used_for_selection": False,
            "train_validation_scene_overlap": overlap,
            "goal_coordinates_supplied_to_point_branch": False,
            "candidate_coordinates_are_standard_mtu3d_inputs": True,
        },
        "architecture": system.point_memory_adapter.audit(),
        "training_policy": trainable_report,
        "checkpoint_report": checkpoint_report,
        "hashes": {
            "training_source": legacy.sha256_file(Path(__file__).resolve()),
            "stage2_checkpoint": legacy.sha256_file(args.stage2_checkpoint),
            "sonata_checkpoint": legacy.sha256_file(args.sonata_checkpoint),
            "alignment_manifest": legacy.sha256_file(args.alignment_manifest),
            "adapter": legacy.sha256_file(adapter_path),
        },
        "split": {
            "train_decisions_per_scene": args.train_decisions_per_scene,
            "selection_decisions_per_scene": args.selection_decisions_per_scene,
            "validation_decisions_per_scene": args.validation_decisions_per_scene,
            "train_scene_ids": train_scene_ids,
            "validation_scene_ids": validation_scene_ids,
            "train_scene_count": len(train_scene_ids),
            "validation_scene_count": len(validation_scene_ids),
            "max_train_scenes_argument": args.max_train_scenes,
            "max_validation_scenes_argument": args.max_validation_scenes,
            "full_manifest_panel_used": not (
                args.max_train_scenes or args.max_validation_scenes
            ),
        },
        "controls": {
            "modes": list(CONTROL_MODES),
            "aggregation": "arithmetic_mean_over_all_predeclared_controls",
            "selection_never_uses_min_or_best_control": True,
            "control_seed_independent_of_training_seed": CONTROL_SEED,
            "wrong_scene_pairing_predeclared": True,
            "train_wrong_scene_mapping": train_wrong_mapping,
            "validation_wrong_scene_mapping": validation_wrong_mapping,
            "contrastive_control_loss_detached_during_training": True,
        },
        "step0_public_exact_frozen_mtu3d": step0_exact,
        "frozen_model_fingerprints": {
            "mtu3d_before": navigation_fingerprint_before,
            "mtu3d_after": navigation_fingerprint_after,
            "ptv3_before": backbone_fingerprint_before,
            "ptv3_after": backbone_fingerprint_after,
            "frozen_gradient_seen": frozen_gradient_seen,
        },
        "optimization": {
            "steps": args.steps,
            "eval_every": args.eval_every,
            "adapter_lr": args.adapter_lr,
            "gate_lr": args.gate_lr,
            "raw_aux_weight": args.raw_aux_weight,
            "ground_bce_weight": args.ground_bce_weight,
            "ground_listwise_weight": args.ground_listwise_weight,
            "decision_weight": args.decision_weight,
            "control_consistency_weight": args.control_consistency_weight,
            "causal_contrast_weight": args.causal_contrast_weight,
            "causal_margin": args.causal_margin,
            "best_step": best_step,
            "optimizer_steps_completed": optimizer_step,
            "training_attempt_count": attempt,
            "skipped_no_local_evidence_count": len(skipped_no_local_evidence),
        },
        "initial_selection": initial_selection,
        "selection_history": evaluation_history,
        "selected_selection": selected_selection,
        "final_heldout_validation": final_validation,
        "training_history": training_history,
        "skipped_no_local_evidence": skipped_no_local_evidence,
        "train_scenes": [scene_audit(scene) for scene in train_scenes],
        "validation_scenes": [scene_audit(scene) for scene in validation_scenes],
        "adapter_path": str(adapter_path),
    }
    result_path = args.output_dir / "result.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "seed": args.seed,
                "best_step": best_step,
                "selected_selection": selected_selection["summary"],
                "final_heldout_validation": final_validation["summary"],
                "result": str(result_path),
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
