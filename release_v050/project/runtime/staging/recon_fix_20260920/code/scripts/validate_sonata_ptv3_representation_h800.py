#!/usr/bin/env python3
"""Independent integrity gate for pretrained Sonata/PointTransformerV3.

This intentionally stops at the frozen pretrained 3D backbone.  It does not
touch the randomly initialized navigation projector, MTU3D, or any fusion
training.  The gate verifies deterministic inference, coordinate provenance,
permutation invariance, non-collapsed features, controlled-perturbation
stability/sensitivity, and cross-scene retrieval on calibrated zplusm clouds.
It is a representation-integrity test, not a semantic or navigation metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch

from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
from nav3r.integration.ptv3_token_encoder import (
    PTV3TokenEncoder,
    numpy_ptv3_to_torch,
)
from nav3r.integration.sonata_bridge import (
    prepare_sonata_from_sim3_aligned_navr1_package,
)


SCHEMA = "nav3r-sonata-ptv3-independent-representation-gate/v1"
THRESHOLDS = {
    "repeat_max_abs": 1.0e-4,
    "repeat_cosine": 0.999999,
    "permutation_cosine": 0.9999,
    "minimum_feature_std": 1.0e-4,
    "minimum_mild_cosine": 0.95,
    "minimum_same_vs_different_margin": 0.01,
    "maximum_corruption_cosine_median": 0.999,
    "minimum_scene_embedding_rank": 5,
    "minimum_formal_top1_retrieval": 0.70,
    "minimum_smoke_top1_retrieval": 2.0 / 3.0,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _module_sha256(module: torch.nn.Module) -> str:
    """Hash every frozen parameter bit-for-bit without retaining a duplicate."""

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _clone_numpy_dict(point_dict: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in point_dict.items()
    }


def _permuted(point_dict: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    result = _clone_numpy_dict(point_dict)
    count = len(np.asarray(point_dict["coord"]))
    order = np.random.default_rng(seed).permutation(count)
    for key in (
        "coord",
        "grid_coord",
        "feat",
        "batch",
        "confidence",
        "confidence_feature",
        "agent_coord",
    ):
        if key in result and isinstance(result[key], np.ndarray) and len(result[key]) == count:
            result[key] = result[key][order]
    return result


def _mild_variant(point_dict: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    """Small metric/color perturbation that should retain scene identity."""

    result = _clone_numpy_dict(point_dict)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.0015, size=result["coord"].shape).astype(np.float32)
    result["coord"] += noise
    result["agent_coord"] += noise
    result["feat"][:, :3] += noise
    # Sonata colors live in [0,1]. Keep the perturbation deterministic and mild.
    result["feat"][:, 3:6] = np.clip(
        result["feat"][:, 3:6] * 0.985 + 0.0075, 0.0, 1.0
    )
    return result


def _corrupted_variant(
    point_dict: Mapping[str, Any], seed: int, grid_size_m: float
) -> Dict[str, Any]:
    """Break local geometry/appearance correspondence without using labels."""

    result = _clone_numpy_dict(point_dict)
    rng = np.random.default_rng(seed)
    count = len(result["coord"])
    order = rng.permutation(count)
    center = np.median(result["coord"], axis=0, keepdims=True)
    result["coord"] = (center + 1.45 * (result["coord"] - center)).astype(np.float32)
    agent_center = np.median(result["agent_coord"], axis=0, keepdims=True)
    result["agent_coord"] = (
        agent_center + 1.45 * (result["agent_coord"] - agent_center)
    ).astype(np.float32)
    # The first three Sonata channels are centered metric coordinates.
    result["feat"][:, :3] = result["coord"]
    # Destroy local color/normal correspondence while retaining their marginals.
    result["feat"][:, 3:9] = result["feat"][order, 3:9]
    origin = result["coord"].min(axis=0)
    result["grid_coord"] = np.floor(
        (result["coord"] - origin) / float(grid_size_m)
    ).astype(np.int32)
    return result


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1.0e-12)
    return float(np.dot(a, b) / denominator)


def _cache_embedding(cache: Mapping[str, Any]) -> np.ndarray:
    features = cache["pooled_backbone_features"][0]
    mask = cache["point_token_mask"][0]
    pooled = features[mask].mean(dim=0)
    pooled = torch.nn.functional.normalize(pooled, dim=0)
    return pooled.detach().float().cpu().numpy()


def _encode(
    encoder: PTV3TokenEncoder,
    prepared: Mapping[str, Any],
    device: torch.device,
) -> tuple[Dict[str, Any], float]:
    point_input = numpy_ptv3_to_torch(prepared, device=device)
    start = time.perf_counter()
    with torch.inference_mode():
        cache = encoder.encode_frozen_backbone(point_input)
        torch.cuda.synchronize(device)
    return cache, time.perf_counter() - start


def _prepare(package_path: Path, max_points: int) -> tuple[Dict[str, Any], str]:
    config = PTV3PreprocessConfig(
        grid_size_m=0.02,
        max_points=max_points,
        min_points=128,
        min_confidence=1.0e-5,
        # Calibrated packages have already removed only the numerical confidence
        # floor. A second percentile cut would invalidate the geometry hard gate.
        confidence_percentile=0.0,
        max_range_m=12.0,
    )
    with np.load(package_path, allow_pickle=False) as package:
        poses = np.asarray(package["poses_c2w"], dtype=np.float32)
        prepared = prepare_sonata_from_sim3_aligned_navr1_package(
            package,
            sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
            reference_camera_c2w_opengl=poses[-1],
            config=config,
        )
    return prepared, _sha256(package_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-limit", type=int, default=0)
    parser.add_argument("--max-points", type=int, default=32768)
    parser.add_argument("--num-tokens", type=int, default=64)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    checkpoint_sha = _sha256(checkpoint)
    scene_paths = sorted(args.scene_root.resolve().glob("*/zplusm_scene_input.npz"))
    if args.scene_limit > 0:
        scene_paths = scene_paths[: args.scene_limit]
    if len(scene_paths) < 3:
        raise ValueError("At least three calibrated scenes are required")
    expected_scene_count = args.scene_limit if args.scene_limit > 0 else 17

    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("Independent PTv3 gate requires CUDA")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(checkpoint),
        download_root=checkpoint.parent,
        hidden_size=64,
        num_tokens=args.num_tokens,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
    ).to(device).eval()
    backbone_shuffle_orders = getattr(encoder.backbone, "shuffle_orders", None)
    backbone_training = bool(encoder.backbone.training)
    frozen_flags_ok = all(not parameter.requires_grad for parameter in encoder.backbone.parameters())
    parameter_sha_before = _module_sha256(encoder.backbone)

    originals: list[np.ndarray] = []
    milds: list[np.ndarray] = []
    corruptions: list[np.ndarray] = []
    per_scene: list[Dict[str, Any]] = []
    repeat_metrics: Dict[str, Any] | None = None
    permutation_metrics: list[Dict[str, Any]] = []
    errors: list[str] = []

    torch.cuda.reset_peak_memory_stats(device)
    for index, package_path in enumerate(scene_paths):
        scene_id = package_path.parent.name
        try:
            prepared, package_sha = _prepare(package_path, args.max_points)
            original_cache, original_latency = _encode(encoder, prepared, device)
            original_embedding = _cache_embedding(original_cache)
            mild_cache, mild_latency = _encode(
                encoder, _mild_variant(prepared, 1000 + index), device
            )
            corrupt_cache, corrupt_latency = _encode(
                encoder,
                _corrupted_variant(prepared, 2000 + index, grid_size_m=0.02),
                device,
            )
            mild_embedding = _cache_embedding(mild_cache)
            corrupt_embedding = _cache_embedding(corrupt_cache)
            originals.append(original_embedding)
            milds.append(mild_embedding)
            corruptions.append(corrupt_embedding)

            feature = original_cache["pooled_backbone_features"]
            mask = original_cache["point_token_mask"]
            locs = original_cache["point_token_locs"][0][mask[0]].detach().cpu().numpy()
            agent_coord = np.asarray(prepared["agent_coord"], dtype=np.float32)
            locs_in_bounds = bool(
                np.all(locs >= agent_coord.min(axis=0) - 1.0e-4)
                and np.all(locs <= agent_coord.max(axis=0) + 1.0e-4)
            )
            scene_result = {
                "scene_id": scene_id,
                "package": str(package_path),
                "package_sha256": package_sha,
                "input_points": int(len(prepared["coord"])),
                "valid_tokens": int(mask.sum().item()),
                "backbone_feature_dim": int(original_cache["backbone_feature_dim"]),
                "hierarchy_levels_restored": int(original_cache["hierarchy_levels_restored"]),
                "encoded_point_count": original_cache["encoded_point_count"].cpu().tolist(),
                "finite": bool(torch.isfinite(feature).all().item()),
                "feature_std": float(feature.float().std().item()),
                "token_locations_inside_input_bounds": locs_in_bounds,
                "mild_cosine": _cosine(original_embedding, mild_embedding),
                "corruption_cosine": _cosine(original_embedding, corrupt_embedding),
                "latency_seconds": {
                    "original": original_latency,
                    "mild": mild_latency,
                    "corrupt": corrupt_latency,
                },
                "preprocess": prepared["metadata"],
            }
            if index == 0:
                repeat_cache, repeat_latency = _encode(encoder, prepared, device)
                repeat_features = repeat_cache["pooled_backbone_features"]
                repeat_metrics = {
                    "scene_id": scene_id,
                    "max_abs": float((feature - repeat_features).abs().max().item()),
                    "cosine": _cosine(
                        original_embedding, _cache_embedding(repeat_cache)
                    ),
                    "latency_seconds": repeat_latency,
                }
            if index < min(3, len(scene_paths)):
                permuted_cache, permutation_latency = _encode(
                    encoder, _permuted(prepared, 3000 + index), device
                )
                permutation_metrics.append(
                    {
                        "scene_id": scene_id,
                        "cosine": _cosine(
                            original_embedding, _cache_embedding(permuted_cache)
                        ),
                        "latency_seconds": permutation_latency,
                    }
                )
            per_scene.append(scene_result)
        except Exception as error:  # Preserve the exact failing scene in JSON.
            errors.append(f"{scene_id}: {type(error).__name__}: {error}")

    parameter_sha_after = _module_sha256(encoder.backbone)
    no_frozen_gradients = all(parameter.grad is None for parameter in encoder.backbone.parameters())
    original_matrix = np.stack(originals) if originals else np.empty((0, 0), np.float32)
    mild_matrix = np.stack(milds) if milds else np.empty((0, 0), np.float32)
    similarity = mild_matrix @ original_matrix.T if len(original_matrix) else np.empty((0, 0))
    if len(similarity):
        targets = np.arange(len(similarity))
        retrieval_top1 = float(np.mean(np.argmax(similarity, axis=1) == targets))
        same_similarity = np.diag(similarity)
        different_similarity = similarity[~np.eye(len(similarity), dtype=bool)]
        same_median = float(np.median(same_similarity))
        different_median = float(np.median(different_similarity))
        same_vs_different_margin = same_median - different_median
        centered = original_matrix - original_matrix.mean(axis=0, keepdims=True)
        singular_values = np.linalg.svd(centered, compute_uv=False)
        embedding_rank = int(np.sum(singular_values > max(float(singular_values.max()), 1e-12) * 1e-4))
    else:
        retrieval_top1 = 0.0
        same_median = 0.0
        different_median = 0.0
        same_vs_different_margin = 0.0
        embedding_rank = 0
    corruption_cosines = [item["corruption_cosine"] for item in per_scene]
    corruption_median = float(np.median(corruption_cosines)) if corruption_cosines else 1.0

    is_smoke = args.scene_limit > 0
    retrieval_threshold = (
        THRESHOLDS["minimum_smoke_top1_retrieval"]
        if is_smoke
        else THRESHOLDS["minimum_formal_top1_retrieval"]
    )
    minimum_rank = min(
        THRESHOLDS["minimum_scene_embedding_rank"], max(len(per_scene) - 1, 1)
    )
    gates = {
        "checkpoint_sha256_matches": checkpoint_sha == args.expected_checkpoint_sha256,
        "scene_count_matches": len(per_scene) == expected_scene_count and not errors,
        "backbone_frozen": frozen_flags_ok,
        "backbone_parameters_bitwise_unchanged": parameter_sha_before == parameter_sha_after,
        "no_frozen_gradients": no_frozen_gradients,
        "backbone_eval_mode": not backbone_training,
        "serialization_order_shuffle_disabled": backbone_shuffle_orders is False,
        "all_outputs_finite": bool(per_scene) and all(item["finite"] for item in per_scene),
        "all_have_64_real_tokens": bool(per_scene) and all(item["valid_tokens"] == args.num_tokens for item in per_scene),
        "all_restore_hierarchy": bool(per_scene) and all(item["hierarchy_levels_restored"] > 0 for item in per_scene),
        "all_feature_dimensions_1088": bool(per_scene) and all(item["backbone_feature_dim"] == 1088 for item in per_scene),
        "all_features_noncollapsed": bool(per_scene) and all(item["feature_std"] >= THRESHOLDS["minimum_feature_std"] for item in per_scene),
        "all_token_locations_inside_input_bounds": bool(per_scene) and all(item["token_locations_inside_input_bounds"] for item in per_scene),
        "repeat_deterministic": bool(repeat_metrics) and repeat_metrics["max_abs"] <= THRESHOLDS["repeat_max_abs"] and repeat_metrics["cosine"] >= THRESHOLDS["repeat_cosine"],
        "permutation_invariant": bool(permutation_metrics) and min(item["cosine"] for item in permutation_metrics) >= THRESHOLDS["permutation_cosine"],
        "mild_perturbations_stable": bool(per_scene) and min(item["mild_cosine"] for item in per_scene) >= THRESHOLDS["minimum_mild_cosine"],
        "cross_scene_retrieval": retrieval_top1 >= retrieval_threshold,
        "same_scene_similarity_margin": same_vs_different_margin >= THRESHOLDS["minimum_same_vs_different_margin"],
        "corruption_changes_representation": corruption_median <= THRESHOLDS["maximum_corruption_cosine_median"],
        "scene_embeddings_noncollapsed": embedding_rank >= minimum_rank,
    }
    status = "passed" if all(gates.values()) else "failed"
    result = {
        "schema": SCHEMA,
        "status": status,
        "mode": "smoke" if is_smoke else "formal_17_scene",
        "claims_semantic_accuracy": False,
        "claims_navigation_quality": False,
        "claims_closed_loop_sr_spl": False,
        "scope": "frozen pretrained Sonata PTv3 representation integrity only",
        "scene_root": str(args.scene_root.resolve()),
        "scene_count": len(per_scene),
        "errors": errors,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "expected_checkpoint_sha256": args.expected_checkpoint_sha256,
        "parameter_sha256_before": parameter_sha_before,
        "parameter_sha256_after": parameter_sha_after,
        "implementation": {
            "validator_source_sha256": _sha256(Path(__file__).resolve()),
            "encoder_source_sha256": _sha256(
                Path(sys.modules[PTV3TokenEncoder.__module__].__file__).resolve()
            ),
        },
        "thresholds": THRESHOLDS,
        "effective_retrieval_threshold": retrieval_threshold,
        "effective_minimum_rank": minimum_rank,
        "gates": gates,
        "repeat": repeat_metrics,
        "permutation": permutation_metrics,
        "aggregate": {
            "retrieval_top1": retrieval_top1,
            "same_scene_cosine_median": same_median,
            "different_scene_cosine_median": different_median,
            "same_vs_different_margin": same_vs_different_margin,
            "corruption_cosine_median": corruption_median,
            "scene_embedding_rank": embedding_rank,
            "minimum_mild_cosine": min((item["mild_cosine"] for item in per_scene), default=0.0),
            "minimum_permutation_cosine": min((item["cosine"] for item in permutation_metrics), default=0.0),
            "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / (1024**2)),
        },
        "per_scene": per_scene,
        "runtime": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "backbone_training": backbone_training,
            "backbone_shuffle_orders": backbone_shuffle_orders,
            "deterministic_inference_seed": encoder.deterministic_inference_seed,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": status, "gates": gates, "aggregate": result["aggregate"]}, indent=2))
    if status != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
