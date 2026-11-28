#!/usr/bin/env python3
"""Real-checkpoint gate for the candidate-local PTv3 -> MTU3D interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


SCHEMA = "nav3r-candidate-local-real-checkpoint-gate/v25"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _clone(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-source", type=Path, required=True)
    parser.add_argument("--decision-cache", type=Path, required=True)
    parser.add_argument("--scene-package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "project_root",
        "mtu3d_root",
        "stage2_checkpoint",
        "sonata_checkpoint",
        "sonata_source",
        "decision_cache",
        "scene_package",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [
        str(args.project_root),
        str(args.mtu3d_root),
        str(args.sonata_source),
    ]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory import (
        MTU3DPTV3CandidateMemorySystem,
        configure_frozen_candidate_memory_training,
    )
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_causal_controls import (
        make_highres_point_cache_control,
    )
    from nav3r.integration.ptv3_token_encoder import (
        PTV3TokenEncoder,
        numpy_ptv3_to_torch,
    )
    from nav3r.integration.sonata_bridge import (
        prepare_sonata_from_sim3_aligned_navr1_package,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Real candidate-local gate requires CUDA")
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.manual_seed(20260816)
    np.random.seed(20260816)
    torch.cuda.manual_seed_all(20260816)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()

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
    training_report = configure_frozen_candidate_memory_training(system)

    decision = torch.load(
        args.decision_cache, map_location="cpu", weights_only=False
    )
    if bool(decision.get("goal_coordinates_in_artifact", True)):
        raise RuntimeError("Decision cache unexpectedly contains goal coordinates")
    batch = _to_device(decision["batch"], device)
    reference_pose = np.asarray(
        decision["point_reference_pose_c2w_opengl"], dtype=np.float32
    )
    with np.load(args.scene_package, allow_pickle=False) as package:
        prepared = prepare_sonata_from_sim3_aligned_navr1_package(
            package,
            sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
            reference_camera_c2w_opengl=reference_pose,
            config=PTV3PreprocessConfig(
                grid_size_m=0.02,
                max_points=131_072,
                min_points=128,
                min_confidence=1.0e-5,
                confidence_percentile=0.0,
                max_range_m=12.0,
            ),
            normal_neighbors=16,
        )
    point_input = numpy_ptv3_to_torch(prepared, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        point_cache = point_encoder.encode_frozen_backbone(point_input)
        torch.cuda.synchronize(device)
    encode_seconds = time.perf_counter() - started

    with torch.inference_mode():
        baseline = navigation_model(_clone(batch))
        output = system.forward_from_point_cache(
            _clone(batch), point_cache, baseline_output=baseline
        )
        zero_cache = make_highres_point_cache_control(
            point_cache,
            mode="ptv3_zero_content",
            identity=str(decision["episode_identity_sha256"]),
            seed=20260816,
        )
        zero_output = system.forward_from_point_cache(
            _clone(batch), zero_cache, baseline_output=baseline
        )
        shuffled_cache = make_highres_point_cache_control(
            point_cache,
            mode="spatial_feature_shuffle",
            identity=str(decision["episode_identity_sha256"]),
            seed=20260816,
        )
        shuffled_output = system.forward_from_point_cache(
            _clone(batch), shuffled_cache, baseline_output=baseline
        )

    logit_metrics: dict[str, Any] = {}
    for key in ("ground_logits", "decision_logits"):
        public = output[key]
        base = baseline[key]
        raw = output[f"ptv3_raw_{key}"]
        logit_metrics[key] = {
            "public_exact_baseline": bool(torch.equal(public, base)),
            "public_max_abs_delta": float((public - base).abs().max().item()),
            "raw_max_abs_delta": float((raw - base).abs().max().item()),
            "zero_raw_vs_correct_raw_max_abs_delta": float(
                (zero_output[f"ptv3_raw_{key}"] - raw).abs().max().item()
            ),
            "shuffle_raw_vs_correct_raw_max_abs_delta": float(
                (shuffled_output[f"ptv3_raw_{key}"] - raw).abs().max().item()
            ),
        }

    # One backward pass verifies that the raw auxiliary branch can train the
    # adapter while neither pretrained model receives gradients.
    for parameter in system.parameters():
        parameter.grad = None
    train_output = system.forward_from_point_cache(
        _clone(batch), point_cache, baseline_output=baseline
    )
    train_loss = train_output["ptv3_raw_ground_logits"].float().square().mean()
    train_loss = train_loss + train_output["ptv3_raw_decision_logits"].float().square().mean()
    train_loss.backward()
    adapter_gradients = [
        parameter.grad
        for parameter in system.point_memory_adapter.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    pretrained_gradients = [
        parameter.grad
        for module in (system.navigation_model, system.point_encoder)
        for parameter in module.parameters()
        if parameter.grad is not None
    ]

    local_has = output["ptv3_local_has_evidence"]
    query_valid = batch["query_pad_masks"].bool()
    real_candidates = int(query_valid.sum().item())
    covered_candidates = int((local_has & query_valid).sum().item())
    highres_features = point_cache["highres_backbone_features"]
    checks = {
        "public_is_bitwise_original_mtu3d": all(
            item["public_exact_baseline"] for item in logit_metrics.values()
        ),
        "raw_branch_changes_logits": all(
            item["raw_max_abs_delta"] > 0 for item in logit_metrics.values()
        ),
        "zero_control_changes_raw_branch": all(
            item["zero_raw_vs_correct_raw_max_abs_delta"] > 0
            for item in logit_metrics.values()
        ),
        "shuffle_control_changes_raw_branch": all(
            item["shuffle_raw_vs_correct_raw_max_abs_delta"] > 0
            for item in logit_metrics.values()
        ),
        "highres_features_finite": bool(torch.isfinite(highres_features).all()),
        "highres_features_not_collapsed": float(highres_features.float().std()) > 1.0e-4,
        "at_least_one_candidate_has_local_evidence": covered_candidates > 0,
        "adapter_has_finite_gradients": bool(adapter_gradients)
        and all(bool(torch.isfinite(value).all()) for value in adapter_gradients),
        "pretrained_models_have_no_gradients": not pretrained_gradients,
        "single_insertion_after_layer_3": (
            system.point_memory_adapter.layer_index == 2
        ),
        "global_pool_not_used_for_fusion": output[
            "ptv3_global_pool_used_for_fusion"
        ]
        is False,
    }
    payload = {
        "schema": SCHEMA,
        "passed": all(checks.values()),
        "checks": checks,
        "checkpoint_report": checkpoint_report,
        "training_report": training_report,
        "architecture": output["ptv3_candidate_memory_audit"],
        "decision_identity": decision["episode_identity_sha256"],
        "decision_index": int(decision["decision_index"]),
        "goal_coordinates_in_artifact": False,
        "input_points": int(len(prepared["coord"])),
        "highres_feature_shape": list(highres_features.shape),
        "highres_feature_dtype": str(highres_features.dtype),
        "highres_feature_std": float(highres_features.float().std().item()),
        "candidate_count": real_candidates,
        "covered_candidate_count": covered_candidates,
        "candidate_coverage_rate": covered_candidates / max(real_candidates, 1),
        "local_shell_counts": output["ptv3_local_shell_counts"].cpu().tolist(),
        "logits": logit_metrics,
        "adapter_gradient_tensor_count": len(adapter_gradients),
        "pretrained_gradient_tensor_count": len(pretrained_gradients),
        "sonata_encode_seconds": encode_seconds,
        "cuda_peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "hashes": {
            "stage2_checkpoint": _sha256(args.stage2_checkpoint),
            "sonata_checkpoint": _sha256(args.sonata_checkpoint),
            "decision_cache": _sha256(args.decision_cache),
            "scene_package": _sha256(args.scene_package),
        },
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    if not payload["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
