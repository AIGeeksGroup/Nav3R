"""Real zplusm -> Sonata/PTv3 -> original MTU3D checkpoint smoke test.

This validates tensor flow and strict checkpoint compatibility only.  The new
PTv3 projector is intentionally untrained, so output changes are not navigation
quality claims and must not be reported as SR/SPL improvements.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


def _build_navigation_batch(device: torch.device, *, seed: int = 42):
    generator = torch.Generator(device=device).manual_seed(seed)
    num_objects = 5
    num_frontiers = 3
    num_queries = num_objects + num_frontiers

    object_xyz = torch.tensor(
        [
            [-1.2, 2.0, 0.4],
            [0.8, 2.5, 0.7],
            [1.5, 4.0, 0.5],
            [-2.0, 3.5, 0.6],
            [0.2, 5.5, 0.8],
        ],
        device=device,
    )
    frontier_xyz = torch.tensor(
        [[-2.5, 6.0, 0.0], [0.0, 7.0, 0.0], [2.8, 5.8, 0.0]],
        device=device,
    )
    object_boxes = torch.full((num_objects, 3), 0.5, device=device)
    frontier_boxes = torch.zeros((num_frontiers, 3), device=device)
    seg_center = torch.cat((object_xyz, object_boxes), dim=-1).unsqueeze(0)
    query_locs = torch.cat(
        (
            seg_center[0],
            torch.cat((frontier_xyz, frontier_boxes), dim=-1),
        ),
        dim=0,
    ).unsqueeze(0)

    mv = torch.randn((1, num_objects, 768), generator=generator, device=device)
    vocab = torch.randn((1, num_objects, 768), generator=generator, device=device)
    mv = torch.nn.functional.normalize(mv, dim=-1)
    vocab = torch.nn.functional.normalize(vocab, dim=-1)
    prompt_ids = torch.tensor([49406, 320, 1125, 49407], device=device)
    valid_queries = torch.ones((1, num_queries), dtype=torch.bool, device=device)
    real_objects = torch.cat(
        (
            torch.ones(num_objects, dtype=torch.bool, device=device),
            torch.zeros(num_frontiers, dtype=torch.bool, device=device),
        )
    ).unsqueeze(0)

    return {
        "prompt": [prompt_ids],
        "prompt_pad_masks": torch.ones((1, len(prompt_ids)), dtype=torch.bool, device=device),
        "prompt_type": torch.tensor([1], dtype=torch.long, device=device),
        "query_locs": query_locs,
        "query_pad_masks": valid_queries,
        "real_obj_pad_masks": real_objects,
        "seg_center": seg_center,
        "mv_seg_fts": mv,
        "mv_seg_pad_masks": torch.ones((1, num_objects), dtype=torch.bool, device=device),
        "vocab_seg_fts": vocab,
        "vocab_seg_pad_masks": torch.ones((1, num_objects), dtype=torch.bool, device=device),
        "tgt_object_id": torch.zeros((1, num_queries), device=device),
        "obj_labels": torch.full((1, num_queries), -100, dtype=torch.long, device=device),
        "decision_label": torch.zeros(1, dtype=torch.long, device=device),
    }


def _logit_summary(output):
    ground = output["ground_logits"].detach().float().cpu()
    decision = output["decision_logits"].detach().float().cpu()
    return {
        "ground_shape": list(ground.shape),
        "decision_shape": list(decision.shape),
        "selected_query": int(ground.argmax(dim=-1)[0]),
        "decision_probability": torch.softmax(decision, dim=-1)[0].tolist(),
        "finite": bool(torch.isfinite(ground).all() and torch.isfinite(decision).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/root/userdata/Nav3R")
    parser.add_argument(
        "--mtu3d-root",
        default="/root/userdata/Nav3R/runtime/ptv3/MTU3D-src/MTU3D-main",
    )
    parser.add_argument(
        "--checkpoint",
        default="/root/userdata/Nav3R/Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin",
    )
    parser.add_argument(
        "--scene-package",
        default=(
            "/root/userdata/Nav3R/runtime/ptv3/reconstructed_hm3d/"
            "scans_train/wcojb4TFT35/zplusm_scene_input.npz"
        ),
    )
    parser.add_argument("--scene-id", default="wcojb4TFT35")
    parser.add_argument(
        "--sonata-cache",
        default="/root/userdata/Nav3R/runtime/ptv3/checkpoints",
    )
    parser.add_argument(
        "--sonata-checkpoint",
        default="/root/userdata/Nav3R/runtime/ptv3/checkpoints/sonata.pth",
        help="Verified local Sonata checkpoint; avoids Hugging Face Xet at runtime.",
    )
    parser.add_argument(
        "--sonata-root",
        default="/root/userdata/Nav3R/runtime/ptv3/sonata",
    )
    parser.add_argument(
        "--output",
        default="/root/userdata/Nav3R/runtime/ptv3/mtu3d_ptv3_real_smoke.json",
    )
    args = parser.parse_args()

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    project_root = Path(args.project_root).resolve()
    mtu3d_root = Path(args.mtu3d_root).resolve()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(mtu3d_root))
    sys.path.insert(0, str(Path(args.sonata_root).resolve()))

    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3DPTV3System,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.ptv3_token_encoder import (
        PTV3TokenEncoder,
        numpy_ptv3_to_torch,
    )
    from nav3r.integration.sonata_bridge import prepare_sonata_from_navr1_package

    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test must run on the remote CUDA server")
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats()

    cfg = OmegaConf.load(mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml")
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model, args.checkpoint
    )
    navigation_model.eval().to(device)

    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=args.sonata_checkpoint,
        download_root=args.sonata_cache,
        hidden_size=768,
        num_tokens=64,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
    ).eval().to(device)
    system = MTU3DPTV3System(point_encoder, navigation_model).eval()

    with np.load(args.scene_package, allow_pickle=False) as package_file:
        package = {key: package_file[key] for key in package_file.files}
    sonata_numpy = prepare_sonata_from_navr1_package(package)
    ptv3_input = numpy_ptv3_to_torch(sonata_numpy, device=device)

    start = time.perf_counter()
    with torch.inference_mode():
        baseline = navigation_model(_build_navigation_batch(device))
    baseline_seconds = time.perf_counter() - start

    start = time.perf_counter()
    with torch.inference_mode():
        fused = system(_build_navigation_batch(device), ptv3_input)
    torch.cuda.synchronize(device)
    fused_seconds = time.perf_counter() - start

    ground_delta = (
        fused["ground_logits"].detach().float()
        - baseline["ground_logits"].detach().float()
    )
    decision_delta = (
        fused["decision_logits"].detach().float()
        - baseline["decision_logits"].detach().float()
    )
    report = {
        "status": "passed",
        "scope": "tensor_flow_and_checkpoint_compatibility_only",
        "quality_claim_allowed": False,
        "checkpoint": {
            **checkpoint_report,
            "sha256": "0bd24d081257ecba1b58df4203ecaa657763a6c2928e59fb3a0efe8aef3fc791",
            "verified_source": "bigai/MTU3D/stage2-pretrain-all/pytorch_model.bin",
        },
        "real_reconstruction_input": {
            "scene_package": str(Path(args.scene_package).resolve()),
            "scene_id": args.scene_id,
            "adapter_training_allowed": False,
            "trusted_voxels": int(len(sonata_numpy["coord"])),
            "coordinate_frame": sonata_numpy["metadata"]["coordinate_frame"],
        },
        "ptv3": {
            "token_shape": list(fused["ptv3_tokens"].shape),
            "valid_tokens": int(fused["ptv3_token_mask"].sum().item()),
            "token_location_shape": list(fused["ptv3_token_locs"].shape),
            "encoded_point_count": fused["ptv3_encoded_point_count"].tolist(),
            "hierarchy_levels_restored": fused["ptv3_hierarchy_levels_restored"],
            "backbone_feature_dim": fused["ptv3_backbone_feature_dim"],
            "fusion_scale": float(fused["ptv3_fusion_scale"].item()),
            "gate_mode": fused["ptv3_gate_mode"],
            "projector_is_trained": False,
        },
        "baseline": _logit_summary(baseline),
        "fused": _logit_summary(fused),
        "point_path_effect": {
            "ground_mean_abs_delta": float(ground_delta.abs().mean().item()),
            "ground_max_abs_delta": float(ground_delta.abs().max().item()),
            "decision_mean_abs_delta": float(decision_delta.abs().mean().item()),
            "nonzero": bool(
                ground_delta.abs().max().item() > 0
                and decision_delta.abs().max().item() > 0
            ),
        },
        "runtime": {
            "baseline_seconds": baseline_seconds,
            "fused_seconds": fused_seconds,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
        },
    }
    if not report["baseline"]["finite"] or not report["fused"]["finite"]:
        raise RuntimeError("Non-finite navigation logits detected")
    if not report["point_path_effect"]["nonzero"]:
        raise RuntimeError("PTv3 tokens did not affect both MTU3D output heads")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
