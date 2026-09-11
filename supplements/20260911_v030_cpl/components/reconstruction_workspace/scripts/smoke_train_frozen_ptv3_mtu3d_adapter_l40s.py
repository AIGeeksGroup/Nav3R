#!/usr/bin/env python3
"""Gradient smoke for the frozen Sonata/PTv3 -> MTU3D adapter.

This uses a real zplusm point package but a deterministic synthetic navigation
target.  It validates optimization mechanics only and must never be reported as
navigation quality or as a deliverable checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/root/userdata/Nav3R")
    parser.add_argument(
        "--mtu3d-root",
        default="/root/userdata/Nav3R/runtime/ptv3/MTU3D-src/MTU3D-main",
    )
    parser.add_argument(
        "--navigation-checkpoint",
        default=(
            "/root/userdata/Nav3R/Nav-R1/model_archive/extracted_7z/"
            "Nav-R1/pytorch_model.bin"
        ),
    )
    parser.add_argument(
        "--sonata-checkpoint",
        default="/root/userdata/Nav3R/runtime/ptv3/checkpoints/sonata.pth",
    )
    parser.add_argument(
        "--scene-package",
        default=(
            "/root/userdata/Nav3R/runtime/ptv3/reconstructed_hm3d/"
            "scans_train/wcojb4TFT35/zplusm_scene_input.npz"
        ),
    )
    parser.add_argument(
        "--alignment",
        default=(
            "/root/userdata/Nav3R/runtime/ptv3/reconstructed_hm3d/"
            "scans_train/wcojb4TFT35/sim3_alignment.json"
        ),
    )
    parser.add_argument(
        "--provenance",
        default=(
            "/root/userdata/Nav3R/runtime/ptv3/reconstructed_hm3d/"
            "scans_train/wcojb4TFT35/provenance.json"
        ),
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Optional fixed-reference manifest selected from synchronized cameras",
    )
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--adapter-lr", type=float, default=1.0e-3)
    parser.add_argument("--gate-lr", type=float, default=1.0e-2)
    parser.add_argument(
        "--output",
        default=(
            "/root/userdata/Nav3R/runtime/ptv3/"
            "frozen_adapter_gradient_smoke.json"
        ),
    )
    args = parser.parse_args()

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    project_root = Path(args.project_root).resolve()
    mtu3d_root = Path(args.mtu3d_root).resolve()
    sys.path[:0] = [
        str(project_root),
        str(mtu3d_root),
        str(project_root / "runtime/ptv3/sonata"),
    ]

    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3DPTV3System,
        adapter_optimizer_groups,
        configure_frozen_adapter_training,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.ptv3_token_encoder import (
        PTV3TokenEncoder,
        numpy_ptv3_to_torch,
    )
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.sonata_bridge import (
        prepare_sonata_from_sim3_aligned_navr1_package,
    )
    from scripts.smoke_mtu3d_ptv3_fusion_l40s import _build_navigation_batch

    if not torch.cuda.is_available():
        raise RuntimeError("This smoke must run on the L40S CUDA environment")
    if args.steps < 2:
        raise ValueError("At least two steps are required")
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    cfg = OmegaConf.load(mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml")
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model, args.navigation_checkpoint
    )
    navigation_model.eval().to(device)
    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=args.sonata_checkpoint,
        download_root=str(Path(args.sonata_checkpoint).parent),
        hidden_size=768,
        num_tokens=64,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
    ).to(device)
    system = MTU3DPTV3System(point_encoder, navigation_model)
    trainable_report = configure_frozen_adapter_training(system)
    system.navigation_model.eval()
    system.point_encoder.backbone.eval()
    system.point_encoder.projector.train()
    system.point_encoder.confidence_projector.train()
    system.point_encoder.agent_coord_projector.train()
    optimizer = torch.optim.AdamW(
        adapter_optimizer_groups(
            system, adapter_lr=args.adapter_lr, gate_lr=args.gate_lr
        ),
        weight_decay=0.0,
    )

    with np.load(args.scene_package, allow_pickle=False) as package_file:
        package = {key: package_file[key] for key in package_file.files}
    alignment = json.loads(Path(args.alignment).read_text(encoding="utf-8"))
    provenance = json.loads(Path(args.provenance).read_text(encoding="utf-8"))
    if args.reference is not None:
        reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        if not reference.get("meets_minimum_trusted_voxels", False):
            raise RuntimeError("Fixed-reference manifest did not pass its point-count gate")
        reference_pose = np.asarray(reference["reference_camera_c2w_opengl"])
        preprocess_config = PTV3PreprocessConfig(**reference["preprocess_config"])
        reference_source = str(Path(args.reference).resolve())
    else:
        reference_pose = np.asarray(provenance["source_current_pose_c2w_opengl"])
        preprocess_config = None
        reference_source = "legacy_provenance_current_pose"
    prepared = prepare_sonata_from_sim3_aligned_navr1_package(
        package,
        sim3_reconstruction_to_habitat=np.asarray(alignment["sim3_matrix"]),
        reference_camera_c2w_opengl=reference_pose,
        config=preprocess_config,
    )
    point_input = numpy_ptv3_to_torch(prepared, device=device)

    initial_navigation = {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.navigation_model.named_parameters()
    }
    initial_backbone = {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.point_encoder.backbone.named_parameters()
    }
    losses = []
    scales = []
    adapter_gradient_seen = False
    frozen_gradient_seen = False
    for _ in range(args.steps):
        batch = _build_navigation_batch(device)
        batch["tgt_object_id"].zero_()
        batch["tgt_object_id"][0, 2] = 1.0
        batch["decision_label"].fill_(1)
        optimizer.zero_grad(set_to_none=True)
        output = system(batch, point_input)
        loss = F.binary_cross_entropy_with_logits(
            output["ground_logits"], batch["tgt_object_id"]
        ) + F.cross_entropy(output["decision_logits"], batch["decision_label"])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite adapter loss")
        loss.backward()
        adapter_gradient_seen |= any(
            parameter.grad is not None and parameter.grad.abs().sum().item() > 0
            for parameter in system.point_encoder.projector.parameters()
        )
        frozen_gradient_seen |= any(
            parameter.grad is not None
            for parameter in list(system.navigation_model.parameters())
            + list(system.point_encoder.backbone.parameters())
        )
        torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for parameter in system.parameters()
                if parameter.requires_grad
            ],
            5.0,
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        scales.append(
            float(torch.sigmoid(system.point_encoder.fusion_gate_logit).detach().cpu())
        )

    navigation_unchanged = all(
        torch.equal(parameter.detach().cpu(), initial_navigation[name])
        for name, parameter in system.navigation_model.named_parameters()
    )
    backbone_unchanged = all(
        torch.equal(parameter.detach().cpu(), initial_backbone[name])
        for name, parameter in system.point_encoder.backbone.named_parameters()
    )
    result = {
        "schema": "nav3r-frozen-ptv3-mtu3d-gradient-smoke/v1",
        "status": "passed",
        "quality_claim_allowed": False,
        "uses_synthetic_navigation_target": True,
        "real_point_input": str(Path(args.scene_package).resolve()),
        "point_coordinate_frame": prepared["metadata"]["coordinate_frame"],
        "fixed_reference_source": reference_source,
        "trusted_voxels": int(len(prepared["coord"])),
        "steps": args.steps,
        "losses": losses,
        "loss_decreased": losses[-1] < losses[0],
        "fusion_scales": scales,
        "adapter_gradient_seen": adapter_gradient_seen,
        "frozen_gradient_seen": frozen_gradient_seen,
        "navigation_parameters_bitwise_unchanged": navigation_unchanged,
        "sonata_backbone_parameters_bitwise_unchanged": backbone_unchanged,
        "checkpoint": checkpoint_report,
        "parameter_policy": {
            key: value
            for key, value in trainable_report.items()
            if key != "frozen_names"
        },
        "gpu": torch.cuda.get_device_name(device),
    }
    if not all(
        (
            result["loss_decreased"],
            adapter_gradient_seen,
            not frozen_gradient_seen,
            navigation_unchanged,
            backbone_unchanged,
        )
    ):
        raise RuntimeError(f"Frozen-adapter gradient smoke failed: {result}")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
