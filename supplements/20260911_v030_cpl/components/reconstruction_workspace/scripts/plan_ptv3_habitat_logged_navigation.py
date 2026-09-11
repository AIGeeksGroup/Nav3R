#!/usr/bin/env python3
"""Create a frozen baseline/Nav3R policy plan for Habitat-Sim execution.

This planner uses held-out MTU3D candidate memories and a frozen Sonata/PTv3
scene reconstruction.  Habitat-Sim subsequently executes the selected world
coordinates with an oracle low-level geodesic controller.  It is therefore a
closed-loop high-level grounding test, not an RGB-online perception result.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


POLICY_NAMES = ("baseline", "seed42", "seed123", "seed777", "ensemble")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def episode_lookup(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        episodes = json.load(stream)["episodes"]
    mapping: dict[str, int] = {}
    for index, episode in enumerate(episodes):
        mapping[str(index)] = index
        mapping[str(episode.get("episode_id", index))] = index
    return episodes, mapping


def target_world_positions(
    sample: dict[str, Any],
    feature_memory: dict[int, dict[str, list[Any]]],
    observation_index: int,
) -> list[list[float]]:
    """Return logged target-object centers in Habitat xyz coordinates."""

    positions: list[list[float]] = []
    for object_id in sample["target_object_ids"]:
        record = feature_memory[int(object_id)]
        choice = int(observation_index) % len(record["object_box"])
        center_xzy = np.asarray(record["object_box"][choice], dtype=np.float64)[:3]
        positions.append(
            [float(center_xzy[0]), float(center_xzy[2]), float(center_xzy[1])]
        )
    if not positions:
        raise RuntimeError("Object-decision sample has no logged target position")
    return positions


def candidate_world_position(
    sample: dict[str, Any],
    feature_memory: dict[int, dict[str, list[Any]]],
    observation_index: int,
    candidate_index: int,
) -> tuple[list[float], str, int]:
    object_count = len(sample["object_ids"])
    if candidate_index < object_count:
        object_id = int(sample["object_ids"][candidate_index])
        record = feature_memory[object_id]
        choice = int(observation_index) % len(record["object_feat"])
        center_xzy = np.asarray(record["object_box"][choice], dtype=np.float64)[:3]
        return (
            [float(center_xzy[0]), float(center_xzy[2]), float(center_xzy[1])],
            "object",
            object_id,
        )
    frontier_index = candidate_index - object_count
    center_xzy = np.asarray(
        sample["frontiers_mtu3d_xzy"][frontier_index], dtype=np.float64
    )
    return (
        [float(center_xzy[0]), float(center_xzy[2]), float(center_xzy[1])],
        "frontier",
        int(frontier_index),
    )


def policy_record(
    *,
    name: str,
    ground_logits: torch.Tensor,
    decision_logits: torch.Tensor,
    sample: dict[str, Any],
    target_mask: torch.Tensor,
    feature_memory: dict[int, dict[str, list[Any]]],
    observation_index: int,
) -> dict[str, Any]:
    ground = ground_logits.detach().float().cpu()[0]
    decision = decision_logits.detach().float().cpu()[0]
    decision_prediction = int(decision.argmax().item())
    object_count = len(sample["object_ids"])
    if decision_prediction == 1:
        eligible = torch.arange(object_count)
    else:
        eligible = torch.arange(object_count, len(ground))
    if not len(eligible):
        candidate_index = int(ground.argmax().item())
    else:
        candidate_index = int(eligible[ground[eligible].argmax()].item())
    world_position, candidate_type, candidate_id = candidate_world_position(
        sample,
        feature_memory,
        observation_index,
        candidate_index,
    )
    ground_correct = bool(target_mask[candidate_index].item() > 0.5)
    decision_label = 1 if sample["is_object_decision"] else 0
    decision_correct = decision_prediction == decision_label
    return {
        "policy": name,
        "decision_prediction": decision_prediction,
        "decision_label": decision_label,
        "decision_correct": decision_correct,
        "candidate_index": candidate_index,
        "candidate_type": candidate_type,
        "candidate_id": candidate_id,
        "target_world_xyz": world_position,
        "ground_correct": ground_correct,
        "joint_correct": bool(ground_correct and decision_correct),
        "ground_margin": float(
            (ground.topk(min(2, len(ground))).values[0]
             - ground.topk(min(2, len(ground))).values[-1]).item()
        ),
        "decision_margin": float(abs(decision[1] - decision[0]).item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root", type=Path, default=Path("/opt/data/gaomingju/Nav3R0805")
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--episodes-per-scene", type=int, default=10)
    parser.add_argument("--exclude-plan", type=Path)
    parser.add_argument("--use-all-remaining", action="store_true")
    parser.add_argument(
        "--ensemble-rule",
        choices=("mean_logits", "highest_ground_margin_seed"),
        default="mean_logits",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_root.resolve()
    runtime = project / "runtime" / "ptv3"
    mtu3d_root = runtime / "MTU3D-src" / "MTU3D-main"
    checkpoint = project / "Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin"
    sonata_checkpoint = runtime / "checkpoints" / "sonata.pth"
    tokenizer_root = runtime / "tokenizers" / "clip-vit-large-patch14"
    alignment_manifest_path = runtime / "alignment_manifest_17train_5val_final.json"
    feature_root = runtime / "data/extracted/embodied_scan_stage2_feat/HM3D"
    vle_root = runtime / "data/extracted/embodied_scan_vle_data/ovon/val_seen"
    reconstruction_root = (
        runtime
        / "reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"
    )
    habitat_root = project / "runtime/habitat/data"
    objectnav_root = habitat_root / "datasets/objectnav_hm3d_v2/val/content"
    scene_root = habitat_root / "scene_datasets/hm3d/val"
    adapters = {
        "seed42": runtime
        / "optimized_v3_trials/global_semantic_v2_b64_noappend_confirmatory4_seed42/best_adapter.pt",
        "seed123": runtime
        / "optimized_v3_trials/global_semantic_v2_b64_noappend_confirmatory4_seed123/best_adapter.pt",
        "seed777": runtime
        / "optimized_v3_trials/global_semantic_v2_b64_noappend_confirmatory4_seed777/best_adapter.pt",
    }

    required = [
        mtu3d_root,
        checkpoint,
        sonata_checkpoint,
        tokenizer_root,
        alignment_manifest_path,
        feature_root,
        vle_root,
        reconstruction_root,
        objectnav_root,
        scene_root,
        *adapters.values(),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required closed-loop inputs are missing: {missing}")
    if not torch.cuda.is_available():
        raise RuntimeError("PTv3 navigation planning requires CUDA")
    if args.episodes_per_scene < 1 and not args.use_all_remaining:
        raise ValueError("episodes-per-scene must be positive")

    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    sys.path[:0] = [str(project), str(mtu3d_root), str(runtime / "sonata")]
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer

    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3DPTV3System,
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
    from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
        balanced_limit_decisions,
        build_real_batch,
        decision_identity,
        disjoint_balanced_decision_splits,
        load_adapter_state,
        load_feature_memory,
        load_ovon_decisions,
        uniformly_limit,
    )

    torch.manual_seed(20260810)
    torch.cuda.manual_seed_all(20260810)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    manifest = json.loads(alignment_manifest_path.read_text(encoding="utf-8"))
    validation_ids = list(manifest["validation_scene_ids"])
    excluded_plan_identities: set[tuple[str, str, int, int]] = set()
    excluded_plan_sha256 = None
    if args.exclude_plan is not None:
        excluded_plan = json.loads(args.exclude_plan.read_text(encoding="utf-8"))
        if excluded_plan.get("schema") != "nav3r-habitat-logged-candidate-plan/v1":
            raise RuntimeError("Unexpected excluded plan schema")
        excluded_plan_sha256 = sha256_file(args.exclude_plan)
        for excluded_scene in excluded_plan["scenes"]:
            for excluded_episode in excluded_scene["episodes"]:
                excluded_plan_identities.add(
                    (
                        str(excluded_episode["scene_id"]),
                        str(excluded_episode["annotation_episode_id"]),
                        int(excluded_episode["sub_episode_id"]),
                        int(excluded_episode["time_step"]),
                    )
                )

    cfg = OmegaConf.load(mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml")
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(navigation_model, checkpoint)
    navigation_model.eval().to(device)
    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(sonata_checkpoint),
        download_root=str(sonata_checkpoint.parent),
        hidden_size=768,
        num_tokens=256,
        spatial_residual_num_tokens=256,
        freeze_backbone=True,
        enable_flash=False,
        patch_size=128,
        initial_fusion_scale=0.35,
    ).to(device)
    system = MTU3DPTV3System(
        point_encoder,
        navigation_model,
        enable_spatial_residual=False,
        enable_global_semantic_residual=True,
        append_point_tokens=False,
        point_decision_residual_enabled=False,
        global_semantic_bottleneck_size=64,
        initial_residual_fusion_scale=0.35,
    ).to(device)
    configure_frozen_adapter_training(system)
    system.eval()

    adapter_payloads: dict[str, dict[str, Any]] = {}
    for name, path in adapters.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != "nav3r-ptv3-mtu3d-real-ovon-adapter/v3":
            raise RuntimeError(f"Unexpected adapter schema: {path}")
        if not payload.get("global_semantic_ground_only"):
            raise RuntimeError(f"Adapter is not ground-only: {path}")
        if payload.get("global_semantic_bottleneck_size") != 64:
            raise RuntimeError(f"Adapter bottleneck is not 64: {path}")
        if payload.get("point_memory_append_enabled"):
            raise RuntimeError(f"Adapter unexpectedly enables point append: {path}")
        adapter_payloads[name] = payload

    scene_plans: list[dict[str, Any]] = []
    policy_counts = {name: {"ground": 0, "joint": 0} for name in POLICY_NAMES}
    for scene_index, scene_id in enumerate(validation_ids):
        feature_files = sorted(feature_root.glob(f"*-{scene_id}_*.pth"))
        if not feature_files:
            raise FileNotFoundError(f"No feature files for {scene_id}")
        official_id = feature_files[0].name.split("_")[0]
        memory = load_feature_memory(feature_files)
        annotation_path = vle_root / f"{official_id}.json"
        all_samples = load_ovon_decisions(
            annotation_path, visible_feature_ids=set(memory), limit=0
        )
        reserved: set[tuple[str, int, int]] = set()
        for offset in (0, 64, 128, 192):
            if offset == 0:
                selected = balanced_limit_decisions(all_samples, 64)
            else:
                selected = disjoint_balanced_decision_splits(
                    all_samples, (offset, 64)
                )[1]
            reserved.update(decision_identity(sample) for sample in selected)
        reserved_episode_ids = {identity[0] for identity in reserved}

        objectnav_path = objectnav_root / f"{scene_id}.json.gz"
        episodes, _ = episode_lookup(objectnav_path)
        fresh_objects = [
            (stable_index, sample)
            for stable_index, sample in enumerate(all_samples)
            if decision_identity(sample) not in reserved
            and (scene_id, *decision_identity(sample)) not in excluded_plan_identities
            and bool(sample["is_object_decision"])
        ]
        requested_count = (
            min(len(fresh_objects), len(episodes))
            if args.use_all_remaining
            else args.episodes_per_scene
        )
        if requested_count == 0:
            scene_plans.append(
                {
                    "scene_id": scene_id,
                    "official_scene_id": official_id,
                    "fresh_episode_count": 0,
                    "fresh_decision_count": 0,
                    "reserved_decision_count": len(reserved),
                    "reserved_episode_count": len(reserved_episode_ids),
                    "excluded_plan_decision_count": sum(
                        identity[0] == scene_id
                        for identity in excluded_plan_identities
                    ),
                    "eligible_fresh_object_decision_count": len(fresh_objects),
                    "episodes": [],
                }
            )
            continue
        chosen_samples = uniformly_limit(fresh_objects, requested_count)
        chosen_starts = uniformly_limit(
            list(enumerate(episodes)), requested_count
        )
        if len(chosen_samples) != requested_count:
            raise RuntimeError(
                f"{scene_id} has {len(chosen_samples)} eligible fresh object decisions, "
                f"expected {requested_count}"
            )
        if len(chosen_starts) != requested_count:
            raise RuntimeError(
                f"{scene_id} has {len(chosen_starts)} valid Habitat starts, "
                f"expected {requested_count}"
            )
        chosen = [
            (episode_index, stable_index, sample, episode)
            for (stable_index, sample), (episode_index, episode) in zip(
                chosen_samples, chosen_starts, strict=True
            )
        ]

        root = reconstruction_root / scene_id
        alignment = json.loads((root / "sim3_alignment.json").read_text())
        reference = json.loads((root / "fixed_reference.json").read_text())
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
        point_input = numpy_ptv3_to_torch(prepared, device=device)
        with torch.inference_mode():
            point_cache = {
                key: value.detach().clone() if torch.is_tensor(value) else value
                for key, value in system.point_encoder.encode_frozen_backbone(
                    point_input
                ).items()
            }
        del point_input

        episodes_out = []
        for local_index, (episode_index, stable_index, sample, episode) in enumerate(chosen):
            observation_index = int(stable_index)
            batch = build_real_batch(
                sample,
                feature_memory=memory,
                tokenizer=tokenizer,
                reference_pose_c2w_opengl=torch.as_tensor(
                    reference["reference_camera_c2w_opengl"],
                    dtype=torch.float32,
                    device=device,
                ),
                device=device,
                observation_index=observation_index,
                transform_locations=transform_mtu3d_hm3d_locations_to_agent_frame,
            )
            with torch.inference_mode():
                baseline_output = system.navigation_model(dict(batch))
            records: dict[str, dict[str, Any]] = {
                "baseline": policy_record(
                    name="baseline",
                    ground_logits=baseline_output["ground_logits"],
                    decision_logits=baseline_output["decision_logits"],
                    sample=sample,
                    target_mask=batch["tgt_object_id"][0].cpu(),
                    feature_memory=memory,
                    observation_index=observation_index,
                )
            }
            fused_ground = []
            fused_decision = []
            for name in ("seed42", "seed123", "seed777"):
                payload = adapter_payloads[name]
                load_adapter_state(system, payload["state_dict"])
                calibration = payload.get("logit_calibration", {})
                system.configure_logit_calibration(
                    enabled=bool(calibration.get("enabled", False)),
                    ground_temperature=float(calibration.get("ground_temperature", 1.0)),
                    ground_bias=float(calibration.get("ground_bias", 0.0)),
                    decision_temperature=float(calibration.get("decision_temperature", 1.0)),
                )
                with torch.inference_mode():
                    output = system.forward_from_point_cache(
                        dict(batch), point_cache, baseline_output=baseline_output
                    )
                if not torch.equal(
                    output["decision_logits"].argmax(dim=-1),
                    baseline_output["decision_logits"].argmax(dim=-1),
                ):
                    raise RuntimeError(f"Ground-only decision changed for {name}")
                records[name] = policy_record(
                    name=name,
                    ground_logits=output["ground_logits"],
                    decision_logits=output["decision_logits"],
                    sample=sample,
                    target_mask=batch["tgt_object_id"][0].cpu(),
                    feature_memory=memory,
                    observation_index=observation_index,
                )
                fused_ground.append(output["ground_logits"].detach())
                fused_decision.append(output["decision_logits"].detach())
            if args.ensemble_rule == "mean_logits":
                records["ensemble"] = policy_record(
                    name="ensemble",
                    ground_logits=torch.stack(fused_ground).mean(dim=0),
                    decision_logits=torch.stack(fused_decision).mean(dim=0),
                    sample=sample,
                    target_mask=batch["tgt_object_id"][0].cpu(),
                    feature_memory=memory,
                    observation_index=observation_index,
                )
                records["ensemble"]["ensemble_rule"] = "mean_logits"
                records["ensemble"]["selected_member"] = None
            else:
                selected_member = max(
                    ("seed42", "seed123", "seed777"),
                    key=lambda name: (records[name]["ground_margin"], name),
                )
                records["ensemble"] = dict(records[selected_member])
                records["ensemble"]["policy"] = "ensemble"
                records["ensemble"][
                    "ensemble_rule"
                ] = "highest_ground_margin_seed"
                records["ensemble"]["selected_member"] = selected_member
            for name, record in records.items():
                policy_counts[name]["ground"] += int(record["ground_correct"])
                policy_counts[name]["joint"] += int(record["joint_correct"])
            episodes_out.append(
                {
                    "scene_id": scene_id,
                    "official_scene_id": official_id,
                    "scene_path": str(
                        (scene_root / official_id / f"{scene_id}.basis.glb").resolve()
                    ),
                    "navmesh_path": str(
                        (scene_root / official_id / f"{scene_id}.basis.navmesh").resolve()
                    ),
                    "objectnav_content_path": str(objectnav_path.resolve()),
                    "episode_index": int(episode_index),
                    "episode_id": str(episode.get("episode_id", episode_index)),
                    "annotation_episode_id": str(sample["episode_id"]),
                    "sub_episode_id": int(sample["sub_episode_id"]),
                    "time_step": int(sample["time_step"]),
                    "object_category": str(sample["sentence"]),
                    "start_episode_object_category": str(
                        episode.get("object_category", "")
                    ),
                    "evaluation_goal_source": "logged_target_object",
                    "official_objectnav_goal_used": False,
                    "evaluation_goal_positions_xyz": target_world_positions(
                        sample, memory, observation_index
                    ),
                    "sentence": str(sample["sentence"]),
                    "start_position": [float(x) for x in episode["start_position"]],
                    "start_rotation": [float(x) for x in episode["start_rotation"]],
                    "stable_observation_index": observation_index,
                    "candidate_count": int(batch["query_locs"].shape[1]),
                    "object_candidate_count": len(sample["object_ids"]),
                    "policy": records,
                }
            )
        scene_plans.append(
            {
                "scene_id": scene_id,
                "official_scene_id": official_id,
                "fresh_episode_count": len(episodes_out),
                "fresh_decision_count": len(episodes_out),
                "reserved_decision_count": len(reserved),
                "reserved_episode_count": len(reserved_episode_ids),
                "excluded_plan_decision_count": sum(
                    identity[0] == scene_id for identity in excluded_plan_identities
                ),
                "eligible_fresh_object_decision_count": len(fresh_objects),
                "episodes": episodes_out,
            }
        )
        del memory, point_cache
        torch.cuda.empty_cache()

    sample_count = sum(len(scene["episodes"]) for scene in scene_plans)
    if sample_count == 0:
        raise RuntimeError("No exact-unseen decisions remain for confirmation")
    planned_identities = {
        (
            str(episode["scene_id"]),
            str(episode["annotation_episode_id"]),
            int(episode["sub_episode_id"]),
            int(episode["time_step"]),
        )
        for scene in scene_plans
        for episode in scene["episodes"]
    }
    if len(planned_identities) != sample_count:
        raise RuntimeError("Confirmatory plan contains duplicate decision identities")
    overlap = planned_identities & excluded_plan_identities
    if overlap:
        raise RuntimeError(f"Confirmatory plan overlaps excluded plan: {sorted(overlap)}")
    metric_preview = {
        name: {
            "sample_count": sample_count,
            "ground_accuracy": policy_counts[name]["ground"] / sample_count,
            "joint_accuracy": policy_counts[name]["joint"] / sample_count,
        }
        for name in POLICY_NAMES
    }
    payload = {
        "schema": "nav3r-habitat-logged-candidate-plan/v1",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "heldout_recorded_candidate_logged_goal_high_level_plan",
        "online_rgb_perception": False,
        "oracle_low_level_controller": True,
        "formal_closed_loop_claim": (
            "Habitat-Sim executes frozen model-selected candidate coordinates; "
            "this does not validate FastSAM/MTU3D online candidate generation."
        ),
        "freshness": {
            "excluded_offline_validation_offsets": [0, 64, 128, 192],
            "excluded_decisions_per_offset": 64,
            "selection_rule": (
                "uniform over exact-unseen object decisions after excluding every "
                "decision identity used by prior offline validation panels and the "
                "optional earlier Habitat plan; pair "
                "them with uniformly selected official ObjectNav-v2 starts from the "
                "same scene without consulting predictions"
            ),
            "excluded_habitat_plan": str(args.exclude_plan.resolve())
            if args.exclude_plan is not None
            else None,
            "excluded_habitat_plan_sha256": excluded_plan_sha256,
            "excluded_habitat_decision_count": len(excluded_plan_identities),
            "all_remaining_eligible_used": bool(args.use_all_remaining),
            "exact_decision_identity_disjoint": True,
            "exact_decision_identity_disjoint_from_excluded_plan": not overlap,
            "fresh_decision_identity_count": len(planned_identities),
            "episode_context_overlap_possible": True,
            "fresh_decisions_unique_within_plan": True,
            "limitation": (
                "MTU3D logged episode ids and ObjectNav-v2 episode ids are different "
                "annotation systems. Official ObjectNav episodes provide valid start "
                "states only; success goals are exact-unseen logged target objects. "
                "This is not an official ObjectNav-v2 benchmark result."
            ),
        },
        "sample_count": sample_count,
        "episodes_per_scene": args.episodes_per_scene,
        "ensemble_rule": args.ensemble_rule,
        "policies": list(POLICY_NAMES),
        "acceptance_predeclared": {
            "primary_policy": "ensemble",
            "minimum_sr_gain": 0.01,
            "minimum_spl_gain": 0.0,
            "individual_seed_positive_sr_or_spl": 2,
            "videos_required": True,
            "paired_episode_identity_required": True,
            "official_objectnav_goal_required": False,
        },
        "implementation": {
            "planner_sha256": sha256_file(Path(__file__).resolve()),
            "bridge_sha256": sha256_file(
                project / "nav3r/integration/mtu3d_ptv3_bridge.py"
            ),
            "token_encoder_sha256": sha256_file(
                project / "nav3r/integration/ptv3_token_encoder.py"
            ),
            "mtu3d_query_sha256": sha256_file(
                mtu3d_root / "model/query3d_vle.py"
            ),
            "checkpoint_report": checkpoint_report,
        },
        "weights": {
            "mtu3d": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
            "sonata": {
                "path": str(sonata_checkpoint),
                "sha256": sha256_file(sonata_checkpoint),
            },
            "adapters": {
                name: {"path": str(path), "sha256": sha256_file(path)}
                for name, path in adapters.items()
            },
        },
        "metric_preview_not_sr_spl": metric_preview,
        "scenes": scene_plans,
    }
    write_json_atomic(args.output.resolve(), payload)
    print(json.dumps({"status": "complete", "sample_count": sample_count}))


if __name__ == "__main__":
    main()
