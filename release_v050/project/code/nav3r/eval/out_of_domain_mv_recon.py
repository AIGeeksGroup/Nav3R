from __future__ import annotations

import argparse
import hashlib
import json
import os
import os.path as osp
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
import open3d as o3d
import torch
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.mv_recon.criterion import L21, Regr3D_t_ScaleShiftInv
from eval.mv_recon.data import NRGBD, SevenScenes
from eval.mv_recon.utils import accuracy, completion
from stream3r.models.components.utils.geometry import unproject_depth_map_to_point_map
from stream3r.models.components.utils.pose_enc import pose_encoding_to_extri_intri
from stream3r.models.stream3r import STream3R
from stream3r.utils.utils import ImgDust3r2Stream3r
from stream3r.dust3r.utils.geometry import geotrf

from nav3r.consistency import depth_scale_metrics, points_to_first_camera_frame
from nav3r.eval.common import (
    build_nav3r_depth_hints,
    load_stream3r_weights,
    select_reconstruction_cameras,
)
from nav3r.bridge.pose_uncertainty import uncertainty_aware_hint_gate
from nav3r.bridge.empirical_pose import load_pose_residual_bank

if TYPE_CHECKING:
    from nav3r.bridge.mvsplat_bridge import MVSplatPriorBridge


torch.backends.cuda.matmul.allow_tf32 = True

# avoid high cpu usage
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
torch.set_num_threads(1)


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Nav3R out-of-domain multi-view reconstruction eval", add_help=False)
    parser.add_argument("--weights", type=str, required=True, help="checkpoint file")
    parser.add_argument("--device", type=str, default="cuda:0", help="device")
    parser.add_argument("--output_dir", type=str, required=True, help="output directory")
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--revisit", type=int, default=1, help="revisit times")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--mode", type=str, default="causal", choices=["causal", "window", "full"])
    parser.add_argument("--in_chans", type=int, default=5)
    parser.add_argument(
        "--local_hint_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--local_hint_hidden_dim", type=int, default=64)
    parser.add_argument(
        "--external_manifest",
        type=str,
        default="configs/data_splits/nav3r_external_blind_v1.json",
    )
    parser.add_argument(
        "--geometry_camera_policy",
        choices=["input_both"],
        default="input_both",
    )
    parser.add_argument("--icp_threshold", type=float, default=0.1)
    parser.add_argument(
        "--no_save_artifacts",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument(
        "--prior_source",
        type=str,
        default="mvsplat",
        choices=["none", "gt", "mvsplat"],
    )
    parser.add_argument(
        "--anchor_indices",
        type=int,
        nargs=2,
        default=[0, -1],
        metavar=("I0", "I1"),
    )
    parser.add_argument("--anchor_overlap_min", type=float, default=0.18)
    parser.add_argument("--anchor_overlap_points", type=int, default=4096)
    parser.add_argument("--anchor_eval_candidates", type=int, default=16)
    parser.add_argument("--max_points", type=int, default=120000)
    parser.add_argument("--min_point_weight", type=float, default=0.2)
    parser.add_argument("--point_outlier_quantile", type=float, default=0.99)
    parser.add_argument(
        "--hint_confidence_mode",
        choices=["binary", "continuous", "mask_confidence"],
        default="binary",
    )
    parser.add_argument("--mvsplat_ckpt", type=str, default="mvsplat/checkpoints/re10k.ckpt")
    parser.add_argument(
        "--mvsplat_encoder_cfg",
        type=str,
        default="mvsplat/config/model/encoder/costvolume_re10k.yaml",
    )
    parser.add_argument(
        "--mvsplat_resolution",
        type=int,
        nargs=2,
        default=[256, 256],
        metavar=("W", "H"),
    )
    parser.add_argument(
        "--mvsplat_near",
        type=float,
        default=0.5,
        help="Near depth bound passed to MVSplat; 0.5 is calibrated for indoor scenes.",
    )
    parser.add_argument("--mvsplat_far", type=float, default=20.0)
    parser.add_argument(
        "--mvsplat_adaptive_depth",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--mvsplat_reference_baseline", type=float, default=1.0)
    parser.add_argument("--mvsplat_depth_scale_min", type=float, default=0.5)
    parser.add_argument("--mvsplat_depth_scale_max", type=float, default=2.0)
    parser.add_argument("--mvsplat_depth_adaptation_lower_ratio", type=float, default=0.0)
    parser.add_argument(
        "--mvsplat_depth_adaptation_upper_ratio", type=float, default=float("inf")
    )
    parser.add_argument("--pose_noise_translation_std", type=float, default=0.0)
    parser.add_argument("--pose_noise_rotation_deg_std", type=float, default=0.0)
    parser.add_argument("--pose_noise_probability", type=float, default=1.0)
    parser.add_argument("--pose_noise_seed", type=int, default=20260721)
    parser.add_argument("--pose_residual_bank", type=str, default=None)
    parser.add_argument("--pose_residual_scale", type=float, default=1.0)
    parser.add_argument(
        "--pose_residual_sampling",
        choices=("iid", "trajectory"),
        default="iid",
    )
    parser.add_argument(
        "--uncertainty_aware_hint_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--pose_gate_translation_reference", type=float, default=0.02)
    parser.add_argument("--pose_gate_rotation_reference_deg", type=float, default=1.0)
    parser.add_argument("--pose_gate_attenuation_strength", type=float, default=0.25)
    parser.add_argument("--pose_gate_min_scale", type=float, default=0.2)

    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["7scenes", "NRGBD"],
        choices=["7scenes", "NRGBD"],
    )
    parser.add_argument("--root_7scenes", type=str, default="./data/7scenes")
    parser.add_argument("--root_nrgbd", type=str, default="./data/neural_rgbd")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_external_manifest(path: str) -> Dict[str, object]:
    manifest_path = Path(path)
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared_total = int(value.get("total_sequence_count", -1))
    actual_total = sum(
        len(dataset["sequences"])
        for dataset in value.get("datasets", {}).values()
    )
    if (
        value.get("status") != "frozen_before_first_nav3r_evaluation"
        or declared_total != actual_total
        or declared_total <= 0
        or value.get("hm3d_overlap") != 0
        or value.get("navigation_allowed") is not False
    ):
        raise ValueError("External blind manifest is incomplete or changed")
    return value


def _build_datasets(
    args: argparse.Namespace,
    resolution,
    manifest: Dict[str, object],
) -> Dict[str, object]:
    datasets_all: Dict[str, object] = {}
    if "7scenes" in args.datasets:
        datasets_all["7scenes"] = SevenScenes(
            split="test",
            ROOT=args.root_7scenes,
            resolution=resolution,
            num_seq=1,
            full_video=True,
            kf_every=200,
        )
        datasets_all["7scenes"].scene_list = list(
            manifest["datasets"]["7scenes"]["sequences"]
        )
    if "NRGBD" in args.datasets:
        datasets_all["NRGBD"] = NRGBD(
            split="test",
            ROOT=args.root_nrgbd,
            resolution=resolution,
            num_seq=1,
            full_video=True,
            kf_every=500,
        )
        datasets_all["NRGBD"].scene_list = list(
            manifest["datasets"]["NRGBD"]["sequences"]
        )
    return datasets_all


def _validate_external_inventory(
    manifest: Dict[str, object], datasets: Dict[str, object]
) -> None:
    for name, dataset in datasets.items():
        record = manifest["datasets"][name]
        expected = record["sequences"]
        if list(dataset.scene_list) != list(expected):
            raise ValueError(f"{name} sequence order differs from manifest")
        if len(dataset) != int(record["sequence_count"]):
            raise ValueError(f"{name} sequence count differs from manifest")
        root = Path(record["root"])
        for sequence, sequence_record in expected.items():
            if name == "7scenes":
                sequence_root = root / sequence
                frame_count = len(
                    list(sequence_root.glob("frame-*.color.png"))
                )
                selected = list(range(0, frame_count, 200))
            else:
                sequence_root = root / sequence / "images"
                frame_count = len(
                    [path for path in sequence_root.iterdir() if path.is_file()]
                )
                step = max(1, min(500, frame_count // 2))
                selected = list(range(0, frame_count, step))
            if frame_count != int(sequence_record["frame_count"]):
                raise ValueError(
                    f"{name}/{sequence} frame count differs from manifest"
                )
            if selected != list(sequence_record["selected_indices"]):
                raise ValueError(
                    f"{name}/{sequence} selected views differ from manifest"
                )


def _move_batch_to_device(batch: List[Dict[str, object]], device: torch.device) -> None:
    ignore_keys = {"depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng"}
    for view in batch:
        for name, value in list(view.items()):
            if name in ignore_keys:
                continue
            if isinstance(value, (tuple, list)):
                moved = []
                for x in value:
                    moved.append(x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x)
                view[name] = moved
            elif isinstance(value, torch.Tensor):
                view[name] = value.to(device, non_blocking=True)


def main(args: argparse.Namespace) -> None:
    program_started = time.perf_counter()
    if args.prior_source == "mvsplat" and tuple(args.mvsplat_resolution) != (256, 256):
        print(
            "[nav3r][out_of_domain] warning: non-default --mvsplat_resolution "
            f"{tuple(args.mvsplat_resolution)}. Released MVSplat checkpoints are calibrated at (256, 256)."
        )

    if args.size == 518:
        resolution = (518, 392)
    elif args.size == 512:
        resolution = (512, 384)
    elif args.size == 224:
        resolution = 224
    else:
        raise NotImplementedError

    manifest = _load_external_manifest(args.external_manifest)
    datasets_all = _build_datasets(args, resolution, manifest)
    _validate_external_inventory(manifest, datasets_all)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pose_noise_generator = torch.Generator(device=device)
    pose_noise_generator.manual_seed(args.pose_noise_seed)
    pose_residual_bank = (
        load_pose_residual_bank(
            args.pose_residual_bank,
            sampling_mode=args.pose_residual_sampling,
        )
        if args.pose_residual_bank
        else None
    )
    model = STream3R(
        in_chans=args.in_chans,
        local_hint_fusion=args.local_hint_fusion,
        local_hint_hidden_dim=args.local_hint_hidden_dim,
    ).to(device)
    used_prefix, load_msg = load_stream3r_weights(model, args.weights, strict=True)
    hint_gate = getattr(model.aggregator, "hint_gate", None)
    if args.uncertainty_aware_hint_gate:
        if hint_gate is None:
            raise ValueError("--uncertainty_aware_hint_gate requires hint channels")
        attenuated_gate, attenuation = uncertainty_aware_hint_gate(
            float(hint_gate.detach().cpu()),
            translation_std=args.pose_noise_translation_std,
            rotation_std_deg=args.pose_noise_rotation_deg_std,
            translation_reference=args.pose_gate_translation_reference,
            rotation_reference_deg=args.pose_gate_rotation_reference_deg,
            attenuation_strength=args.pose_gate_attenuation_strength,
            min_scale=args.pose_gate_min_scale,
        )
        with torch.no_grad():
            hint_gate.fill_(attenuated_gate)
        print(
            f"[nav3r][out_of_domain] pose-uncertainty gate attenuation={attenuation:.6f}, "
            f"active_gate={attenuated_gate:.6f}"
        )
    model.eval()
    print(
        f"[nav3r][out_of_domain] loaded {args.weights} with in_chans={args.in_chans}, "
        f"prefix='{used_prefix}', missing={len(load_msg.missing_keys)}, "
        f"unexpected={len(load_msg.unexpected_keys)}"
    )

    bridge: Optional["MVSplatPriorBridge"] = None
    if args.prior_source == "mvsplat" and args.in_chans > 3:
        from nav3r.bridge.mvsplat_bridge import MVSplatPriorBridge

        bridge = MVSplatPriorBridge(
            checkpoint_path=args.mvsplat_ckpt,
            encoder_cfg_path=args.mvsplat_encoder_cfg,
            device=device,
        )

    criterion = Regr3D_t_ScaleShiftInv(L21, norm_mode=False, gt_scale=True)
    run_config = {
        **vars(args),
        "external_manifest_sha256": _sha256(Path(args.external_manifest)),
        "weights_sha256": _sha256(Path(args.weights)),
        "resolution": list(resolution),
        "program_started_unix": time.time(),
    }
    Path(args.output_dir, "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with torch.no_grad():
        for name_data, dataset in datasets_all.items():
            save_path = osp.join(args.output_dir, name_data)
            os.makedirs(save_path, exist_ok=True)

            per_scene_metrics: List[Dict[str, float]] = []
            lines: List[str] = []

            idxs = list(range(len(dataset)))
            for data_idx in tqdm(idxs, desc=f"{name_data}"):
                scene_started = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                batch = default_collate([dataset[data_idx]])
                _move_batch_to_device(batch, device)

                revisit = args.revisit
                update = not args.freeze
                if revisit > 1:
                    new_views = []
                    for r in range(revisit):
                        for i in range(len(batch)):
                            new_view = deepcopy(batch[i])
                            new_view["idx"] = [(r * len(batch) + i) for _ in range(len(batch[i]["idx"]))]
                            new_view["instance"] = [str(r * len(batch) + i) for _ in range(len(batch[i]["instance"]))]
                            if r > 0 and not update:
                                new_view["update"] = torch.zeros_like(batch[i]["update"]).bool()
                            new_views.append(new_view)
                    batch = new_views

                with torch.autocast(device_type=device.type, enabled=False):
                    images = torch.cat([item["img"] for item in batch], dim=0)
                    images = ImgDust3r2Stream3r(images).to(device)

                    depth_hints, _ = build_nav3r_depth_hints(
                        views=batch,
                        prior_source=args.prior_source,
                        in_chans=args.in_chans,
                        anchor_indices=args.anchor_indices,
                        anchor_overlap_min=args.anchor_overlap_min,
                        anchor_overlap_points=args.anchor_overlap_points,
                        anchor_eval_candidates=args.anchor_eval_candidates,
                        max_points=args.max_points,
                        min_point_weight=args.min_point_weight,
                        point_outlier_quantile=args.point_outlier_quantile,
                        mvsplat_resolution_hw=(args.mvsplat_resolution[1], args.mvsplat_resolution[0]),
                        mvsplat_near=args.mvsplat_near,
                        mvsplat_far=args.mvsplat_far,
                        bridge=bridge,
                        hint_confidence_mode=args.hint_confidence_mode,
                        mvsplat_adaptive_depth=args.mvsplat_adaptive_depth,
                        mvsplat_reference_baseline=args.mvsplat_reference_baseline,
                        mvsplat_depth_scale_min=args.mvsplat_depth_scale_min,
                        mvsplat_depth_scale_max=args.mvsplat_depth_scale_max,
                        mvsplat_depth_adaptation_lower_ratio=(
                            args.mvsplat_depth_adaptation_lower_ratio
                        ),
                        mvsplat_depth_adaptation_upper_ratio=(
                            args.mvsplat_depth_adaptation_upper_ratio
                        ),
                        pose_noise_translation_std=args.pose_noise_translation_std,
                        pose_noise_rotation_deg_std=args.pose_noise_rotation_deg_std,
                        pose_noise_probability=args.pose_noise_probability,
                        pose_noise_generator=pose_noise_generator,
                        pose_residual_bank=pose_residual_bank,
                        pose_residual_scale=args.pose_residual_scale,
                    )
                    if depth_hints is not None:
                        depth_hints = depth_hints.to(device=device, dtype=images.dtype)

                    predictions = model(images, depth_hints=depth_hints, mode=args.mode)

                predicted_extrinsic, predicted_intrinsic = (
                    pose_encoding_to_extri_intri(
                    predictions["pose_enc"], predictions["images"].shape[-2:]
                    )
                )
                gt_poses_c2w = torch.stack(
                    [view["camera_pose"] for view in batch], dim=1
                ).to(device=device)
                supplied_intrinsics = torch.stack(
                    [view["camera_intrinsics"] for view in batch], dim=1
                ).to(device=device)
                extrinsic, intrinsic, geometry_poses_c2w = (
                    select_reconstruction_cameras(
                        predicted_extrinsic,
                        predicted_intrinsic,
                        gt_poses_c2w,
                        supplied_intrinsics,
                        use_supplied_pose=True,
                        use_supplied_intrinsics=True,
                    )
                )
                world_points_from_depth = unproject_depth_map_to_point_map(
                    predictions["depth"].cpu().numpy().squeeze(0),
                    extrinsic.cpu().numpy().squeeze(0),
                    intrinsic.cpu().numpy().squeeze(0),
                )
                world_points_from_depth = torch.from_numpy(world_points_from_depth).unsqueeze(0).to(device=device)
                metric_pred_points = points_to_first_camera_frame(
                    world_points_from_depth, geometry_poses_c2w
                )
                gt_world_points = torch.stack(
                    [view["pts3d"] for view in batch], dim=1
                ).to(device=device)
                metric_gt_points = points_to_first_camera_frame(
                    gt_world_points, gt_poses_c2w
                )
                gt_depth = torch.stack(
                    [view["depthmap"] for view in batch], dim=1
                ).to(device=device)
                gt_valid = torch.stack(
                    [view["valid_mask"] for view in batch], dim=1
                ).to(device=device)
                depth_scale_stats = {
                    key: float(value)
                    for key, value in depth_scale_metrics(
                        predictions["depth"], gt_depth, gt_valid
                    ).items()
                }

                preds = world_points_from_depth
                confs = predictions["depth_conf"]
                all_preds = []
                for idx in range(preds.shape[1]):
                    all_preds.append({"pts3d": preds[0][idx:idx + 1].cpu(), "conf": confs[0][idx:idx + 1]})

                valid_length = len(all_preds) // revisit
                preds = all_preds[-valid_length:]
                batch = batch[-valid_length:]
                views = [
                    {k: v.to("cpu") if isinstance(v, torch.Tensor) else v for k, v in sample.items()}
                    for sample in batch
                ]

                gt_pts, pred_pts, _, _, _, monitoring = criterion.get_all_pts3d_t(views, preds)
                gt_shift_z = monitoring["gt_shift_z"]

                in_camera1 = None
                pts_all = []
                pts_gt_all = []
                metric_pts_all = []
                metric_pts_gt_all = []
                images_all = []
                masks_all = []

                for j, view in enumerate(batch):
                    if in_camera1 is None:
                        in_camera1 = view["camera_pose"][0].cpu()

                    image = view["img"].permute(0, 2, 3, 1).cpu().numpy()[0]
                    mask = view["valid_mask"].cpu().numpy()[0]
                    pts = pred_pts[j].cpu().numpy()[0]
                    pts_gt = gt_pts[j].detach().cpu().numpy()[0]
                    metric_pts = metric_pred_points[0, j].detach().cpu().numpy()
                    metric_pts_gt = metric_gt_points[0, j].detach().cpu().numpy()

                    h, w = image.shape[:2]
                    cx = w // 2
                    cy = h // 2
                    l, t = cx - 112, cy - 112
                    r, b = cx + 112, cy + 112
                    image = image[t:b, l:r]
                    mask = mask[t:b, l:r]
                    pts = pts[t:b, l:r]
                    pts_gt = pts_gt[t:b, l:r]
                    metric_pts = metric_pts[t:b, l:r]
                    metric_pts_gt = metric_pts_gt[t:b, l:r]

                    pts[..., -1] += gt_shift_z.cpu().numpy().item()
                    pts = geotrf(in_camera1, pts)
                    pts_gt[..., -1] += gt_shift_z.cpu().numpy().item()
                    pts_gt = geotrf(in_camera1, pts_gt)

                    images_all.append((image[None, ...] + 1.0) / 2.0)
                    pts_all.append(pts[None, ...])
                    pts_gt_all.append(pts_gt[None, ...])
                    metric_pts_all.append(metric_pts[None, ...])
                    metric_pts_gt_all.append(metric_pts_gt[None, ...])
                    masks_all.append(mask[None, ...])

                images_all = np.concatenate(images_all, axis=0)
                pts_all = np.concatenate(pts_all, axis=0)
                pts_gt_all = np.concatenate(pts_gt_all, axis=0)
                metric_pts_all = np.concatenate(metric_pts_all, axis=0)
                metric_pts_gt_all = np.concatenate(
                    metric_pts_gt_all, axis=0
                )
                masks_all = np.concatenate(masks_all, axis=0)

                scene_id = view["label"][0].rsplit("/", 1)[0]
                if not args.no_save_artifacts:
                    save_params = {
                        "images_all": images_all,
                        "pts_all": pts_all,
                        "pts_gt_all": pts_gt_all,
                        "metric_pts_all": metric_pts_all,
                        "metric_pts_gt_all": metric_pts_gt_all,
                        "masks_all": masks_all,
                    }
                    np.save(
                        os.path.join(
                            save_path,
                            f"{scene_id.replace('/', '_')}.npy",
                        ),
                        save_params,
                    )

                pts_all_masked = pts_all[masks_all > 0]
                pts_gt_all_masked = pts_gt_all[masks_all > 0]
                metric_pts_all_masked = metric_pts_all[masks_all > 0]
                metric_pts_gt_all_masked = metric_pts_gt_all[masks_all > 0]
                images_all_masked = images_all[masks_all > 0]

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts_all_masked.reshape(-1, 3))
                pcd.colors = o3d.utility.Vector3dVector(images_all_masked.reshape(-1, 3))

                pcd_gt = o3d.geometry.PointCloud()
                pcd_gt.points = o3d.utility.Vector3dVector(pts_gt_all_masked.reshape(-1, 3))
                pcd_gt.colors = o3d.utility.Vector3dVector(images_all_masked.reshape(-1, 3))
                metric_pcd = o3d.geometry.PointCloud()
                metric_pcd.points = o3d.utility.Vector3dVector(
                    metric_pts_all_masked.reshape(-1, 3)
                )
                metric_pcd_gt = o3d.geometry.PointCloud()
                metric_pcd_gt.points = o3d.utility.Vector3dVector(
                    metric_pts_gt_all_masked.reshape(-1, 3)
                )
                if not args.no_save_artifacts:
                    o3d.io.write_point_cloud(
                        os.path.join(
                            save_path,
                            f"{scene_id.replace('/', '_')}-mask.ply",
                        ),
                        pcd,
                    )
                    o3d.io.write_point_cloud(
                        os.path.join(
                            save_path,
                            f"{scene_id.replace('/', '_')}-gt.ply",
                        ),
                        pcd_gt,
                    )

                metric_pcd.estimate_normals()
                metric_pcd_gt.estimate_normals()
                metric_gt_normal = np.asarray(metric_pcd_gt.normals)
                metric_pred_normal = np.asarray(metric_pcd.normals)
                metric_acc, metric_acc_med, metric_nc1, metric_nc1_med = (
                    accuracy(
                        metric_pcd_gt.points,
                        metric_pcd.points,
                        metric_gt_normal,
                        metric_pred_normal,
                    )
                )
                metric_comp, metric_comp_med, metric_nc2, metric_nc2_med = (
                    completion(
                        metric_pcd_gt.points,
                        metric_pcd.points,
                        metric_gt_normal,
                        metric_pred_normal,
                    )
                )
                pcd.estimate_normals()
                pcd_gt.estimate_normals()
                raw_gt_normal = np.asarray(pcd_gt.normals)
                raw_pred_normal = np.asarray(pcd.normals)
                raw_acc, raw_acc_med, raw_nc1, raw_nc1_med = accuracy(
                    pcd_gt.points,
                    pcd.points,
                    raw_gt_normal,
                    raw_pred_normal,
                )
                raw_comp, raw_comp_med, raw_nc2, raw_nc2_med = completion(
                    pcd_gt.points,
                    pcd.points,
                    raw_gt_normal,
                    raw_pred_normal,
                )

                reg_p2p = o3d.pipelines.registration.registration_icp(
                    pcd,
                    pcd_gt,
                    args.icp_threshold,
                    np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                )

                pcd = pcd.transform(reg_p2p.transformation)
                pcd.estimate_normals()
                pcd_gt.estimate_normals()

                gt_normal = np.asarray(pcd_gt.normals)
                pred_normal = np.asarray(pcd.normals)

                acc, acc_med, nc1, nc1_med = accuracy(pcd_gt.points, pcd.points, gt_normal, pred_normal)
                comp, comp_med, nc2, nc2_med = completion(pcd_gt.points, pcd.points, gt_normal, pred_normal)

                line = (
                    f"Idx: {scene_id}, RawAcc: {raw_acc}, "
                    f"RawComp: {raw_comp}, MetricAcc: {metric_acc}, "
                    f"MetricComp: {metric_comp}, Acc: {acc}, Comp: {comp}, "
                    f"NC1: {nc1}, NC2: {nc2} - "
                    f"Acc_med: {acc_med}, Compc_med: {comp_med}, NC1_med: {nc1_med}, NC2_med: {nc2_med}"
                )
                print(line)
                lines.append(line)

                per_scene_metrics.append(
                    {
                        "scene_id": scene_id,
                        "num_views": int(len(batch)),
                        "runtime_seconds": float(
                            time.perf_counter() - scene_started
                        ),
                        "peak_gpu_memory_mb": (
                            float(
                                torch.cuda.max_memory_allocated(device)
                                / (1024**2)
                            )
                            if device.type == "cuda"
                            else 0.0
                        ),
                        **depth_scale_stats,
                        "raw_acc": float(raw_acc),
                        "raw_comp": float(raw_comp),
                        "raw_nc1": float(raw_nc1),
                        "raw_nc2": float(raw_nc2),
                        "raw_acc_med": float(raw_acc_med),
                        "raw_comp_med": float(raw_comp_med),
                        "raw_nc1_med": float(raw_nc1_med),
                        "raw_nc2_med": float(raw_nc2_med),
                        "raw_nc": float((raw_nc1 + raw_nc2) / 2.0),
                        "raw_nc_med": float(
                            (raw_nc1_med + raw_nc2_med) / 2.0
                        ),
                        "metric_acc": float(metric_acc),
                        "metric_comp": float(metric_comp),
                        "metric_nc1": float(metric_nc1),
                        "metric_nc2": float(metric_nc2),
                        "metric_acc_med": float(metric_acc_med),
                        "metric_comp_med": float(metric_comp_med),
                        "metric_nc1_med": float(metric_nc1_med),
                        "metric_nc2_med": float(metric_nc2_med),
                        "metric_nc": float(
                            (metric_nc1 + metric_nc2) / 2.0
                        ),
                        "metric_nc_med": float(
                            (metric_nc1_med + metric_nc2_med) / 2.0
                        ),
                        "acc": float(acc),
                        "comp": float(comp),
                        "nc1": float(nc1),
                        "nc2": float(nc2),
                        "acc_med": float(acc_med),
                        "comp_med": float(comp_med),
                        "nc1_med": float(nc1_med),
                        "nc2_med": float(nc2_med),
                        "nc": float((nc1 + nc2) / 2.0),
                        "nc_med": float((nc1_med + nc2_med) / 2.0),
                    }
                )

                torch.cuda.empty_cache()

            mean_metrics = {}
            population_std = {}
            minimum_metrics = {}
            maximum_metrics = {}
            if len(per_scene_metrics) > 0:
                for key, sample_value in per_scene_metrics[0].items():
                    if not isinstance(sample_value, (int, float)):
                        continue
                    values = np.asarray(
                        [float(metrics[key]) for metrics in per_scene_metrics],
                        dtype=np.float64,
                    )
                    mean_metrics[key] = float(np.mean(values))
                    population_std[key] = float(np.std(values))
                    minimum_metrics[key] = float(np.min(values))
                    maximum_metrics[key] = float(np.max(values))

            mean_line = "mean                : "
            for key, value in mean_metrics.items():
                mean_line += f"{key}: {value:.3f} | "
            print(mean_line)

            with open(osp.join(save_path, "logs_all.txt"), "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")
                f.write(mean_line + "\n")
            metrics_payload = {
                "dataset": name_data,
                "sequence_count": len(per_scene_metrics),
                "per_scene": per_scene_metrics,
                "mean": mean_metrics,
                "population_std": population_std,
                "min": minimum_metrics,
                "max": maximum_metrics,
                "run_config": str(
                    Path(args.output_dir, "run_config.json").resolve()
                ),
                "external_manifest": str(
                    Path(args.external_manifest).resolve()
                ),
                "external_manifest_sha256": _sha256(
                    Path(args.external_manifest)
                ),
                "weights": str(Path(args.weights).resolve()),
                "weights_sha256": _sha256(Path(args.weights)),
                "official_hm3d_test_set_used": False,
                "navigation_used": False,
            }
            Path(save_path, "metrics.json").write_text(
                json.dumps(
                    metrics_payload,
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    Path(args.output_dir, "completed.json").write_text(
        json.dumps(
            {
                "completed": True,
                "datasets": list(datasets_all),
                "sequence_count": sum(len(dataset) for dataset in datasets_all.values()),
                "runtime_seconds": time.perf_counter() - program_started,
                "official_hm3d_test_set_used": False,
                "navigation_used": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)
