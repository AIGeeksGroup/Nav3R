from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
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

from nav3r.eval.common import build_nav3r_depth_hints, load_stream3r_weights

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
    parser.add_argument("--point_outlier_quantile", type=float, default=0.995)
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
        "--datasets",
        type=str,
        nargs="+",
        default=["7scenes", "NRGBD"],
        choices=["7scenes", "NRGBD"],
    )
    parser.add_argument("--root_7scenes", type=str, default="./data/7scenes")
    parser.add_argument("--root_nrgbd", type=str, default="./data/neural_rgbd")
    return parser


def _build_datasets(args: argparse.Namespace, resolution) -> Dict[str, object]:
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
    if "NRGBD" in args.datasets:
        datasets_all["NRGBD"] = NRGBD(
            split="test",
            ROOT=args.root_nrgbd,
            resolution=resolution,
            num_seq=1,
            full_video=True,
            kf_every=500,
        )
    return datasets_all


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

    datasets_all = _build_datasets(args, resolution)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = STream3R(in_chans=args.in_chans).to(device)
    used_prefix, load_msg = load_stream3r_weights(model, args.weights, strict=True)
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

    with torch.no_grad():
        for name_data, dataset in datasets_all.items():
            save_path = osp.join(args.output_dir, name_data)
            os.makedirs(save_path, exist_ok=True)

            per_scene_metrics: List[Dict[str, float]] = []
            lines: List[str] = []

            idxs = list(range(len(dataset)))
            for data_idx in tqdm(idxs, desc=f"{name_data}"):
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
                        bridge=bridge,
                    )
                    if depth_hints is not None:
                        depth_hints = depth_hints.to(device=device, dtype=images.dtype)

                    predictions = model(images, depth_hints=depth_hints, mode=args.mode)

                extrinsic, intrinsic = pose_encoding_to_extri_intri(
                    predictions["pose_enc"], predictions["images"].shape[-2:]
                )
                world_points_from_depth = unproject_depth_map_to_point_map(
                    predictions["depth"].cpu().numpy().squeeze(0),
                    extrinsic.cpu().numpy().squeeze(0),
                    intrinsic.cpu().numpy().squeeze(0),
                )
                world_points_from_depth = torch.from_numpy(world_points_from_depth).unsqueeze(0).to(device=device)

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
                images_all = []
                masks_all = []

                for j, view in enumerate(batch):
                    if in_camera1 is None:
                        in_camera1 = view["camera_pose"][0].cpu()

                    image = view["img"].permute(0, 2, 3, 1).cpu().numpy()[0]
                    mask = view["valid_mask"].cpu().numpy()[0]
                    pts = pred_pts[j].cpu().numpy()[0]
                    pts_gt = gt_pts[j].detach().cpu().numpy()[0]

                    h, w = image.shape[:2]
                    cx = w // 2
                    cy = h // 2
                    l, t = cx - 112, cy - 112
                    r, b = cx + 112, cy + 112
                    image = image[t:b, l:r]
                    mask = mask[t:b, l:r]
                    pts = pts[t:b, l:r]
                    pts_gt = pts_gt[t:b, l:r]

                    pts[..., -1] += gt_shift_z.cpu().numpy().item()
                    pts = geotrf(in_camera1, pts)
                    pts_gt[..., -1] += gt_shift_z.cpu().numpy().item()
                    pts_gt = geotrf(in_camera1, pts_gt)

                    images_all.append((image[None, ...] + 1.0) / 2.0)
                    pts_all.append(pts[None, ...])
                    pts_gt_all.append(pts_gt[None, ...])
                    masks_all.append(mask[None, ...])

                images_all = np.concatenate(images_all, axis=0)
                pts_all = np.concatenate(pts_all, axis=0)
                pts_gt_all = np.concatenate(pts_gt_all, axis=0)
                masks_all = np.concatenate(masks_all, axis=0)

                scene_id = view["label"][0].rsplit("/", 1)[0]
                save_params = {
                    "images_all": images_all,
                    "pts_all": pts_all,
                    "pts_gt_all": pts_gt_all,
                    "masks_all": masks_all,
                }
                np.save(
                    os.path.join(save_path, f"{scene_id.replace('/', '_')}.npy"),
                    save_params,
                )

                threshold = 0.1
                pts_all_masked = pts_all[masks_all > 0]
                pts_gt_all_masked = pts_gt_all[masks_all > 0]
                images_all_masked = images_all[masks_all > 0]

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts_all_masked.reshape(-1, 3))
                pcd.colors = o3d.utility.Vector3dVector(images_all_masked.reshape(-1, 3))
                o3d.io.write_point_cloud(
                    os.path.join(save_path, f"{scene_id.replace('/', '_')}-mask.ply"),
                    pcd,
                )

                pcd_gt = o3d.geometry.PointCloud()
                pcd_gt.points = o3d.utility.Vector3dVector(pts_gt_all_masked.reshape(-1, 3))
                pcd_gt.colors = o3d.utility.Vector3dVector(images_all_masked.reshape(-1, 3))
                o3d.io.write_point_cloud(
                    os.path.join(save_path, f"{scene_id.replace('/', '_')}-gt.ply"),
                    pcd_gt,
                )

                reg_p2p = o3d.pipelines.registration.registration_icp(
                    pcd,
                    pcd_gt,
                    threshold,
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
                    f"Idx: {scene_id}, Acc: {acc}, Comp: {comp}, NC1: {nc1}, NC2: {nc2} - "
                    f"Acc_med: {acc_med}, Compc_med: {comp_med}, NC1_med: {nc1_med}, NC2_med: {nc2_med}"
                )
                print(line)
                lines.append(line)

                per_scene_metrics.append(
                    {
                        "acc": acc,
                        "comp": comp,
                        "nc1": nc1,
                        "nc2": nc2,
                        "acc_med": acc_med,
                        "comp_med": comp_med,
                        "nc1_med": nc1_med,
                        "nc2_med": nc2_med,
                        "nc": (nc1 + nc2) / 2.0,
                        "nc_med": (nc1_med + nc2_med) / 2.0,
                    }
                )

                torch.cuda.empty_cache()

            mean_metrics = {}
            if len(per_scene_metrics) > 0:
                for key in per_scene_metrics[0].keys():
                    mean_metrics[key] = float(np.mean([m[key] for m in per_scene_metrics]))

            mean_line = "mean                : "
            for key, value in mean_metrics.items():
                mean_line += f"{key}: {value:.3f} | "
            print(mean_line)

            with open(osp.join(save_path, "logs_all.txt"), "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")
                f.write(mean_line + "\n")


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)
