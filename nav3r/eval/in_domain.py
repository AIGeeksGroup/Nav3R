from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d
import torch
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.mv_recon.base import BaseStereoViewDataset
from eval.mv_recon.criterion import L21, Regr3D_t_ScaleShiftInv
from eval.mv_recon.utils import accuracy, completion
from stream3r.dust3r.utils.geometry import geotrf
from stream3r.models.components.utils.geometry import unproject_depth_map_to_point_map
from stream3r.models.components.utils.pose_enc import pose_encoding_to_extri_intri
from stream3r.models.stream3r import STream3R
from stream3r.utils.utils import ImgDust3r2Stream3r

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

# Fixed in-domain eval settings (kept out of CLI on purpose)
IN_DOMAIN_RESOLUTION = (518, 392)
IN_DOMAIN_KF_EVERY = 100


def _imread_cv2(path: str, options: int = cv2.IMREAD_COLOR):
    img = cv2.imread(path, options)
    if img is None:
        raise IOError(f"Could not load image={path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


class HM3DForEval(BaseStereoViewDataset):
    """
    HM3D evaluator dataset with scene-level sampling.
    Each dataset item corresponds to one scene sequence (like SevenScenes/NRGBD eval).
    """

    def __init__(
        self,
        *,
        ROOT: str,
        split: str,
        kf_every: int = 1,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.split = split
        self.kf_every = max(1, int(kf_every))
        super().__init__(split=split, **kwargs)
        self._load_scene_index()

    def _scan_root(self) -> str:
        if self.split in ("scans_test", "test"):
            return osp.join(self.ROOT, "scans_test")
        if self.split in ("scans_train", "train"):
            return osp.join(self.ROOT, "scans_train")
        raise ValueError(f"Unsupported split: {self.split}")

    def _load_scene_index(self) -> None:
        scene_root = self._scan_root()
        if not osp.isdir(scene_root):
            raise FileNotFoundError(f"HM3D split directory not found: {scene_root}")

        all_scenes = sorted(
            s
            for s in os.listdir(scene_root)
            if s.startswith("hm3d") and osp.isdir(osp.join(scene_root, s))
        )

        self.scene_root = scene_root
        self.scene_list: List[str] = []
        self.scene_basenames: Dict[str, List[str]] = {}

        for scene in all_scenes:
            scene_dir = osp.join(scene_root, scene)
            meta_path = osp.join(scene_dir, "new_scene_metadata.npz")
            basenames: List[str]
            if osp.exists(meta_path):
                with np.load(meta_path, allow_pickle=True) as data:
                    basenames = [str(x) for x in data["images"].tolist()]
            else:
                color_dir = osp.join(scene_dir, "color")
                if not osp.isdir(color_dir):
                    continue
                names = [
                    osp.splitext(fn)[0]
                    for fn in os.listdir(color_dir)
                    if fn.lower().endswith(".jpg")
                ]
                basenames = sorted(names)

            basenames = basenames[:: self.kf_every]
            if len(basenames) < 2:
                continue

            self.scene_list.append(scene)
            self.scene_basenames[scene] = basenames

        print(
            f"Found {len(self.scene_list)} HM3D scenes in split {self.split} "
            f"(kf_every={self.kf_every})"
        )

    def __len__(self) -> int:
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng):
        scene = self.scene_list[idx]
        basenames = self.scene_basenames[scene]
        views = []

        scene_dir = osp.join(self.scene_root, scene)
        rgb_dir = osp.join(scene_dir, "color")
        depth_dir = osp.join(scene_dir, "depth")
        cam_dir = osp.join(scene_dir, "cam")

        # keep deterministic scene order for eval
        img_idxs = deque(basenames)
        while len(img_idxs) > 0:
            basename = img_idxs.popleft()
            impath = osp.join(rgb_dir, basename + ".jpg")
            depthpath = osp.join(depth_dir, basename + ".png")
            campath = osp.join(cam_dir, basename + ".npz")

            rgb_image = _imread_cv2(impath)
            depthmap = _imread_cv2(depthpath, cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
            depthmap[depthmap < 1e-3] = 0.0

            cam = np.load(campath)
            camera_pose = cam["pose"].astype(np.float32)
            intrinsics = cam["intrinsics"].astype(np.float32)

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset="hm3d",
                    label=osp.join(scene, basename),
                    instance=impath,
                )
            )

        return views


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Nav3R in-domain (HM3D) multi-view reconstruction eval")
    parser.add_argument("--data_root", type=str, default="data/processed_hm3d")
    parser.add_argument(
        "--split",
        type=str,
        default="scans_test",
        choices=["scans_train", "scans_test", "train", "test"],
    )
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--in_chans", type=int, default=5)
    parser.add_argument("--mode", type=str, default="causal", choices=["causal", "window", "full"])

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
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()
    if args.prior_source == "mvsplat" and tuple(args.mvsplat_resolution) != (256, 256):
        print(
            "[nav3r][in_domain] warning: non-default --mvsplat_resolution "
            f"{tuple(args.mvsplat_resolution)}. Released MVSplat checkpoints are calibrated at (256, 256)."
        )

    resolution = IN_DOMAIN_RESOLUTION
    save_path = osp.join(args.output_dir, "HM3D")
    os.makedirs(save_path, exist_ok=True)

    dataset = HM3DForEval(
        split=args.split,
        ROOT=args.data_root,
        resolution=resolution,
        kf_every=IN_DOMAIN_KF_EVERY,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = STream3R(in_chans=args.in_chans).to(device)
    used_prefix, load_msg = load_stream3r_weights(model, args.weights, strict=True)
    model.eval()
    print(
        f"[nav3r][in_domain] loaded {args.weights} with in_chans={args.in_chans}, "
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
        per_scene_metrics: List[Dict[str, float]] = []
        lines: List[str] = []

        idxs = list(range(len(dataset)))

        for data_idx in tqdm(idxs, desc="HM3D"):
            batch = default_collate([dataset[data_idx]])
            _move_batch_to_device(batch, device)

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
                all_preds.append({"pts3d": preds[0][idx : idx + 1].cpu(), "conf": confs[0][idx : idx + 1]})

            views = [
                {k: v.to("cpu") if isinstance(v, torch.Tensor) else v for k, v in sample.items()}
                for sample in batch
            ]

            gt_pts, pred_pts, _, _, _, monitoring = criterion.get_all_pts3d_t(views, all_preds)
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

            scene_id = str(batch[0]["label"][0]).rsplit("/", 1)[0]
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
    main()
