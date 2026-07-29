from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time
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

from nav3r.eval.common import (
    build_nav3r_depth_hints,
    load_stream3r_weights,
    prepare_nav3r_input_poses,
    resolve_geometry_camera_mode,
    select_reconstruction_cameras,
)
from nav3r.hm3d_split import read_scene_list
from nav3r.bridge.pose_uncertainty import uncertainty_aware_hint_gate
from nav3r.confidence import hint_depth_reliability_metrics
from nav3r.bridge.empirical_pose import load_pose_residual_bank
from nav3r.consistency import (
    depth_scale_metrics,
    geometry_trajectory_consistency_metrics,
    points_to_first_camera_frame,
    relative_pose_residual_records,
    trajectory_consistency_metrics,
)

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
        max_views: Optional[int] = None,
        scene_list_file: Optional[str] = None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.split = split
        self.kf_every = max(1, int(kf_every))
        self.max_views = None if max_views is None else max(2, int(max_views))
        self.scene_list_file = scene_list_file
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
        requested_scenes = read_scene_list(self.scene_list_file)
        if requested_scenes is not None:
            available = set(all_scenes)
            unknown = sorted(set(requested_scenes) - available)
            if unknown:
                raise ValueError(
                    f"Scenes in {self.scene_list_file} are absent from {scene_root}: {unknown}"
                )
            # A committed manifest defines both membership and deterministic order.
            all_scenes = requested_scenes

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
            if self.max_views is not None and len(basenames) > self.max_views:
                # Keep the first/last frames and sample the interval evenly. This
                # makes small evaluation runs deterministic and representative.
                positions = np.linspace(0, len(basenames) - 1, self.max_views)
                indices = np.rint(positions).astype(np.int64)
                basenames = [basenames[int(i)] for i in indices]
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
    scene_selection = parser.add_mutually_exclusive_group()
    scene_selection.add_argument(
        "--scene_ids",
        type=str,
        nargs="*",
        default=None,
        help="Evaluate only these exact scene directory names, in the given order.",
    )
    scene_selection.add_argument(
        "--scene_list_file",
        type=str,
        default=None,
        help="Evaluate exactly the newline-delimited scene manifest, in file order.",
    )
    parser.add_argument(
        "--max_scenes",
        type=int,
        default=None,
        help="Evaluate at most the first N selected scenes (default: all).",
    )
    parser.add_argument(
        "--kf_every",
        type=int,
        default=IN_DOMAIN_KF_EVERY,
        help="Keep one frame every N source frames.",
    )
    parser.add_argument(
        "--max_views",
        type=int,
        default=None,
        help="Deterministically keep at most N evenly spaced views per scene.",
    )
    parser.add_argument(
        "--icp_threshold",
        type=float,
        default=0.1,
        help="Maximum correspondence distance in metres for post-alignment ICP.",
    )
    parser.add_argument(
        "--no_save_artifacts",
        action="store_true",
        help="Do not save large per-scene NPY/PLY artifacts; metrics are always saved.",
    )
    parser.add_argument(
        "--diagnostic_input_pose_geometry",
        action="store_true",
        help=(
            "Validation-only oracle: use supplied camera poses/intrinsics for final "
            "depth unprojection. Default remains the Stream3R-predicted camera."
        ),
    )
    parser.add_argument(
        "--diagnostic_camera_component",
        choices=("predicted", "supplied_extrinsics", "supplied_intrinsics", "supplied_both"),
        default=None,
        help=(
            "Validation-only component ablation for final depth unprojection. "
            "It never changes model inputs or weights."
        ),
    )
    parser.add_argument(
        "--geometry_camera_policy",
        choices=("predicted", "input_extrinsics", "input_both"),
        default="predicted",
        help=(
            "Camera used by the produced point cloud. Input policies reuse the "
            "exact external-pose realization already used to build MVSplat hints."
        ),
    )
    parser.add_argument(
        "--hint_gate_override",
        type=float,
        default=None,
        help=(
            "Override the loaded scalar hint-gate parameter for ablations. "
            "The effective residual scale is tanh(value); default keeps the checkpoint value."
        ),
    )

    parser.add_argument("--in_chans", type=int, default=5)
    parser.add_argument(
        "--local_hint_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--local_hint_hidden_dim", type=int, default=64)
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
    parser.add_argument("--point_outlier_quantile", type=float, default=0.99)
    parser.add_argument(
        "--hint_confidence_mode",
        choices=["binary", "continuous", "mask_confidence"],
        default="binary",
        help=(
            "Use depth+mask, depth+confidence, or depth+mask+confidence hint channels."
        ),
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
        help="Near depth bound passed to MVSplat; 0.5 is calibrated for indoor HM3D scenes.",
    )
    parser.add_argument("--mvsplat_far", type=float, default=20.0)
    parser.add_argument(
        "--mvsplat_adaptive_depth",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Scale near/far from the selected anchor-camera baseline.",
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
        help=(
            "Sample empirical residuals independently or preserve complete "
            "per-scene residual trajectories."
        ),
    )
    parser.add_argument(
        "--pose_uncertainty_local_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Feed calibrated per-frame pose uncertainty into the patchwise "
            "local hint gate. Zero uncertainty is an exact clean-path identity."
        ),
    )
    parser.add_argument(
        "--pose_uncertainty_mass_preserving",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Redistribute pose reliability between frames while preserving "
            "the sequence-wide calibrated local-gate mass."
        ),
    )
    parser.add_argument(
        "--pose_uncertainty_translation_reference",
        type=float,
        default=0.626469722201914,
    )
    parser.add_argument(
        "--pose_uncertainty_rotation_reference_deg",
        type=float,
        default=16.9579819781286,
    )
    parser.add_argument("--pose_uncertainty_min_scale", type=float, default=0.2)
    parser.add_argument(
        "--uncertainty_aware_hint_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Attenuate the loaded hint gate from the supplied pose uncertainty.",
    )
    parser.add_argument("--pose_gate_translation_reference", type=float, default=0.02)
    parser.add_argument("--pose_gate_rotation_reference_deg", type=float, default=1.0)
    parser.add_argument("--pose_gate_attenuation_strength", type=float, default=0.25)
    parser.add_argument("--pose_gate_min_scale", type=float, default=0.2)
    parser.add_argument(
        "--pose_residual_output",
        type=str,
        default=None,
        help=(
            "Optional JSON output for empirical relative-pose residuals. "
            "Use only training scenes when building a training residual bank."
        ),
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
    program_started = time.perf_counter()
    args = parse_args()
    if (
        args.pose_uncertainty_local_fusion
        and args.uncertainty_aware_hint_gate
    ):
        raise ValueError(
            "Use either local pose-uncertainty fusion or global hint-gate "
            "attenuation, not both"
        )
    if (
        args.pose_uncertainty_mass_preserving
        and not args.pose_uncertainty_local_fusion
    ):
        raise ValueError(
            "pose_uncertainty_mass_preserving requires "
            "pose_uncertainty_local_fusion"
        )
    geometry_camera_mode = resolve_geometry_camera_mode(
        diagnostic_input_pose_geometry=args.diagnostic_input_pose_geometry,
        diagnostic_camera_component=args.diagnostic_camera_component,
        geometry_camera_policy=args.geometry_camera_policy,
    )
    args.geometry_camera_mode = geometry_camera_mode
    if geometry_camera_mode in {
        "supplied_extrinsics",
        "supplied_intrinsics",
        "supplied_both",
    }:
        print(
            "[nav3r][in_domain] diagnostic camera component: "
            f"{geometry_camera_mode}; this is not a production candidate evaluation."
        )
    elif geometry_camera_mode in {"input_extrinsics", "input_both"}:
        print(
            "[nav3r][in_domain] reconstruction camera policy: "
            f"{geometry_camera_mode}; hint generation and final unprojection "
            "share one external-pose realization."
        )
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
        kf_every=args.kf_every,
        max_views=args.max_views,
        scene_list_file=args.scene_list_file,
    )

    with open(osp.join(save_path, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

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
        pose_uncertainty_fusion=args.pose_uncertainty_local_fusion,
        pose_uncertainty_mass_preserving=(
            args.pose_uncertainty_mass_preserving
        ),
        pose_uncertainty_translation_reference=(
            args.pose_uncertainty_translation_reference
        ),
        pose_uncertainty_rotation_reference_deg=(
            args.pose_uncertainty_rotation_reference_deg
        ),
        pose_uncertainty_min_scale=args.pose_uncertainty_min_scale,
    ).to(device)
    used_prefix, load_msg = load_stream3r_weights(model, args.weights, strict=True)
    hint_gate = getattr(model.aggregator, "hint_gate", None)
    loaded_hint_gate = None if hint_gate is None else float(hint_gate.detach().cpu())
    hint_gate_attenuation = 1.0
    if args.hint_gate_override is not None:
        if hint_gate is None:
            raise ValueError("--hint_gate_override requires a model with hint channels")
        with torch.no_grad():
            hint_gate.fill_(float(args.hint_gate_override))
    elif args.uncertainty_aware_hint_gate:
        if hint_gate is None or loaded_hint_gate is None:
            raise ValueError("--uncertainty_aware_hint_gate requires hint channels")
        attenuated_gate, hint_gate_attenuation = uncertainty_aware_hint_gate(
            loaded_hint_gate,
            translation_std=args.pose_noise_translation_std,
            rotation_std_deg=args.pose_noise_rotation_deg_std,
            translation_reference=args.pose_gate_translation_reference,
            rotation_reference_deg=args.pose_gate_rotation_reference_deg,
            attenuation_strength=args.pose_gate_attenuation_strength,
            min_scale=args.pose_gate_min_scale,
        )
        with torch.no_grad():
            hint_gate.fill_(attenuated_gate)
    active_hint_gate = None if hint_gate is None else float(hint_gate.detach().cpu())
    model.eval()
    print(
        f"[nav3r][in_domain] loaded {args.weights} with in_chans={args.in_chans}, "
        f"prefix='{used_prefix}', missing={len(load_msg.missing_keys)}, "
        f"unexpected={len(load_msg.unexpected_keys)}, "
        f"loaded_hint_gate={loaded_hint_gate}, active_hint_gate={active_hint_gate}"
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
        per_scene_metrics: List[Dict[str, object]] = []
        all_pose_residuals: List[Dict[str, object]] = []
        lines: List[str] = []

        if args.scene_ids:
            scene_to_idx = {scene: idx for idx, scene in enumerate(dataset.scene_list)}
            unknown = [scene for scene in args.scene_ids if scene not in scene_to_idx]
            if unknown:
                raise ValueError(
                    f"Unknown --scene_ids: {unknown}. Available scenes: {dataset.scene_list}"
                )
            idxs = [scene_to_idx[scene] for scene in args.scene_ids]
        else:
            idxs = list(range(len(dataset)))

        if args.max_scenes is not None:
            if args.max_scenes < 1:
                raise ValueError("--max_scenes must be at least 1")
            idxs = idxs[: args.max_scenes]
        print(
            f"[nav3r][in_domain] evaluating {len(idxs)}/{len(dataset)} scenes: "
            f"{[dataset.scene_list[idx] for idx in idxs]}"
        )

        for data_idx in tqdm(idxs, desc="HM3D"):
            scene_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            batch = default_collate([dataset[data_idx]])
            _move_batch_to_device(batch, device)

            input_pose_state = prepare_nav3r_input_poses(
                batch,
                pose_noise_translation_std=args.pose_noise_translation_std,
                pose_noise_rotation_deg_std=args.pose_noise_rotation_deg_std,
                pose_noise_probability=args.pose_noise_probability,
                pose_noise_generator=pose_noise_generator,
                pose_residual_bank=pose_residual_bank,
                pose_residual_scale=args.pose_residual_scale,
                return_pose_uncertainty=args.pose_uncertainty_local_fusion,
            )
            if args.pose_uncertainty_local_fusion:
                effective_input_poses_c2w, pose_uncertainty = input_pose_state
            else:
                effective_input_poses_c2w = input_pose_state
                pose_uncertainty = None

            with torch.autocast(device_type=device.type, enabled=False):
                images = torch.cat([item["img"] for item in batch], dim=0)
                images = ImgDust3r2Stream3r(images).to(device)

                hint_debug: Dict[str, object] = {}
                depth_hints, hint_coverage = build_nav3r_depth_hints(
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
                    prepared_input_poses_c2w=effective_input_poses_c2w,
                    debug_collector=hint_debug,
                )
                hint_depth_stats: Dict[str, float] = {}
                if depth_hints is not None:
                    depth_hints = depth_hints.to(device=device, dtype=images.dtype)
                    valid_hint_depth = depth_hints[:, :, 0][depth_hints[:, :, 0] > 0]
                    if valid_hint_depth.numel() > 0:
                        hint_depth_stats = {
                            "hint_depth_min": float(valid_hint_depth.min().cpu()),
                            "hint_depth_median": float(valid_hint_depth.median().cpu()),
                            "hint_depth_mean": float(valid_hint_depth.mean().cpu()),
                            "hint_depth_max": float(valid_hint_depth.max().cpu()),
                        }
                    hint_depth_stats["hint_confidence_mean"] = float(
                        hint_debug.get("hint_confidence_mean", 0.0)
                    )
                    adaptive_stats = hint_debug.get("mvsplat_adaptive_stats", [])
                    if isinstance(adaptive_stats, list) and adaptive_stats:
                        for key in ("anchor_baseline", "depth_scale", "used_near", "used_far"):
                            hint_depth_stats[f"mvsplat_{key}"] = float(
                                sum(float(item[key]) for item in adaptive_stats) / len(adaptive_stats)
                            )

                predictions = model(
                    images,
                    depth_hints=depth_hints,
                    pose_uncertainty=pose_uncertainty,
                    mode=args.mode,
                )
                local_gate_mean = getattr(
                    model.aggregator, "last_hint_local_gate_mean", None
                )
                local_gate_coverage = getattr(
                    model.aggregator, "last_hint_local_gate_coverage", None
                )
                if local_gate_mean is not None:
                    hint_depth_stats["hint_local_gate_mean"] = float(
                        local_gate_mean.detach().cpu()
                    )
                if local_gate_coverage is not None:
                    hint_depth_stats["hint_local_gate_coverage"] = float(
                        local_gate_coverage.detach().cpu()
                    )
                for attribute, metric_name in (
                    (
                        "last_pose_hint_reliability_mean",
                        "pose_hint_reliability_mean",
                    ),
                    (
                        "last_pose_hint_reliability_min",
                        "pose_hint_reliability_min",
                    ),
                    (
                        "last_pose_hint_reliability_max",
                        "pose_hint_reliability_max",
                    ),
                    (
                        "last_pose_hint_gate_mass_relative_error",
                        "pose_hint_gate_mass_relative_error",
                    ),
                ):
                    value = getattr(model.aggregator, attribute, None)
                    if value is not None:
                        hint_depth_stats[metric_name] = float(value.detach().cpu())
                for attribute, metric_name in (
                    (
                        "last_hint_local_gate_low_confidence_mean",
                        "hint_local_gate_low_confidence_mean",
                    ),
                    (
                        "last_hint_local_gate_high_confidence_mean",
                        "hint_local_gate_high_confidence_mean",
                    ),
                    (
                        "last_hint_local_confidence_gate_correlation",
                        "hint_local_confidence_gate_correlation",
                    ),
                ):
                    value = getattr(model.aggregator, attribute, None)
                    if value is not None:
                        hint_depth_stats[metric_name] = float(value.detach().cpu())

            predicted_extrinsic, predicted_intrinsic = pose_encoding_to_extri_intri(
                predictions["pose_enc"], predictions["images"].shape[-2:]
            )
            gt_poses_c2w = torch.stack(
                [view["camera_pose"] for view in batch], dim=1
            ).to(device=device)
            supplied_intrinsics = torch.stack(
                [view["camera_intrinsics"] for view in batch], dim=1
            ).to(device=device)
            supplied_geometry_poses = (
                effective_input_poses_c2w
                if geometry_camera_mode in {"input_extrinsics", "input_both"}
                else gt_poses_c2w
            )
            extrinsic, intrinsic, geometry_poses_c2w = select_reconstruction_cameras(
                predicted_extrinsic,
                predicted_intrinsic,
                supplied_geometry_poses,
                supplied_intrinsics,
                use_supplied_pose=geometry_camera_mode
                in {"supplied_extrinsics", "supplied_both", "input_extrinsics", "input_both"},
                use_supplied_intrinsics=geometry_camera_mode
                in {"supplied_intrinsics", "supplied_both", "input_both"},
            )
            _, _, pred_poses_c2w = select_reconstruction_cameras(
                predicted_extrinsic,
                predicted_intrinsic,
                gt_poses_c2w,
                supplied_intrinsics,
                use_supplied_pose=False,
            )
            trajectory_metrics = trajectory_consistency_metrics(
                predictions["pose_enc"], gt_poses_c2w
            )
            geometry_trajectory_metrics = geometry_trajectory_consistency_metrics(
                geometry_poses_c2w, gt_poses_c2w
            )
            gt_depth = torch.stack([view["depthmap"] for view in batch], dim=1).to(
                device=device
            )
            gt_valid = torch.stack(
                [view["valid_mask"] for view in batch], dim=1
            ).to(device=device)
            if depth_hints is not None:
                reliability_metrics = hint_depth_reliability_metrics(
                    depth_hints.float(),
                    gt_depth.float(),
                    patch_size=int(model.aggregator.patch_size),
                    local_gate=getattr(
                        model.aggregator, "last_hint_local_gate", None
                    ),
                )
                hint_depth_stats.update(
                    {
                        key: float(value.detach().cpu())
                        for key, value in reliability_metrics.items()
                    }
                )
            depth_scale_stats = depth_scale_metrics(
                predictions["depth"], gt_depth, gt_valid
            )
            scene_pose_residuals = relative_pose_residual_records(
                predictions["pose_enc"], gt_poses_c2w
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
            metric_pts_gt_all = np.concatenate(metric_pts_gt_all, axis=0)
            masks_all = np.concatenate(masks_all, axis=0)

            scene_id = str(batch[0]["label"][0]).rsplit("/", 1)[0]
            for residual in scene_pose_residuals:
                all_pose_residuals.append({"scene_id": scene_id, **residual})
            pts_all_masked = pts_all[masks_all > 0]
            pts_gt_all_masked = pts_gt_all[masks_all > 0]
            metric_pts_all_masked = metric_pts_all[masks_all > 0]
            metric_pts_gt_all_masked = metric_pts_gt_all[masks_all > 0]
            images_all_masked = images_all[masks_all > 0]
            if len(pts_all_masked) == 0 or len(pts_gt_all_masked) == 0:
                raise RuntimeError(f"Scene {scene_id} has no valid points to evaluate")

            if not args.no_save_artifacts:
                save_params = {
                    "images_all": images_all,
                    "pts_all": pts_all,
                    "pts_gt_all": pts_gt_all,
                    "metric_pts_all": metric_pts_all,
                    "metric_pts_gt_all": metric_pts_gt_all,
                    "masks_all": masks_all,
                    "camera_poses_c2w": gt_poses_c2w[0].detach().cpu().numpy(),
                    "predicted_camera_poses_c2w": pred_poses_c2w[0]
                    .detach()
                    .cpu()
                    .numpy(),
                    "geometry_camera_poses_c2w": geometry_poses_c2w[0]
                    .detach()
                    .cpu()
                    .numpy(),
                }
                np.save(
                    os.path.join(save_path, f"{scene_id.replace('/', '_')}.npy"),
                    save_params,
                )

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
                    os.path.join(save_path, f"{scene_id.replace('/', '_')}-mask.ply"),
                    pcd,
                )
                o3d.io.write_point_cloud(
                    os.path.join(save_path, f"{scene_id.replace('/', '_')}-gt.ply"),
                    pcd_gt,
                )

            # Report both metrics before and after ICP. ICP is useful for measuring
            # local geometry, but the raw metrics expose global pose/scale drift.
            # The metric-anchored pair removes only the arbitrary first-camera
            # world-frame gauge. It preserves absolute scale and depth bias that
            # the legacy ScaleShiftInv criterion removes before ``raw_*``.
            metric_pcd.estimate_normals()
            metric_pcd_gt.estimate_normals()
            metric_gt_normal = np.asarray(metric_pcd_gt.normals)
            metric_pred_normal = np.asarray(metric_pcd.normals)
            metric_acc, metric_acc_med, metric_nc1, metric_nc1_med = accuracy(
                metric_pcd_gt.points,
                metric_pcd.points,
                metric_gt_normal,
                metric_pred_normal,
            )
            metric_comp, metric_comp_med, metric_nc2, metric_nc2_med = completion(
                metric_pcd_gt.points,
                metric_pcd.points,
                metric_gt_normal,
                metric_pred_normal,
            )
            pcd.estimate_normals()
            pcd_gt.estimate_normals()
            raw_gt_normal = np.asarray(pcd_gt.normals)
            raw_pred_normal = np.asarray(pcd.normals)
            raw_acc, raw_acc_med, raw_nc1, raw_nc1_med = accuracy(
                pcd_gt.points, pcd.points, raw_gt_normal, raw_pred_normal
            )
            raw_comp, raw_comp_med, raw_nc2, raw_nc2_med = completion(
                pcd_gt.points, pcd.points, raw_gt_normal, raw_pred_normal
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
                f"Idx: {scene_id}, RawAcc: {raw_acc}, RawComp: {raw_comp}, "
                f"MetricAcc: {metric_acc}, MetricComp: {metric_comp}, "
                f"Acc: {acc}, Comp: {comp}, NC1: {nc1}, NC2: {nc2} - "
                f"Acc_med: {acc_med}, Compc_med: {comp_med}, NC1_med: {nc1_med}, NC2_med: {nc2_med}"
            )
            print(line)
            lines.append(line)

            per_scene_metrics.append(
                {
                    "scene_id": scene_id,
                    "num_views": int(len(batch)),
                    "hint_coverage": float(hint_coverage),
                    **trajectory_metrics,
                    **geometry_trajectory_metrics,
                    **depth_scale_stats,
                    "runtime_seconds": float(time.perf_counter() - scene_started),
                    "peak_gpu_memory_mb": (
                        float(torch.cuda.max_memory_allocated(device) / (1024**2))
                        if device.type == "cuda"
                        else 0.0
                    ),
                    **hint_depth_stats,
                    "raw_acc": float(raw_acc),
                    "raw_comp": float(raw_comp),
                    "raw_nc1": float(raw_nc1),
                    "raw_nc2": float(raw_nc2),
                    "raw_acc_med": float(raw_acc_med),
                    "raw_comp_med": float(raw_comp_med),
                    "raw_nc1_med": float(raw_nc1_med),
                    "raw_nc2_med": float(raw_nc2_med),
                    "raw_nc": float((raw_nc1 + raw_nc2) / 2.0),
                    "raw_nc_med": float((raw_nc1_med + raw_nc2_med) / 2.0),
                    "metric_acc": float(metric_acc),
                    "metric_comp": float(metric_comp),
                    "metric_nc1": float(metric_nc1),
                    "metric_nc2": float(metric_nc2),
                    "metric_acc_med": float(metric_acc_med),
                    "metric_comp_med": float(metric_comp_med),
                    "metric_nc1_med": float(metric_nc1_med),
                    "metric_nc2_med": float(metric_nc2_med),
                    "metric_nc": float((metric_nc1 + metric_nc2) / 2.0),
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

        mean_metrics: Dict[str, float] = {}
        if len(per_scene_metrics) > 0:
            metric_keys = [
                key
                for key, value in per_scene_metrics[0].items()
                if key not in {"scene_id", "num_views"} and isinstance(value, (int, float))
            ]
            for key in metric_keys:
                mean_metrics[key] = float(np.mean([float(m[key]) for m in per_scene_metrics]))

        mean_line = "mean                : "
        for key, value in mean_metrics.items():
            mean_line += f"{key}: {value:.3f} | "
        print(mean_line)

        with open(osp.join(save_path, "logs_all.txt"), "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
            f.write(mean_line + "\n")

        with open(osp.join(save_path, "metrics.json"), "w", encoding="utf-8") as f:
            wall_clock_seconds = float(time.perf_counter() - program_started)
            total_views = int(sum(int(item["num_views"]) for item in per_scene_metrics))
            json.dump(
                {
                    "scenes": per_scene_metrics,
                    "mean": mean_metrics,
                    "icp_threshold": args.icp_threshold,
                    "loaded_hint_gate": loaded_hint_gate,
                    "active_hint_gate": active_hint_gate,
                    "hint_gate_attenuation": hint_gate_attenuation,
                    "effective_hint_scale": (
                        None if active_hint_gate is None else float(np.tanh(active_hint_gate))
                    ),
                    "wall_clock_seconds": wall_clock_seconds,
                    "total_views": total_views,
                    "views_per_second": total_views / max(wall_clock_seconds, 1e-9),
                    "geometry_pose_source": (
                        {
                            "predicted": "stream3r_predicted",
                            "supplied_extrinsics": "supplied_extrinsics_diagnostic",
                            "supplied_intrinsics": "supplied_intrinsics_diagnostic",
                            "supplied_both": "supplied_diagnostic",
                            "input_extrinsics": "input_external_extrinsics",
                            "input_both": "input_external_camera",
                        }[geometry_camera_mode]
                    ),
                    "geometry_camera_source": geometry_camera_mode,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        if args.pose_residual_output is not None:
            residual_output = Path(args.pose_residual_output)
            residual_output.parent.mkdir(parents=True, exist_ok=True)
            translations = np.asarray(
                [item["translation"] for item in all_pose_residuals], dtype=np.float64
            )
            rotations = np.asarray(
                [item["rotation_axis_angle_deg"] for item in all_pose_residuals],
                dtype=np.float64,
            )
            residual_payload = {
                "source_split": args.split,
                "source_scene_list_file": args.scene_list_file,
                "weights": args.weights,
                "scene_ids": [item["scene_id"] for item in per_scene_metrics],
                "residual_count": len(all_pose_residuals),
                "translation_norm_mean": (
                    float(np.linalg.norm(translations, axis=1).mean())
                    if len(translations)
                    else 0.0
                ),
                "rotation_norm_deg_mean": (
                    float(np.linalg.norm(rotations, axis=1).mean())
                    if len(rotations)
                    else 0.0
                ),
                "residuals": all_pose_residuals,
            }
            residual_output.write_text(
                json.dumps(residual_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"[nav3r][in_domain] pose residual bank saved: {residual_output} "
                f"({len(all_pose_residuals)} residuals)"
            )


if __name__ == "__main__":
    main()
