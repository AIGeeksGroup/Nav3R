# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, List, Optional, Tuple
import re
import roma
import torch
from safetensors.torch import load_file
from torch.distributed import all_gather_object, barrier
from lightning import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from torchmetrics import MaxMetric, MeanMetric, MinMetric, SumMetric, Metric
from torchmetrics.aggregation import BaseAggregator
from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR

from stream3r.dust3r.model import FlashDUSt3R
from stream3r.models.stream3r import STream3R
from stream3r.utils import pylogger
from nav3r.bridge import MVSplatPriorBridge, build_depth_hints_from_sparse_points_batch

log = pylogger.RankedLogger(__name__, rank_zero_only=True)

class AccumulatedSum(BaseAggregator):
    def __init__(
        self,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            fn="sum",
            default_value=torch.tensor(0.0, dtype=torch.long),
            nan_strategy='warn',
            state_name="sum_value",
            **kwargs,
        )

    def update(self, value: int) -> None:
        self.sum_value += value

    def compute(self) -> torch.LongTensor:
        return self.sum_value

class MultiViewDUSt3RLitModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        train_criterion: torch.nn.Module,
        validation_criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        pretrained: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
        eval_use_pts3d_from_local_head: bool = True,
        use_nav3r: bool = False,
        nav3r_prior_source: str = "gt",
        nav3r_anchor_indices: Tuple[int, int] = (0, -1),
        nav3r_anchor_overlap_min: float = 0.18,
        nav3r_anchor_overlap_points: int = 4096,
        nav3r_anchor_eval_candidates: int = 16,
        nav3r_max_points: int = 120000,
        nav3r_min_point_weight: float = 0.2,
        nav3r_point_outlier_quantile: float = 0.995,
        nav3r_hint_dropout_prob: float = 0.2,
        nav3r_mvsplat_ckpt: Optional[str] = None,
        nav3r_mvsplat_encoder_cfg: str = "mvsplat/config/model/encoder/costvolume_re10k.yaml",
        nav3r_mvsplat_resolution: Tuple[int, int] = (256, 256),
        anti_forgetting_weight: float = 0.0,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False, ignore=['net', 'train_criterion', 'validation_criterion'])

        self.net = net
        self.train_criterion = train_criterion
        self.validation_criterion = validation_criterion
        self.pretrained = pretrained
        self.resume_from_checkpoint = resume_from_checkpoint
        self.eval_use_pts3d_from_local_head = eval_use_pts3d_from_local_head
        self.use_nav3r = use_nav3r
        self.nav3r_prior_source = nav3r_prior_source
        self.nav3r_anchor_indices = nav3r_anchor_indices
        self.nav3r_anchor_overlap_min = nav3r_anchor_overlap_min
        self.nav3r_anchor_overlap_points = nav3r_anchor_overlap_points
        self.nav3r_anchor_eval_candidates = nav3r_anchor_eval_candidates
        self.nav3r_max_points = nav3r_max_points
        self.nav3r_min_point_weight = nav3r_min_point_weight
        self.nav3r_point_outlier_quantile = nav3r_point_outlier_quantile
        self.nav3r_hint_dropout_prob = nav3r_hint_dropout_prob
        self.nav3r_mvsplat_ckpt = nav3r_mvsplat_ckpt
        self.nav3r_mvsplat_encoder_cfg = nav3r_mvsplat_encoder_cfg
        self.nav3r_mvsplat_resolution = nav3r_mvsplat_resolution
        self.anti_forgetting_weight = anti_forgetting_weight
        self._nav3r_bridge: Optional[MVSplatPriorBridge] = None
        self._parameter_anchor: Dict[str, torch.Tensor] = {}
        self._last_nav3r_prior_source: str = self.nav3r_prior_source
        self._last_nav3r_anchor_pairs: int = 1
        self._last_nav3r_anchor_overlap: float = 0.0

        # use register_buffer to save these with checkpoints
        # so that when we resume training, these bookkeeping variables are preserved
        self.register_buffer("epoch_fraction", torch.tensor(0.0, dtype=torch.float32, device=self.device))
        self.register_buffer("train_total_samples", torch.tensor(0, dtype=torch.long, device=self.device))
        self.register_buffer("train_total_images", torch.tensor(0, dtype=torch.long, device=self.device))

        self.train_total_samples_per_step = AccumulatedSum()  # these need to be reduced across GPUs, so use Metric
        self.train_total_images_per_step = AccumulatedSum()  # these need to be reduced across GPUs, so use Metric

        self.val_loss = MeanMetric()

    @classmethod
    def load_for_inference(cls, net: STream3R):
        lit_module = cls(net=net, train_criterion=None, validation_criterion=None, optimizer=None, scheduler=None, compile=False)
        lit_module.eval()
        return lit_module

    def forward(
        self,
        views: List[Dict[str, torch.Tensor]],
        depth_hints: Optional[torch.Tensor] = None,
    ) -> Any:
        return self.net(views, depth_hints=depth_hints)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # Legacy: if the checkpoint does not contain the epoch_fraction, train_total_samples, and train_total_images
        # we manually add them to the checkpoint
        # if self.trainer.strategy.strategy_name != "deepseed":
        #     if checkpoint["state_dict"].get("epoch_fraction") is None:
        #         checkpoint["state_dict"]["epoch_fraction"] = self.epoch_fraction
        #     if checkpoint["state_dict"].get("train_total_samples") is None:
        #         checkpoint["state_dict"]["train_total_samples"] = self.train_total_samples
        #     if checkpoint["state_dict"].get("train_total_images") is None:
        #         checkpoint["state_dict"]["train_total_images"] = self.train_total_images
        pass

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()

        if self.use_nav3r and getattr(self.net, "in_chans", 3) <= 3:
            log.warning(
                "Nav3R is enabled but net.in_chans <= 3, so depth hints will not be injected."
            )
        if not (0 <= self.nav3r_anchor_overlap_min <= 1):
            raise ValueError(
                f"nav3r_anchor_overlap_min must be in [0,1], got {self.nav3r_anchor_overlap_min}"
            )
        if self.nav3r_anchor_overlap_points < 128:
            raise ValueError(
                f"nav3r_anchor_overlap_points must be >= 128, got {self.nav3r_anchor_overlap_points}"
            )
        if self.nav3r_anchor_eval_candidates < 1:
            raise ValueError(
                f"nav3r_anchor_eval_candidates must be >= 1, got {self.nav3r_anchor_eval_candidates}"
            )
        if not (0.5 <= self.nav3r_point_outlier_quantile <= 1.0):
            raise ValueError(
                f"nav3r_point_outlier_quantile must be in [0.5,1.0], got {self.nav3r_point_outlier_quantile}"
            )
        valid_prior_sources = {"gt", "mvsplat", "none"}
        if self.nav3r_prior_source not in valid_prior_sources:
            raise ValueError(
                f"nav3r_prior_source must be one of {sorted(valid_prior_sources)}, "
                f"got {self.nav3r_prior_source}"
            )
        if self.use_nav3r and self.nav3r_prior_source == "mvsplat" and not self.nav3r_mvsplat_ckpt:
            raise ValueError(
                "nav3r_mvsplat_ckpt must be set when nav3r_prior_source is 'mvsplat'"
            )
        if self.use_nav3r and self.nav3r_prior_source == "mvsplat":
            mvs_hw = tuple(int(x) for x in self.nav3r_mvsplat_resolution)
            if mvs_hw != (256, 256):
                log.warning(
                    "Nav3R MVSplat prior uses non-default resolution "
                    f"{mvs_hw}. Released MVSplat checkpoints are calibrated at (256, 256)."
                )

        # the wandb logger lives in self.loggers
        # find the wandb logger and watch the model and gradients
        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                self.wandb_logger = logger
                # log gradients, parameter histogram and model topology
                self.wandb_logger.watch(self.net, log="all", log_freq=500, log_graph=False)

    def on_train_epoch_start(self) -> None:
        # save initial checkpoint to check pretrained model
        # if self.trainer.global_step == 0:
        #     checkpoint_path = os.path.join(self.trainer.checkpoint_callback.dirpath, "step_0.ckpt")
        #     self.trainer.save_checkpoint(checkpoint_path)

        # our custom dataset and sampler has to have epoch set by calling set_epoch
        if hasattr(self.trainer.train_dataloader, "dataset") and hasattr(self.trainer.train_dataloader.dataset, "set_epoch"):
            self.trainer.train_dataloader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.train_dataloader, "sampler") and hasattr(self.trainer.train_dataloader.sampler, "set_epoch"):
            self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)

    def on_validation_epoch_start(self) -> None:
        # our custom dataset and sampler has to have epoch set by calling set_epoch
        for loader in self.trainer.val_dataloaders:
            if hasattr(loader, "dataset") and hasattr(loader.dataset, "set_epoch"):
                loader.dataset.set_epoch(0)
            if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(0)

    def model_step(
        self, batch: List[Dict[str, torch.Tensor]], criterion: torch.nn.Module,
    ) -> Tuple[torch.Tensor, Dict]:
        device = self.device

        # Move data to device
        for view in batch:
            for name in "img pts3d valid_mask camera_pose camera_intrinsics F_matrix corres".split():
                if name in view:
                    view[name] = view[name].to(device, non_blocking=True)

        views = batch

        depth_hints = None
        if self.use_nav3r:
            depth_hints = self._build_nav3r_depth_hints(views)

        preds = self.forward(views, depth_hints=depth_hints)

        # Compute the loss in higher precision
        with torch.autocast(device_type=self.device.type, dtype=torch.float32):
            loss, loss_details = criterion(views, preds) if criterion is not None else None

        return views, preds, loss, loss_details

    def _resolve_anchor_index(self, idx: int, seq_len: int) -> int:
        return idx if idx >= 0 else seq_len + idx

    def _default_anchor_pair(self, seq_len: int) -> Tuple[int, int]:
        if seq_len < 2:
            return 0, 0
        anchor0 = self._resolve_anchor_index(self.nav3r_anchor_indices[0], seq_len)
        anchor1 = self._resolve_anchor_index(self.nav3r_anchor_indices[1], seq_len)
        anchor0 = int(max(0, min(anchor0, seq_len - 1)))
        anchor1 = int(max(0, min(anchor1, seq_len - 1)))
        if anchor0 == anchor1:
            anchor1 = seq_len - 1 if anchor0 != seq_len - 1 else 0
        return (anchor0, anchor1) if anchor0 < anchor1 else (anchor1, anchor0)

    def _sample_points_for_overlap(
        self, points: torch.Tensor, max_points: int
    ) -> torch.Tensor:
        if points.shape[0] <= max_points:
            return points
        keep_idx = torch.linspace(
            0,
            points.shape[0] - 1,
            steps=max_points,
            device=points.device,
        ).long()
        return points[keep_idx]

    def _project_valid_ratio_to_view(
        self,
        points_world: torch.Tensor,
        pose_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        image_hw: Tuple[int, int],
    ) -> float:
        if points_world.numel() == 0:
            return 0.0
        h, w = image_hw
        points = points_world.to(dtype=torch.float32)
        finite_points = torch.isfinite(points).all(dim=-1)
        points = points[finite_points]
        if points.numel() == 0:
            return 0.0

        ones = torch.ones((points.shape[0], 1), device=points.device, dtype=points.dtype)
        points_h = torch.cat([points, ones], dim=-1)
        pose_w2c = torch.linalg.inv(pose_c2w.to(dtype=torch.float32))
        points_cam = (pose_w2c @ points_h.t()).t()[:, :3]

        z = points_cam[:, 2]
        valid = torch.isfinite(z) & (z > 1e-6)
        if not valid.any():
            return 0.0

        k = intrinsics.to(dtype=torch.float32)
        xy_h = (k @ points_cam.t()).t()
        u = xy_h[:, 0] / (xy_h[:, 2] + 1e-6)
        v = xy_h[:, 1] / (xy_h[:, 2] + 1e-6)
        valid = valid & torch.isfinite(u) & torch.isfinite(v)
        valid = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return float(valid.float().mean().item())

    def _estimate_pair_overlap_ratio(
        self,
        views: List[Dict[str, torch.Tensor]],
        batch_idx: int,
        pair: Tuple[int, int],
        image_hw: Tuple[int, int],
    ) -> float:
        i, j = pair
        if "pts3d" not in views[i] or "pts3d" not in views[j]:
            return 0.0
        if "valid_mask" not in views[i] or "valid_mask" not in views[j]:
            return 0.0

        pts_i = views[i]["pts3d"][batch_idx]
        msk_i = views[i]["valid_mask"][batch_idx].bool()
        pts_i = pts_i[msk_i] if msk_i.any() else pts_i.new_empty((0, 3))
        pts_i = self._sample_points_for_overlap(pts_i, self.nav3r_anchor_overlap_points)

        pts_j = views[j]["pts3d"][batch_idx]
        msk_j = views[j]["valid_mask"][batch_idx].bool()
        pts_j = pts_j[msk_j] if msk_j.any() else pts_j.new_empty((0, 3))
        pts_j = self._sample_points_for_overlap(pts_j, self.nav3r_anchor_overlap_points)

        if pts_i.shape[0] == 0 or pts_j.shape[0] == 0:
            return 0.0

        overlap_i_to_j = self._project_valid_ratio_to_view(
            points_world=pts_i,
            pose_c2w=views[j]["camera_pose"][batch_idx],
            intrinsics=views[j]["camera_intrinsics"][batch_idx],
            image_hw=image_hw,
        )
        overlap_j_to_i = self._project_valid_ratio_to_view(
            points_world=pts_j,
            pose_c2w=views[i]["camera_pose"][batch_idx],
            intrinsics=views[i]["camera_intrinsics"][batch_idx],
            image_hw=image_hw,
        )
        return float(min(overlap_i_to_j, overlap_j_to_i))

    def _select_anchor_pair_for_sample(
        self, views: List[Dict[str, torch.Tensor]], batch_idx: int
    ) -> Tuple[int, int]:
        seq_len = len(views)
        if seq_len < 2:
            self._last_nav3r_anchor_pairs = 1
            self._last_nav3r_anchor_overlap = 0.0
            return (0, 0)

        centers = []
        for s_idx in range(seq_len):
            pose = views[s_idx]["camera_pose"][batch_idx]
            center = pose[:3, 3].float()
            if not torch.isfinite(center).all():
                pair = self._default_anchor_pair(seq_len)
                self._last_nav3r_anchor_pairs = 1
                self._last_nav3r_anchor_overlap = 0.0
                return pair
            centers.append(center)

        centers_tensor = torch.stack(centers, dim=0)  # [S, 3]
        dists = torch.cdist(centers_tensor, centers_tensor, p=2)

        candidates: List[Tuple[float, int, int]] = []
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                candidates.append((float(dists[i, j].item()), i, j))
        if len(candidates) == 0:
            pair = self._default_anchor_pair(seq_len)
            self._last_nav3r_anchor_pairs = 1
            self._last_nav3r_anchor_overlap = 0.0
            return pair

        image_hw = tuple(views[0]["img"].shape[-2:])
        candidates.sort(key=lambda x: x[0], reverse=True)
        overlap_candidates = candidates[: self.nav3r_anchor_eval_candidates]
        scored: List[Tuple[float, float, float, int, int]] = []
        for baseline, i, j in overlap_candidates:
            overlap = self._estimate_pair_overlap_ratio(
                views=views,
                batch_idx=batch_idx,
                pair=(i, j),
                image_hw=image_hw,
            )
            if overlap < self.nav3r_anchor_overlap_min:
                continue
            score = baseline * overlap
            scored.append((score, overlap, baseline, i, j))

        if len(scored) == 0:
            # Fallback: no pair satisfies overlap threshold.
            candidates.sort(key=lambda x: x[0], reverse=True)
            pair = (candidates[0][1], candidates[0][2])
            self._last_nav3r_anchor_pairs = 1
            self._last_nav3r_anchor_overlap = 0.0
            return pair

        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, best_overlap, _, best_i, best_j = scored[0]
        self._last_nav3r_anchor_pairs = 1
        self._last_nav3r_anchor_overlap = float(best_overlap)
        return (best_i, best_j)

    def _merge_and_filter_sparse_points(
        self,
        points_list: List[torch.Tensor],
        weights_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        non_empty_points = [p for p in points_list if p is not None and p.numel() > 0]
        if len(non_empty_points) == 0:
            if len(points_list) > 0 and points_list[0] is not None:
                point_dtype = points_list[0].dtype
                point_device = points_list[0].device
            else:
                point_dtype = torch.float32
                point_device = self.device
            empty_points = torch.empty((0, 3), device=point_device, dtype=point_dtype)
            if weights_list is None:
                return empty_points, None
            empty_weights = torch.empty((0,), device=point_device, dtype=point_dtype)
            return empty_points, empty_weights

        points = torch.cat(non_empty_points, dim=0)
        weights: Optional[torch.Tensor] = None
        if weights_list is not None:
            non_empty_weights = [
                w for w in weights_list if w is not None and w.numel() > 0
            ]
            if len(non_empty_weights) > 0:
                weights = torch.cat(non_empty_weights, dim=0)
        if weights is not None and weights.shape[0] != points.shape[0]:
            n = min(weights.shape[0], points.shape[0])
            points = points[:n]
            weights = weights[:n]

        finite_mask = torch.isfinite(points).all(dim=-1)
        points = points[finite_mask]
        if weights is not None:
            weights = weights[finite_mask]

        if weights is not None:
            finite_w = torch.isfinite(weights)
            points = points[finite_w]
            weights = weights[finite_w]
            if self.nav3r_min_point_weight is not None:
                keep_w = weights > float(self.nav3r_min_point_weight)
                if keep_w.any():
                    points = points[keep_w]
                    weights = weights[keep_w]

        if points.shape[0] >= 64 and self.nav3r_point_outlier_quantile < 1.0:
            # quantile() only supports float32/float64; mixed precision may feed bf16/fp16 here.
            points_stats = points
            if points_stats.dtype not in (torch.float32, torch.float64):
                points_stats = points_stats.float()
            center = points_stats.median(dim=0).values
            dist = torch.norm(points_stats - center, dim=-1)
            radius = torch.quantile(dist, float(self.nav3r_point_outlier_quantile))
            keep = dist <= radius
            if keep.any():
                points = points[keep]
                if weights is not None:
                    weights = weights[keep]

        if self.nav3r_max_points is not None and points.shape[0] > self.nav3r_max_points:
            if weights is not None and weights.shape[0] == points.shape[0]:
                keep_idx = torch.topk(
                    weights,
                    k=self.nav3r_max_points,
                    largest=True,
                    sorted=False,
                ).indices
            else:
                keep_idx = torch.linspace(
                    0,
                    points.shape[0] - 1,
                    steps=self.nav3r_max_points,
                    device=points.device,
                ).long()
            points = points[keep_idx]
            if weights is not None:
                weights = weights[keep_idx]

        return points, weights

    def _apply_hint_dropout(
        self, depth_hints: torch.Tensor, depth_masks: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            return depth_hints, depth_masks
        if self.nav3r_hint_dropout_prob <= 0:
            return depth_hints, depth_masks

        keep = (
            torch.rand(
                (depth_hints.shape[0], depth_hints.shape[1], 1, 1, 1),
                device=depth_hints.device,
            )
            > float(self.nav3r_hint_dropout_prob)
        ).to(depth_hints.dtype)
        depth_hints = depth_hints * keep
        depth_masks = depth_masks * keep.to(depth_masks.dtype)
        return depth_hints, depth_masks

    def _initialize_parameter_anchor(self) -> None:
        if self.anti_forgetting_weight <= 0:
            return
        if len(self._parameter_anchor) > 0:
            return

        anchor: Dict[str, torch.Tensor] = {}
        for name, param in self.net.named_parameters():
            if not param.requires_grad:
                continue
            if torch.is_floating_point(param):
                anchor_dtype = torch.float16
            else:
                anchor_dtype = param.dtype
            anchor[name] = param.detach().clone().to(dtype=anchor_dtype)
        self._parameter_anchor = anchor
        log.info(
            f"Initialized anti-forgetting parameter anchor for {len(self._parameter_anchor)} trainable tensors."
        )

    def _compute_anti_forgetting_loss(self) -> Optional[torch.Tensor]:
        if self.anti_forgetting_weight <= 0:
            return None
        if len(self._parameter_anchor) == 0:
            return None

        loss = torch.zeros((), device=self.device, dtype=torch.float32)
        count = 0
        for name, param in self.net.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self._parameter_anchor:
                continue
            anchor = self._parameter_anchor[name].to(
                device=param.device, dtype=param.dtype
            )
            loss = loss + torch.mean((param - anchor) ** 2)
            count += 1

        if count == 0:
            return None
        return loss / float(count)

    def _collect_gt_sparse_points(self, views: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        batch_size = views[0]["img"].shape[0]
        point_dtype = views[0]["pts3d"].dtype if "pts3d" in views[0] else views[0]["img"].dtype

        sparse_points_per_batch: List[torch.Tensor] = []
        for b_idx in range(batch_size):
            anchor_pair = self._select_anchor_pair_for_sample(
                views=views,
                batch_idx=b_idx,
            )
            anchor_indices = sorted(set(anchor_pair))
            points_list = []
            for a_idx in anchor_indices:
                pts3d = views[a_idx]["pts3d"][b_idx]
                valid = views[a_idx]["valid_mask"][b_idx].bool()
                if valid.any():
                    points_list.append(pts3d[valid])
            if len(points_list) == 0:
                points = torch.empty((0, 3), device=self.device, dtype=point_dtype)
            else:
                points, _ = self._merge_and_filter_sparse_points(points_list)
            sparse_points_per_batch.append(points)
        return sparse_points_per_batch

    def _get_nav3r_bridge(self) -> MVSplatPriorBridge:
        if self._nav3r_bridge is None:
            if not self.nav3r_mvsplat_ckpt:
                raise ValueError("nav3r_mvsplat_ckpt must be set when nav3r_prior_source='mvsplat'")
            self._nav3r_bridge = MVSplatPriorBridge(
                checkpoint_path=self.nav3r_mvsplat_ckpt,
                encoder_cfg_path=self.nav3r_mvsplat_encoder_cfg,
                device=self.device,
            )
        return self._nav3r_bridge

    def _collect_mvsplat_sparse_points(
        self, views: List[Dict[str, torch.Tensor]]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        batch_size = views[0]["img"].shape[0]
        bridge = self._get_nav3r_bridge()

        sparse_points_per_batch: List[torch.Tensor] = []
        point_weights_per_batch: List[torch.Tensor] = []
        for b_idx in range(batch_size):
            anchor0, anchor1 = self._select_anchor_pair_for_sample(
                views=views,
                batch_idx=b_idx,
            )
            image0 = ((views[anchor0]["img"][b_idx] + 1.0) / 2.0).clamp(0, 1)
            image1 = ((views[anchor1]["img"][b_idx] + 1.0) / 2.0).clamp(0, 1)
            pose0 = views[anchor0]["camera_pose"][b_idx]
            pose1 = views[anchor1]["camera_pose"][b_idx]
            k0 = views[anchor0]["camera_intrinsics"][b_idx]
            k1 = views[anchor1]["camera_intrinsics"][b_idx]

            prior = bridge.infer_sparse_prior(
                image0=image0,
                image1=image1,
                pose0_c2w=pose0,
                pose1_c2w=pose1,
                k0_pixel=k0,
                k1_pixel=k1,
                mvs_image_hw=self.nav3r_mvsplat_resolution,
                min_opacity=self.nav3r_min_point_weight,
                max_points=self.nav3r_max_points,
            )

            points_world, point_weights_opt = self._merge_and_filter_sparse_points(
                points_list=[prior["points_world"]],
                weights_list=[prior["point_weights"]],
            )
            if point_weights_opt is None:
                point_weights = torch.ones(
                    (points_world.shape[0],),
                    device=points_world.device,
                    dtype=points_world.dtype,
                )
            else:
                point_weights = point_weights_opt

            sparse_points_per_batch.append(points_world)
            point_weights_per_batch.append(point_weights)
        return sparse_points_per_batch, point_weights_per_batch

    def _build_nav3r_depth_hints(
        self, views: List[Dict[str, torch.Tensor]]
    ) -> Optional[torch.Tensor]:
        image_hw = tuple(views[0]["img"].shape[-2:])
        prior_source = self.nav3r_prior_source
        self._last_nav3r_prior_source = prior_source

        poses_c2w = torch.stack([view["camera_pose"] for view in views], dim=1)
        intrinsics = torch.stack([view["camera_intrinsics"] for view in views], dim=1)

        if prior_source == "none":
            return None

        if prior_source == "mvsplat":
            sparse_points, point_weights = self._collect_mvsplat_sparse_points(views)
            depth_hints, depth_masks = build_depth_hints_from_sparse_points_batch(
                sparse_points_per_batch=sparse_points,
                poses_c2w=poses_c2w,
                intrinsics=intrinsics,
                image_hw=image_hw,
                point_weights_per_batch=point_weights,
                min_weight=self.nav3r_min_point_weight,
            )
        else:
            sparse_points = self._collect_gt_sparse_points(views)
            depth_hints, depth_masks = build_depth_hints_from_sparse_points_batch(
                sparse_points_per_batch=sparse_points,
                poses_c2w=poses_c2w,
                intrinsics=intrinsics,
                image_hw=image_hw,
            )

        depth_hints, depth_masks = self._apply_hint_dropout(depth_hints, depth_masks)
        depth_hints = depth_hints.to(dtype=views[0]["img"].dtype)
        depth_masks = depth_masks.to(dtype=views[0]["img"].dtype)

        extra_channels = max(getattr(self.net, "in_chans", 3) - 3, 0)
        if extra_channels <= 0:
            return None
        if extra_channels == 1:
            return depth_hints
        return torch.cat([depth_hints, depth_masks], dim=2)

    def training_step(
        self, batch: List[Dict[str, torch.Tensor]], batch_idx: int
    ) -> torch.Tensor:
        views, preds, loss, loss_details = self.model_step(batch, self.train_criterion)

        if not isinstance(loss, (torch.Tensor, dict, type(None))):  # this will cause a lightning.fabric.utilities.exceptions.MisconfigurationException
            # log loss and the batch information to help debugging
            # use print instead of log because the logger only logs on rank 0, but this could happen on any rank
            print(f"Loss is not a tensor or dict but {type(loss)}, value: {loss}")
            print(f"Loss details: {loss_details}")
            print(f"Batch: {batch}")
            print(f"Batch index: {batch_idx}")
            print(f"Views: {views}")
            print(f"Preds: {preds}")
            loss = None  # set loss to None will still break the training loop in DDP, this is intended - we should fix the data to avoid nan loss in the first place
            return loss

        anti_forgetting_loss = self._compute_anti_forgetting_loss()
        if anti_forgetting_loss is not None:
            loss = loss + self.anti_forgetting_weight * anti_forgetting_loss
            self.log(
                "train/anti_forgetting_loss",
                anti_forgetting_loss,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            self.log(
                "train/anti_forgetting_weight",
                torch.tensor(self.anti_forgetting_weight, device=self.device),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )

        self.epoch_fraction = torch.tensor(self.trainer.current_epoch + batch_idx / self.trainer.num_training_batches, device=self.device)

        self.log("trainer/epoch", self.epoch_fraction, on_step=True, on_epoch=False, prog_bar=True)
        self.log("trainer/lr", self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()[0], on_step=True, on_epoch=False, prog_bar=True)
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        if self.use_nav3r:
            source_code = {"gt": 0.0, "mvsplat": 1.0, "none": 2.0}.get(
                self._last_nav3r_prior_source, -1.0
            )
            self.log(
                "train/nav3r_prior_source_code",
                torch.tensor(source_code, device=self.device),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            self.log(
                "train/nav3r_anchor_pairs",
                torch.tensor(float(self._last_nav3r_anchor_pairs), device=self.device),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            self.log(
                "train/nav3r_anchor_overlap",
                torch.tensor(float(self._last_nav3r_anchor_overlap), device=self.device),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )

        # log the details of the loss
        if loss_details is not None:
            for key, value in loss_details.items():
                self.log(f"train_detail_{key}", value, on_step=True, on_epoch=False, prog_bar=False)
                match = re.search(r'/(\d{1,2})$', key)
                if match:
                    stripped_key = key[:match.start()]
                    self.log(f"train/{stripped_key}", value, on_step=True, on_epoch=False, prog_bar=False)

        # Log the total number of samples seen so far
        batch_size = views[0]["img"].shape[0]
        self.train_total_samples_per_step(batch_size)  # aggregate across all GPUs
        self.train_total_samples += self.train_total_samples_per_step.compute()  # accumulate across all steps
        self.train_total_samples_per_step.reset()
        self.log("trainer/total_samples", self.train_total_samples, on_step=True, on_epoch=False, prog_bar=False)

        # Log the total number of images seen so far
        num_views = len(views)
        n_image_cur_step = batch_size * num_views
        self.train_total_images_per_step(n_image_cur_step)  # aggregate across all GPUs
        self.train_total_images += self.train_total_images_per_step.compute()  # accumulate across all steps
        self.train_total_images_per_step.reset()
        self.log("trainer/total_images", self.train_total_images, on_step=True, on_epoch=False, prog_bar=False)

        return loss

    def validation_step(
        self, batch: List[Dict[str, torch.Tensor]], batch_idx: int, dataloader_idx: int = 0,
    ) -> torch.Tensor:
        views, preds, loss, loss_details = self.model_step(batch, self.validation_criterion)

        # Extract the dataset name and batch size
        dataset_name = views[0]['dataset'][0]  # all views should have the same dataset name because we use "sequential" mode of CombinedLoader
        batch_size = views[0]["img"].shape[0]

        self.val_loss(loss)

        for key, value in loss_details.items():
            self.log(
                f"val_detail_{dataset_name}_{key}",
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                reduce_fx="mean",
                sync_dist=True,
                add_dataloader_idx=False,
                batch_size=batch_size,
            )
            match = re.search(r'/(\d{1,2})$', key)
            if match:
                stripped_key = key[:match.start()]
                self.log(f"val/{dataset_name}_{stripped_key}", value, on_step=False, on_epoch=True, prog_bar=False, reduce_fx="mean", sync_dist=True, add_dataloader_idx=False, batch_size=batch_size)

        loss_value = loss.detach().cpu().item()
        del loss, loss_details
        torch.cuda.empty_cache()

        del views, preds
        torch.cuda.empty_cache()

        return loss_value

    def on_validation_epoch_end(self) -> None:
        self.log("val/loss", self.val_loss, prog_bar=True)

        # if we dont do these, wandb for some reason cannot display the validation loss with them as the x-axis
        self.log("trainer/epoch", self.epoch_fraction, sync_dist=True)
        self.log("trainer/total_samples", self.train_total_samples.cpu().item(), sync_dist=True)
        self.log("trainer/total_images", self.train_total_images.cpu().item(), sync_dist=True)

    # def test_step(
    #     self, batch: List[Dict[str, torch.Tensor]], batch_idx: int
    # ) -> None:
    #     pass

    def configure_optimizers(self) -> Dict[str, Any]:
        trainable_params = [p for p in self.trainer.model.parameters() if p.requires_grad]
        optimizer = self.hparams.optimizer(params=trainable_params)

        if self.hparams.scheduler is not None:
            scheduler_config = self.hparams.scheduler

            # HACK: if the class is pl_bolts.optimizers.lr_scheduler.LinearWarmupCosineAnnealingLR,
            # both warmup_epochs and max_epochs should be scaled.
            # more specifically, max_epochs should be scaled to total number of steps that we will have during training,
            # and warmup_epochs should be scaled up proportionally.
            if scheduler_config.func is LinearWarmupCosineAnnealingLR:
                # Extract the keyword arguments from the partial object
                scheduler_kwargs = {k: v for k, v in scheduler_config.keywords.items()}
                original_warmup_epochs = scheduler_kwargs['warmup_epochs']
                original_max_epochs = scheduler_kwargs['max_epochs']

                total_steps = self.trainer.estimated_stepping_batches  # total number of total steps in all training epochs

                # Scale warmup_epochs and max_epochs
                scaled_warmup_epochs = int(original_warmup_epochs * total_steps / original_max_epochs)
                scaled_max_epochs = total_steps

                # Update the kwargs with scaled values
                scheduler_kwargs.update({
                    'warmup_epochs': scaled_warmup_epochs,
                    'max_epochs': scaled_max_epochs
                })

                # Re-initialize the scheduler with updated parameters
                scheduler = LinearWarmupCosineAnnealingLR(
                    optimizer=optimizer,
                    **scheduler_kwargs
                )
            else:
                scheduler = scheduler_config(optimizer=optimizer)

            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'name': 'train/lr',  # put lr inside train group in loggers
                    'scheduler': scheduler,
                    'interval': 'step' if scheduler_config.func is LinearWarmupCosineAnnealingLR else 'epoch',
                    'frequency': 1,
                }
            }

        return {"optimizer": optimizer}

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

        # Load pretrained weights if available and not resuming
        # note that if resume_from_checkpoint is set, the Trainer is responsible for actually loading the checkpoint
        # so we are only using resume_from_checkpoint as a check of whether we should load the pretrained weights
        if self.pretrained and not self.resume_from_checkpoint:
            self._load_pretrained_weights()

        if stage == "fit":
            self._initialize_parameter_anchor()

    def _load_pretrained_weights(self) -> None:
        log.info(f"Loading pretrained: {self.pretrained}")

        # Load state_dict based on file extension
        if self.pretrained.endswith('.safetensors'):
            state_dict = load_file(self.pretrained)
        elif self.pretrained.endswith('.pt') or self.pretrained.endswith('.ckpt'):
            checkpoint = torch.load(self.pretrained, map_location='cpu')
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
        else:
            raise ValueError(f"Unsupported model file format: {self.pretrained}")

        if isinstance(self.net, FlashDUSt3R):
            # if the model is FlashDUSt3R, use the weights of the first head only
            state_dict = self._update_ckpt_keys({'model': state_dict}, new_head_name='downstream_head', head_to_keep='downstream_head1', head_to_discard='downstream_head2')['model']
            self.net.load_state_dict(state_dict, strict=False)
        elif isinstance(self.net, STream3R):
            # if the checkpoint is also STream3R, load all weights
            log.info(f"Loading pretrained weights from {self.pretrained}")
            state_dict = self._adapt_state_dict_for_input_channels(state_dict)
            missing_keys, unexpected_keys = self.net.load_state_dict(state_dict, strict=False)
            log.info(f"Missing keys: {missing_keys}")
            log.info(f"Unexpected keys: {unexpected_keys}")

    def _adapt_state_dict_for_input_channels(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Adapt patch-embedding conv weights when checkpoint/model input channels differ.

        - source 3 -> target >3: keep RGB weights, zero-init extra channels.
        - source >target: keep leading target channels (RGB-first fallback).
        """
        model_state = self.net.state_dict()
        adapted = dict(state_dict)
        channel_overflow: Dict[str, torch.Tensor] = {}

        for key, target_tensor in model_state.items():
            if key not in adapted:
                continue
            source_tensor = adapted[key]
            if source_tensor.ndim != 4 or target_tensor.ndim != 4:
                continue
            if source_tensor.shape == target_tensor.shape:
                continue

            same_kernel = source_tensor.shape[0] == target_tensor.shape[0] and source_tensor.shape[2:] == target_tensor.shape[2:]
            need_expand_channels = source_tensor.shape[1] == 3 and target_tensor.shape[1] > 3
            need_trim_channels = source_tensor.shape[1] > target_tensor.shape[1]
            if same_kernel and need_expand_channels:
                expanded = torch.zeros_like(target_tensor)
                expanded[:, :3] = source_tensor
                adapted[key] = expanded
                log.info(
                    f"Expanded pretrained conv input channels for {key}: "
                    f"{tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}"
                )
            elif same_kernel and need_trim_channels:
                channel_overflow[key] = source_tensor[:, target_tensor.shape[1] :].clone()
                adapted[key] = source_tensor[:, : target_tensor.shape[1]]
                log.info(
                    f"Trimmed pretrained conv input channels for {key}: "
                    f"{tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}"
                )

        # Backward compatibility: old Nav3R checkpoints store RGB+hint together in
        # aggregator.patch_embed.*.proj.weight (e.g. [out, 5, k, k]). New architecture
        # separates hint channels into aggregator.hint_patch_embed.proj.weight.
        hint_weight_key = "aggregator.hint_patch_embed.proj.weight"
        if hint_weight_key in model_state and hint_weight_key not in adapted:
            candidate_keys = [
                "aggregator.patch_embed.patch_embed.proj.weight",
                "aggregator.patch_embed.proj.weight",
            ]
            for candidate in candidate_keys:
                overflow = channel_overflow.get(candidate)
                if overflow is None:
                    continue
                if overflow.shape == model_state[hint_weight_key].shape:
                    adapted[hint_weight_key] = overflow.to(
                        dtype=model_state[hint_weight_key].dtype
                    )
                    log.info(
                        "Recovered hint patch-embed weights from legacy packed input conv: "
                        f"{candidate} -> {hint_weight_key}, shape={tuple(overflow.shape)}"
                    )
                    break

        return adapted

    @staticmethod
    def _update_ckpt_keys(ckpt, new_head_name='downstream_head', head_to_keep='downstream_head1', head_to_discard='downstream_head2'):
        """Helper function to use the weights of a model with multiple heads in a model with a single head.
        specifically, keep only the weights of the first head and delete the weights of the second head.
        """
        new_ckpt = {'model': {}}

        for key, value in ckpt['model'].items():
            if key.startswith(head_to_keep):
                new_key = key.replace(head_to_keep, new_head_name)
                new_ckpt['model'][new_key] = value
            elif key.startswith(head_to_discard):
                continue
            else:
                new_ckpt['model'][key] = value

        return new_ckpt
