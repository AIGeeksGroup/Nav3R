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
from torch.optim.lr_scheduler import LambdaLR
from lightning import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from torchmetrics import MaxMetric, MeanMetric, MinMetric, SumMetric, Metric
from torchmetrics.aggregation import BaseAggregator
from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR

from stream3r.dust3r.model import FlashDUSt3R
from stream3r.models.stream3r import STream3R
from stream3r.utils import pylogger
from nav3r.bridge import (
    MVSplatPriorBridge,
    build_depth_hints_from_sparse_points_batch,
    perturb_camera_poses,
)
from nav3r.bridge.empirical_pose import (
    load_pose_residual_bank,
    perturb_camera_poses_empirical,
)
from nav3r.consistency import (
    depth_pose_to_world_points,
    depth_global_scale_loss,
    depth_scale_consistency_loss,
    deterministic_median,
    global_pose_consistency_loss,
    point_coverage_consistency_loss,
    surface_normal_consistency_loss,
)
from nav3r.training_controls import (
    ANCHOR_LOSS_MODES,
    parameter_anchor_loss,
    resolve_warmup_steps,
    scaled_submodule_parameter_groups,
    warmup_cosine_multiplier,
)
from nav3r.confidence import local_gate_calibration_loss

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
        pretrained_hint_gate_override: Optional[float] = None,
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
        nav3r_point_outlier_quantile: float = 0.99,
        nav3r_hint_dropout_prob: float = 0.2,
        nav3r_hint_confidence_mode: str = "binary",
        nav3r_mvsplat_ckpt: Optional[str] = None,
        nav3r_mvsplat_encoder_cfg: str = "mvsplat/config/model/encoder/costvolume_re10k.yaml",
        nav3r_mvsplat_resolution: Tuple[int, int] = (256, 256),
        nav3r_mvsplat_near: float = 0.5,
        nav3r_mvsplat_far: float = 20.0,
        nav3r_mvsplat_adaptive_depth: bool = False,
        nav3r_mvsplat_reference_baseline: float = 1.0,
        nav3r_mvsplat_depth_scale_min: float = 0.5,
        nav3r_mvsplat_depth_scale_max: float = 2.0,
        nav3r_mvsplat_depth_adaptation_lower_ratio: float = 0.0,
        nav3r_mvsplat_depth_adaptation_upper_ratio: float = float("inf"),
        nav3r_pose_noise_translation_std: float = 0.0,
        nav3r_pose_noise_rotation_deg_std: float = 0.0,
        nav3r_pose_noise_probability: float = 0.0,
        nav3r_pose_residual_bank: Optional[str] = None,
        nav3r_pose_residual_scale: float = 1.0,
        nav3r_pose_residual_sampling: str = "iid",
        nav3r_pose_uncertainty_fusion: bool = False,
        nav3r_pose_uncertainty_mass_preserving: bool = False,
        nav3r_pose_uncertainty_translation_reference: float = 0.626469722201914,
        nav3r_pose_uncertainty_rotation_reference_deg: float = 16.9579819781286,
        nav3r_pose_uncertainty_min_scale: float = 0.2,
        nav3r_global_pose_consistency_weight: float = 0.0,
        nav3r_pose_scale_drift_loss_weight: float = 0.0,
        nav3r_pose_global_scale_loss_weight: float = 0.0,
        nav3r_depth_scale_consistency_weight: float = 0.0,
        nav3r_depth_global_scale_weight: float = 0.0,
        nav3r_point_coverage_weight: float = 0.0,
        nav3r_surface_normal_weight: float = 0.0,
        nav3r_point_coverage_samples: int = 1024,
        nav3r_point_coverage_normalization: str = "evaluator",
        nav3r_point_coverage_direction: str = "completion",
        anti_forgetting_weight: float = 0.0,
        anti_forgetting_mode: str = "absolute",
        anti_forgetting_scale_floor: float = 1e-3,
        camera_head_lr_multiplier: float = 1.0,
        scheduler_warmup_fraction: Optional[float] = None,
        nav3r_local_gate_calibration_weight: float = 0.0,
        nav3r_local_gate_reliability_scale: float = 0.1,
        nav3r_local_gate_target_aggregation: str = "mean_pixel_reliability",
        scheduler_preserve_group_ratios: bool = False,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False, ignore=['net', 'train_criterion', 'validation_criterion'])

        self.net = net
        self.train_criterion = train_criterion
        self.validation_criterion = validation_criterion
        self.pretrained = pretrained
        self.pretrained_hint_gate_override = pretrained_hint_gate_override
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
        self.nav3r_hint_confidence_mode = nav3r_hint_confidence_mode
        self.nav3r_mvsplat_ckpt = nav3r_mvsplat_ckpt
        self.nav3r_mvsplat_encoder_cfg = nav3r_mvsplat_encoder_cfg
        self.nav3r_mvsplat_resolution = nav3r_mvsplat_resolution
        self.nav3r_mvsplat_near = nav3r_mvsplat_near
        self.nav3r_mvsplat_far = nav3r_mvsplat_far
        self.nav3r_mvsplat_adaptive_depth = nav3r_mvsplat_adaptive_depth
        self.nav3r_mvsplat_reference_baseline = nav3r_mvsplat_reference_baseline
        self.nav3r_mvsplat_depth_scale_min = nav3r_mvsplat_depth_scale_min
        self.nav3r_mvsplat_depth_scale_max = nav3r_mvsplat_depth_scale_max
        self.nav3r_mvsplat_depth_adaptation_lower_ratio = (
            nav3r_mvsplat_depth_adaptation_lower_ratio
        )
        self.nav3r_mvsplat_depth_adaptation_upper_ratio = (
            nav3r_mvsplat_depth_adaptation_upper_ratio
        )
        self.nav3r_pose_noise_translation_std = nav3r_pose_noise_translation_std
        self.nav3r_pose_noise_rotation_deg_std = nav3r_pose_noise_rotation_deg_std
        self.nav3r_pose_noise_probability = nav3r_pose_noise_probability
        self.nav3r_pose_residual_bank = nav3r_pose_residual_bank
        self.nav3r_pose_residual_scale = nav3r_pose_residual_scale
        self.nav3r_pose_residual_sampling = nav3r_pose_residual_sampling
        self.nav3r_pose_uncertainty_fusion = bool(
            nav3r_pose_uncertainty_fusion
        )
        self.nav3r_pose_uncertainty_mass_preserving = bool(
            nav3r_pose_uncertainty_mass_preserving
        )
        self.nav3r_pose_uncertainty_translation_reference = float(
            nav3r_pose_uncertainty_translation_reference
        )
        self.nav3r_pose_uncertainty_rotation_reference_deg = float(
            nav3r_pose_uncertainty_rotation_reference_deg
        )
        self.nav3r_pose_uncertainty_min_scale = float(
            nav3r_pose_uncertainty_min_scale
        )
        self.nav3r_global_pose_consistency_weight = nav3r_global_pose_consistency_weight
        self.nav3r_pose_scale_drift_loss_weight = nav3r_pose_scale_drift_loss_weight
        self.nav3r_pose_global_scale_loss_weight = nav3r_pose_global_scale_loss_weight
        self.nav3r_depth_scale_consistency_weight = nav3r_depth_scale_consistency_weight
        self.nav3r_depth_global_scale_weight = nav3r_depth_global_scale_weight
        self.nav3r_point_coverage_weight = nav3r_point_coverage_weight
        self.nav3r_surface_normal_weight = nav3r_surface_normal_weight
        self.nav3r_point_coverage_samples = nav3r_point_coverage_samples
        self.nav3r_point_coverage_normalization = nav3r_point_coverage_normalization
        self.nav3r_point_coverage_direction = nav3r_point_coverage_direction
        self._pose_residual_bank = (
            load_pose_residual_bank(
                nav3r_pose_residual_bank,
                sampling_mode=nav3r_pose_residual_sampling,
            )
            if nav3r_pose_residual_bank
            else None
        )
        self.anti_forgetting_weight = anti_forgetting_weight
        self.anti_forgetting_mode = anti_forgetting_mode
        self.anti_forgetting_scale_floor = anti_forgetting_scale_floor
        self.camera_head_lr_multiplier = camera_head_lr_multiplier
        self.scheduler_warmup_fraction = scheduler_warmup_fraction
        self.nav3r_local_gate_calibration_weight = nav3r_local_gate_calibration_weight
        self.nav3r_local_gate_reliability_scale = nav3r_local_gate_reliability_scale
        self.nav3r_local_gate_target_aggregation = (
            nav3r_local_gate_target_aggregation
        )
        self.scheduler_preserve_group_ratios = bool(scheduler_preserve_group_ratios)
        self._nav3r_bridge: Optional[MVSplatPriorBridge] = None
        self._parameter_anchor: Dict[str, torch.Tensor] = {}
        self._last_nav3r_prior_source: str = self.nav3r_prior_source
        self._last_nav3r_anchor_pairs: int = 1
        self._last_nav3r_anchor_overlap: float = 0.0
        self._last_nav3r_hint_confidence: float = 0.0
        self._last_nav3r_pose_uncertainty: Optional[torch.Tensor] = None
        self._last_nav3r_anchor_baseline: float = 0.0
        self._last_nav3r_depth_scale: float = 1.0
        self._last_nav3r_used_near: float = self.nav3r_mvsplat_near
        self._last_nav3r_used_far: float = self.nav3r_mvsplat_far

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
        pose_uncertainty: Optional[torch.Tensor] = None,
    ) -> Any:
        return self.net(
            views,
            depth_hints=depth_hints,
            pose_uncertainty=pose_uncertainty,
        )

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
        if self.nav3r_hint_confidence_mode not in {
            "binary",
            "continuous",
            "mask_confidence",
        }:
            raise ValueError(
                "nav3r_hint_confidence_mode must be 'binary', 'continuous', or "
                "'mask_confidence', got "
                f"{self.nav3r_hint_confidence_mode}"
            )
        if self.nav3r_pose_noise_translation_std < 0 or self.nav3r_pose_noise_rotation_deg_std < 0:
            raise ValueError("Nav3R pose-noise standard deviations must be non-negative")
        if not 0.0 <= self.nav3r_pose_noise_probability <= 1.0:
            raise ValueError("nav3r_pose_noise_probability must be in [0,1]")
        if self.nav3r_pose_residual_scale < 0:
            raise ValueError("nav3r_pose_residual_scale must be non-negative")
        if self.nav3r_pose_residual_sampling not in {"iid", "trajectory"}:
            raise ValueError(
                "nav3r_pose_residual_sampling must be 'iid' or 'trajectory'"
            )
        if self.nav3r_pose_uncertainty_translation_reference <= 0:
            raise ValueError(
                "nav3r_pose_uncertainty_translation_reference must be positive"
            )
        if self.nav3r_pose_uncertainty_rotation_reference_deg <= 0:
            raise ValueError(
                "nav3r_pose_uncertainty_rotation_reference_deg must be positive"
            )
        if not 0.0 <= self.nav3r_pose_uncertainty_min_scale <= 1.0:
            raise ValueError(
                "nav3r_pose_uncertainty_min_scale must be in [0,1]"
            )
        if self.nav3r_pose_uncertainty_fusion != bool(
            getattr(self.net.aggregator, "pose_uncertainty_fusion", False)
        ):
            raise ValueError(
                "model and aggregator pose-uncertainty fusion settings differ"
            )
        if self.nav3r_pose_uncertainty_mass_preserving != bool(
            getattr(
                self.net.aggregator,
                "pose_uncertainty_mass_preserving",
                False,
            )
        ):
            raise ValueError(
                "model and aggregator mass-preserving pose-uncertainty "
                "settings differ"
            )
        if (
            self.nav3r_pose_uncertainty_mass_preserving
            and not self.nav3r_pose_uncertainty_fusion
        ):
            raise ValueError(
                "nav3r_pose_uncertainty_mass_preserving requires "
                "nav3r_pose_uncertainty_fusion"
            )
        if self.nav3r_global_pose_consistency_weight < 0:
            raise ValueError("nav3r_global_pose_consistency_weight must be non-negative")
        if self.nav3r_pose_scale_drift_loss_weight < 0:
            raise ValueError("nav3r_pose_scale_drift_loss_weight must be non-negative")
        if self.nav3r_pose_global_scale_loss_weight < 0:
            raise ValueError("nav3r_pose_global_scale_loss_weight must be non-negative")
        if self.nav3r_depth_scale_consistency_weight < 0:
            raise ValueError("nav3r_depth_scale_consistency_weight must be non-negative")
        if self.nav3r_depth_global_scale_weight < 0:
            raise ValueError("nav3r_depth_global_scale_weight must be non-negative")
        if self.nav3r_point_coverage_weight < 0:
            raise ValueError("nav3r_point_coverage_weight must be non-negative")
        if self.nav3r_surface_normal_weight < 0:
            raise ValueError("nav3r_surface_normal_weight must be non-negative")
        if self.nav3r_point_coverage_samples < 32:
            raise ValueError("nav3r_point_coverage_samples must be at least 32")
        if self.nav3r_point_coverage_normalization not in {"origin_scale", "evaluator"}:
            raise ValueError(
                "nav3r_point_coverage_normalization must be 'origin_scale' or 'evaluator'"
            )
        if self.nav3r_point_coverage_direction not in {"completion", "bidirectional"}:
            raise ValueError(
                "nav3r_point_coverage_direction must be 'completion' or 'bidirectional'"
            )
        if self.anti_forgetting_mode not in ANCHOR_LOSS_MODES:
            raise ValueError(
                f"anti_forgetting_mode must be one of {sorted(ANCHOR_LOSS_MODES)}"
            )
        if self.anti_forgetting_scale_floor <= 0:
            raise ValueError("anti_forgetting_scale_floor must be positive")
        if self.camera_head_lr_multiplier <= 0:
            raise ValueError("camera_head_lr_multiplier must be positive")
        if self.scheduler_warmup_fraction is not None and not (
            0.0 <= self.scheduler_warmup_fraction < 1.0
        ):
            raise ValueError("scheduler_warmup_fraction must be in [0, 1)")
        if self.nav3r_local_gate_calibration_weight < 0:
            raise ValueError("nav3r_local_gate_calibration_weight must be non-negative")
        if self.nav3r_local_gate_reliability_scale <= 0:
            raise ValueError("nav3r_local_gate_reliability_scale must be positive")
        if self.nav3r_local_gate_target_aggregation not in {
            "mean_pixel_reliability",
            "patch_mean_error",
        }:
            raise ValueError(
                "nav3r_local_gate_target_aggregation must be "
                "'mean_pixel_reliability' or 'patch_mean_error'"
            )
        if self.scheduler_preserve_group_ratios and self.scheduler_warmup_fraction is None:
            raise ValueError(
                "scheduler_preserve_group_ratios requires scheduler_warmup_fraction"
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
            if not (0.0 < float(self.nav3r_mvsplat_near) < float(self.nav3r_mvsplat_far)):
                raise ValueError(
                    "Expected 0 < nav3r_mvsplat_near < nav3r_mvsplat_far, got "
                    f"{self.nav3r_mvsplat_near}, {self.nav3r_mvsplat_far}"
                )
            if self.nav3r_mvsplat_reference_baseline <= 0:
                raise ValueError("nav3r_mvsplat_reference_baseline must be positive")
            if not (
                0
                < self.nav3r_mvsplat_depth_scale_min
                <= self.nav3r_mvsplat_depth_scale_max
            ):
                raise ValueError(
                    "Expected 0 < nav3r_mvsplat_depth_scale_min <= "
                    "nav3r_mvsplat_depth_scale_max"
                )
            if not (
                0.0
                <= self.nav3r_mvsplat_depth_adaptation_lower_ratio
                < 1.0
                < self.nav3r_mvsplat_depth_adaptation_upper_ratio
            ):
                raise ValueError(
                    "Expected 0 <= nav3r_mvsplat_depth_adaptation_lower_ratio "
                    "< 1 < nav3r_mvsplat_depth_adaptation_upper_ratio"
                )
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
        self.val_loss.reset()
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
        pose_uncertainty = None
        if self.use_nav3r:
            depth_hints = self._build_nav3r_depth_hints(views)
            if self.nav3r_pose_uncertainty_fusion:
                pose_uncertainty = self._last_nav3r_pose_uncertainty

        preds = self.forward(
            views,
            depth_hints=depth_hints,
            pose_uncertainty=pose_uncertainty,
        )

        # Compute the loss in higher precision
        with torch.autocast(device_type=self.device.type, dtype=torch.float32):
            loss, loss_details = criterion(views, preds) if criterion is not None else None
            if loss is not None and (
                self.nav3r_global_pose_consistency_weight > 0
                or self.nav3r_depth_scale_consistency_weight > 0
                or self.nav3r_depth_global_scale_weight > 0
                or self.nav3r_point_coverage_weight > 0
                or self.nav3r_surface_normal_weight > 0
            ):
                pose_terms = global_pose_consistency_loss(
                    preds["pose_enc"],
                    torch.stack([view["camera_pose"] for view in views], dim=1),
                    scale_drift_weight=self.nav3r_pose_scale_drift_loss_weight,
                    global_scale_weight=self.nav3r_pose_global_scale_loss_weight,
                )
                scale_term = depth_scale_consistency_loss(
                    preds["depth"],
                    torch.stack([view["depthmap"] for view in views], dim=1),
                    torch.stack([view["valid_mask"] for view in views], dim=1),
                )
                global_depth_scale_term = depth_global_scale_loss(
                    preds["depth"],
                    torch.stack([view["depthmap"] for view in views], dim=1),
                    torch.stack([view["valid_mask"] for view in views], dim=1),
                )
                weighted_pose = (
                    self.nav3r_global_pose_consistency_weight * pose_terms["total"]
                )
                weighted_scale = (
                    self.nav3r_depth_scale_consistency_weight * scale_term
                )
                weighted_global_depth_scale = (
                    self.nav3r_depth_global_scale_weight * global_depth_scale_term
                )
                coverage_term = loss.new_zeros(())
                weighted_coverage = loss.new_zeros(())
                normal_term = loss.new_zeros(())
                weighted_normal = loss.new_zeros(())
                if (
                    self.nav3r_point_coverage_weight > 0
                    or self.nav3r_surface_normal_weight > 0
                ):
                    gt_world_points = torch.stack(
                        [view["pts3d"] for view in views], dim=1
                    ).float()
                    gt_poses = torch.stack(
                        [view["camera_pose"] for view in views], dim=1
                    ).float()
                    anchor_w2c = torch.linalg.inv(gt_poses[:, 0])
                    gt_anchor_points = torch.einsum(
                        "bij,bshwj->bshwi",
                        anchor_w2c[:, :3, :3],
                        gt_world_points,
                    ) + anchor_w2c[:, None, None, None, :3, 3]
                    reconstructed_points = depth_pose_to_world_points(
                        preds["depth"], preds["pose_enc"]
                    )
                    point_valid = torch.stack(
                        [view["valid_mask"] for view in views], dim=1
                    )
                    if self.nav3r_point_coverage_weight > 0:
                        coverage_term = point_coverage_consistency_loss(
                            reconstructed_points,
                            gt_anchor_points,
                            point_valid,
                            max_points=self.nav3r_point_coverage_samples,
                            normalization_mode=self.nav3r_point_coverage_normalization,
                            direction=self.nav3r_point_coverage_direction,
                        )
                        weighted_coverage = (
                            self.nav3r_point_coverage_weight * coverage_term
                        )
                    if self.nav3r_surface_normal_weight > 0:
                        normal_term = surface_normal_consistency_loss(
                            reconstructed_points, gt_anchor_points, point_valid
                        )
                        weighted_normal = self.nav3r_surface_normal_weight * normal_term
                loss = (
                    loss
                    + weighted_pose
                    + weighted_scale
                    + weighted_global_depth_scale
                    + weighted_coverage
                    + weighted_normal
                )
                if loss_details is None:
                    loss_details = {}
                loss_details.update(
                    {
                        "Nav3RConsistency_pose_translation/00": float(
                            pose_terms["translation"].detach()
                        ),
                        "Nav3RConsistency_pose_rotation/00": float(
                            pose_terms["rotation"].detach()
                        ),
                        "Nav3RConsistency_pose_scale_drift/00": float(
                            pose_terms["scale_drift"].detach()
                        ),
                        "Nav3RConsistency_pose_global_scale/00": float(
                            pose_terms["global_scale"].detach()
                        ),
                        "Nav3RConsistency_depth_scale/00": float(scale_term.detach()),
                        "Nav3RConsistency_depth_global_scale/00": float(
                            global_depth_scale_term.detach()
                        ),
                        "Nav3RConsistency_point_coverage/00": float(
                            coverage_term.detach()
                        ),
                        "Nav3RConsistency_surface_normal/00": float(
                            normal_term.detach()
                        ),
                        "Nav3RConsistency_weighted/00": float(
                            (
                                weighted_pose
                                + weighted_scale
                                + weighted_global_depth_scale
                                + weighted_coverage
                                + weighted_normal
                            ).detach()
                        ),
                    }
                )

            local_gate_for_loss = getattr(
                getattr(self.net, "aggregator", None),
                "last_hint_local_gate_for_loss",
                None,
            )
            if (
                loss is not None
                and self.nav3r_local_gate_calibration_weight > 0
                and depth_hints is not None
                and local_gate_for_loss is not None
            ):
                calibration_term = local_gate_calibration_loss(
                    depth_hints,
                    torch.stack([view["depthmap"] for view in views], dim=1),
                    local_gate_for_loss,
                    patch_size=int(self.net.aggregator.patch_size),
                    reliability_scale=self.nav3r_local_gate_reliability_scale,
                    target_aggregation=self.nav3r_local_gate_target_aggregation,
                )
                if calibration_term is not None:
                    weighted_calibration = (
                        self.nav3r_local_gate_calibration_weight * calibration_term
                    )
                    loss = loss + weighted_calibration
                    if loss_details is None:
                        loss_details = {}
                    loss_details.update(
                        {
                            "Nav3RConsistency_local_gate_calibration/00": float(
                                calibration_term.detach()
                            ),
                            "Nav3RConsistency_local_gate_calibration_weighted/00": float(
                                weighted_calibration.detach()
                            ),
                        }
                    )
            if getattr(self.net, "aggregator", None) is not None:
                self.net.aggregator.last_hint_local_gate_for_loss = None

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
                points = points[keep_w]
                weights = weights[keep_w]

        if points.shape[0] >= 64 and self.nav3r_point_outlier_quantile < 1.0:
            # quantile() only supports float32/float64; mixed precision may feed bf16/fp16 here.
            points_stats = points
            if points_stats.dtype not in (torch.float32, torch.float64):
                points_stats = points_stats.float()
            center = deterministic_median(points_stats, dim=0)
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
                anchor_dtype = (
                    torch.float32
                    if self.anti_forgetting_mode == "relative_rms"
                    else torch.float16
                )
            else:
                anchor_dtype = param.dtype
            anchor[name] = param.detach().clone().to(dtype=anchor_dtype)
        self._parameter_anchor = anchor
        log.info(
            "Initialized anti-forgetting parameter anchor for "
            f"{len(self._parameter_anchor)} trainable tensors "
            f"(mode={self.anti_forgetting_mode}, "
            f"scale_floor={self.anti_forgetting_scale_floor})."
        )

    def _compute_anti_forgetting_loss(self) -> Optional[torch.Tensor]:
        if self.anti_forgetting_weight <= 0:
            return None
        if len(self._parameter_anchor) == 0:
            return None

        return parameter_anchor_loss(
            self.net.named_parameters(),
            self._parameter_anchor,
            mode=self.anti_forgetting_mode,
            scale_floor=self.anti_forgetting_scale_floor,
        )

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
        anchor_baselines: List[float] = []
        depth_scales: List[float] = []
        used_nears: List[float] = []
        used_fars: List[float] = []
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
                near=self.nav3r_mvsplat_near,
                far=self.nav3r_mvsplat_far,
                adaptive_depth=self.nav3r_mvsplat_adaptive_depth,
                reference_baseline=self.nav3r_mvsplat_reference_baseline,
                depth_scale_min=self.nav3r_mvsplat_depth_scale_min,
                depth_scale_max=self.nav3r_mvsplat_depth_scale_max,
                depth_adaptation_lower_ratio=self.nav3r_mvsplat_depth_adaptation_lower_ratio,
                depth_adaptation_upper_ratio=self.nav3r_mvsplat_depth_adaptation_upper_ratio,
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
            anchor_baselines.append(float(prior["anchor_baseline"].detach().cpu()))
            depth_scales.append(float(prior["depth_scale"].detach().cpu()))
            used_nears.append(float(prior["used_near"].detach().cpu()))
            used_fars.append(float(prior["used_far"].detach().cpu()))
        if anchor_baselines:
            self._last_nav3r_anchor_baseline = sum(anchor_baselines) / len(anchor_baselines)
            self._last_nav3r_depth_scale = sum(depth_scales) / len(depth_scales)
            self._last_nav3r_used_near = sum(used_nears) / len(used_nears)
            self._last_nav3r_used_far = sum(used_fars) / len(used_fars)
        return sparse_points_per_batch, point_weights_per_batch

    def _build_nav3r_depth_hints(
        self, views: List[Dict[str, torch.Tensor]]
    ) -> Optional[torch.Tensor]:
        image_hw = tuple(views[0]["img"].shape[-2:])
        prior_source = self.nav3r_prior_source
        self._last_nav3r_prior_source = prior_source

        poses_c2w = torch.stack([view["camera_pose"] for view in views], dim=1)
        intrinsics = torch.stack([view["camera_intrinsics"] for view in views], dim=1)
        self._last_nav3r_pose_uncertainty = torch.zeros(
            poses_c2w.shape[0],
            poses_c2w.shape[1],
            2,
            device=poses_c2w.device,
            dtype=poses_c2w.dtype,
        )

        hint_views = views
        if self.training and self._pose_residual_bank is not None:
            perturbed = perturb_camera_poses_empirical(
                poses_c2w,
                self._pose_residual_bank,
                probability=self.nav3r_pose_noise_probability,
                residual_scale=self.nav3r_pose_residual_scale,
                keep_first=True,
                return_uncertainty=self.nav3r_pose_uncertainty_fusion,
            )
            if self.nav3r_pose_uncertainty_fusion:
                poses_c2w, self._last_nav3r_pose_uncertainty = perturbed
            else:
                poses_c2w = perturbed
            hint_views = [
                {**view, "camera_pose": poses_c2w[:, view_idx]}
                for view_idx, view in enumerate(views)
            ]
        elif self.training and (
            self.nav3r_pose_noise_translation_std > 0
            or self.nav3r_pose_noise_rotation_deg_std > 0
        ):
            perturbed = perturb_camera_poses(
                poses_c2w,
                translation_std=self.nav3r_pose_noise_translation_std,
                rotation_std_deg=self.nav3r_pose_noise_rotation_deg_std,
                probability=self.nav3r_pose_noise_probability,
                keep_first=True,
                return_uncertainty=self.nav3r_pose_uncertainty_fusion,
            )
            if self.nav3r_pose_uncertainty_fusion:
                poses_c2w, self._last_nav3r_pose_uncertainty = perturbed
            else:
                poses_c2w = perturbed
            hint_views = [
                {**view, "camera_pose": poses_c2w[:, view_idx]}
                for view_idx, view in enumerate(views)
            ]

        if prior_source == "none":
            return None

        if prior_source == "mvsplat":
            sparse_points, point_weights = self._collect_mvsplat_sparse_points(hint_views)
            depth_hints, depth_masks, depth_confidence = build_depth_hints_from_sparse_points_batch(
                sparse_points_per_batch=sparse_points,
                poses_c2w=poses_c2w,
                intrinsics=intrinsics,
                image_hw=image_hw,
                point_weights_per_batch=point_weights,
                min_weight=self.nav3r_min_point_weight,
                return_confidence=True,
            )
        else:
            sparse_points = self._collect_gt_sparse_points(hint_views)
            depth_hints, depth_masks, depth_confidence = build_depth_hints_from_sparse_points_batch(
                sparse_points_per_batch=sparse_points,
                poses_c2w=poses_c2w,
                intrinsics=intrinsics,
                image_hw=image_hw,
                return_confidence=True,
            )

        valid_confidence = depth_confidence[depth_masks]
        self._last_nav3r_hint_confidence = (
            float(valid_confidence.float().mean().detach().cpu())
            if valid_confidence.numel() > 0
            else 0.0
        )
        if self.nav3r_hint_confidence_mode == "binary":
            hint_aux = depth_masks
        elif self.nav3r_hint_confidence_mode == "continuous":
            hint_aux = depth_confidence
        else:
            hint_aux = torch.cat([depth_masks, depth_confidence], dim=2)
        depth_hints, hint_aux = self._apply_hint_dropout(depth_hints, hint_aux)
        depth_hints = depth_hints.to(dtype=views[0]["img"].dtype)
        hint_aux = hint_aux.to(dtype=views[0]["img"].dtype)

        extra_channels = max(getattr(self.net, "in_chans", 3) - 3, 0)
        if extra_channels <= 0:
            return None
        if extra_channels == 1:
            return depth_hints
        return torch.cat([depth_hints, hint_aux], dim=2)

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
            weighted_anti_forgetting_loss = (
                self.anti_forgetting_weight * anti_forgetting_loss
            )
            loss = loss + weighted_anti_forgetting_loss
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
            self.log(
                "train/anti_forgetting_weighted",
                weighted_anti_forgetting_loss,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )

        self.epoch_fraction = torch.tensor(self.trainer.current_epoch + batch_idx / self.trainer.num_training_batches, device=self.device)

        self.log("trainer/epoch", self.epoch_fraction, on_step=True, on_epoch=False, prog_bar=True)
        current_lrs = self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()
        self.log("trainer/lr", current_lrs[0], on_step=True, on_epoch=False, prog_bar=True)
        if len(current_lrs) > 1:
            self.log(
                "trainer/lr_camera",
                current_lrs[1],
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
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
            self.log(
                "train/nav3r_hint_confidence_mean",
                torch.tensor(self._last_nav3r_hint_confidence, device=self.device),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            local_gate_mean = getattr(
                getattr(self.net, "aggregator", None),
                "last_hint_local_gate_mean",
                None,
            )
            local_gate_coverage = getattr(
                getattr(self.net, "aggregator", None),
                "last_hint_local_gate_coverage",
                None,
            )
            if local_gate_mean is not None:
                self.log(
                    "train/nav3r_local_gate_mean",
                    local_gate_mean,
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
                )
            if local_gate_coverage is not None:
                self.log(
                    "train/nav3r_local_gate_coverage",
                    local_gate_coverage,
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
                )
            for attribute, metric_name in (
                (
                    "last_hint_local_gate_low_confidence_mean",
                    "train/nav3r_local_gate_low_confidence_mean",
                ),
                (
                    "last_hint_local_gate_high_confidence_mean",
                    "train/nav3r_local_gate_high_confidence_mean",
                ),
                (
                    "last_hint_local_confidence_gate_correlation",
                    "train/nav3r_local_confidence_gate_correlation",
                ),
            ):
                value = getattr(getattr(self.net, "aggregator", None), attribute, None)
                if value is not None:
                    self.log(
                        metric_name,
                        value,
                        on_step=True,
                        on_epoch=False,
                        prog_bar=False,
                    )
            if self._last_nav3r_prior_source == "mvsplat":
                for metric_name, metric_value in (
                    ("anchor_baseline", self._last_nav3r_anchor_baseline),
                    ("depth_scale", self._last_nav3r_depth_scale),
                    ("used_near", self._last_nav3r_used_near),
                    ("used_far", self._last_nav3r_used_far),
                ):
                    self.log(
                        f"train/nav3r_{metric_name}",
                        torch.tensor(metric_value, device=self.device),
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
        if self.camera_head_lr_multiplier == 1.0:
            optimizer_params = trainable_params
        else:
            optimizer_keywords = getattr(self.hparams.optimizer, "keywords", {})
            if "lr" not in optimizer_keywords:
                raise ValueError(
                    "Differential camera-head LR requires an optimizer partial with an explicit lr"
                )
            optimizer_params = scaled_submodule_parameter_groups(
                self.trainer.model,
                self.net.camera_head,
                base_lr=float(optimizer_keywords["lr"]),
                lr_multiplier=self.camera_head_lr_multiplier,
            )
        optimizer = self.hparams.optimizer(params=optimizer_params)
        optimizer_group_summary = [
            {
                "tensor_count": len(group["params"]),
                "parameter_count": sum(
                    parameter.numel() for parameter in group["params"]
                ),
                "lr": float(group["lr"]),
            }
            for group in optimizer.param_groups
        ]
        log.info(f"Optimizer parameter groups: {optimizer_group_summary}")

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
                if self.scheduler_warmup_fraction is None:
                    scaled_warmup_epochs = int(
                        original_warmup_epochs * total_steps / original_max_epochs
                    )
                else:
                    scaled_warmup_epochs = resolve_warmup_steps(
                        total_steps, self.scheduler_warmup_fraction
                    )
                scaled_max_epochs = total_steps

                log.info(
                    "Resolved step LR schedule: "
                    f"total_steps={total_steps}, "
                    f"warmup_steps={scaled_warmup_epochs}, "
                    f"camera_head_lr_multiplier={self.camera_head_lr_multiplier}"
                )

                if self.scheduler_preserve_group_ratios:
                    base_lr = float(optimizer.param_groups[0]["lr"])
                    warmup_start_factor = float(
                        scheduler_kwargs["warmup_start_lr"]
                    ) / base_lr
                    eta_min_factor = float(scheduler_kwargs["eta_min"]) / base_lr
                    if not 0.0 <= warmup_start_factor <= 1.0:
                        raise ValueError(
                            "scheduler warmup_start_lr must be in [0, base_lr] "
                            "when preserving group ratios"
                        )
                    if not 0.0 <= eta_min_factor <= 1.0:
                        raise ValueError(
                            "scheduler eta_min must be in [0, base_lr] when "
                            "preserving group ratios"
                        )
                    scheduler = LambdaLR(
                        optimizer,
                        lr_lambda=lambda step: warmup_cosine_multiplier(
                            step,
                            total_steps=scaled_max_epochs,
                            warmup_steps=scaled_warmup_epochs,
                            warmup_start_factor=warmup_start_factor,
                            eta_min_factor=eta_min_factor,
                        ),
                    )
                    log.info(
                        "Using group-ratio-preserving warmup/cosine schedule: "
                        f"warmup_start_factor={warmup_start_factor}, "
                        f"eta_min_factor={eta_min_factor}"
                    )
                else:
                    # Preserve historical absolute warmup/floor semantics.
                    scheduler_kwargs.update({
                        'warmup_epochs': scaled_warmup_epochs,
                        'max_epochs': scaled_max_epochs
                    })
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
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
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
            state_dict, source_prefix, overlap = self._select_pretrained_net_state_dict(
                state_dict
            )
            log.info(
                f"Selected pretrained prefix '{source_prefix}' with "
                f"{overlap}/{len(self.net.state_dict())} model tensors matched"
            )
            if overlap == 0:
                raise RuntimeError(
                    f"No STream3R tensors in pretrained checkpoint: {self.pretrained}"
                )
            state_dict = self._adapt_state_dict_for_input_channels(state_dict)
            missing_keys, unexpected_keys = self.net.load_state_dict(state_dict, strict=False)
            log.info(f"Missing keys: {missing_keys}")
            log.info(f"Unexpected keys: {unexpected_keys}")
            if self.pretrained_hint_gate_override is not None:
                hint_gate = getattr(self.net.aggregator, "hint_gate", None)
                if hint_gate is None:
                    raise ValueError(
                        "pretrained_hint_gate_override requires net.in_chans > 3"
                    )
                with torch.no_grad():
                    hint_gate.fill_(float(self.pretrained_hint_gate_override))
                log.info(
                    "Overrode loaded hint gate with "
                    f"{self.pretrained_hint_gate_override} "
                    f"(effective tanh scale {torch.tanh(hint_gate.detach()).item():.6f})"
                )

    def _select_pretrained_net_state_dict(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], str, int]:
        """Select and strip the wrapper prefix with the best STream3R key overlap."""
        model_keys = set(self.net.state_dict())
        prefixes = ("", "net.", "model.", "module.", "module.net.", "model.net.")
        best_prefix = ""
        best_overlap = -1
        best_state: Dict[str, torch.Tensor] = {}

        for prefix in prefixes:
            candidate = {
                (key[len(prefix) :] if prefix else key): value
                for key, value in state_dict.items()
                if not prefix or key.startswith(prefix)
            }
            overlap = len(model_keys.intersection(candidate))
            if overlap > best_overlap:
                best_prefix = prefix
                best_overlap = overlap
                best_state = candidate

        return best_state, best_prefix, max(best_overlap, 0)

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
            need_expand_channels = source_tensor.shape[1] < target_tensor.shape[1]
            need_trim_channels = source_tensor.shape[1] > target_tensor.shape[1]
            if same_kernel and need_expand_channels:
                expanded = torch.zeros_like(target_tensor)
                expanded[:, : source_tensor.shape[1]] = source_tensor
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
