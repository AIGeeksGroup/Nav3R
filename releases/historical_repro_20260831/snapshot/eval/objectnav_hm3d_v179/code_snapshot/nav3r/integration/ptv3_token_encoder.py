"""Official PTv3 loader and fixed-size 3D token adapter for navigation."""

from __future__ import annotations

from contextlib import nullcontext
import importlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn


OFFICIAL_PTV3_COMMIT = "3229e9b7de1770c8ad17c316f8e349982de509f8"


def _point_has(point: Any, key: str) -> bool:
    """Check a Point field without triggering addict.Dict auto-creation."""

    if isinstance(point, Mapping):
        return key in point
    return hasattr(point, key)


def _point_get(point: Any, key: str) -> Any:
    if isinstance(point, Mapping):
        return point[key]
    return getattr(point, key)


def load_official_ptv3_class(repository_root: str | Path):
    """Load ``PointTransformerV3`` from the detached official repository."""

    root = Path(repository_root).expanduser().resolve()
    if not (root / "model.py").is_file() or not (root / "serialization").is_dir():
        raise FileNotFoundError(
            f"{root} is not a detached PointTransformerV3 checkout (model.py/serialization missing)"
        )
    parent = str(root.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        module = importlib.import_module(f"{root.name}.model")
    except ImportError as exc:
        raise RuntimeError(
            "PTv3 runtime dependencies are incomplete. Install matching builds of "
            "spconv, torch-scatter, timm and addict on the GPU server; no local "
            "installation is required."
        ) from exc
    return module.PointTransformerV3


def numpy_ptv3_to_torch(
    point_dict: Mapping[str, Any],
    *,
    device: Optional[torch.device | str] = None,
) -> Dict[str, torch.Tensor]:
    """Convert a preprocessed NumPy dictionary without copying metadata into PTv3."""

    result = {
        "coord": torch.as_tensor(point_dict["coord"], dtype=torch.float32, device=device),
        "grid_coord": torch.as_tensor(
            point_dict["grid_coord"], dtype=torch.int32, device=device
        ),
        "feat": torch.as_tensor(point_dict["feat"], dtype=torch.float32, device=device),
        "batch": torch.as_tensor(point_dict["batch"], dtype=torch.long, device=device),
        "offset": torch.as_tensor(point_dict["offset"], dtype=torch.long, device=device),
    }
    confidence = point_dict.get("confidence_feature", point_dict.get("confidence"))
    if confidence is not None:
        result["confidence"] = torch.as_tensor(
            confidence, dtype=torch.float32, device=device
        ).reshape(-1)
    if "agent_coord" in point_dict:
        result["agent_coord"] = torch.as_tensor(
            point_dict["agent_coord"], dtype=torch.float32, device=device
        )
    auxiliary_dtypes = {
        "semantic_features": torch.float32,
        "observation_count": torch.float32,
        "age": torch.float32,
        "source_indices": torch.long,
    }
    for key, dtype in auxiliary_dtypes.items():
        if key in point_dict:
            result[key] = torch.as_tensor(point_dict[key], dtype=dtype, device=device)
    return result


class FixedTokenPool(nn.Module):
    """Turn variable-size PTv3 features into a masked fixed-size token sequence."""

    def __init__(self, num_tokens: int):
        super().__init__()
        if num_tokens < 1:
            raise ValueError("num_tokens must be positive")
        self.num_tokens = int(num_tokens)

    def forward(
        self,
        features: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2 or batch.ndim != 1 or len(features) != len(batch):
            raise ValueError(
                f"Expected features [N,C] and batch [N], got {features.shape}, {batch.shape}"
            )
        batch_size = int(batch.max().item()) + 1 if len(batch) else 0
        tokens = features.new_zeros((batch_size, self.num_tokens, features.shape[-1]))
        mask = torch.zeros(
            (batch_size, self.num_tokens), dtype=torch.bool, device=features.device
        )
        for batch_index in range(batch_size):
            current = features[batch == batch_index]
            point_count = len(current)
            if point_count == 0:
                continue
            valid_tokens = min(self.num_tokens, point_count)
            if point_count <= self.num_tokens:
                tokens[batch_index, :point_count] = current
                mask[batch_index, :point_count] = True
                continue
            # Contiguous groups preserve the serialized/local ordering created by
            # PTv3 and stay fully differentiable with respect to feature values.
            boundaries = torch.linspace(
                0, point_count, self.num_tokens + 1, device=features.device
            ).round().long()
            for token_index in range(self.num_tokens):
                start = int(boundaries[token_index].item())
                end = max(int(boundaries[token_index + 1].item()), start + 1)
                tokens[batch_index, token_index] = current[start:end].mean(dim=0)
            mask[batch_index, :valid_tokens] = True
        return tokens, mask


class PTV3TokenEncoder(nn.Module):
    """Encode a point batch with PTv3 and project it to Nav-R1 hidden tokens.

    ``backbone`` can be injected for CPU unit tests.  Production normally uses
    :meth:`from_official_repository`, which instantiates the encoder-only
    (``cls_mode=True``) detached PTv3.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        backbone_dim: int = 512,
        hidden_size: int = 768,
        num_tokens: int = 64,
        spatial_residual_num_tokens: Optional[int] = None,
        freeze_backbone: bool = False,
        restore_hierarchy_features: bool = False,
        hierarchy_merge_levels: int = 2,
        initial_fusion_scale: float = 0.01,
        deterministic_inference_seed: Optional[int] = None,
        retain_high_resolution_cache: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.pool = FixedTokenPool(num_tokens=num_tokens)
        self.spatial_residual_num_tokens = (
            int(num_tokens)
            if spatial_residual_num_tokens is None
            else int(spatial_residual_num_tokens)
        )
        if self.spatial_residual_num_tokens < 1:
            raise ValueError("spatial_residual_num_tokens must be positive")
        self.spatial_residual_pool = (
            None
            if self.spatial_residual_num_tokens == int(num_tokens)
            else FixedTokenPool(num_tokens=self.spatial_residual_num_tokens)
        )
        self.restore_hierarchy_features = bool(restore_hierarchy_features)
        self.hierarchy_merge_levels = int(hierarchy_merge_levels)
        self.deterministic_inference_seed = (
            None
            if deterministic_inference_seed is None
            else int(deterministic_inference_seed)
        )
        self.retain_high_resolution_cache = bool(retain_high_resolution_cache)
        if self.hierarchy_merge_levels < 0:
            raise ValueError("hierarchy_merge_levels must be non-negative")
        if not 0.0 < initial_fusion_scale < 1.0:
            raise ValueError("initial_fusion_scale must be strictly between 0 and 1")
        initial_gate_logit = math.log(
            float(initial_fusion_scale) / (1.0 - float(initial_fusion_scale))
        )
        self.fusion_gate_logit = nn.Parameter(torch.tensor(initial_gate_logit))
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )
        # Pretrained Sonata consumes geometry/color/normal features.  Keep
        # zplusm's confidence as a parallel local token bias instead of changing
        # the pretrained input width and invalidating the checkpoint.
        self.confidence_projector = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),
            nn.LayerNorm(hidden_size),
        )
        self.agent_coord_projector = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    @classmethod
    def from_official_repository(
        cls,
        repository_root: str | Path,
        *,
        hidden_size: int = 768,
        num_tokens: int = 64,
        spatial_residual_num_tokens: Optional[int] = None,
        freeze_backbone: bool = False,
        enable_flash: bool = False,
        patch_size: int = 128,
        initial_fusion_scale: float = 0.01,
        retain_high_resolution_cache: bool = False,
    ) -> "PTV3TokenEncoder":
        model_class = load_official_ptv3_class(repository_root)
        backbone = model_class(
            in_channels=6,
            enc_patch_size=(patch_size,) * 5,
            enable_flash=enable_flash,
            cls_mode=True,
        )
        return cls(
            backbone=backbone,
            backbone_dim=512,
            hidden_size=hidden_size,
            num_tokens=num_tokens,
            spatial_residual_num_tokens=spatial_residual_num_tokens,
            freeze_backbone=freeze_backbone,
            initial_fusion_scale=initial_fusion_scale,
            retain_high_resolution_cache=retain_high_resolution_cache,
        )

    @classmethod
    def from_sonata_pretrained(
        cls,
        *,
        checkpoint: str = "sonata",
        repo_id: str = "facebook/sonata",
        download_root: Optional[str | Path] = None,
        hidden_size: int = 768,
        num_tokens: int = 64,
        spatial_residual_num_tokens: Optional[int] = None,
        freeze_backbone: bool = True,
        enable_flash: bool = False,
        patch_size: int = 128,
        shuffle_orders: bool = False,
        deterministic_inference_seed: Optional[int] = 20260805,
        initial_fusion_scale: float = 0.01,
        retain_high_resolution_cache: bool = False,
    ) -> "PTV3TokenEncoder":
        try:
            import sonata
        except ImportError as exc:
            raise RuntimeError(
                "Sonata is not installed in this Python environment. Use the "
                "remote L40S setup script; do not install it on the local machine."
            ) from exc
        backbone = sonata.load(
            checkpoint,
            repo_id=repo_id,
            download_root=str(download_root) if download_root is not None else None,
            custom_config={
                "enc_mode": True,
                "traceable": True,
                "enable_flash": enable_flash,
                "enc_patch_size": [patch_size] * 5,
                # Sonata defaults this to True even in eval mode. That randomly
                # reassigns serialization orders to transformer blocks on every
                # forward pass, which makes cached frozen features and held-out
                # checkpoint selection non-reproducible. Training-time order
                # augmentation remains available through the explicit argument.
                "shuffle_orders": bool(shuffle_orders),
            },
        )
        return cls(
            backbone=backbone,
            # Sonata's documented two-level feature restoration concatenates
            # stage-3 (384), stage-4 (512), and stage-2 (192) features.
            backbone_dim=1088,
            hidden_size=hidden_size,
            num_tokens=num_tokens,
            spatial_residual_num_tokens=spatial_residual_num_tokens,
            freeze_backbone=freeze_backbone,
            restore_hierarchy_features=True,
            hierarchy_merge_levels=2,
            initial_fusion_scale=initial_fusion_scale,
            deterministic_inference_seed=deterministic_inference_seed,
            retain_high_resolution_cache=retain_high_resolution_cache,
        )

    def load_backbone_checkpoint(self, checkpoint_path: str | Path) -> Dict[str, Any]:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        cleaned = {}
        for key, value in state.items():
            for prefix in ("module.", "backbone.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
            cleaned[key] = value
        missing, unexpected = self.backbone.load_state_dict(cleaned, strict=False)
        return {"missing_keys": list(missing), "unexpected_keys": list(unexpected)}

    def encode_frozen_backbone(
        self, point_dict: Mapping[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """Encode and pool one fixed scene before trainable adapter layers.

        Sonata is frozen during adapter training.  Caching this boundary both
        avoids redundant sparse-convolution work and prevents tiny CUDA sparse
        kernel jitter from influencing held-out checkpoint selection.
        """
        # Pointcept wraps this mapping in a mutable ``Point`` object and several
        # serialization/pooling operators attach fields in-place.  Keep the
        # scene cache immutable: validation may encode the same reconstruction
        # before and after checkpoint restoration, and any mutation would make
        # those two measurements incomparable.
        backbone_input = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_dict.items()
        }
        seed = self.deterministic_inference_seed
        feature_device = backbone_input["feat"].device
        rng_devices = []
        if feature_device.type == "cuda":
            rng_devices = [
                feature_device.index
                if feature_device.index is not None
                else torch.cuda.current_device()
            ]
        rng_context = (
            torch.random.fork_rng(devices=rng_devices, enabled=True)
            if seed is not None
            else nullcontext()
        )
        # Sonata's CUDA path contains stochastic order machinery outside normal
        # eval-mode modules. Fork and restore RNG state around the frozen
        # backbone so each scene is bitwise reproducible and resume order cannot
        # change cached features or downstream checkpoint selection.
        with rng_context:
            if seed is not None:
                torch.manual_seed(seed)
                if feature_device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
            encoded = self.backbone(backbone_input)
        if not _point_has(encoded, "feat") or not _point_has(encoded, "batch"):
            raise TypeError("PTv3 backbone must return an object with .feat and .batch")
        encoded_feat = _point_get(encoded, "feat")
        encoded_batch = _point_get(encoded, "batch")
        restored_levels = 0
        restored_order = None
        if self.restore_hierarchy_features:
            encoded_feat, encoded_batch, restored_levels = (
                self._restore_sonata_hierarchy(encoded, self.hierarchy_merge_levels)
            )
            # Hierarchy restoration returns features in the caller's raw input
            # order. FixedTokenPool groups contiguous rows, so an otherwise
            # equivalent point permutation would change the navigation tokens.
            # Canonicalize with a Morton (Z-order) space-filling curve before
            # pooling.  Unlike plain XYZ lexicographic sorting, contiguous
            # Morton ranges remain spatially local instead of averaging whole
            # cross-scene slabs into a single navigation token.
            raw_grid_coord = point_dict.get("grid_coord")
            if raw_grid_coord is not None and len(raw_grid_coord) == len(encoded_feat):
                restored_order = self._stable_spatial_order(
                    raw_grid_coord, encoded_batch
                )
                encoded_feat = encoded_feat[restored_order]
                encoded_batch = encoded_batch[restored_order]
        pooled, mask = self.pool(encoded_feat, encoded_batch)
        spatial_pooled = spatial_mask = None
        if self.spatial_residual_pool is not None:
            spatial_pooled, spatial_mask = self.spatial_residual_pool(
                encoded_feat, encoded_batch
            )
        raw_confidence = point_dict.get("confidence")
        if restored_levels and raw_confidence is not None:
            encoded_confidence = raw_confidence.reshape(-1, 1)
            if restored_order is not None:
                encoded_confidence = encoded_confidence[restored_order]
        else:
            encoded_confidence = self._map_values_to_encoded(encoded, raw_confidence)
        pooled_confidence = None
        if encoded_confidence is not None:
            pooled_confidence, _ = self.pool(encoded_confidence, encoded_batch)
        spatial_pooled_confidence = None
        if (
            encoded_confidence is not None
            and self.spatial_residual_pool is not None
        ):
            spatial_pooled_confidence, _ = self.spatial_residual_pool(
                encoded_confidence, encoded_batch
            )
        raw_agent_coord = point_dict.get("agent_coord")
        if restored_levels and raw_agent_coord is not None:
            encoded_agent_coord = raw_agent_coord
            if restored_order is not None:
                encoded_agent_coord = encoded_agent_coord[restored_order]
        else:
            encoded_agent_coord = self._map_values_to_encoded(encoded, raw_agent_coord)
        pooled_agent_coord = None
        token_locs = None
        if encoded_agent_coord is not None:
            pooled_agent_coord, _ = self.pool(encoded_agent_coord, encoded_batch)
            token_locs = pooled_agent_coord
        elif _point_has(encoded, "coord"):
            # Random/detached PTv3 smoke tests may not carry the auxiliary
            # agent-frame coordinate.  Its output coordinate is still a useful
            # fallback, whereas Sonata production inputs always take the branch
            # above so centered pretraining coordinates cannot leak into MTU3D.
            token_locs, _ = self.pool(_point_get(encoded, "coord"), encoded_batch)
        spatial_pooled_agent_coord = None
        spatial_token_locs = None
        if self.spatial_residual_pool is not None:
            if encoded_agent_coord is not None:
                spatial_pooled_agent_coord, _ = self.spatial_residual_pool(
                    encoded_agent_coord, encoded_batch
                )
                spatial_token_locs = spatial_pooled_agent_coord
            elif _point_has(encoded, "coord"):
                spatial_token_locs, _ = self.spatial_residual_pool(
                    _point_get(encoded, "coord"), encoded_batch
                )
        if token_locs is None:
            raise ValueError(
                "PTv3 output has no token locations. Supply agent_coord in the "
                "input (required for the checkpoint-compatible MTU3D bridge)."
            )
        cache: Dict[str, Any] = {
            "pooled_backbone_features": pooled,
            "point_token_mask": mask,
            "point_token_locs": token_locs,
            "encoded_point_count": torch.bincount(encoded_batch),
            "hierarchy_levels_restored": restored_levels,
            "backbone_feature_dim": int(encoded_feat.shape[-1]),
        }
        if pooled_confidence is not None:
            cache["pooled_confidence"] = pooled_confidence
        if pooled_agent_coord is not None:
            cache["pooled_agent_coord"] = pooled_agent_coord
        if spatial_pooled is not None:
            cache["spatial_pooled_backbone_features"] = spatial_pooled
            cache["spatial_point_token_mask"] = spatial_mask
            cache["spatial_point_token_locs"] = spatial_token_locs
        if spatial_pooled_confidence is not None:
            cache["spatial_pooled_confidence"] = spatial_pooled_confidence
        if spatial_pooled_agent_coord is not None:
            cache["spatial_pooled_agent_coord"] = spatial_pooled_agent_coord
        if self.retain_high_resolution_cache:
            if encoded_agent_coord is None:
                raise ValueError(
                    "High-resolution PTv3 cache requires agent_coord aligned "
                    "with every restored backbone feature"
                )
            # Keep the official Sonata feature restored to the input voxel
            # scale.  Float16 halves the persistent memory footprint while the
            # trainable projector promotes values back to its parameter dtype.
            # Candidate binding happens before MTU3D attention, so these flat
            # tensors are never expanded to a global Q-by-N attention matrix.
            cache.update(
                {
                    "highres_backbone_features": encoded_feat.to(torch.float16),
                    "highres_point_batch": encoded_batch,
                    "highres_point_locs": encoded_agent_coord,
                    "highres_cache_dtype": "float16",
                }
            )
            if encoded_confidence is not None:
                cache["highres_confidence"] = encoded_confidence
            auxiliary_fields = {
                "semantic_features": "highres_semantic_features",
                "observation_count": "highres_observation_count",
                "age": "highres_age",
            }
            for source, destination in auxiliary_fields.items():
                raw_value = point_dict.get(source)
                if raw_value is None:
                    continue
                if restored_levels:
                    encoded_value = raw_value
                    if restored_order is not None:
                        encoded_value = encoded_value[restored_order]
                else:
                    encoded_value = self._map_values_to_encoded(encoded, raw_value)
                if encoded_value is None or len(encoded_value) != len(encoded_feat):
                    raise ValueError(
                        f"{source} is not aligned with restored PTv3 features"
                    )
                cache[destination] = encoded_value.to(torch.float16)
        return cache

    def project_backbone_cache(
        self, cache: Mapping[str, Any]
    ) -> Dict[str, torch.Tensor]:
        """Apply only the trainable adapter layers to a frozen scene cache."""

        pooled = cache["pooled_backbone_features"]
        mask = cache["point_token_mask"]
        token_locs = cache["point_token_locs"]
        tokens = self.projector(pooled)
        pooled_confidence = cache.get("pooled_confidence")
        if pooled_confidence is not None:
            tokens = tokens + self.confidence_projector(pooled_confidence)
        pooled_agent_coord = cache.get("pooled_agent_coord")
        if pooled_agent_coord is not None:
            tokens = tokens + self.agent_coord_projector(pooled_agent_coord)
        spatial_tokens = tokens
        spatial_mask = mask
        spatial_token_locs = token_locs
        spatial_pooled = cache.get("spatial_pooled_backbone_features")
        if spatial_pooled is not None:
            spatial_tokens = self.projector(spatial_pooled)
            spatial_confidence = cache.get("spatial_pooled_confidence")
            if spatial_confidence is not None:
                spatial_tokens = spatial_tokens + self.confidence_projector(
                    spatial_confidence
                )
            spatial_agent_coord = cache.get("spatial_pooled_agent_coord")
            if spatial_agent_coord is not None:
                spatial_tokens = spatial_tokens + self.agent_coord_projector(
                    spatial_agent_coord
                )
            spatial_mask = cache["spatial_point_token_mask"]
            spatial_token_locs = cache["spatial_point_token_locs"]
        spatial_tokens = spatial_tokens * spatial_mask.unsqueeze(-1).to(
            spatial_tokens.dtype
        )
        spatial_token_locs = spatial_token_locs * spatial_mask.unsqueeze(-1).to(
            spatial_token_locs.dtype
        )
        fusion_scale = torch.sigmoid(self.fusion_gate_logit).to(tokens.dtype)
        tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)
        token_locs = token_locs * mask.unsqueeze(-1).to(token_locs.dtype)
        return {
            "point_tokens": tokens,
            "point_token_mask": mask,
            "point_token_locs": token_locs,
            "spatial_point_tokens": spatial_tokens,
            "spatial_point_token_mask": spatial_mask,
            "spatial_point_token_locs": spatial_token_locs,
            "encoded_point_count": cache["encoded_point_count"],
            "hierarchy_levels_restored": cache["hierarchy_levels_restored"],
            "backbone_feature_dim": cache["backbone_feature_dim"],
            "fusion_scale": fusion_scale,
        }

    def forward(self, point_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.project_backbone_cache(self.encode_frozen_backbone(point_dict))

    @staticmethod
    def _stable_spatial_order(
        grid_coord: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        """Return deterministic batch/Morton point order.

        Coordinates are translated independently per batch before their bits
        are interleaved.  The 21-bit bound fills at most 63 signed-int64 bits
        and covers more than 40 km at the production 2 cm grid size.
        """

        if grid_coord.ndim != 2 or grid_coord.shape[1] != 3:
            raise ValueError(f"grid_coord must be [N,3], got {grid_coord.shape}")
        if batch.ndim != 1 or len(batch) != len(grid_coord):
            raise ValueError(
                f"batch must be [N] aligned with grid_coord, got {batch.shape}"
            )
        coordinates = grid_coord.to(torch.int64)
        ordered_batches = []
        for batch_index in torch.unique(batch, sorted=True):
            members = torch.nonzero(batch == batch_index, as_tuple=False).flatten()
            local = coordinates[members]
            local = local - local.amin(dim=0, keepdim=True)
            if local.numel() and int(local.max().item()) >= (1 << 21):
                raise ValueError(
                    "grid_coord span exceeds the 21-bit Morton ordering bound"
                )
            morton = torch.zeros(len(local), dtype=torch.int64, device=local.device)
            for bit in range(21):
                for axis in range(3):
                    morton |= ((local[:, axis] >> bit) & 1) << (3 * bit + axis)
            ordered_batches.append(members[torch.argsort(morton, stable=True)])
        if not ordered_batches:
            return torch.empty(0, dtype=torch.long, device=batch.device)
        return torch.cat(ordered_batches)

    @staticmethod
    def _restore_sonata_hierarchy(
        encoded: Any,
        merge_levels: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Map Sonata features back using its documented inference recipe.

        The first two inverse-pooling levels concatenate skip and deep features;
        remaining levels only propagate that multi-scale representation.  This
        restores enough spatial samples to produce 64 real navigation tokens
        instead of padding the very sparse deepest encoder output.
        """

        current = encoded
        features = _point_get(current, "feat")
        levels = 0
        while _point_has(current, "pooling_inverse") and _point_has(
            current, "pooling_parent"
        ):
            inverse = _point_get(current, "pooling_inverse").long()
            parent = _point_get(current, "pooling_parent")
            propagated = features[inverse]
            if levels < merge_levels:
                propagated = torch.cat(
                    (_point_get(parent, "feat"), propagated), dim=-1
                )
            features = propagated
            current = parent
            levels += 1
        if levels == 0:
            raise RuntimeError(
                "Sonata hierarchy restoration was requested, but traceable "
                "pooling_parent/pooling_inverse fields are absent"
            )
        return features, _point_get(current, "batch"), levels

    @staticmethod
    def _map_values_to_encoded(
        encoded: Any,
        values: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Average raw-point auxiliary values into the deepest PTv3 voxels."""

        if values is None:
            return None
        encoded_feat = _point_get(encoded, "feat")
        values = values.to(encoded_feat.device)
        if values.ndim == 1:
            values = values.unsqueeze(-1)
        values = values.reshape(values.shape[0], -1)
        inverses = []
        current = encoded
        while _point_has(current, "pooling_inverse") and _point_has(
            current, "pooling_parent"
        ):
            inverses.append(_point_get(current, "pooling_inverse").long())
            current = _point_get(current, "pooling_parent")
        if inverses:
            mapping = inverses[-1]
            for inverse in reversed(inverses[:-1]):
                mapping = inverse[mapping]
        elif len(values) == len(encoded_feat):
            mapping = torch.arange(len(values), device=values.device)
        else:
            return None
        if len(mapping) != len(values):
            return None
        output_count = len(encoded_feat)
        sums = values.new_zeros((output_count, values.shape[1]))
        counts = values.new_zeros((output_count, 1))
        sums.scatter_add_(0, mapping[:, None].expand_as(values), values)
        counts.scatter_add_(0, mapping[:, None], values.new_ones((len(values), 1)))
        return sums / counts.clamp_min(1.0)
