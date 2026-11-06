"""Independent PTv3 point memory for a frozen MTU3D model.

The earlier bridge appended scene tokens to MTU3D's ``mv`` memory or changed
logits after the model.  This module instead injects an explicitly separate
point-memory cross-attention update after the last two MTU3D encoder layers.
The pretrained MTU3D attention tensors are copied as immutable buffers and
only rank-r LoRA deltas, point-position/type embeddings, and zero-initialized
signed safety gates are optimized.  Consequently:

* no PTv3 token is appended to ``mv``;
* the Sonata/PTv3 backbone and every original MTU3D parameter stay frozen;
* public step-0 output is exactly the original MTU3D output;
* an ungated raw branch provides gradients while the public gate starts at 0;
* an empty point mask is exactly equivalent to the baseline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_bridge import FixedLogitCalibrator
from .ptv3_token_encoder import PTV3TokenEncoder


def _copy_buffer(module: nn.Module, name: str, value: Optional[torch.Tensor]) -> None:
    module.register_buffer(
        name,
        None if value is None else value.detach().clone(),
        persistent=True,
    )


class FrozenBaseLoRAPointCrossAttention(nn.Module):
    """Point cross-attention initialized from one frozen MTU3D ``mv`` layer."""

    def __init__(
        self,
        source_cross_attention: nn.Module,
        *,
        rank: int = 8,
        alpha: float = 8.0,
        coordinate_scale_m: float = 10.0,
        local_radius_m: float = 2.0,
    ) -> None:
        super().__init__()
        source_attn = source_cross_attention.multihead_attn
        if source_attn.in_proj_weight is None:
            raise ValueError("MTU3D attention must use a combined Q/K/V projection")
        self.hidden_size = int(source_attn.embed_dim)
        self.num_heads = int(source_attn.num_heads)
        if self.hidden_size % self.num_heads:
            raise ValueError("Attention hidden size must be divisible by head count")
        if rank < 1 or rank > self.hidden_size:
            raise ValueError("LoRA rank must be in [1, hidden_size]")
        if alpha <= 0 or coordinate_scale_m <= 0 or local_radius_m <= 0:
            raise ValueError(
                "LoRA alpha, coordinate scale and local radius must be positive"
            )
        self.rank = int(rank)
        self.lora_scale = float(alpha) / float(rank)
        self.coordinate_scale_m = float(coordinate_scale_m)
        self.local_radius_m = float(local_radius_m)
        self.head_dim = self.hidden_size // self.num_heads

        qkv_weight = source_attn.in_proj_weight.detach().chunk(3, dim=0)
        qkv_bias = (
            (None, None, None)
            if source_attn.in_proj_bias is None
            else source_attn.in_proj_bias.detach().chunk(3, dim=0)
        )
        for name, value in zip(("q", "k", "v"), qkv_weight):
            _copy_buffer(self, f"base_{name}_weight", value)
        for name, value in zip(("q", "k", "v"), qkv_bias):
            _copy_buffer(self, f"base_{name}_bias", value)
        _copy_buffer(self, "base_o_weight", source_attn.out_proj.weight)
        _copy_buffer(self, "base_o_bias", source_attn.out_proj.bias)
        _copy_buffer(self, "base_norm_weight", source_cross_attention.norm.weight)
        _copy_buffer(self, "base_norm_bias", source_cross_attention.norm.bias)
        self.norm_eps = float(source_cross_attention.norm.eps)

        for projection in ("q", "k", "v", "o"):
            a = nn.Parameter(torch.empty(self.rank, self.hidden_size))
            b = nn.Parameter(torch.zeros(self.hidden_size, self.rank))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5.0))
            setattr(self, f"lora_{projection}_a", a)
            setattr(self, f"lora_{projection}_b", b)

        self.point_type_embedding = nn.Parameter(torch.zeros(self.hidden_size))
        self.query_position = nn.Linear(3, self.hidden_size)
        self.point_position = nn.Linear(3, self.hidden_size)
        nn.init.normal_(self.query_position.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.point_position.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.query_position.bias)
        nn.init.zeros_(self.point_position.bias)
        # softplus(-2.25) ~= 0.1: a weak metric-locality prior, learned from
        # training scenes only. It never sees target coordinates.
        self.log_distance_penalty = nn.Parameter(torch.tensor(-2.25))
        # A signed gate has an exact zero and a non-zero derivative at step 0.
        self.gate_raw = nn.Parameter(torch.zeros(()))

    def _weight(self, projection: str) -> torch.Tensor:
        base = getattr(self, f"base_{projection}_weight")
        a = getattr(self, f"lora_{projection}_a")
        b = getattr(self, f"lora_{projection}_b")
        return base + self.lora_scale * (b @ a)

    def _split_heads(self, value: torch.Tensor) -> torch.Tensor:
        batch, length, _ = value.shape
        return value.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        *,
        point_tokens: torch.Tensor,
        point_valid: torch.Tensor,
        query_locs: torch.Tensor,
        point_locs: torch.Tensor,
        query_valid: torch.Tensor,
        gate_mode: str,
    ) -> torch.Tensor:
        if query.ndim != 3 or point_tokens.ndim != 3:
            raise ValueError("Query and point memory must be [B,N,C] tensors")
        if query.shape[0] != point_tokens.shape[0]:
            raise ValueError("Query and point memory batch sizes differ")
        if query.shape[-1] != self.hidden_size or point_tokens.shape[-1] != self.hidden_size:
            raise ValueError("Point-memory hidden size does not match MTU3D")
        if point_valid.shape != point_tokens.shape[:2]:
            raise ValueError("Point validity mask does not match point tokens")
        if query_valid.shape != query.shape[:2]:
            raise ValueError("Query validity mask does not match MTU3D candidates")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("Aligned point-frame query locations are required")
        if point_locs.shape != (*point_tokens.shape[:2], 3):
            raise ValueError("Point token locations must be [B,T,3]")
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"Unknown point-memory gate mode: {gate_mode}")

        point_valid = point_valid.bool()
        query_valid = query_valid.bool()
        # Padding values are explicitly sanitized before any projection. This
        # prevents 0*NaN propagation in the exact-baseline/no-point branches.
        point_tokens = torch.nan_to_num(point_tokens) * point_valid.unsqueeze(-1)
        point_locs = torch.nan_to_num(point_locs) * point_valid.unsqueeze(-1)
        query_locs = torch.nan_to_num(query_locs[..., :3]) * query_valid.unsqueeze(-1)
        coordinate_denominator = self.coordinate_scale_m
        query_metric = (query_locs / coordinate_denominator).clamp(-5.0, 5.0)
        point_metric = (point_locs / coordinate_denominator).clamp(-5.0, 5.0)

        q_input = query + self.query_position(query_metric)
        k_input = (
            point_tokens
            + self.point_position(point_metric)
            + self.point_type_embedding.view(1, 1, -1)
        )
        q = F.linear(q_input, self._weight("q"), self.base_q_bias)
        k = F.linear(k_input, self._weight("k"), self.base_k_bias)
        v = F.linear(point_tokens, self._weight("v"), self.base_v_bias)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        metric_distance = torch.cdist(query_locs.float(), point_locs.float()).to(
            dtype=scores.dtype
        )
        local_point_valid = (
            point_valid[:, None, :]
            & (metric_distance <= self.local_radius_m)
        )
        distance_penalty = F.softplus(self.log_distance_penalty).to(scores.dtype)
        scores = scores - distance_penalty * metric_distance.unsqueeze(1)
        scores = scores.masked_fill(
            local_point_valid[:, None, :, :].logical_not(), -1.0e4
        )
        attention = torch.softmax(scores, dim=-1)
        attention = attention * local_point_valid[:, None, :, :].to(
            attention.dtype
        )
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        context = torch.matmul(attention, v)
        context = context.transpose(1, 2).contiguous().reshape_as(query)
        update = F.linear(context, self._weight("o"), self.base_o_bias)
        normalized = F.layer_norm(
            query + update,
            (self.hidden_size,),
            self.base_norm_weight,
            self.base_norm_bias,
            self.norm_eps,
        )
        query_has_local_points = local_point_valid.any(dim=-1, keepdim=True)
        delta = (normalized - query) * query_has_local_points.to(query.dtype)
        delta = delta * query_valid.unsqueeze(-1).to(query.dtype)
        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(query.dtype)
        return query + gate * delta

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)


class MTU3DLastTwoLayerPointMemory(nn.Module):
    """Apply independent point memory after MTU3D's last two encoder layers."""

    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        rank: int = 8,
        alpha: float = 8.0,
        layer_indices: Sequence[int] = (2, 3),
        local_radius_m: float = 2.0,
    ) -> None:
        super().__init__()
        layers = navigation_model.unified_encoder.unified_encoder
        indices = tuple(int(index) for index in layer_indices)
        if len(indices) != 2 or len(set(indices)) != 2:
            raise ValueError("Exactly two distinct MTU3D layer indices are required")
        if min(indices) < 0 or max(indices) >= len(layers):
            raise ValueError("Point-memory layer index is outside MTU3D")
        self.layer_indices = indices
        modules = {}
        for index in indices:
            source = layers[index].memory2ca.get("mv")
            if source is None:
                raise ValueError(f"MTU3D layer {index} has no mv cross-attention")
            modules[str(index)] = FrozenBaseLoRAPointCrossAttention(
                source,
                rank=rank,
                alpha=alpha,
                local_radius_m=local_radius_m,
            )
        self.layers = nn.ModuleDict(modules)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.local_radius_m = float(local_radius_m)

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        key = str(int(layer_index))
        if key not in self.layers:
            return query
        required = {
            "tokens",
            "valid",
            "point_locs",
            "query_locs",
            "query_valid",
            "gate_mode",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"Independent point memory lacks fields: {missing}")
        return self.layers[key](
            query,
            point_tokens=point_memory["tokens"],
            point_valid=point_memory["valid"],
            query_locs=point_memory["query_locs"],
            point_locs=point_memory["point_locs"],
            query_valid=point_memory["query_valid"],
            gate_mode=str(point_memory["gate_mode"]),
        )

    def public_fusion_scale(self) -> torch.Tensor:
        gates = torch.stack([layer.public_gate() for layer in self.layers.values()])
        return gates.abs().mean()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": "independent_point_memory_last_two_mtu3d_layers_v1",
            "layer_indices": list(self.layer_indices),
            "lora_rank": self.rank,
            "lora_alpha": self.alpha,
            "base_attention_source": "immutable_copy_of_same_layer_mv_cross_attention",
            "point_tokens_appended_to_mv": False,
            "strict_candidate_locality": True,
            "local_radius_m": {
                key: float(layer.local_radius_m) for key, layer in self.layers.items()
            },
            "public_gates": {
                key: float(layer.public_gate().detach().cpu())
                for key, layer in self.layers.items()
            },
            "distance_penalty_per_meter": {
                key: float(
                    F.softplus(layer.log_distance_penalty).detach().cpu()
                )
                for key, layer in self.layers.items()
            },
        }


class MTU3DPTV3PointMemoryLoRASystem(nn.Module):
    """Frozen Sonata/PTv3 + frozen MTU3D with trainable point-memory LoRA."""

    BLENDED_LOGIT_KEYS = (
        "ground_logits",
        "og3d_logits",
        "decision_logits",
        "query_cls_logits",
    )

    def __init__(
        self,
        point_encoder: PTV3TokenEncoder,
        navigation_model: nn.Module,
        *,
        rank: int = 8,
        alpha: float = 8.0,
        layer_indices: Sequence[int] = (2, 3),
        local_radius_m: float = 2.0,
    ) -> None:
        super().__init__()
        self.point_encoder = point_encoder
        self.navigation_model = navigation_model
        self.point_memory_adapter = MTU3DLastTwoLayerPointMemory(
            navigation_model,
            rank=rank,
            alpha=alpha,
            layer_indices=layer_indices,
            local_radius_m=local_radius_m,
        )
        self.logit_calibrator = FixedLogitCalibrator()
        # Compatibility attributes deliberately remain empty: this architecture
        # does not use the old post-logit residual adapters or mv append path.
        self.spatial_residual = None
        self.global_semantic_residual = None
        self.spatial_fusion_gate_logit = None
        self.append_point_tokens = False
        self.point_decision_residual_enabled = True
        self.global_semantic_decision_residual_enabled = False

    def _point_memory(
        self,
        data_dict: Mapping[str, Any],
        point_output: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        required = ("query_pad_masks", "ptv3_query_locs")
        missing = [key for key in required if key not in data_dict]
        if missing:
            raise KeyError(
                "Independent point memory requires aligned candidate geometry: "
                f"{missing}"
            )
        return {
            "tokens": point_output["point_tokens"],
            "valid": point_output["point_token_mask"].bool(),
            "point_locs": point_output["point_token_locs"],
            "query_locs": data_dict["ptv3_query_locs"],
            "query_valid": data_dict["query_pad_masks"].bool(),
            "gate_mode": gate_mode,
        }

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_output: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        batch = dict(data_dict)
        if "ptv3_tokens" in batch:
            raise RuntimeError(
                "Independent point-memory LoRA forbids the legacy mv append input"
            )
        batch["nav3r_point_memory_adapter"] = self.point_memory_adapter
        batch["nav3r_point_memory"] = self._point_memory(
            batch, point_output, gate_mode=gate_mode
        )
        output = self.navigation_model(batch)
        output.pop("nav3r_point_memory_adapter", None)
        output.pop("nav3r_point_memory", None)
        return output

    def forward(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        ptv3_input: Mapping[str, torch.Tensor],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        point_output = self.point_encoder(ptv3_input)
        return self._forward_with_point_output(
            data_dict, point_output, baseline_output=baseline_output
        )

    def forward_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        point_output = self.point_encoder.project_backbone_cache(point_cache)
        return self._forward_with_point_output(
            data_dict, point_output, baseline_output=baseline_output
        )

    def _forward_with_point_output(
        self,
        data_dict: Mapping[str, Any],
        point_output: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        if baseline_output is None:
            baseline_output = self.navigation_model(dict(data_dict))
        raw_output = self._navigation_forward(
            data_dict, point_output, gate_mode="raw"
        )
        output = self._navigation_forward(
            data_dict, point_output, gate_mode="public"
        )
        for key in self.BLENDED_LOGIT_KEYS:
            if key in raw_output:
                output[f"ptv3_raw_{key}"] = raw_output[key]
        output.update(
            {
                "ptv3_tokens": point_output["point_tokens"],
                "ptv3_token_mask": point_output["point_token_mask"],
                "ptv3_token_locs": point_output["point_token_locs"],
                "ptv3_encoded_point_count": point_output["encoded_point_count"],
                "ptv3_hierarchy_levels_restored": point_output[
                    "hierarchy_levels_restored"
                ],
                "ptv3_backbone_feature_dim": point_output[
                    "backbone_feature_dim"
                ],
                "ptv3_fusion_scale": self.public_fusion_scale(),
                "ptv3_point_memory_append_enabled": False,
                "ptv3_independent_point_memory_enabled": True,
                "ptv3_point_memory_lora_audit": self.point_memory_adapter.audit(),
                "ptv3_spatial_query_locs_source": (
                    "explicit_aligned_ptv3_query_locs"
                ),
                "ptv3_gate_mode": "zero_exact_signed_internal_layer_gates",
            }
        )
        for key in ("ground_logits", "og3d_logits"):
            if key in output:
                output[key] = self.logit_calibrator.ground(output[key])
        if "decision_logits" in output:
            output["decision_logits"] = self.logit_calibrator.decision(
                output["decision_logits"]
            )
        output["ptv3_logit_calibration_enabled"] = self.logit_calibrator.enabled
        return output

    def public_fusion_scale(self) -> torch.Tensor:
        return self.point_memory_adapter.public_fusion_scale()

    def configure_logit_calibration(
        self,
        *,
        enabled: bool,
        ground_temperature: float = 1.0,
        ground_bias: float = 0.0,
        decision_temperature: float = 1.0,
    ) -> None:
        self.logit_calibrator.configure(
            enabled=enabled,
            ground_temperature=ground_temperature,
            ground_bias=ground_bias,
            decision_temperature=decision_temperature,
        )


def configure_frozen_point_memory_lora_training(
    system: MTU3DPTV3PointMemoryLoRASystem,
) -> Dict[str, Any]:
    """Freeze both pretrained models and train only PTv3 projection + LoRA."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    trainable_modules = (
        system.point_encoder.projector,
        system.point_encoder.confidence_projector,
        system.point_encoder.agent_coord_projector,
        system.point_memory_adapter,
    )
    for module in trainable_modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    trainable_names = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    forbidden_fragments = (
        "navigation_model.",
        "point_encoder.backbone.",
    )
    offending = [
        name
        for name in trainable_names
        if any(name.startswith(fragment) for fragment in forbidden_fragments)
    ]
    if offending:
        raise RuntimeError(f"Pretrained parameters became trainable: {offending[:8]}")
    return {
        "policy": "frozen_sonata_and_mtu3d_point_memory_lora_only",
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "frozen_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if not parameter.requires_grad
        ),
        "trainable_names": trainable_names,
        "architecture_audit": system.point_memory_adapter.audit(),
    }


def point_memory_lora_optimizer_groups(
    system: MTU3DPTV3PointMemoryLoRASystem,
    *,
    adapter_lr: float = 1.0e-4,
    gate_lr: float = 1.0e-3,
) -> list[Dict[str, Any]]:
    if adapter_lr <= 0 or gate_lr <= 0:
        raise ValueError("Learning rates must be positive")
    gates = []
    adapters = []
    for name, parameter in system.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".gate_raw"):
            gates.append(parameter)
        else:
            adapters.append(parameter)
    if not gates or not adapters:
        raise RuntimeError("Configure frozen point-memory LoRA before the optimizer")
    return [
        {"params": adapters, "lr": float(adapter_lr), "name": "point_memory_lora"},
        {"params": gates, "lr": float(gate_lr), "name": "zero_exact_layer_gates"},
    ]
