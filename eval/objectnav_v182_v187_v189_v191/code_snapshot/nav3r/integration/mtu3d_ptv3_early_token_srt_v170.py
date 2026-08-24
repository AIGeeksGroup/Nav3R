"""Candidate-owned high-resolution PTv3 tokens inside MTU3D's SRT.

V170 is intentionally different from the late query and post-logit bridges.
For each MTU3D candidate it keeps 64 nearby frozen Sonata/PTv3 features, then
lets the already prompt-conditioned candidate query cross-attend only to its
own tokens inside encoder layers 1--3.  The insertion is after MTU3D's prompt
cross-attention and before the frozen spatial self-attention/FFN.  Encoder
layer 4 and every original task head remain an unmodified frozen digest path.

The attention Q/K/V/O matrices start from immutable copies of the matching
MTU3D ``mv`` cross-attention.  Only rank-8 LoRA deltas, point/semantic/
geometry projectors, reconstruction reliability, and three signed zero gates
are trainable.  PTv3 content is the sole value source, so an empty local set,
PTv3-zero, or all public gates at zero is exactly the point-free baseline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory import MTU3DPTV3CandidateMemorySystem


V170_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-early-token-srt-adapter/v170"
V170_LOCAL_SHELLS: tuple[tuple[float, float, int], ...] = (
    (0.0, 0.5, 24),
    (0.5, 1.5, 24),
    (1.5, 3.0, 16),
)


def _copy_buffer(module: nn.Module, name: str, value: Optional[torch.Tensor]) -> None:
    module.register_buffer(
        name,
        None if value is None else value.detach().clone(),
        persistent=True,
    )


def _masked_mean(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    weight = valid.unsqueeze(-1).to(value.dtype)
    return (value * weight).sum(dim=-2) / weight.sum(dim=-2).clamp_min(1.0)


class FrozenMVLoRACandidateTokenAttentionV170(nn.Module):
    """One candidate-owned PTv3 read before a frozen MTU3D spatial block."""

    def __init__(
        self,
        source_cross_attention: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        shell_count: int = 3,
        rank: int = 8,
        alpha: float = 8.0,
        coordinate_scale_m: float = 3.0,
    ) -> None:
        super().__init__()
        source = source_cross_attention.multihead_attn
        if source.in_proj_weight is None:
            raise ValueError("v170 requires combined MTU3D Q/K/V projections")
        self.hidden_size = int(source.embed_dim)
        self.num_heads = int(source.num_heads)
        if self.hidden_size % self.num_heads:
            raise ValueError("v170 hidden size must be divisible by attention heads")
        if min(point_feature_dim, semantic_feature_dim, shell_count, rank) < 1:
            raise ValueError("v170 dimensions and LoRA rank must be positive")
        if alpha <= 0 or coordinate_scale_m <= 0:
            raise ValueError("v170 LoRA alpha and coordinate scale must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.shell_count = int(shell_count)
        self.rank = int(rank)
        self.lora_scale = float(alpha) / float(rank)
        self.coordinate_scale_m = float(coordinate_scale_m)
        self.head_dim = self.hidden_size // self.num_heads

        qkv_weight = source.in_proj_weight.detach().chunk(3, dim=0)
        qkv_bias = (
            (None, None, None)
            if source.in_proj_bias is None
            else source.in_proj_bias.detach().chunk(3, dim=0)
        )
        for name, value in zip(("q", "k", "v"), qkv_weight):
            _copy_buffer(self, f"base_{name}_weight", value)
        for name, value in zip(("q", "k", "v"), qkv_bias):
            _copy_buffer(self, f"base_{name}_bias", value)
        _copy_buffer(self, "base_o_weight", source.out_proj.weight)

        for projection in ("q", "k", "v", "o"):
            down = nn.Parameter(torch.empty(self.rank, self.hidden_size))
            up = nn.Parameter(torch.zeros(self.hidden_size, self.rank))
            nn.init.kaiming_uniform_(down, a=math.sqrt(5.0))
            setattr(self, f"lora_{projection}_down", down)
            setattr(self, f"lora_{projection}_up", up)

        # PTv3 content is the only value source.  All value-path layers are
        # bias-free, hence zero PTv3 features imply a mathematically zero delta.
        self.point_norm = nn.LayerNorm(
            self.point_feature_dim, elementwise_affine=False
        )
        self.point_projector = nn.Linear(
            self.point_feature_dim, self.hidden_size, bias=False
        )
        self.semantic_projector = nn.Linear(
            self.semantic_feature_dim, self.hidden_size, bias=False
        )
        self.relative_projector = nn.Sequential(
            nn.Linear(7, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.shell_embedding = nn.Embedding(self.shell_count, self.hidden_size)
        self.candidate_type_embedding = nn.Embedding(2, self.hidden_size)
        nn.init.zeros_(self.shell_embedding.weight)
        nn.init.zeros_(self.candidate_type_embedding.weight)
        self.query_norm = nn.LayerNorm(self.hidden_size, elementwise_affine=False)
        self.key_norm = nn.LayerNorm(self.hidden_size)

        reliability_hidden = max(self.hidden_size // 8, 16)
        self.reliability_gate = nn.Sequential(
            nn.Linear(3, reliability_hidden, bias=False),
            nn.GELU(),
            nn.Linear(reliability_hidden, 1, bias=False),
        )
        # tanh(0) is exactly zero and still has a non-zero derivative.
        self.gate_raw = nn.Parameter(torch.zeros(()))
        self._last_audit: Dict[str, Any] = {}

    def _weight(self, name: str) -> torch.Tensor:
        return getattr(self, f"base_{name}_weight") + self.lora_scale * (
            getattr(self, f"lora_{name}_up")
            @ getattr(self, f"lora_{name}_down")
        )

    @staticmethod
    def _optional_scalar(
        memory: Mapping[str, Any], key: str, reference: torch.Tensor
    ) -> torch.Tensor:
        value = memory.get(key)
        if value is None:
            return reference.new_zeros(reference.shape)
        value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
        if value.ndim == reference.ndim + 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.shape != reference.shape:
            raise ValueError(f"v170 {key} shape {value.shape} != {reference.shape}")
        return torch.nan_to_num(value)

    def _split_query_heads(self, value: torch.Tensor) -> torch.Tensor:
        return value.reshape(
            value.shape[0], value.shape[1], self.num_heads, self.head_dim
        )

    def _split_token_heads(self, value: torch.Tensor) -> torch.Tensor:
        return value.reshape(
            value.shape[0],
            value.shape[1],
            value.shape[2],
            self.num_heads,
            self.head_dim,
        ).permute(0, 1, 3, 2, 4)

    def forward(self, query: torch.Tensor, point_memory: Mapping[str, Any]) -> torch.Tensor:
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "query_locs",
            "query_valid",
            "candidate_is_object",
            "gate_mode",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"v170 candidate token memory lacks fields: {missing}")
        features = point_memory["local_backbone_features"]
        point_locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        shell = point_memory["local_shell_index"].long()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        candidate_is_object = point_memory["candidate_is_object"].bool()
        gate_mode = str(point_memory["gate_mode"])
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v170 gate mode: {gate_mode}")
        if query.ndim != 3 or features.ndim != 4:
            raise ValueError("v170 query/local PTv3 tensors must be [B,Q,C]/[B,Q,K,D]")
        if query.shape[:2] != features.shape[:2]:
            raise ValueError("v170 candidate ownership and query shapes differ")
        if query.shape[-1] != self.hidden_size or features.shape[-1] != self.point_feature_dim:
            raise ValueError("v170 hidden or PTv3 feature dimension drift")
        if point_locs.shape != (*features.shape[:3], 3):
            raise ValueError("v170 local point locations must be [B,Q,K,3]")
        if distance.shape != features.shape[:3] or point_valid.shape != features.shape[:3]:
            raise ValueError("v170 local distance/mask shape drift")
        if shell.shape != features.shape[:3]:
            raise ValueError("v170 shell shape drift")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("v170 candidate locations must be [B,Q,>=3]")
        if query_valid.shape != query.shape[:2] or candidate_is_object.shape != query.shape[:2]:
            raise ValueError("v170 candidate masks must be [B,Q]")

        point_valid = point_valid & query_valid.unsqueeze(-1)
        active = query_valid & point_valid.any(dim=-1)
        if not bool(active.any()):
            self._last_audit = {
                "active_candidate_count": 0,
                "candidate_ownership_violations": 0,
                "max_abs_delta": 0.0,
            }
            return query

        dtype = self.point_projector.weight.dtype
        clean_features = torch.nan_to_num(features).to(dtype)
        clean_points = torch.nan_to_num(point_locs).to(dtype)
        clean_queries = torch.nan_to_num(query_locs[..., :3]).to(dtype)
        clean_distance = torch.nan_to_num(distance).to(dtype)
        point_content = self.point_projector(self.point_norm(clean_features))
        point_content = point_content * point_valid.unsqueeze(-1).to(dtype)

        relative_xyz = (
            clean_points - clean_queries.unsqueeze(-2)
        ) / self.coordinate_scale_m
        relative_distance = clean_distance.unsqueeze(-1) / self.coordinate_scale_m
        relative = torch.cat(
            (
                relative_xyz,
                relative_xyz.abs(),
                relative_distance,
            ),
            dim=-1,
        )
        key_input = point_content + self.relative_projector(relative)
        shell_index = shell.clamp(min=0, max=self.shell_count - 1)
        key_input = key_input + self.shell_embedding(shell_index)
        key_input = key_input + self.candidate_type_embedding(
            candidate_is_object.long()
        ).unsqueeze(-2)
        semantic = point_memory.get("local_semantic_features")
        if semantic is not None:
            semantic_mask = torch.as_tensor(
                point_memory.get("local_semantic_mask", point_valid),
                device=point_valid.device,
                dtype=torch.bool,
            ) & point_valid
            if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
                raise ValueError("v170 same-source semantic feature dimension drift")
            key_input = key_input + self.semantic_projector(
                torch.nan_to_num(semantic).to(dtype)
            ) * semantic_mask.unsqueeze(-1).to(dtype)
        key_input = self.key_norm(key_input)

        q = F.linear(
            self.query_norm(query.to(dtype)),
            self._weight("q"),
            self.base_q_bias,
        )
        k = F.linear(key_input, self._weight("k"), self.base_k_bias)
        # Q/K biases are harmless conditioning.  V/O deliberately omit their
        # copied biases so PTv3-zero remains exact with an open public gate.
        v = F.linear(point_content, self._weight("v"), None)
        qh = self._split_query_heads(q)
        kh = self._split_token_heads(k)
        vh = self._split_token_heads(v)
        scores = (
            qh.unsqueeze(-2) * kh
        ).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            ~point_valid.unsqueeze(2), torch.finfo(scores.dtype).min
        )
        attention = torch.softmax(scores, dim=-1)
        attention = attention * point_valid.unsqueeze(2).to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        context = (attention.unsqueeze(-1) * vh).sum(dim=-2).reshape_as(query)
        delta = F.linear(context, self._weight("o"), None)

        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp(0.0, 1.0)
        observations = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        valid_age = age[point_valid]
        if valid_age.numel():
            age = age / valid_age.abs().amax().clamp_min(1.0)
        reliability_features = torch.stack(
            (confidence, observations, -age), dim=-1
        )
        reliability = 2.0 * torch.sigmoid(
            self.reliability_gate(_masked_mean(reliability_features, point_valid))
        )
        delta = delta * reliability
        delta = delta * active.unsqueeze(-1).to(delta.dtype)
        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(query.dtype)
        gated_delta = gate * delta.to(query.dtype)
        self._last_audit = {
            "active_candidate_count": int(active.sum().detach().cpu()),
            "candidate_ownership_violations": 0,
            "max_abs_delta": float(gated_delta.detach().abs().max().cpu()),
            "public_gate": float(torch.tanh(self.gate_raw).detach().cpu()),
        }
        return query + gated_delta

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)

    def last_audit(self) -> Dict[str, Any]:
        return dict(self._last_audit)


class MTU3DEarlyCandidateTokenSRTV170(nn.Module):
    """Inject candidate-owned tokens before spatial attention in layers 1--3."""

    injection_stage = "pre_spatial"

    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_indices: Sequence[int] = (0, 1, 2),
        shell_count: int = len(V170_LOCAL_SHELLS),
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
    ) -> None:
        super().__init__()
        encoder = navigation_model.unified_encoder
        layers = encoder.unified_encoder
        indices = tuple(int(value) for value in layer_indices)
        if len(layers) != 4 or int(getattr(encoder, "num_blocks", 1)) != 1:
            raise ValueError("v170 requires one four-layer MTU3D SRT block")
        if indices != (0, 1, 2):
            raise ValueError("v170 is predeclared for zero-based SRT layers 0,1,2")
        modules = {}
        for index in indices:
            source = layers[index].memory2ca.get("mv")
            if source is None:
                raise ValueError(f"v170 MTU3D layer {index} lacks mv cross-attention")
            modules[str(index)] = FrozenMVLoRACandidateTokenAttentionV170(
                source,
                point_feature_dim=point_feature_dim,
                semantic_feature_dim=semantic_feature_dim,
                shell_count=shell_count,
                rank=lora_rank,
                alpha=lora_alpha,
            )
        self.layers = nn.ModuleDict(modules)
        self.layer_indices = indices
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)

    def inject_before_spatial(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        key = str(int(layer_index))
        return query if key not in self.layers else self.layers[key](query, point_memory)

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        # Direct calls are retained for isolated audits.  Production MTU3D
        # detects ``inject_before_spatial`` and never uses the late hook.
        return self.inject_before_spatial(layer_index, query, point_memory)

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.stack(
            [layer.public_gate().abs() for layer in self.layers.values()]
        ).mean()

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V170_ADAPTER_SCHEMA,
            "architecture": "candidate_owned_highres_ptv3_tokens_inside_early_mtu3d_srt",
            "injection_stage": "after_prompt_cross_attention_before_spatial_self_attention_and_ffn",
            "zero_based_injection_layers": list(self.layer_indices),
            "human_injection_layers": [index + 1 for index in self.layer_indices],
            "frozen_digest_layer": 4,
            "candidate_ownership_mask": "each_query_reads_only_its_bound_64_local_points",
            "tokens_per_candidate": sum(shell[2] for shell in V170_LOCAL_SHELLS),
            "metric_shells_m": [list(shell) for shell in V170_LOCAL_SHELLS],
            "global_point_pool_used": False,
            "post_logit_residual_used": False,
            "point_tokens_appended_to_global_mv": False,
            "qkvo_base_source": "immutable_same_layer_mtu3d_mv_cross_attention",
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "ptv3_is_only_attention_value_source": True,
            "same_source_semantics_geometry_quality_are_key_or_gate_only": True,
            "ptv3_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "public_gates": {
                name: float(layer.public_gate().detach().cpu())
                for name, layer in self.layers.items()
            },
            "last_forward": {
                name: layer.last_audit() for name, layer in self.layers.items()
            },
        }


class MTU3DPTV3EarlyTokenSRTV170System(MTU3DPTV3CandidateMemorySystem):
    """Frozen Sonata + frozen MTU3D with trainable early candidate tokens."""

    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        shells: Sequence[tuple[float, float, int]] = V170_LOCAL_SHELLS,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
    ) -> None:
        normalized_shells = tuple(
            (float(lower), float(upper), int(capacity))
            for lower, upper, capacity in shells
        )
        if normalized_shells != V170_LOCAL_SHELLS:
            raise ValueError("v170 local shell/token budget is predeclared and immutable")
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=2,
            shells=normalized_shells,
        )
        self.point_memory_adapter = MTU3DEarlyCandidateTokenSRTV170(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=len(normalized_shells),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )

    def _point_memory(
        self,
        data_dict: Mapping[str, Any],
        point_cache: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        local = super()._point_memory(
            data_dict, point_cache, gate_mode=gate_mode
        )
        candidate_is_object = data_dict.get("real_obj_pad_masks")
        if candidate_is_object is None:
            raise KeyError("v170 MTU3D batch lacks real_obj_pad_masks")
        candidate_is_object = candidate_is_object.bool()
        if candidate_is_object.shape != local["query_valid"].shape:
            raise ValueError("v170 candidate type mask does not match query topology")
        local["candidate_is_object"] = candidate_is_object
        return local

    def _align_local_semantics(
        self, point_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        output = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        raw = output.get("local_semantic_features")
        if not torch.is_tensor(raw):
            raise KeyError("v170 requires same-source local semantic features")
        mask = output["local_semantic_mask"].bool() & output[
            "local_point_mask"
        ].bool()
        mask &= torch.linalg.vector_norm(raw.float(), dim=-1) > 1.0e-8
        parameter = next(self.navigation_model.mv_encoder.parameters())
        with torch.no_grad():
            encoded = self.navigation_model.mv_encoder(
                torch.nan_to_num(raw).to(
                    device=parameter.device, dtype=parameter.dtype
                )
            )
        if encoded.shape[:-1] != raw.shape[:-1]:
            raise RuntimeError("v170 frozen MTU3D mv_encoder semantic shape drift")
        output["local_semantic_features"] = encoded * mask.unsqueeze(-1).to(
            encoded.dtype
        )
        output["local_semantic_mask"] = mask
        output["local_semantic_feature_source"] = (
            "same_source_rgb_segment_after_frozen_official_mtu3d_mv_encoder"
        )
        return output

    @staticmethod
    def _attach_candidate_types(
        data_dict: Mapping[str, Any], point_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        output = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        candidate_is_object = data_dict.get("real_obj_pad_masks")
        if candidate_is_object is None:
            raise KeyError("v170 MTU3D batch lacks real_obj_pad_masks")
        candidate_is_object = candidate_is_object.bool()
        if candidate_is_object.shape != output["query_valid"].shape:
            raise ValueError("v170 candidate type mask does not match query topology")
        existing = output.get("candidate_is_object")
        if torch.is_tensor(existing) and not torch.equal(
            existing.bool(), candidate_is_object
        ):
            raise RuntimeError("v170 cached candidate types disagree with MTU3D batch")
        output["candidate_is_object"] = candidate_is_object
        return output

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: MutableMapping[str, Any],
    ) -> Dict[str, Any]:
        return super()._navigation_forward(
            data_dict,
            self._align_local_semantics(
                self._attach_candidate_types(data_dict, point_memory)
            ),
        )

    @staticmethod
    def _mark_v170(output: Dict[str, Any]) -> Dict[str, Any]:
        output["ptv3_gate_mode"] = "three_zero_exact_pre_spatial_srt_layer_gates"
        output["ptv3_early_srt_enabled"] = True
        output["ptv3_post_logit_residual_enabled"] = False
        return output

    def forward_from_point_cache(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v170(super().forward_from_point_cache(*args, **kwargs))

    def forward_public_from_point_cache(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v170(
            super().forward_public_from_point_cache(*args, **kwargs)
        )

    def forward_from_local_memory(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v170(super().forward_from_local_memory(*args, **kwargs))

    def forward_public_from_local_memory(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v170(
            super().forward_public_from_local_memory(*args, **kwargs)
        )
