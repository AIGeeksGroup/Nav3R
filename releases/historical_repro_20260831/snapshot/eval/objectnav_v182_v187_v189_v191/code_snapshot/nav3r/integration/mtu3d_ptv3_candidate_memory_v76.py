"""Aligned-semantic, candidate-local PTv3 memory for frozen MTU3D.

V76 fixes the v70-v72 semantic-space error: raw ``mv_seg_fts`` are first
passed through MTU3D's own frozen ``mv_encoder`` before a trainable low-rank
goal/candidate-to-point attention is formed.  Attention values remain a
bias-free function of frozen PTv3 features only, so PTv3=0 is still an exact
frozen-MTU3D baseline.  A semantic candidate score is exposed only as an
object-example training auxiliary; it is never added to deployed logits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import MTU3DPTV3CandidateMemoryV32System
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V76_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-aligned-semantic-attention-adapter/v76"


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    clean = torch.nan_to_num(values) * valid.unsqueeze(-1).to(values.dtype)
    return clean.sum(dim=-2) / valid.sum(dim=-1, keepdim=True).clamp_min(1).to(
        values.dtype
    )


class AlignedSemanticShellPTV3Attention(nn.Module):
    """One goal-conditioned local read after layer 3 and before layer 4."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        semantic_feature_dim: int,
        shell_count: int,
        attention_rank: int = 64,
        lora_rank: int = 8,
        coordinate_scale_m: float = 3.0,
    ) -> None:
        super().__init__()
        if semantic_feature_dim != hidden_size:
            raise ValueError("v76 requires frozen MTU3D-aligned semantics")
        if min(point_feature_dim, hidden_size, shell_count, attention_rank, lora_rank) < 1:
            raise ValueError("v76 dimensions and ranks must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.shell_count = int(shell_count)
        self.attention_rank = int(attention_rank)
        self.lora_rank = int(lora_rank)
        self.coordinate_scale_m = float(coordinate_scale_m)

        self.point_norm = nn.LayerNorm(
            self.point_feature_dim, elementwise_affine=False
        )
        self.semantic_norm = nn.LayerNorm(
            self.semantic_feature_dim, elementwise_affine=False
        )
        self.query_norm = nn.LayerNorm(self.hidden_size, elementwise_affine=False)
        self.key_norm = nn.LayerNorm(self.attention_rank, elementwise_affine=False)

        self.query_key = nn.Linear(self.hidden_size, self.attention_rank, bias=False)
        self.goal_key = nn.Linear(self.hidden_size, self.attention_rank, bias=False)
        self.point_key = nn.Linear(
            self.point_feature_dim, self.attention_rank, bias=False
        )
        self.semantic_key = nn.Linear(
            self.semantic_feature_dim, self.attention_rank, bias=False
        )
        self.relative_key = nn.Linear(
            4 + self.shell_count, self.attention_rank, bias=False
        )
        self.quality_key = nn.Linear(3, self.attention_rank, bias=False)

        # Only frozen PTv3 content can create a deployed value.
        self.point_value = nn.Linear(
            self.point_feature_dim, self.hidden_size, bias=False
        )
        self.shell_fusion = nn.Linear(
            self.shell_count * self.hidden_size, self.hidden_size, bias=False
        )
        self.output_down = nn.Linear(self.hidden_size, self.lora_rank, bias=False)
        self.output_up = nn.Linear(self.lora_rank, self.hidden_size, bias=False)

        self.point_aux_query = nn.Linear(
            self.hidden_size, self.attention_rank, bias=False
        )
        self.point_aux_value = nn.Linear(
            self.hidden_size, self.attention_rank, bias=False
        )
        self.rank_value_direction = nn.Parameter(torch.empty(self.hidden_size))
        nn.init.normal_(self.rank_value_direction, mean=0.0, std=0.002)
        self.gate_raw = nn.Parameter(torch.zeros(()))
        self.last_auxiliary_logits: Optional[torch.Tensor] = None
        self.last_semantic_auxiliary_logits: Optional[torch.Tensor] = None
        self.last_numeric_tensors: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any], key: str, reference: torch.Tensor
    ) -> torch.Tensor:
        value = point_memory.get(key)
        if value is None:
            return reference.new_zeros(reference.shape)
        value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
        if value.ndim == reference.ndim + 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.shape != reference.shape:
            raise ValueError(f"v76 {key} shape mismatch")
        return torch.nan_to_num(value)

    @staticmethod
    def _center_valid(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        clean = torch.where(valid, values, torch.zeros_like(values))
        center = clean.sum(dim=-1, keepdim=True) / valid.sum(
            dim=-1, keepdim=True
        ).clamp_min(1).to(values.dtype)
        return torch.where(valid, clean - center, torch.zeros_like(clean))

    def _compose_delta(
        self,
        *,
        content: torch.Tensor,
        context: torch.Tensor,
        point_aux: torch.Tensor,
        semantic_aux: torch.Tensor,
        point_memory: Mapping[str, Any],
        query_valid: torch.Tensor,
        has_points: torch.Tensor,
    ) -> torch.Tensor:
        del context, semantic_aux, point_memory
        rank = torch.tanh(self._center_valid(point_aux, query_valid))
        delta = content + rank.unsqueeze(-1) * self.rank_value_direction
        return delta * has_points.unsqueeze(-1).to(delta.dtype)

    def forward(
        self, query: torch.Tensor, point_memory: Mapping[str, Any]
    ) -> torch.Tensor:
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "local_semantic_features",
            "local_semantic_mask",
            "query_locs",
            "query_valid",
            "goal_tokens",
            "goal_valid",
            "gate_mode",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"v76 candidate-local memory lacks fields: {missing}")
        features = point_memory["local_backbone_features"]
        point_locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        shell_index = point_memory["local_shell_index"].long()
        semantic = point_memory["local_semantic_features"]
        semantic_valid = point_memory["local_semantic_mask"].bool()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        goal_tokens = point_memory["goal_tokens"]
        goal_valid = point_memory["goal_valid"].bool()
        gate_mode = str(point_memory["gate_mode"])

        if query.ndim != 3 or features.ndim != 4:
            raise ValueError("v76 query/features rank mismatch")
        if query.shape[:2] != features.shape[:2]:
            raise ValueError("v76 candidate dimensions do not match")
        if features.shape[-1] != self.point_feature_dim:
            raise ValueError("v76 PTv3 feature dimension mismatch")
        if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
            raise ValueError("v76 aligned semantic feature dimension mismatch")
        if point_locs.shape != (*features.shape[:3], 3):
            raise ValueError("v76 point location shape mismatch")
        if distance.shape != features.shape[:3] or point_valid.shape != distance.shape:
            raise ValueError("v76 point mask/distance shape mismatch")
        if semantic_valid.shape != point_valid.shape or shell_index.shape != point_valid.shape:
            raise ValueError("v76 semantic/shell mask shape mismatch")
        if query_valid.shape != query.shape[:2] or query_locs.shape[:2] != query.shape[:2]:
            raise ValueError("v76 query masks/locations do not match")
        if goal_tokens.shape[-1] != self.hidden_size or goal_valid.shape != goal_tokens.shape[:2]:
            raise ValueError("v76 goal token dimensions do not match")
        if gate_mode not in {"raw", "public", "off", "score_only"}:
            raise ValueError(f"unknown v76 gate mode: {gate_mode}")

        dtype = self.point_value.weight.dtype
        point_valid = point_valid & query_valid.unsqueeze(-1)
        semantic_valid = semantic_valid & point_valid
        has_points = point_valid.any(dim=-1)
        clean_features = torch.nan_to_num(features).to(dtype)
        clean_semantic = torch.nan_to_num(semantic).to(dtype)
        clean_locs = torch.nan_to_num(point_locs).to(dtype)
        clean_queries = torch.nan_to_num(query_locs[..., :3]).to(dtype)
        clean_distance = torch.nan_to_num(distance).to(dtype)
        point_content = self.point_norm(clean_features)
        semantic_content = self.semantic_norm(clean_semantic)

        goal = _masked_mean(goal_tokens.to(dtype), goal_valid)
        conditioned_query = self.query_norm(
            query.to(dtype) + goal.unsqueeze(1)
        )
        q = self.query_key(conditioned_query) + self.goal_key(goal).unsqueeze(1)

        relative_xyz = (
            clean_locs - clean_queries.unsqueeze(-2)
        ) / self.coordinate_scale_m
        shell_one_hot = F.one_hot(
            shell_index.clamp(min=0, max=self.shell_count - 1),
            num_classes=self.shell_count,
        ).to(dtype)
        relative = torch.cat(
            (
                relative_xyz,
                clean_distance.unsqueeze(-1) / self.coordinate_scale_m,
                shell_one_hot,
            ),
            dim=-1,
        )
        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp(0.0, 1.0)
        observation_count = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(point_valid.any()):
            age = age / age[point_valid].abs().amax().clamp_min(1.0)
        quality = torch.stack((confidence, observation_count, age), dim=-1)

        key = self.point_key(point_content)
        key = key + self.relative_key(relative) + self.quality_key(quality)
        key = key + self.semantic_key(semantic_content) * semantic_valid.unsqueeze(
            -1
        ).to(dtype)
        key = self.key_norm(key)
        value = self.point_value(point_content) * point_valid.unsqueeze(-1).to(dtype)

        shell_contexts = []
        for shell in range(self.shell_count):
            mask = point_valid & (shell_index == shell)
            # The frozen runtime can use fp16.  Candidate dot products and
            # softmax reductions must stay in fp32; otherwise a legal large
            # candidate batch can overflow before masking and create NaNs.
            logits = (q.float().unsqueeze(-2) * key.float()).sum(
                dim=-1
            ) / math.sqrt(self.attention_rank)
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
            weights = torch.softmax(logits, dim=-1)
            weights = torch.where(
                mask.any(dim=-1, keepdim=True), weights, torch.zeros_like(weights)
            )
            shell_contexts.append(
                (weights.unsqueeze(-1) * value.float()).sum(dim=-2)
            )
        context = self.shell_fusion(
            torch.cat(shell_contexts, dim=-1).to(dtype)
        )
        context = context * has_points.unsqueeze(-1).to(dtype)

        point_aux_query = self.point_aux_query(conditioned_query)
        point_aux_value = self.point_aux_value(context)
        point_aux = (
            point_aux_query.float() * point_aux_value.float()
        ).sum(dim=-1) / math.sqrt(self.attention_rank)
        point_aux = point_aux.masked_fill(
            ~query_valid, torch.finfo(point_aux.dtype).min
        )
        self.last_auxiliary_logits = point_aux

        # The auxiliary uses the exact same query/semantic compatibility as
        # deployed attention.  It therefore supplies a clean object-only
        # supervision signal to the deployed semantic key, while its scalar
        # score is never added to the policy logits.
        semantic_q = q
        semantic_k = self.semantic_key(semantic_content)
        semantic_token_scores = (
            semantic_q.float().unsqueeze(-2) * semantic_k.float()
        ).sum(dim=-1) / math.sqrt(self.attention_rank)
        semantic_token_scores = semantic_token_scores.masked_fill(
            ~semantic_valid, torch.finfo(semantic_token_scores.dtype).min
        )
        semantic_count = semantic_valid.sum(dim=-1)
        semantic_aux = torch.logsumexp(semantic_token_scores, dim=-1) - torch.log(
            semantic_count.clamp_min(1).to(dtype)
        )
        semantic_aux = torch.where(
            semantic_count > 0, semantic_aux, torch.zeros_like(semantic_aux)
        )
        semantic_aux = semantic_aux.masked_fill(
            ~query_valid, torch.finfo(semantic_aux.dtype).min
        )
        self.last_semantic_auxiliary_logits = semantic_aux
        # Retain only references needed for a fail-fast numerical audit.  V99
        # summarizes them only when a valid candidate score is non-finite.
        self.last_numeric_tensors = {
            "input_query": query,
            "conditioned_query": conditioned_query,
            "attention_query": q,
            "attention_key": key,
            "attention_value": value,
            "context": context,
            "point_aux_query": point_aux_query,
            "point_aux_value": point_aux_value,
            "point_aux": point_aux,
            "semantic_aux": semantic_aux,
        }

        # ``score_only`` is used by direct-logit residual variants.  Return
        # the frozen query *before* constructing the internal residual: an
        # arithmetic zero gate is not sufficient because 0 * NaN is NaN.
        # The candidate-local point/semantic scores above remain available to
        # the caller, while the frozen layer-4 path is bitwise unchanged.
        if gate_mode == "score_only":
            return query

        content = self.output_up(F.gelu(self.output_down(context)))
        delta = self._compose_delta(
            content=content,
            context=context,
            point_aux=point_aux.to(dtype),
            semantic_aux=semantic_aux.to(dtype),
            point_memory=point_memory,
            query_valid=query_valid,
            has_points=has_points,
        )
        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(query.dtype)
        return query + gate * delta.to(query.dtype)

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)


class MTU3DCandidateLocalPointMemoryV76(nn.Module):
    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        attention_rank: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__()
        encoder = navigation_model.unified_encoder
        layers = encoder.unified_encoder
        if len(layers) != 4 or int(getattr(encoder, "num_blocks", 1)) != 1:
            raise ValueError("v76 requires one four-layer MTU3D encoder block")
        if layer_index != 2:
            raise ValueError("v76 is predeclared only after MTU3D layer 3")
        source = layers[layer_index].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        hidden_size = int(source.multihead_attn.embed_dim)
        self.layer_index = int(layer_index)
        self.fusion = AlignedSemanticShellPTV3Attention(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) != self.layer_index:
            return query
        return self.fusion(query, point_memory)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.fusion.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "aligned_semantic_candidate_local_shell_ptv3_attention_"
                "after_layer3_before_layer4_v76"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_count_per_forward": 1,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "shell_count": self.fusion.shell_count,
            "attention_rank": self.fusion.attention_rank,
            "lora_rank": self.fusion.lora_rank,
            "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder": True,
            "candidate_query_and_same_forward_goal_condition_attention": True,
            "attention_value_source": "frozen_ptv3_backbone_only_bias_free",
            "semantic_auxiliary_used_for_object_training_only": True,
            "semantic_auxiliary_added_to_deployed_logits": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "global_point_pool_used": False,
            "frozen_layer4_and_original_heads_consume_update": True,
            "public_gate": float(self.public_fusion_scale().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV76System(MTU3DPTV3CandidateMemoryV32System):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        attention_rank: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV76(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def _align_local_semantics(
        self, point_memory: Mapping[str, Any]
    ) -> dict[str, Any]:
        output = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        raw = output.get("local_semantic_features")
        if not torch.is_tensor(raw):
            raise KeyError("v76 requires same-source local semantic features")
        mask = output["local_semantic_mask"].bool() & output[
            "local_point_mask"
        ].bool()
        # A zeroed semantic tensor must not turn the frozen mv_encoder's bias
        # into artificial semantic evidence.
        mask = mask & (torch.linalg.vector_norm(raw.float(), dim=-1) > 1.0e-8)
        if not hasattr(self.navigation_model, "mv_encoder"):
            raise AttributeError("v76 frozen MTU3D has no official mv_encoder")
        parameter = next(self.navigation_model.mv_encoder.parameters())
        with torch.no_grad():
            encoded = self.navigation_model.mv_encoder(
                torch.nan_to_num(raw).to(
                    device=parameter.device, dtype=parameter.dtype
                )
            )
        if not torch.is_tensor(encoded) or encoded.shape[:-1] != raw.shape[:-1]:
            raise RuntimeError("v76 frozen mv_encoder returned an invalid tensor")
        output["local_semantic_features"] = encoded * mask.unsqueeze(-1).to(
            encoded.dtype
        )
        output["local_semantic_mask"] = mask
        output["local_semantic_feature_source"] = (
            "same_source_segment_feature_after_frozen_official_mtu3d_mv_encoder"
        )
        return output

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        aligned = self._align_local_semantics(point_memory)
        output = super()._navigation_forward(data_dict, aligned)
        point_aux = self.point_memory_adapter.fusion.last_auxiliary_logits
        semantic_aux = (
            self.point_memory_adapter.fusion.last_semantic_auxiliary_logits
        )
        if point_aux is None or semantic_aux is None:
            raise RuntimeError("v76 hook did not expose auxiliary logits")
        output["ptv3_aux_ground_logits"] = point_aux
        output["ptv3_semantic_aux_ground_logits"] = semantic_aux
        return output
