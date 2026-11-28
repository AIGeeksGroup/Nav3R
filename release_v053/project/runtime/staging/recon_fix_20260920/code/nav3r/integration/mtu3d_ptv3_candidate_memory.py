"""Candidate-conditioned high-resolution PTv3 memory for frozen MTU3D.

This is the production successor to the global 512-token point-memory bridge.
It never averages an entire reconstructed scene into one vector.  Instead, a
deterministic metric binding first selects a small multi-scale neighbourhood
for every MTU3D candidate, then one trainable cross-attention update is applied
after encoder layer 3 (zero-based layer index 2).  Both Sonata/PTv3 and MTU3D
remain frozen.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_bridge import FixedLogitCalibrator
from .ptv3_candidate_local import (
    DEFAULT_LOCAL_SHELLS,
    attach_same_source_segment_semantics,
    bind_highres_ptv3_to_candidates,
)
from .ptv3_token_encoder import PTV3TokenEncoder


def _clone_tensor_container(value: Any) -> Any:
    """Clone mutable MTU3D tensors without copying models or metadata."""

    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_tensor_container(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_tensor_container(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_tensor_container(item) for item in value)
    return value


def _masked_mean(
    values: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    valid = valid.bool()
    clean = torch.nan_to_num(values) * valid.unsqueeze(-1).to(values.dtype)
    denominator = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(values.dtype)
    return clean.sum(dim=-2) / denominator


class CandidateLocalPTV3CrossAttention(nn.Module):
    """Fuse one candidate only with its own metric-local PTv3 evidence."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        num_heads: int,
        semantic_feature_dim: Optional[int] = None,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        coordinate_scale_m: float = 3.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if point_feature_dim < 1 or hidden_size < 1:
            raise ValueError("Point and MTU3D feature dimensions must be positive")
        if hidden_size % num_heads:
            raise ValueError("MTU3D hidden size must be divisible by attention heads")
        if shell_count < 1 or coordinate_scale_m <= 0:
            raise ValueError("Shell count and coordinate scale must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.semantic_feature_dim = (
            None if semantic_feature_dim is None else int(semantic_feature_dim)
        )
        self.shell_count = int(shell_count)
        self.coordinate_scale_m = float(coordinate_scale_m)

        self.point_norm = nn.LayerNorm(self.point_feature_dim)
        self.point_projector = nn.Linear(self.point_feature_dim, self.hidden_size)
        self.relative_projector = nn.Sequential(
            nn.Linear(4 + self.shell_count, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        # Confidence, log observation count, and normalized age.  Missing
        # fields are represented by zeros, so all cache variants share exactly
        # the same parameterization.
        self.quality_projector = nn.Sequential(
            nn.Linear(3, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.semantic_projector = (
            None
            if self.semantic_feature_dim is None
            else nn.Sequential(
                nn.LayerNorm(self.semantic_feature_dim),
                nn.Linear(self.semantic_feature_dim, self.hidden_size),
            )
        )
        self.goal_projector = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.query_norm = nn.LayerNorm(self.hidden_size)
        self.memory_norm = nn.LayerNorm(self.hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            self.hidden_size,
            self.num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(self.hidden_size)
        self.output_ffn = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size * 2),
            nn.GELU(),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
        )
        # tanh(0) is exactly zero while its derivative is non-zero.
        self.gate_raw = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any],
        key: str,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        value = point_memory.get(key)
        if value is None:
            return reference.new_zeros(reference.shape)
        value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
        if value.ndim == reference.ndim + 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.shape != reference.shape:
            raise ValueError(f"{key} must have shape {reference.shape}, got {value.shape}")
        return torch.nan_to_num(value)

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "query_locs",
            "query_valid",
            "goal_tokens",
            "goal_valid",
            "gate_mode",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"Candidate-local point memory lacks fields: {missing}")
        features = point_memory["local_backbone_features"]
        point_locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        shell_index = point_memory["local_shell_index"].long()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        goal_tokens = point_memory["goal_tokens"]
        goal_valid = point_memory["goal_valid"].bool()
        gate_mode = str(point_memory["gate_mode"])

        if query.ndim != 3 or features.ndim != 4:
            raise ValueError("Query must be [B,Q,C] and local features [B,Q,K,D]")
        if query.shape[:2] != features.shape[:2]:
            raise ValueError("Candidate count differs between MTU3D and PTv3 memory")
        if query.shape[-1] != self.hidden_size:
            raise ValueError("MTU3D query hidden size does not match the adapter")
        if features.shape[-1] != self.point_feature_dim:
            raise ValueError("PTv3 high-resolution feature dimension does not match")
        if point_locs.shape != (*features.shape[:3], 3):
            raise ValueError("Candidate-local point locations must be [B,Q,K,3]")
        if distance.shape != features.shape[:3] or point_valid.shape != features.shape[:3]:
            raise ValueError("Candidate-local distance/mask shapes do not match")
        if shell_index.shape != features.shape[:3]:
            raise ValueError("Candidate-local shell indices do not match")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("Aligned candidate locations must be [B,Q,>=3]")
        if query_valid.shape != query.shape[:2]:
            raise ValueError("Candidate validity mask does not match query")
        if goal_tokens.ndim != 3 or goal_tokens.shape[0] != query.shape[0]:
            raise ValueError("Goal tokens must be [B,L,C]")
        if goal_tokens.shape[-1] != self.hidden_size or goal_valid.shape != goal_tokens.shape[:2]:
            raise ValueError("Goal token dimensions or validity mask do not match")
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"Unknown candidate-local gate mode: {gate_mode}")

        point_valid = point_valid & query_valid.unsqueeze(-1)
        active = query_valid & point_valid.any(dim=-1)
        if not bool(active.any()):
            return query

        parameter_dtype = self.point_projector.weight.dtype
        clean_features = torch.nan_to_num(features).to(parameter_dtype)
        clean_locs = torch.nan_to_num(point_locs).to(parameter_dtype)
        clean_query_locs = torch.nan_to_num(query_locs[..., :3]).to(parameter_dtype)
        clean_distance = torch.nan_to_num(distance).to(parameter_dtype)

        projected = self.point_projector(self.point_norm(clean_features))
        relative_xyz = (
            clean_locs - clean_query_locs.unsqueeze(-2)
        ) / self.coordinate_scale_m
        relative_distance = clean_distance.unsqueeze(-1) / self.coordinate_scale_m
        shell_one_hot = F.one_hot(
            shell_index.clamp(min=0, max=self.shell_count - 1),
            num_classes=self.shell_count,
        ).to(parameter_dtype)
        shell_one_hot = shell_one_hot * point_valid.unsqueeze(-1).to(parameter_dtype)
        relative = torch.cat((relative_xyz, relative_distance, shell_one_hot), dim=-1)
        projected = projected + self.relative_projector(relative)

        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp_min(0.0)
        observation_count = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(point_valid.any()):
            age_scale = age[point_valid].abs().amax().clamp_min(1.0)
            age = age / age_scale
        quality = torch.stack((confidence, observation_count, age), dim=-1)
        projected = projected + self.quality_projector(quality)

        semantic = point_memory.get("local_semantic_features")
        if semantic is not None:
            if self.semantic_projector is None:
                raise ValueError(
                    "Semantic point features were supplied but the adapter has no semantic projector"
                )
            if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
                raise ValueError("Candidate-local semantic feature shape does not match")
            semantic_mask = point_memory.get("local_semantic_mask")
            if semantic_mask is None:
                semantic_mask = point_valid
            else:
                semantic_mask = torch.as_tensor(
                    semantic_mask, device=point_valid.device, dtype=torch.bool
                )
                if semantic_mask.shape != point_valid.shape:
                    raise ValueError("Local semantic mask shape does not match points")
                semantic_mask = semantic_mask & point_valid
            semantic_projected = self.semantic_projector(
                torch.nan_to_num(semantic).to(parameter_dtype)
            )
            projected = projected + semantic_projected * semantic_mask.unsqueeze(
                -1
            ).to(parameter_dtype)
        projected = self.memory_norm(projected)
        projected = projected * point_valid.unsqueeze(-1).to(projected.dtype)

        goal_context = _masked_mean(
            goal_tokens.to(parameter_dtype), goal_valid
        )
        conditioned_query = self.query_norm(
            query.to(parameter_dtype) + self.goal_projector(goal_context).unsqueeze(1)
        )
        batch_size, query_count, local_count = point_valid.shape
        flat_active = active.reshape(-1)
        active_query = conditioned_query.reshape(-1, self.hidden_size)[flat_active]
        active_memory = projected.reshape(
            batch_size * query_count, local_count, self.hidden_size
        )[flat_active]
        active_mask = point_valid.reshape(batch_size * query_count, local_count)[
            flat_active
        ]
        base_active = query.to(parameter_dtype).reshape(-1, self.hidden_size)[flat_active]

        def evidence_update(memory: torch.Tensor) -> torch.Tensor:
            attended, _ = self.cross_attention(
                active_query.unsqueeze(1),
                memory,
                memory,
                key_padding_mask=~active_mask,
                need_weights=False,
            )
            updated = self.output_norm(base_active + attended.squeeze(1))
            updated = updated + self.output_ffn(updated)
            return updated - base_active

        # A trainable query/goal-only transformation can otherwise improve
        # every non-empty control, letting a wrong-scene point cloud beat the
        # correct one merely by acting as an adapter trigger.  Subtract the
        # response to an identically masked null memory so attention/output
        # biases and the generic query path cancel exactly.  The public update
        # can therefore depend only on candidate-bound point evidence.
        active_delta = evidence_update(active_memory) - evidence_update(
            torch.zeros_like(active_memory)
        )
        delta = torch.zeros_like(query, dtype=parameter_dtype)
        delta.reshape(-1, self.hidden_size)[flat_active] = active_delta
        delta = delta.to(query.dtype)

        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(query.dtype)
        return query + gate * delta

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)


class MTU3DCandidateLocalPointMemory(nn.Module):
    """Single PTv3 insertion after MTU3D layer 3 and before layer 4."""

    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = None,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
    ) -> None:
        super().__init__()
        layers = navigation_model.unified_encoder.unified_encoder
        if layer_index < 0 or layer_index >= len(layers) - 1:
            raise ValueError("Candidate-local insertion must precede a later MTU3D layer")
        source = layers[layer_index].memory2ca.get("mv")
        if source is None:
            raise ValueError(f"MTU3D layer {layer_index} has no mv cross-attention")
        source_attention = source.multihead_attn
        self.layer_index = int(layer_index)
        self.fusion = CandidateLocalPTV3CrossAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source_attention.embed_dim),
            num_heads=int(source_attention.num_heads),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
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
                "candidate_local_highres_ptv3_evidence_centered_"
                "single_mtu3d_insertion_v26"
            ),
            "insertion_after_zero_based_layer": self.layer_index,
            "insertion_before_zero_based_layer": self.layer_index + 1,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "attention_heads": self.fusion.num_heads,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "global_point_pool_used": False,
            "point_tokens_appended_to_mv": False,
            "null_memory_response_subtracted": True,
            "query_goal_only_residual_path": False,
            "public_gate": float(self.fusion.public_gate().detach().cpu()),
        }


class MTU3DPTV3CandidateMemorySystem(nn.Module):
    """Frozen Sonata/PTv3 + frozen MTU3D + trainable candidate-local adapter."""

    LOGIT_KEYS = ("ground_logits", "og3d_logits", "decision_logits", "query_cls_logits")

    def __init__(
        self,
        point_encoder: PTV3TokenEncoder,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = None,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
    ) -> None:
        super().__init__()
        if not bool(getattr(point_encoder, "retain_high_resolution_cache", False)):
            raise ValueError(
                "Candidate-local fusion requires PTV3TokenEncoder(retain_high_resolution_cache=True)"
            )
        self.point_encoder = point_encoder
        self.navigation_model = navigation_model
        self.shells = tuple((float(a), float(b), int(k)) for a, b, k in shells)
        self.point_memory_adapter = MTU3DCandidateLocalPointMemory(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
        )
        self.logit_calibrator = FixedLogitCalibrator()

    def _point_memory(
        self,
        data_dict: Mapping[str, Any],
        point_cache: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        required = ("query_pad_masks", "ptv3_query_locs")
        missing = [key for key in required if key not in data_dict]
        if missing:
            raise KeyError(f"Candidate-local fusion requires MTU3D fields: {missing}")
        local = bind_highres_ptv3_to_candidates(
            point_cache,
            query_locs=data_dict["ptv3_query_locs"],
            query_valid=data_dict["query_pad_masks"].bool(),
            shells=self.shells,
        )
        local.update(
            {
                "query_locs": data_dict["ptv3_query_locs"],
                "query_valid": data_dict["query_pad_masks"].bool(),
                "gate_mode": gate_mode,
            }
        )
        attach_same_source_segment_semantics(local, data_dict)
        # Real Query3DVLE writes its encoded prompt into this mutable payload
        # immediately before unified encoding.  Explicit pre-encoded fields are
        # also supported for isolated tests and offline feature-cache training.
        if "mtu3d_goal_tokens" in data_dict:
            local["goal_tokens"] = data_dict["mtu3d_goal_tokens"]
            local["goal_valid"] = data_dict["mtu3d_goal_valid"].bool()
        return local

    def prepare_local_memory(
        self,
        data_dict: Mapping[str, Any],
        point_cache: Mapping[str, Any],
        *,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        """Bind a high-resolution cache once for decision-synchronous storage.

        The returned tensors contain only the fixed 64-token metric
        neighbourhood of each MTU3D candidate.  They contain neither ObjectNav
        goal coordinates nor trainable adapter activations and can therefore be
        saved immediately before the policy decision, then labelled by the
        evaluator afterwards.
        """

        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"Unknown candidate-local gate mode: {gate_mode}")
        return self._point_memory(data_dict, point_cache, gate_mode=gate_mode)

    def _decorate_local_output(
        self,
        output: Dict[str, Any],
        point_memory: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        output.update(
            {
                "ptv3_fusion_scale": self.public_fusion_scale(),
                "ptv3_candidate_local_enabled": True,
                "ptv3_global_pool_used_for_fusion": False,
                "ptv3_local_shells_m": [list(shell) for shell in self.shells],
                "ptv3_local_has_evidence": point_memory["local_has_evidence"],
                "ptv3_local_shell_counts": point_memory["local_shell_counts"],
                "ptv3_candidate_memory_audit": self.point_memory_adapter.audit(),
                "ptv3_gate_mode": gate_mode,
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

    def forward_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Train/evaluate from a pre-bound causal candidate-memory artifact."""

        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        raw_memory = _clone_tensor_container(dict(local_memory))
        raw_memory["gate_mode"] = "raw"
        public_memory = _clone_tensor_container(dict(local_memory))
        public_memory["gate_mode"] = "public"
        raw_output = self._navigation_forward(data_dict, raw_memory)
        output = self._navigation_forward(data_dict, public_memory)
        for key in self.LOGIT_KEYS:
            if key in raw_output:
                output[f"ptv3_raw_{key}"] = raw_output[key]
        return self._decorate_local_output(
            output, public_memory, gate_mode="zero_exact_single_internal_layer_gate"
        )

    def forward_public_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        """Run a single branch from decision-synchronous local evidence."""

        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"Unknown candidate-local gate mode: {gate_mode}")
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        point_memory = _clone_tensor_container(dict(local_memory))
        point_memory["gate_mode"] = gate_mode
        output = self._navigation_forward(data_dict, point_memory)
        return self._decorate_local_output(output, point_memory, gate_mode=gate_mode)

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: MutableMapping[str, Any],
    ) -> Dict[str, Any]:
        # Upstream Query3DVLE rewrites prompt padding masks and appends outputs
        # in-place.  Raw/public/baseline branches must never share those mutable
        # tensors, otherwise branch order can masquerade as a point-cloud gain.
        batch = _clone_tensor_container(dict(data_dict))
        if "ptv3_tokens" in batch:
            raise RuntimeError("Candidate-local fusion forbids legacy mv token append")
        batch["nav3r_point_memory_adapter"] = self.point_memory_adapter
        batch["nav3r_point_memory"] = point_memory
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
        point_cache = self.point_encoder.encode_frozen_backbone(ptv3_input)
        return self.forward_from_point_cache(
            data_dict,
            point_cache,
            baseline_output=baseline_output,
        )

    def forward_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        raw_memory = self._point_memory(data_dict, point_cache, gate_mode="raw")
        public_memory = dict(raw_memory)
        public_memory["gate_mode"] = "public"
        raw_output = self._navigation_forward(data_dict, raw_memory)
        output = self._navigation_forward(data_dict, public_memory)
        for key in self.LOGIT_KEYS:
            if key in raw_output:
                output[f"ptv3_raw_{key}"] = raw_output[key]
        output.update(
            {
                "ptv3_fusion_scale": self.public_fusion_scale(),
                "ptv3_candidate_local_enabled": True,
                "ptv3_global_pool_used_for_fusion": False,
                "ptv3_local_shells_m": [list(shell) for shell in self.shells],
                "ptv3_local_has_evidence": public_memory["local_has_evidence"],
                "ptv3_local_shell_counts": public_memory["local_shell_counts"],
                "ptv3_candidate_memory_audit": self.point_memory_adapter.audit(),
                "ptv3_gate_mode": "zero_exact_single_internal_layer_gate",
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

    def forward_public_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        """Run one point-conditioned MTU3D branch without the raw audit pass.

        The regular :meth:`forward_from_point_cache` deliberately evaluates
        both the raw (unit gate) and public (learned gate) paths.  Large causal
        panels only need the public prediction for each fixed intervention;
        evaluating the unused raw path would nearly double validation cost.
        This helper is prediction-equivalent to the public branch and keeps the
        same cloning, calibration and metadata rules.
        """

        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"Unknown candidate-local gate mode: {gate_mode}")
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        point_memory = self._point_memory(
            data_dict,
            point_cache,
            gate_mode=gate_mode,
        )
        output = self._navigation_forward(data_dict, point_memory)
        output.update(
            {
                "ptv3_fusion_scale": self.public_fusion_scale(),
                "ptv3_candidate_local_enabled": True,
                "ptv3_global_pool_used_for_fusion": False,
                "ptv3_local_shells_m": [list(shell) for shell in self.shells],
                "ptv3_local_has_evidence": point_memory["local_has_evidence"],
                "ptv3_local_shell_counts": point_memory["local_shell_counts"],
                "ptv3_candidate_memory_audit": self.point_memory_adapter.audit(),
                "ptv3_gate_mode": gate_mode,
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


def configure_frozen_candidate_memory_training(
    system: MTU3DPTV3CandidateMemorySystem,
) -> Dict[str, Any]:
    """Freeze both pretrained models; train only the candidate-local adapter."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    for parameter in system.point_memory_adapter.parameters():
        parameter.requires_grad = True
    trainable_names = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    forbidden = [
        name
        for name in trainable_names
        if name.startswith("navigation_model.") or name.startswith("point_encoder.")
    ]
    if forbidden:
        raise RuntimeError(f"Pretrained parameters became trainable: {forbidden[:8]}")
    return {
        "policy": "frozen_sonata_and_mtu3d_candidate_local_adapter_only",
        "trainable_parameter_count": sum(
            p.numel() for p in system.parameters() if p.requires_grad
        ),
        "frozen_parameter_count": sum(
            p.numel() for p in system.parameters() if not p.requires_grad
        ),
        "trainable_names": trainable_names,
        "architecture_audit": system.point_memory_adapter.audit(),
    }


def candidate_memory_optimizer_groups(
    system: MTU3DPTV3CandidateMemorySystem,
    *,
    adapter_lr: float = 1.0e-4,
    gate_lr: float = 1.0e-3,
) -> list[Dict[str, Any]]:
    if adapter_lr <= 0 or gate_lr <= 0:
        raise ValueError("Learning rates must be positive")
    gate_parameters = []
    adapter_parameters = []
    for name, parameter in system.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("gate_raw"):
            gate_parameters.append(parameter)
        else:
            adapter_parameters.append(parameter)
    if not gate_parameters or not adapter_parameters:
        raise RuntimeError("Configure frozen candidate-memory training first")
    return [
        {"params": adapter_parameters, "lr": float(adapter_lr), "name": "candidate_local_adapter"},
        {"params": gate_parameters, "lr": float(gate_lr), "name": "zero_exact_gate"},
    ]
