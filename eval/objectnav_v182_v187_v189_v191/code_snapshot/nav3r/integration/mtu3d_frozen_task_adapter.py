"""Small task adapter on frozen goal-conditioned MTU3D candidate queries.

The adapter supplies the task-specific candidate/STOP head that raw SG3D
MTU3D does not have for VLN-CE.  It deliberately consumes no RGB-D, point
features, reference path, or goal coordinates.  A later point adapter can
therefore be compared against this exact shared baseline.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenMTU3DTaskResidual(nn.Module):
    """Low-rank candidate and STOP residual for a frozen MTU3D backbone."""

    def __init__(self, *, hidden_size: int = 768, rank: int = 32) -> None:
        super().__init__()
        if hidden_size < 1 or rank < 1 or rank > hidden_size:
            raise ValueError("invalid frozen-MTU3D task adapter dimensions")
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, 1, bias=False)
        self.candidate_type_bias = nn.Parameter(torch.zeros(2))
        self.ground_scale_raw = nn.Parameter(torch.zeros(()))
        self.decision_scale_raw = nn.Parameter(torch.zeros(()))
        self.gate_raw = nn.Parameter(torch.zeros(()))
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)

    @staticmethod
    def _masked_summary(score: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid = valid.bool()
        mean = (score * valid.to(score.dtype)).sum(dim=-1) / valid.sum(
            dim=-1
        ).clamp_min(1).to(score.dtype)
        maximum = score.masked_fill(~valid, torch.finfo(score.dtype).min).amax(-1)
        return torch.where(valid.any(-1), 0.5 * (mean + maximum), torch.zeros_like(mean))

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)

    def forward(
        self,
        query: torch.Tensor,
        *,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        prompt: Optional[torch.Tensor] = None,
        prompt_pad_masks: Optional[torch.Tensor] = None,
        gate_mode: str = "public",
    ) -> Dict[str, torch.Tensor]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown task adapter gate mode: {gate_mode}")
        if query.ndim != 3 or query.shape[-1] != self.hidden_size:
            raise ValueError("task adapter query must be [B,Q,hidden_size]")
        if query_valid.shape != query.shape[:2] or real_object_mask.shape != query_valid.shape:
            raise ValueError("task adapter candidate masks do not match query")
        valid = query_valid.bool()
        real = real_object_mask.bool() & valid
        frontier = (~real_object_mask.bool()) & valid
        parameter_dtype = self.down.weight.dtype
        normalized = F.layer_norm(
            torch.nan_to_num(query.detach()).to(parameter_dtype),
            (self.hidden_size,),
        )
        score = self.up(F.gelu(self.down(normalized))).squeeze(-1)
        score = score + self.candidate_type_bias[real_object_mask.long()]
        score = score * valid.to(score.dtype)
        ground_raw = F.softplus(self.ground_scale_raw) * score
        class_score = torch.stack(
            (
                self._masked_summary(score, frontier),
                self._masked_summary(score, real),
            ),
            dim=-1,
        )
        decision_raw = F.softplus(self.decision_scale_raw) * class_score
        if gate_mode == "raw":
            gate = ground_raw.new_ones(())
        elif gate_mode == "off":
            gate = ground_raw.new_zeros(())
        else:
            gate = self.public_gate().to(ground_raw.dtype)
        return {
            "ground_delta": gate * ground_raw,
            "decision_delta": gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "gate": gate,
        }

    def apply(
        self,
        baseline: Mapping[str, torch.Tensor],
        data_dict: Mapping[str, torch.Tensor],
        *,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        if "mtu3d_query_features" not in baseline:
            raise KeyError("frozen MTU3D baseline lacks final candidate query features")
        residual = self(
            baseline["mtu3d_query_features"],
            query_valid=data_dict["query_pad_masks"].bool(),
            real_object_mask=data_dict["real_obj_pad_masks"].bool(),
            prompt=data_dict.get("prompt"),
            prompt_pad_masks=data_dict.get("prompt_pad_masks"),
            gate_mode=gate_mode,
        )
        output: Dict[str, Any] = dict(baseline)
        output["ground_logits"] = baseline["ground_logits"] + residual["ground_delta"]
        output["og3d_logits"] = output["ground_logits"]
        output["decision_logits"] = baseline["decision_logits"] + residual["decision_delta"]
        output["mtu3d_task_ground_delta"] = residual["ground_delta"]
        output["mtu3d_task_decision_delta"] = residual["decision_delta"]
        output["mtu3d_task_adapter_gate"] = residual["gate"]
        return output

    def apply_with_raw(
        self,
        baseline: Mapping[str, torch.Tensor],
        data_dict: Mapping[str, torch.Tensor],
    ) -> Dict[str, Any]:
        public = self.apply(baseline, data_dict, gate_mode="public")
        raw = self.apply(baseline, data_dict, gate_mode="raw")
        public["mtu3d_task_raw_ground_logits"] = raw["ground_logits"]
        public["mtu3d_task_raw_decision_logits"] = raw["decision_logits"]
        return public

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": "frozen_mtu3d_goal_query_low_rank_task_stop_residual_v31",
            "hidden_size": self.hidden_size,
            "rank": self.rank,
            "uses_rgbd": False,
            "uses_point_features": False,
            "uses_reference_path": False,
            "uses_goal_coordinates": False,
            "uses_teacher_at_inference": False,
            "candidate_type_used": True,
            "zero_gate_exact_raw_mtu3d": True,
            "public_gate": float(self.public_gate().detach().cpu()),
        }


class FrozenMTU3DDecoupledTaskResidualV123(FrozenMTU3DTaskResidual):
    """Point-free ObjectNav residual with separate ground/decision scorers."""

    def __init__(self, *, hidden_size: int = 768, rank: int = 64) -> None:
        nn.Module.__init__(self)
        if hidden_size < 1 or rank < 1 or rank > hidden_size:
            raise ValueError("invalid decoupled task adapter dimensions")
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.ground_down = nn.Linear(hidden_size, rank, bias=False)
        self.ground_up = nn.Linear(rank, 1, bias=False)
        self.decision_down = nn.Linear(hidden_size, rank, bias=False)
        self.decision_up = nn.Linear(rank, 1, bias=False)
        self.ground_candidate_type_bias = nn.Parameter(torch.zeros(2))
        self.decision_candidate_type_bias = nn.Parameter(torch.zeros(2))
        self.ground_scale_raw = nn.Parameter(torch.zeros(()))
        self.decision_scale_raw = nn.Parameter(torch.zeros(()))
        self.ground_gate_raw = nn.Parameter(torch.zeros(()))
        self.decision_gate_raw = nn.Parameter(torch.zeros(()))
        for layer in (self.ground_down, self.decision_down):
            nn.init.kaiming_uniform_(layer.weight, a=5**0.5)
        for layer in (self.ground_up, self.decision_up):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)

    def public_gate(self) -> torch.Tensor:
        return torch.stack(
            (
                torch.tanh(self.ground_gate_raw),
                torch.tanh(self.decision_gate_raw),
            )
        ).abs().amax()

    def forward(
        self,
        query: torch.Tensor,
        *,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        prompt: Optional[torch.Tensor] = None,
        prompt_pad_masks: Optional[torch.Tensor] = None,
        gate_mode: str = "public",
    ) -> Dict[str, torch.Tensor]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown task adapter gate mode: {gate_mode}")
        if query.ndim != 3 or query.shape[-1] != self.hidden_size:
            raise ValueError("decoupled task query must be [B,Q,hidden_size]")
        if query_valid.shape != query.shape[:2] or real_object_mask.shape != query_valid.shape:
            raise ValueError("decoupled task candidate masks do not match query")
        valid = query_valid.bool()
        real = real_object_mask.bool() & valid
        frontier = (~real_object_mask.bool()) & valid
        dtype = self.ground_down.weight.dtype
        normalized = F.layer_norm(
            torch.nan_to_num(query.detach()).to(dtype),
            (self.hidden_size,),
        )
        ground_score = self.ground_up(
            F.gelu(self.ground_down(normalized))
        ).squeeze(-1)
        decision_score = self.decision_up(
            F.gelu(self.decision_down(normalized))
        ).squeeze(-1)
        candidate_type = real_object_mask.long()
        ground_score = ground_score + self.ground_candidate_type_bias[
            candidate_type
        ]
        decision_score = decision_score + self.decision_candidate_type_bias[
            candidate_type
        ]
        ground_score = ground_score * valid.to(ground_score.dtype)
        decision_score = decision_score * valid.to(decision_score.dtype)
        ground_raw = F.softplus(self.ground_scale_raw) * ground_score
        class_score = torch.stack(
            (
                self._masked_summary(decision_score, frontier),
                self._masked_summary(decision_score, real),
            ),
            dim=-1,
        )
        decision_raw = F.softplus(self.decision_scale_raw) * class_score
        if gate_mode == "raw":
            ground_gate = ground_raw.new_ones(())
            decision_gate = decision_raw.new_ones(())
        elif gate_mode == "off":
            ground_gate = ground_raw.new_zeros(())
            decision_gate = decision_raw.new_zeros(())
        else:
            ground_gate = torch.tanh(self.ground_gate_raw).to(ground_raw.dtype)
            decision_gate = torch.tanh(self.decision_gate_raw).to(
                decision_raw.dtype
            )
        return {
            "ground_delta": ground_gate * ground_raw,
            "decision_delta": decision_gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "ground_gate": ground_gate,
            "decision_gate": decision_gate,
            "gate": torch.stack(
                (ground_gate.abs(), decision_gate.abs())
            ).amax(),
        }

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "frozen_mtu3d_goal_query_decoupled_ground_decision_low_rank_"
                "task_residual_v123"
            ),
            "hidden_size": self.hidden_size,
            "rank": self.rank,
            "uses_rgbd": False,
            "uses_point_features": False,
            "uses_reference_path": False,
            "uses_goal_coordinates": False,
            "uses_teacher_at_inference": False,
            "candidate_type_used": True,
            "separate_ground_and_decision_scorers": True,
            "separate_zero_initialized_public_gates": True,
            "zero_gate_exact_raw_mtu3d": True,
            "public_ground_gate": float(
                torch.tanh(self.ground_gate_raw).detach().cpu()
            ),
            "public_decision_gate": float(
                torch.tanh(self.decision_gate_raw).detach().cpu()
            ),
        }


class FrozenMTU3DGoalConditionedTaskResidualV132(
    FrozenMTU3DDecoupledTaskResidualV123
):
    """Point-free ObjectNav residual conditioned on the official goal prompt."""

    def __init__(
        self,
        *,
        hidden_size: int = 768,
        rank: int = 64,
        prompt_vocab_size: int = 49_408,
        prompt_special_token_floor: int = 49_406,
    ) -> None:
        super().__init__(hidden_size=hidden_size, rank=rank)
        if prompt_vocab_size < 2 or not 0 <= prompt_special_token_floor < (
            prompt_vocab_size
        ):
            raise ValueError("invalid frozen-MTU3D prompt vocabulary contract")
        self.prompt_vocab_size = int(prompt_vocab_size)
        self.prompt_special_token_floor = int(prompt_special_token_floor)
        self.prompt_embedding = nn.Embedding(prompt_vocab_size, rank)
        self.ground_prompt_scale_raw = nn.Parameter(torch.zeros(()))
        self.decision_prompt_scale_raw = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.prompt_embedding.weight, mean=0.0, std=0.02)

    def _goal_embedding(
        self,
        prompt: Optional[torch.Tensor],
        prompt_pad_masks: Optional[torch.Tensor],
        *,
        batch_size: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if prompt is None or prompt_pad_masks is None:
            raise KeyError("goal-conditioned task adapter needs official prompt tokens")
        if prompt.ndim != 2 or prompt.shape != prompt_pad_masks.shape or (
            prompt.shape[0] != batch_size
        ):
            raise ValueError("goal prompt tokens and masks do not align")
        tokens = prompt.long()
        if int(tokens.min()) < 0 or int(tokens.max()) >= self.prompt_vocab_size:
            raise ValueError("goal prompt token exceeds frozen CLIP vocabulary")
        lexical = prompt_pad_masks.bool() & (
            tokens < self.prompt_special_token_floor
        )
        if not bool(lexical.any(dim=-1).all()):
            raise ValueError("goal prompt contains no lexical category token")
        embedded = self.prompt_embedding(tokens)
        goal = (embedded * lexical[..., None].to(embedded.dtype)).sum(dim=1)
        goal = goal / lexical.sum(dim=1, keepdim=True).clamp_min(1).to(
            embedded.dtype
        )
        return F.layer_norm(goal, (self.rank,)).to(dtype)

    def forward(
        self,
        query: torch.Tensor,
        *,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        prompt: Optional[torch.Tensor] = None,
        prompt_pad_masks: Optional[torch.Tensor] = None,
        gate_mode: str = "public",
    ) -> Dict[str, torch.Tensor]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown goal-conditioned gate mode: {gate_mode}")
        if query.ndim != 3 or query.shape[-1] != self.hidden_size:
            raise ValueError("goal-conditioned task query has invalid shape")
        if query_valid.shape != query.shape[:2] or real_object_mask.shape != (
            query_valid.shape
        ):
            raise ValueError("goal-conditioned candidate masks do not align")
        valid = query_valid.bool()
        real = real_object_mask.bool() & valid
        frontier = (~real_object_mask.bool()) & valid
        dtype = self.ground_down.weight.dtype
        normalized = F.layer_norm(
            torch.nan_to_num(query.detach()).to(dtype),
            (self.hidden_size,),
        )
        ground_hidden = F.gelu(self.ground_down(normalized))
        decision_hidden = F.gelu(self.decision_down(normalized))
        goal = self._goal_embedding(
            prompt,
            prompt_pad_masks,
            batch_size=query.shape[0],
            dtype=dtype,
        )
        scale = float(self.rank) ** -0.5
        ground_interaction = (ground_hidden * goal[:, None, :]).sum(-1) * scale
        decision_interaction = (
            decision_hidden * goal[:, None, :]
        ).sum(-1) * scale
        ground_score = self.ground_up(ground_hidden).squeeze(-1) + (
            F.softplus(self.ground_prompt_scale_raw) * ground_interaction
        )
        decision_score = self.decision_up(decision_hidden).squeeze(-1) + (
            F.softplus(self.decision_prompt_scale_raw) * decision_interaction
        )
        candidate_type = real_object_mask.long()
        ground_score = ground_score + self.ground_candidate_type_bias[
            candidate_type
        ]
        decision_score = decision_score + self.decision_candidate_type_bias[
            candidate_type
        ]
        ground_score = ground_score * valid.to(ground_score.dtype)
        decision_score = decision_score * valid.to(decision_score.dtype)
        ground_raw = F.softplus(self.ground_scale_raw) * ground_score
        class_score = torch.stack(
            (
                self._masked_summary(decision_score, frontier),
                self._masked_summary(decision_score, real),
            ),
            dim=-1,
        )
        decision_raw = F.softplus(self.decision_scale_raw) * class_score
        if gate_mode == "raw":
            ground_gate = ground_raw.new_ones(())
            decision_gate = decision_raw.new_ones(())
        elif gate_mode == "off":
            ground_gate = ground_raw.new_zeros(())
            decision_gate = decision_raw.new_zeros(())
        else:
            ground_gate = torch.tanh(self.ground_gate_raw).to(ground_raw.dtype)
            decision_gate = torch.tanh(self.decision_gate_raw).to(
                decision_raw.dtype
            )
        return {
            "ground_delta": ground_gate * ground_raw,
            "decision_delta": decision_gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "ground_gate": ground_gate,
            "decision_gate": decision_gate,
            "gate": torch.stack(
                (ground_gate.abs(), decision_gate.abs())
            ).amax(),
        }

    def audit(self) -> Dict[str, Any]:
        result = super().audit()
        result.update(
            {
                "architecture": (
                    "frozen_mtu3d_official_goal_prompt_conditioned_decoupled_"
                    "task_residual_v132"
                ),
                "prompt_vocab_size": self.prompt_vocab_size,
                "prompt_special_token_floor": self.prompt_special_token_floor,
                "uses_official_goal_category_prompt": True,
                "uses_goal_coordinates": False,
                "uses_point_features": False,
            }
        )
        return result


class FrozenMTU3DVisualSemanticTaskResidualV134(
    FrozenMTU3DGoalConditionedTaskResidualV132
):
    """Point-free task residual using MTU3D's existing segment memories."""

    def __init__(
        self,
        *,
        hidden_size: int = 768,
        rank: int = 64,
        prompt_vocab_size: int = 49_408,
        prompt_special_token_floor: int = 49_406,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            rank=rank,
            prompt_vocab_size=prompt_vocab_size,
            prompt_special_token_floor=prompt_special_token_floor,
        )
        self.ground_down = nn.Linear(2 * hidden_size, rank, bias=False)
        self.decision_down = nn.Linear(2 * hidden_size, rank, bias=False)
        for layer in (self.ground_down, self.decision_down):
            nn.init.kaiming_uniform_(layer.weight, a=5**0.5)

    def _candidate_native_semantics(
        self,
        *,
        query: torch.Tensor,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        mv_seg_fts: torch.Tensor,
        mv_seg_pad_masks: torch.Tensor,
        vocab_seg_fts: torch.Tensor,
        vocab_seg_pad_masks: torch.Tensor,
    ) -> torch.Tensor:
        expected_prefix = query.shape[:2]
        if mv_seg_fts.ndim != 3 or vocab_seg_fts.shape != mv_seg_fts.shape:
            raise ValueError("native MTU3D segment memories do not align")
        if mv_seg_fts.shape[0] != query.shape[0] or (
            mv_seg_fts.shape[-1] != self.hidden_size
        ):
            raise ValueError("native MTU3D segment feature width drifted")
        if mv_seg_pad_masks.shape != mv_seg_fts.shape[:2] or (
            vocab_seg_pad_masks.shape != vocab_seg_fts.shape[:2]
        ):
            raise ValueError("native MTU3D segment masks do not align")
        semantic = query.new_zeros((*expected_prefix, self.hidden_size))
        real = real_object_mask.bool() & query_valid.bool()
        for batch_index in range(query.shape[0]):
            candidate_indices = torch.nonzero(
                real[batch_index], as_tuple=False
            ).flatten()
            mv_indices = torch.nonzero(
                mv_seg_pad_masks[batch_index].bool(), as_tuple=False
            ).flatten()
            vocab_indices = torch.nonzero(
                vocab_seg_pad_masks[batch_index].bool(), as_tuple=False
            ).flatten()
            if not (
                candidate_indices.numel()
                == mv_indices.numel()
                == vocab_indices.numel()
            ):
                raise ValueError(
                    "real candidates and native MTU3D segments are not one-to-one"
                )
            mv = F.layer_norm(
                mv_seg_fts[batch_index, mv_indices].detach().to(query.dtype),
                (self.hidden_size,),
            )
            vocab = F.layer_norm(
                vocab_seg_fts[batch_index, vocab_indices]
                .detach()
                .to(query.dtype),
                (self.hidden_size,),
            )
            semantic[batch_index, candidate_indices] = 0.5 * (mv + vocab)
        return semantic

    def forward(
        self,
        query: torch.Tensor,
        *,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        prompt: Optional[torch.Tensor] = None,
        prompt_pad_masks: Optional[torch.Tensor] = None,
        mv_seg_fts: Optional[torch.Tensor] = None,
        mv_seg_pad_masks: Optional[torch.Tensor] = None,
        vocab_seg_fts: Optional[torch.Tensor] = None,
        vocab_seg_pad_masks: Optional[torch.Tensor] = None,
        gate_mode: str = "public",
    ) -> Dict[str, torch.Tensor]:
        if any(
            value is None
            for value in (
                mv_seg_fts,
                mv_seg_pad_masks,
                vocab_seg_fts,
                vocab_seg_pad_masks,
            )
        ):
            raise KeyError("visual-semantic task adapter needs native MTU3D memories")
        if query.ndim != 3 or query.shape[-1] != self.hidden_size:
            raise ValueError("visual-semantic task query has invalid shape")
        valid = query_valid.bool()
        real = real_object_mask.bool() & valid
        frontier = (~real_object_mask.bool()) & valid
        dtype = self.ground_down.weight.dtype
        normalized_query = F.layer_norm(
            torch.nan_to_num(query.detach()).to(dtype),
            (self.hidden_size,),
        )
        semantic = self._candidate_native_semantics(
            query=normalized_query,
            query_valid=valid,
            real_object_mask=real_object_mask,
            mv_seg_fts=mv_seg_fts,
            mv_seg_pad_masks=mv_seg_pad_masks,
            vocab_seg_fts=vocab_seg_fts,
            vocab_seg_pad_masks=vocab_seg_pad_masks,
        )
        combined = torch.cat((normalized_query, semantic), dim=-1)
        ground_hidden = F.gelu(self.ground_down(combined))
        decision_hidden = F.gelu(self.decision_down(combined))
        goal = self._goal_embedding(
            prompt,
            prompt_pad_masks,
            batch_size=query.shape[0],
            dtype=dtype,
        )
        interaction_scale = float(self.rank) ** -0.5
        ground_score = self.ground_up(ground_hidden).squeeze(-1) + (
            F.softplus(self.ground_prompt_scale_raw)
            * (ground_hidden * goal[:, None, :]).sum(-1)
            * interaction_scale
        )
        decision_score = self.decision_up(decision_hidden).squeeze(-1) + (
            F.softplus(self.decision_prompt_scale_raw)
            * (decision_hidden * goal[:, None, :]).sum(-1)
            * interaction_scale
        )
        candidate_type = real_object_mask.long()
        ground_score = ground_score + self.ground_candidate_type_bias[
            candidate_type
        ]
        decision_score = decision_score + self.decision_candidate_type_bias[
            candidate_type
        ]
        ground_score = ground_score * valid.to(ground_score.dtype)
        decision_score = decision_score * valid.to(decision_score.dtype)
        ground_raw = F.softplus(self.ground_scale_raw) * ground_score
        class_score = torch.stack(
            (
                self._masked_summary(decision_score, frontier),
                self._masked_summary(decision_score, real),
            ),
            dim=-1,
        )
        decision_raw = F.softplus(self.decision_scale_raw) * class_score
        if gate_mode == "raw":
            ground_gate = ground_raw.new_ones(())
            decision_gate = decision_raw.new_ones(())
        elif gate_mode == "off":
            ground_gate = ground_raw.new_zeros(())
            decision_gate = decision_raw.new_zeros(())
        elif gate_mode == "public":
            ground_gate = torch.tanh(self.ground_gate_raw).to(ground_raw.dtype)
            decision_gate = torch.tanh(self.decision_gate_raw).to(
                decision_raw.dtype
            )
        else:
            raise ValueError(f"unknown visual-semantic gate mode: {gate_mode}")
        return {
            "ground_delta": ground_gate * ground_raw,
            "decision_delta": decision_gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "ground_gate": ground_gate,
            "decision_gate": decision_gate,
            "gate": torch.stack(
                (ground_gate.abs(), decision_gate.abs())
            ).amax(),
        }

    def apply(
        self,
        baseline: Mapping[str, torch.Tensor],
        data_dict: Mapping[str, torch.Tensor],
        *,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        if "mtu3d_query_features" not in baseline:
            raise KeyError("frozen MTU3D baseline lacks final candidate queries")
        residual = self(
            baseline["mtu3d_query_features"],
            query_valid=data_dict["query_pad_masks"].bool(),
            real_object_mask=data_dict["real_obj_pad_masks"].bool(),
            prompt=data_dict.get("prompt"),
            prompt_pad_masks=data_dict.get("prompt_pad_masks"),
            mv_seg_fts=data_dict.get("mv_seg_fts"),
            mv_seg_pad_masks=data_dict.get("mv_seg_pad_masks"),
            vocab_seg_fts=data_dict.get("vocab_seg_fts"),
            vocab_seg_pad_masks=data_dict.get("vocab_seg_pad_masks"),
            gate_mode=gate_mode,
        )
        output: Dict[str, Any] = dict(baseline)
        output["ground_logits"] = baseline["ground_logits"] + residual[
            "ground_delta"
        ]
        output["og3d_logits"] = output["ground_logits"]
        output["decision_logits"] = baseline["decision_logits"] + residual[
            "decision_delta"
        ]
        output["mtu3d_task_ground_delta"] = residual["ground_delta"]
        output["mtu3d_task_decision_delta"] = residual["decision_delta"]
        output["mtu3d_task_adapter_gate"] = residual["gate"]
        return output

    def audit(self) -> Dict[str, Any]:
        result = super().audit()
        result.update(
            {
                "architecture": (
                    "frozen_mtu3d_native_visual_semantic_goal_prompt_task_"
                    "residual_v134"
                ),
                "uses_native_mtu3d_mv_segment_features": True,
                "uses_native_mtu3d_vocabulary_segment_features": True,
                "uses_extra_perception_model": False,
                "uses_point_features": False,
                "uses_goal_coordinates": False,
            }
        )
        return result

def load_frozen_mtu3d_task_adapter(
    path: str,
    *,
    device: torch.device,
    expected_stage2_sha256: Optional[str] = None,
) -> tuple[FrozenMTU3DTaskResidual, Dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    schema = payload.get("schema")
    if schema not in {
        "nav3r-frozen-mtu3d-task-adapter/v31",
        "nav3r-frozen-mtu3d-decoupled-task-adapter/v123",
        "nav3r-frozen-mtu3d-goal-conditioned-task-adapter/v132",
        "nav3r-frozen-mtu3d-visual-semantic-task-adapter/v134",
    }:
        raise ValueError("unsupported frozen MTU3D task adapter checkpoint")
    if expected_stage2_sha256 is not None and (
        str(payload.get("mtu3d_stage2_checkpoint_sha256"))
        != str(expected_stage2_sha256)
    ):
        raise ValueError("task adapter MTU3D checkpoint identity mismatch")
    architecture = payload.get("architecture") or {}
    adapter_class = (
        FrozenMTU3DVisualSemanticTaskResidualV134
        if schema == "nav3r-frozen-mtu3d-visual-semantic-task-adapter/v134"
        else (
            FrozenMTU3DGoalConditionedTaskResidualV132
            if schema == "nav3r-frozen-mtu3d-goal-conditioned-task-adapter/v132"
            else (
                FrozenMTU3DDecoupledTaskResidualV123
                if schema == "nav3r-frozen-mtu3d-decoupled-task-adapter/v123"
                else FrozenMTU3DTaskResidual
            )
        )
    )
    adapter = adapter_class(
        hidden_size=int(architecture.get("hidden_size", 768)),
        rank=int(architecture.get("rank", 32)),
        **(
            {
                "prompt_vocab_size": int(
                    architecture.get("prompt_vocab_size", 49_408)
                ),
                "prompt_special_token_floor": int(
                    architecture.get("prompt_special_token_floor", 49_406)
                ),
            }
            if schema
            in {
                "nav3r-frozen-mtu3d-goal-conditioned-task-adapter/v132",
                "nav3r-frozen-mtu3d-visual-semantic-task-adapter/v134",
            }
            else {}
        ),
    ).to(device)
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.eval()
    for parameter in adapter.parameters():
        parameter.requires_grad = False
    return adapter, payload
