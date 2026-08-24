"""Same-forward counterfactual audit for ObjectNav point fusion.

Online rollouts executed in separate processes may produce numerically close
but topologically different FastSAM/MTU3D candidate sets.  Such runs remain
useful navigation interventions, but they cannot establish the exact-zero
identity of a point adapter.  This module audits baseline, correct evidence,
zero evidence, and PTv3-zero outputs against one immutable candidate snapshot
inside one worker process.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import torch


V152_COUNTERFACTUAL_SCHEMA = (
    "nav3r-objectnav-shared-candidate-counterfactual-audit/v152"
)


def _tensor_sha256(name: str, value: torch.Tensor, digest: Any) -> None:
    tensor = value.detach().cpu().contiguous()
    digest.update(name.encode("utf-8"))
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())


def candidate_snapshot_sha256(batch: Mapping[str, Any]) -> str:
    """Hash the exact candidate topology shared by all counterfactual arms."""

    aliases = {
        "query_valid": ("query_pad_masks", "query_valid"),
        "candidate_is_object": ("real_obj_pad_masks", "candidate_is_object"),
        "query_locs": ("query_locs",),
    }
    digest = hashlib.sha256()
    for canonical_name, keys in aliases.items():
        value = next((batch[key] for key in keys if key in batch), None)
        if not torch.is_tensor(value):
            raise KeyError(
                f"shared counterfactual batch lacks tensor {canonical_name}"
            )
        _tensor_sha256(canonical_name, value, digest)
    return digest.hexdigest()


def _finite_max_abs_delta(
    reference: torch.Tensor, observed: torch.Tensor
) -> float:
    if reference.shape != observed.shape:
        raise ValueError(
            "counterfactual output shape mismatch: "
            f"{tuple(reference.shape)} != {tuple(observed.shape)}"
        )
    reference = reference.detach()
    observed = observed.detach()
    if not torch.equal(torch.isfinite(reference), torch.isfinite(observed)):
        return float("inf")
    finite = torch.isfinite(reference)
    if not bool(finite.any()):
        return 0.0
    return float((reference[finite] - observed[finite]).abs().max().cpu())


def compare_logits(
    reference: Mapping[str, Any], observed: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare task logits without tolerances or cross-device exceptions."""

    result: dict[str, Any] = {}
    exact_all = True
    for key in ("ground_logits", "decision_logits"):
        reference_tensor = reference.get(key)
        observed_tensor = observed.get(key)
        if not torch.is_tensor(reference_tensor) or not torch.is_tensor(
            observed_tensor
        ):
            raise KeyError(f"counterfactual output lacks tensor {key}")
        exact = bool(torch.equal(reference_tensor, observed_tensor))
        exact_all &= exact
        result[key] = {
            "exact": exact,
            "max_abs_delta": _finite_max_abs_delta(
                reference_tensor, observed_tensor
            ),
            "argmax_equal": bool(
                torch.equal(
                    reference_tensor.argmax(dim=-1),
                    observed_tensor.argmax(dim=-1),
                )
            ),
        }
    result["all_task_logits_exact"] = exact_all
    return result


def build_shared_counterfactual_audit(
    *,
    batch: Mapping[str, Any],
    baseline: Mapping[str, Any],
    correct: Mapping[str, Any],
    zero_point_evidence: Mapping[str, Any],
    ptv3_backbone_zero: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a serializable audit from one process and candidate snapshot."""

    zero = compare_logits(baseline, zero_point_evidence)
    ptv3_zero = compare_logits(baseline, ptv3_backbone_zero)
    return {
        "schema": V152_COUNTERFACTUAL_SCHEMA,
        "same_process": True,
        "same_stage2_batch_object": True,
        "same_candidate_snapshot": True,
        "candidate_snapshot_sha256": candidate_snapshot_sha256(batch),
        "correct_minus_baseline": compare_logits(baseline, correct),
        "zero_point_evidence_minus_baseline": zero,
        "ptv3_backbone_zero_minus_baseline": ptv3_zero,
        "strict_zero_identity_passed": bool(
            zero["all_task_logits_exact"]
            and ptv3_zero["all_task_logits_exact"]
        ),
        "tolerance_used": False,
    }

