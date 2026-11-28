from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).parent / "nav3r" / "eval" / "confidence_intervention.py"
SPEC = importlib.util.spec_from_file_location("e4_confidence_intervention", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
intervene_confidence_channel = MODULE.intervene_confidence_channel


def fixture() -> tuple[torch.Tensor, torch.Tensor]:
    confidence = torch.tensor([[[[[0.1, 0.2], [0.7, 0.9]]]]])
    mask = torch.tensor([[[[[True, True], [False, True]]]]])
    return confidence, mask


def test_none_is_exact() -> None:
    confidence, mask = fixture()
    output, audit = intervene_confidence_channel(confidence, mask, intervention="none")
    assert torch.equal(output, confidence)
    assert audit["valid_changed_fraction"] == 0.0


def test_valid_one_changes_only_confidence_values() -> None:
    confidence, mask = fixture()
    output, audit = intervene_confidence_channel(confidence, mask, intervention="valid_one")
    assert torch.equal(output, mask.float())
    assert audit["invalid_max_abs_after"] == 0.0


def test_global_constant_preserves_mask_support() -> None:
    confidence, mask = fixture()
    output, _ = intervene_confidence_channel(
        confidence, mask, intervention="global_constant", global_constant=0.5
    )
    assert torch.equal(output[mask], torch.full_like(output[mask], 0.5))
    assert torch.count_nonzero(output[~mask]) == 0


def test_shuffle_is_deterministic_and_preserves_multiset() -> None:
    confidence, mask = fixture()
    first, first_audit = intervene_confidence_channel(
        confidence, mask, intervention="valid_shuffle", shuffle_seed=20260831
    )
    second, _ = intervene_confidence_channel(
        confidence, mask, intervention="valid_shuffle", shuffle_seed=20260831
    )
    assert torch.equal(first, second)
    assert torch.equal(
        torch.sort(first[mask]).values,
        torch.sort(confidence[mask]).values,
    )
    assert torch.count_nonzero(first[~mask]) == 0
    assert first_audit["shuffle_multiset_preserved"] == 1
