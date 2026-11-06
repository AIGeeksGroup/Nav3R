import torch

from stream3r.models.components.aggregator.streamaggregator import (
    summarize_local_hint_gate,
)


def test_local_gate_summary_tracks_confidence_quartiles() -> None:
    confidence = torch.tensor([[[0.1], [0.3], [0.7], [0.9]]])
    gate = torch.tensor([[[0.2], [0.6], [1.4], [1.8]]])
    present = torch.ones_like(confidence)

    summary = summarize_local_hint_gate(confidence, gate, present)

    torch.testing.assert_close(summary["mean"], torch.tensor(1.0))
    torch.testing.assert_close(summary["low"], torch.tensor(0.2))
    torch.testing.assert_close(summary["high"], torch.tensor(1.8))
    torch.testing.assert_close(summary["correlation"], torch.tensor(1.0))


def test_local_gate_summary_ignores_absent_patches() -> None:
    confidence = torch.tensor([[[0.1], [0.9]]])
    gate = torch.tensor([[[0.2], [1.8]]])
    present = torch.tensor([[[0.0], [1.0]]])

    summary = summarize_local_hint_gate(confidence, gate, present)

    torch.testing.assert_close(summary["mean"], torch.tensor(1.8))
    torch.testing.assert_close(summary["low"], torch.tensor(1.8))
    torch.testing.assert_close(summary["high"], torch.tensor(1.8))
    torch.testing.assert_close(summary["correlation"], torch.tensor(0.0))
