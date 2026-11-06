import pytest
import torch
from torch import nn

from nav3r.training_controls import (
    parameter_anchor_loss,
    resolve_warmup_steps,
    scaled_submodule_parameter_groups,
    warmup_cosine_multiplier,
)


def test_relative_anchor_loss_is_invariant_to_parameter_scale() -> None:
    first = nn.Parameter(torch.tensor([1.1, 2.2]))
    second = nn.Parameter(torch.tensor([11.0, 22.0]))
    loss = parameter_anchor_loss(
        (("first", first), ("second", second)),
        {
            "first": torch.tensor([1.0, 2.0]),
            "second": torch.tensor([10.0, 20.0]),
        },
        mode="relative_rms",
    )
    assert loss is not None
    assert loss.item() == pytest.approx(0.01)


def test_relative_anchor_loss_handles_zero_initialized_tensors() -> None:
    parameter = nn.Parameter(torch.tensor([1e-3, -1e-3]))
    loss = parameter_anchor_loss(
        (("gate", parameter),),
        {"gate": torch.zeros(2)},
        mode="relative_rms",
        scale_floor=1e-3,
    )
    assert loss is not None
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(1.0)


def test_scaled_parameter_groups_are_complete_and_non_overlapping() -> None:
    root = nn.Module()
    root.base = nn.Linear(2, 2)
    root.camera = nn.Linear(2, 1)
    root.base.bias.requires_grad_(False)

    groups = scaled_submodule_parameter_groups(
        root,
        root.camera,
        base_lr=2e-5,
        lr_multiplier=0.25,
    )
    assert [group["lr"] for group in groups] == [2e-5, 5e-6]
    grouped_ids = [id(parameter) for group in groups for parameter in group["params"]]
    expected_ids = [id(parameter) for parameter in root.parameters() if parameter.requires_grad]
    assert sorted(grouped_ids) == sorted(expected_ids)
    assert len(grouped_ids) == len(set(grouped_ids))


@pytest.mark.parametrize(
    ("total_steps", "fraction", "expected"),
    [(500, 0.1, 50), (5, 0.1, 1), (1, 0.1, 0), (100, 0.0, 0)],
)
def test_resolve_warmup_steps(total_steps: int, fraction: float, expected: int) -> None:
    assert resolve_warmup_steps(total_steps, fraction) == expected


def test_resolve_warmup_steps_rejects_full_run_warmup() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        resolve_warmup_steps(100, 1.0)


def test_group_scaled_warmup_cosine_has_expected_endpoints() -> None:
    kwargs = {
        "total_steps": 100,
        "warmup_steps": 10,
        "warmup_start_factor": 0.1,
        "eta_min_factor": 0.1,
    }
    assert warmup_cosine_multiplier(0, **kwargs) == pytest.approx(0.1)
    assert warmup_cosine_multiplier(5, **kwargs) == pytest.approx(0.55)
    assert warmup_cosine_multiplier(10, **kwargs) == pytest.approx(1.0)
    assert warmup_cosine_multiplier(100, **kwargs) == pytest.approx(0.1)


def test_shared_multiplier_preserves_parameter_group_ratio() -> None:
    factor = warmup_cosine_multiplier(
        75,
        total_steps=100,
        warmup_steps=10,
        warmup_start_factor=0.1,
        eta_min_factor=0.1,
    )
    base_lr = 5e-6 * factor
    camera_lr = 1.5e-6 * factor
    assert camera_lr / base_lr == pytest.approx(0.3)


def test_lambda_scheduler_preserves_parameter_group_ratio_across_steps() -> None:
    base = nn.Parameter(torch.zeros(()))
    camera = nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD(
        [{"params": [base], "lr": 5e-6}, {"params": [camera], "lr": 1.5e-6}]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: warmup_cosine_multiplier(
            step,
            total_steps=100,
            warmup_steps=10,
            warmup_start_factor=0.1,
            eta_min_factor=0.1,
        ),
    )
    for _ in range(100):
        lrs = scheduler.get_last_lr()
        assert lrs[1] / lrs[0] == pytest.approx(0.3)
        optimizer.step()
        scheduler.step()
