from ..misc.step_tracker import StepTracker
from .types import Stage


def get_dataset(
    cfg,
    stage: Stage,
    step_tracker: StepTracker | None,
):
    # Dataset construction is training-only. Keep it lazy so importing the
    # encoder for inference does not pull PyTorch Lightning through the
    # evaluation view sampler.
    from .dataset_re10k import DatasetRE10k
    from .view_sampler import get_view_sampler

    view_sampler = get_view_sampler(
        cfg.view_sampler,
        stage,
        cfg.overfit_to_scene is not None,
        cfg.cameras_are_circular,
        step_tracker,
    )
    if cfg.name != "re10k":
        raise KeyError(f"Unknown dataset: {cfg.name}")
    return DatasetRE10k(cfg, stage, view_sampler)


def __getattr__(name: str):
    """Preserve training-time public imports without eager side effects."""

    if name in {"DatasetCfg", "DatasetRE10kCfg", "DatasetRE10k"}:
        from .dataset_re10k import DatasetRE10k, DatasetRE10kCfg

        values = {
            "DatasetCfg": DatasetRE10kCfg,
            "DatasetRE10kCfg": DatasetRE10kCfg,
            "DatasetRE10k": DatasetRE10k,
        }
        return values[name]
    raise AttributeError(name)
