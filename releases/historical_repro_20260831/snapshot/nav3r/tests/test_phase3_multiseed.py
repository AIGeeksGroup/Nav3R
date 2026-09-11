import json

import pytest

from scripts.select_phase3_candidate import METRIC_WEIGHTS
from scripts.summarize_phase3_multiseed import seed_artifact_provenance, summarize_multiseed


def _metrics(*, raw_acc: float = 1.0, raw_comp: float = 1.0, raw_nc: float = 1.0):
    values = {key: 1.0 for key in METRIC_WEIGHTS}
    values.update(raw_acc=raw_acc, raw_comp=raw_comp, raw_nc=raw_nc)
    return values


def test_multiseed_requires_every_seed_to_pass_strict_gate() -> None:
    baseline = _metrics()
    passing = _metrics(raw_acc=0.97, raw_comp=1.0, raw_nc=0.995)
    failing = _metrics(raw_acc=0.97, raw_comp=1.02, raw_nc=0.995)
    result = summarize_multiseed(
        baseline,
        {"42": passing, "123": passing, "777": failing},
    )
    assert result["seed_count"] == 3
    assert result["eligible_seed_count"] == 2
    assert not result["all_seeds_eligible"]
    assert result["aggregate"]["raw_comp"]["mean"] == pytest.approx(1.02 / 3 + 2 / 3)


def test_multiseed_rejects_fewer_than_three_seeds() -> None:
    with pytest.raises(ValueError, match="At least three"):
        summarize_multiseed(
            _metrics(), {"42": _metrics(), "123": _metrics()}
        )


def test_multiseed_applies_metric_anchored_gate_to_every_seed() -> None:
    baseline = _metrics()
    baseline.update(metric_acc=1.0, metric_comp=1.0, metric_nc=1.0)
    passing = _metrics(raw_acc=0.97, raw_comp=1.0, raw_nc=0.995)
    passing.update(metric_acc=1.0, metric_comp=1.0, metric_nc=1.0)
    hidden_failure = dict(passing)
    hidden_failure["metric_comp"] = 1.02

    result = summarize_multiseed(
        baseline,
        {"42": passing, "123": passing, "777": hidden_failure},
        require_metric_anchored=True,
    )

    assert result["eligible_seed_count"] == 2
    assert not result["all_seeds_eligible"]
    assert "metric_comp" in result["aggregate"]


def test_seed_artifact_provenance_hashes_distinct_files(tmp_path) -> None:
    weights = tmp_path / "seed42.safetensors"
    weights.write_bytes(b"independent seed weights")
    metrics = tmp_path / "metrics.json"
    metrics.write_text('{"mean": {}}', encoding="utf-8")
    (tmp_path / "run_config.json").write_text(
        json.dumps({"weights": str(weights)}), encoding="utf-8"
    )

    provenance = seed_artifact_provenance(metrics)

    assert provenance["weights_path"] == str(weights.resolve())
    assert len(provenance["weights_sha256"]) == 64
    assert len(provenance["metrics_sha256"]) == 64
