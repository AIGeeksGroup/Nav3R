import json
from pathlib import Path

import pytest

from scripts.select_reconstruction_candidate import (
    load_validation_result,
    select_candidate,
)


def _result(raw_acc: float, raw_comp: float, raw_nc: float) -> dict:
    return {
        "mean": {
            "raw_acc": raw_acc,
            "raw_comp": raw_comp,
            "raw_nc": raw_nc,
            "acc": raw_acc,
            "comp": raw_comp,
            "nc": raw_nc,
        }
    }


def test_candidate_selection_enforces_accuracy_bound_then_minimizes_completeness() -> None:
    selected, records = select_candidate(
        ("baseline", _result(1.0, 1.0, 0.5)),
        [
            ("regressed", _result(1.02, 0.7, 0.7)),
            ("candidate-a", _result(1.004, 0.9, 0.5)),
            ("candidate-b", _result(0.99, 0.8, 0.4)),
        ],
        accuracy_tolerance=0.005,
    )
    assert selected == "candidate-b"
    assert [record["eligible"] for record in records] == [False, True, True]


def test_validation_loader_rejects_test_split_and_partial_scene_set(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({"scenes": [{"scene_id": "a"}], **_result(1.0, 1.0, 0.5)}),
        encoding="utf-8",
    )
    config_path = tmp_path / "run_config.json"
    config_path.write_text(json.dumps({"split": "test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="split=train"):
        load_validation_result(metrics_path, ["a"])

    config_path.write_text(json.dumps({"split": "train"}), encoding="utf-8")
    with pytest.raises(ValueError, match="scene mismatch"):
        load_validation_result(metrics_path, ["a", "b"])
