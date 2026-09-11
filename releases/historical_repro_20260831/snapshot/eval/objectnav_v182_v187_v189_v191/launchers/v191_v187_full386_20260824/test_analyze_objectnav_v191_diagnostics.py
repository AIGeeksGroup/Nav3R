from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

import pytest


PATH = Path(__file__).with_name("analyze_objectnav_v191_diagnostics.py")
SPEC = importlib.util.spec_from_file_location("v191_diag", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_first_divergence_handles_equal_prefix_and_length() -> None:
    assert MODULE.first_divergence(["a", "b"], ["a", "c"]) == 1
    assert MODULE.first_divergence(["a"], ["a", "b"]) == 1
    assert MODULE.first_divergence(["a"], ["a"]) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [(2.9, "[0,3)"), (3.0, "[3,5)"), (9.9, "[5,10)"), (10.0, "[10,inf)")],
)
def test_dtg_bins_are_fixed(value: float, expected: str) -> None:
    assert MODULE.dtg_bin({"initial_dtg_m": value}) == expected


def test_update_acceptance_uses_scan_and_navigation_requests() -> None:
    row = {
        "initial_scan_geometry_update_requests": 10,
        "initial_scan_successful_point_updates": 9,
        "navigation_geometry_update_requests": 10,
        "navigation_successful_point_updates": 7,
    }
    assert MODULE.update_acceptance(row) == pytest.approx(0.8)


def test_diagnostics_were_fixed_before_fresh320_completion() -> None:
    prereg = json.loads(
        PATH.with_name("preregistration_diagnostics.json").read_text(encoding="utf-8")
    )
    assert prereg["created_before_fresh320_completion"] is True
    assert prereg["partial_performance_metrics_read_or_used"] is False
    assert prereg["fixed_strata"]["initial_dtg_m"] == [
        [0.0, 3.0],
        [3.0, 5.0],
        [5.0, 10.0],
        [10.0, None],
    ]
    assert prereg["script_sha256"] == hashlib.sha256(PATH.read_bytes()).hexdigest()
