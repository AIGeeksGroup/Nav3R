from __future__ import annotations

import importlib.util
from pathlib import Path


ANALYZER = (
    Path(__file__).parent
    / "code_snapshot"
    / "experiment"
    / "analyze_v179_large66.py"
)
SPEC = importlib.util.spec_from_file_location("v179_analysis", ANALYZER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

MECHANISM_ANALYZER = (
    Path(__file__).parent
    / "code_snapshot"
    / "experiment"
    / "analyze_v179_mechanism.py"
)
MECHANISM_SPEC = importlib.util.spec_from_file_location(
    "v179_mechanism_analysis", MECHANISM_ANALYZER
)
assert MECHANISM_SPEC is not None and MECHANISM_SPEC.loader is not None
MECHANISM_MODULE = importlib.util.module_from_spec(MECHANISM_SPEC)
MECHANISM_SPEC.loader.exec_module(MECHANISM_MODULE)


def row(*, stop_called: bool) -> dict[str, float | bool]:
    return {
        "stop_called": stop_called,
        "final_dtg_m": 0.05,
        "initial_dtg_m": 5.0,
        "path_length_m": 10.0,
    }


def test_habitat_010_requires_stop_but_mtu3d_025_does_not() -> None:
    without_stop = row(stop_called=False)
    assert MODULE.success_at(without_stop, 0.10, require_stop=True) == 0.0
    assert MODULE.spl_at(without_stop, 0.10, require_stop=True) == 0.0
    assert MODULE.success_at(without_stop, 0.25, require_stop=False) == 1.0
    assert MODULE.spl_at(without_stop, 0.25, require_stop=False) == 0.5


def test_both_conventions_accept_a_stopped_close_episode() -> None:
    stopped = row(stop_called=True)
    assert MODULE.success_at(stopped, 0.10, require_stop=True) == 1.0
    assert MODULE.success_at(stopped, 0.25, require_stop=False) == 1.0


def test_mechanism_audit_uses_the_same_explicit_conventions() -> None:
    without_stop = row(stop_called=False)
    assert MECHANISM_MODULE.success(
        without_stop, 0.10, require_stop=True
    ) == 0
    assert MECHANISM_MODULE.success(
        without_stop, 0.25, require_stop=False
    ) == 1
