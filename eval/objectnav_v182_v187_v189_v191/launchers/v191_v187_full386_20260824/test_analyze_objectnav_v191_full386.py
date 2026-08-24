from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


PATH = Path(__file__).with_name("analyze_objectnav_v191_full386.py")
SPEC = importlib.util.spec_from_file_location("v191_analyzer", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class V191AnalysisUnitTest(unittest.TestCase):
    def test_benefit_direction(self) -> None:
        self.assertAlmostEqual(MODULE.benefit_delta(0.6, 0.4, "success_025m"), 0.2)
        self.assertAlmostEqual(MODULE.benefit_delta(2.0, 3.0, "final_dtg_m"), 1.0)

    def test_merge_disjoint(self) -> None:
        self.assertEqual(set(MODULE.merge_disjoint({"a": {}}, {"b": {}})), {"a", "b"})
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            MODULE.merge_disjoint({"a": {}}, {"a": {}})

    def test_paired_direction(self) -> None:
        t = {
            "a": {"success_025m": 1.0},
            "b": {"success_025m": 0.0},
            "c": {"success_025m": 0.0},
        }
        c = {
            "a": {"success_025m": 0.0},
            "b": {"success_025m": 1.0},
            "c": {"success_025m": 0.0},
        }
        self.assertEqual(
            MODULE.paired_direction(t, c, "success_025m"),
            {"positive": 1, "negative": 1, "ties": 1},
        )


if __name__ == "__main__":
    unittest.main()
