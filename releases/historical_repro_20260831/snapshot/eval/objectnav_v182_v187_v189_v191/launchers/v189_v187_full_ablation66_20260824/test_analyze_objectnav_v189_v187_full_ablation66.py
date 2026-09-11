from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).with_name(
    "analyze_objectnav_v189_v187_full_ablation66.py"
)
SPEC = importlib.util.spec_from_file_location("v189_analyzer", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PrimitiveActionSchemaTest(unittest.TestCase):
    def test_supports_current_name_schema(self) -> None:
        row = {
            "action_trace": [
                {"action": "turn_left", "step": 0},
                {"action": "MOVE_FORWARD", "step": 1},
            ]
        }
        self.assertEqual(
            MODULE.primitive_actions(row),
            ["name:TURN_LEFT", "name:MOVE_FORWARD"],
        )

    def test_supports_legacy_id_schema(self) -> None:
        row = {"action_trace": [{"action_id": "2"}, {"action_id": 1}]}
        self.assertEqual(MODULE.primitive_actions(row), ["id:2", "id:1"])

    def test_rejects_unknown_schema(self) -> None:
        with self.assertRaisesRegex(KeyError, "neither action nor action_id"):
            MODULE.primitive_actions({"action_trace": [{"step": 0}]})


if __name__ == "__main__":
    unittest.main()
