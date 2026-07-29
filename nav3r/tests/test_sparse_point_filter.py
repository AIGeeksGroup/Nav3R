from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace

import torch

from nav3r.eval.common import merge_and_filter_sparse_points
from nav3r.visualization.utils import merge_sparse_points
from stream3r.models.multiview_dust3r_module import MultiViewDUSt3RLitModule
from stream3r.models.stream3r import STream3R


class SparsePointFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.points = torch.tensor(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]]
        )

    def test_eval_filter_returns_empty_when_all_weights_are_rejected(self) -> None:
        points, weights = merge_and_filter_sparse_points(
            points_list=[self.points],
            weights_list=[torch.tensor([0.1, 0.2, 0.0])],
            min_point_weight=0.2,
            max_points=100,
            point_outlier_quantile=1.0,
        )
        self.assertEqual(tuple(points.shape), (0, 3))
        self.assertEqual(tuple(weights.shape), (0,))

    def test_visualization_filter_returns_empty_when_all_weights_are_rejected(
        self,
    ) -> None:
        points, weights = merge_sparse_points(
            points_list=[self.points],
            weights_list=[torch.tensor([0.1, 0.2, 0.0])],
            min_weight=0.2,
            max_points=100,
            outlier_quantile=1.0,
        )
        self.assertEqual(tuple(points.shape), (0, 3))
        self.assertEqual(tuple(weights.shape), (0,))

    def test_training_filter_returns_empty_when_all_weights_are_rejected(self) -> None:
        module_stub = SimpleNamespace(
            nav3r_min_point_weight=0.2,
            nav3r_point_outlier_quantile=1.0,
            nav3r_max_points=100,
        )
        points, weights = MultiViewDUSt3RLitModule._merge_and_filter_sparse_points(
            module_stub,
            points_list=[self.points],
            weights_list=[torch.tensor([0.1, 0.2, 0.0])],
        )
        self.assertEqual(tuple(points.shape), (0, 3))
        self.assertEqual(tuple(weights.shape), (0,))

    def test_only_strictly_valid_weights_are_kept(self) -> None:
        points, weights = merge_and_filter_sparse_points(
            points_list=[self.points],
            weights_list=[torch.tensor([0.1, 0.2, 0.9])],
            min_point_weight=0.2,
            max_points=100,
            point_outlier_quantile=1.0,
        )
        torch.testing.assert_close(points, self.points[2:3])
        torch.testing.assert_close(weights, torch.tensor([0.9]))

    def test_hint_gate_initialization_is_exposed_for_ablation(self) -> None:
        parameters = inspect.signature(STream3R.__init__).parameters
        self.assertIn("hint_adapter_init_scale", parameters)
        self.assertEqual(parameters["hint_adapter_init_scale"].default, 0.0)


if __name__ == "__main__":
    unittest.main()
