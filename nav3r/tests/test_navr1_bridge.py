from __future__ import annotations

import json

import numpy as np

from nav3r.integration.navr1_bridge import (
    _select_and_normalize_points,
    prepare_navr1_scene_package,
)


def test_real_zplusm_export_is_packaged_for_navr1(tmp_path) -> None:
    rng = np.random.default_rng(42)
    views, height, width = 3, 4, 5
    points = rng.normal(size=(views, height, width, 3)).astype(np.float32)
    confidence = np.linspace(
        1.0,
        10.0,
        views * height * width,
        dtype=np.float32,
    ).reshape(views, height, width)
    images = rng.random((views, 3, height, width), dtype=np.float32)
    extrinsic = np.zeros((views, 3, 4), dtype=np.float32)
    extrinsic[:, :3, :3] = np.eye(3, dtype=np.float32)
    extrinsic[1, 0, 3] = -0.25
    extrinsic[2, 0, 3] = -0.50
    intrinsic = np.tile(np.eye(3, dtype=np.float32), (views, 1, 1))

    artifacts = prepare_navr1_scene_package(
        export_dict={
            "world_points": points,
            "world_points_conf": confidence,
            "images": images,
            "extrinsic": extrinsic,
            "intrinsic": intrinsic,
        },
        output_dir=str(tmp_path),
        instruction="前往最后一个观察位置",
        max_points=16,
        max_views=3,
        image_size=8,
    )

    package = np.load(artifacts["package"], allow_pickle=False)
    assert package["images_uint8"].shape == (3, 8, 8, 3)
    assert package["point_cloud_world"].shape == (16, 3)
    assert package["point_cloud_normalized"].shape == (16, 3)
    assert package["point_confidence"].shape == (16,)
    assert package["poses_c2w"].shape == (3, 4, 4)

    manifest = json.loads(tmp_path.joinpath("navr1_scene_manifest.json").read_text(encoding="utf-8"))
    assert manifest["random_placeholder_data_used"] is False
    assert manifest["official_navr1_checkpoint_required_for_semantic_policy"] is True

    plan = json.loads(tmp_path.joinpath("navr1_navigation_plan.json").read_text(encoding="utf-8"))
    assert plan["is_navr1_policy_output"] is False
    assert plan["actions"][-1]["action"] == "STOP"


def test_point_selection_preserves_views_instead_of_pure_confidence_topk() -> None:
    # View 0 has all of the highest confidence values. A pure top-k selector
    # collapses to x=0, whereas the bridge must retain coverage from view 1.
    points = np.zeros((2, 8, 8, 3), dtype=np.float32)
    points[1, ..., 0] = 10.0
    colors = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    confidence = np.ones((2, 8, 8), dtype=np.float32)
    confidence[0] = 100.0

    selected, _, _, selected_confidence, _, _ = _select_and_normalize_points(
        points,
        colors,
        confidence,
        max_points=16,
    )

    assert selected.shape == (16, 3)
    assert selected[:, 0].min() == 0.0
    assert selected[:, 0].max() == 10.0
    assert np.any(selected_confidence == 1.0)
    assert np.any(selected_confidence == 100.0)
