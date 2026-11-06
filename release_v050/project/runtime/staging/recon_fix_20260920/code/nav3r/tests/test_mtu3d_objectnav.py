import numpy as np

from nav3r.navigation.mtu3d_objectnav import (
    OccupancyConfig,
    SensorOccupancyMap,
    camera_point_from_z_depth,
    depth_clearance,
    fixed_initial_scan_actions,
    frontier_terminal_escape_action,
    model_ranked_frontier_fallback,
    official_objectnav_metrics,
    objectnav_category_prompt,
    recyclable_unvisited_frontiers,
    select_objectnav_teacher_candidate,
    should_recover_failed_object_waypoint,
    waypoint_action,
    waypoint_redecision_reason,
)


def test_after_decision_teacher_prefers_close_real_object_then_frontier() -> None:
    object_target = select_objectnav_teacher_candidate(
        candidate_real_object_mask=[True, False, True, False],
        candidate_goal_geodesic_m=[0.8, 4.0, 0.6, 2.0],
        object_positive_distance_m=1.0,
    )
    assert object_target == {
        "target_candidate_index": 2,
        "target_candidate_indices": [2, 0],
        "target_positive_count": 2,
        "decision_label": 1,
        "target_kind": "object_within_fixed_goal_viewpoint_distance",
        "target_geodesic_m": 0.6,
    }
    frontier_target = select_objectnav_teacher_candidate(
        candidate_real_object_mask=[True, False, True, False],
        candidate_goal_geodesic_m=[1.2, 4.0, float("inf"), 2.0],
        object_positive_distance_m=1.0,
    )
    assert frontier_target is not None
    assert frontier_target["target_candidate_index"] == 3
    assert frontier_target["target_candidate_indices"] == [3]
    assert frontier_target["target_positive_count"] == 1
    assert frontier_target["decision_label"] == 0


def test_after_decision_teacher_fails_closed_without_reachable_frontier() -> None:
    assert (
        select_objectnav_teacher_candidate(
            candidate_real_object_mask=[True, False],
            candidate_goal_geodesic_m=[2.0, float("inf")],
            object_positive_distance_m=1.0,
        )
        is None
    )


def test_failed_object_recovery_uses_model_ranked_sensor_frontier() -> None:
    frontiers = np.asarray(
        [[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]], dtype=np.float32
    )
    fallback = model_ranked_frontier_fallback(
        frontiers,
        {
            "object_candidate_count": 2,
            "frontier_candidate_count": 2,
            "ground_logits": [9.0, 8.0, -1.0, 2.0],
        },
    )
    assert fallback is not None
    assert fallback["frontier_index"] == 1
    np.testing.assert_array_equal(fallback["target_world"], frontiers[1])


def test_failed_object_recovery_fails_closed_on_misaligned_logits() -> None:
    fallback = model_ranked_frontier_fallback(
        np.asarray([[1.0, 0.0, 2.0]], dtype=np.float32),
        {
            "object_candidate_count": 2,
            "frontier_candidate_count": 2,
            "ground_logits": [9.0, 8.0, 1.0, 2.0],
        },
    )
    assert fallback is None


def test_failed_object_recovery_includes_ggf_executability_failure() -> None:
    assert should_recover_failed_object_waypoint(
        was_object_target=True,
        redecision_reason="greedy_geodesic_follower_failure",
    )
    assert not should_recover_failed_object_waypoint(
        was_object_target=False,
        redecision_reason="greedy_geodesic_follower_failure",
    )
    assert not should_recover_failed_object_waypoint(
        was_object_target=True,
        redecision_reason="frontier_reached",
    )


def test_exhausted_frontier_memory_starts_a_new_sensor_exploration_cycle() -> None:
    raw = np.asarray(
        [[1.0, 0.0, 1.0], [2.0, 0.0, 2.0]], dtype=np.float32
    )
    result = recyclable_unvisited_frontiers(
        raw,
        [raw[0].copy(), raw[1].copy()],
        visited_radius_m=0.8,
    )
    assert result["memory_reset"] is True
    np.testing.assert_array_equal(result["frontiers_world"], raw)


def test_frontier_terminal_escape_advances_after_bounded_depth_scan() -> None:
    depth = np.full((90, 120), 2.0, dtype=np.float32)
    scanning = frontier_terminal_escape_action(
        depth, terminal_turns=5, maximum_terminal_turns=6
    )
    assert scanning["action"] in ("TURN_LEFT", "TURN_RIGHT")
    escape = frontier_terminal_escape_action(
        depth, terminal_turns=6, maximum_terminal_turns=6
    )
    assert escape["action"] == "MOVE_FORWARD"
    assert escape["escape_forward"] is True


def test_habitat_z_depth_unprojection_does_not_normalize_off_axis_ray() -> None:
    point = camera_point_from_z_depth(
        4,
        2,
        2.0,
        width=5,
        height=5,
        hfov_deg=90.0,
    )
    np.testing.assert_allclose(point, [2.0, 0.0, -2.0], atol=1.0e-6)


def test_fixed_initial_scan_is_goal_independent_full_rotation() -> None:
    actions = fixed_initial_scan_actions(24)
    assert actions == ("TURN_LEFT",) * 24
    assert len(actions) * 15.0 == 360.0


def test_fixed_initial_scan_rejects_negative_turn_count() -> None:
    try:
        fixed_initial_scan_actions(-1)
    except ValueError as error:
        assert "non-negative" in str(error)
    else:
        raise AssertionError("negative scan turn count must fail closed")


def test_depth_clearance_uses_near_field_percentile() -> None:
    depth = np.full((90, 120), 3.0, dtype=np.float32)
    depth[30:60, 40:80] = 0.2
    clearance = depth_clearance(depth)
    assert clearance["center"] == np.float32(0.2)
    assert clearance["left"] == 3.0
    assert clearance["right"] == 3.0


def test_waypoint_controller_turns_and_stops_without_goal_input() -> None:
    depth = np.full((90, 120), 3.0, dtype=np.float32)
    rotation = np.eye(3, dtype=np.float32)
    right = waypoint_action(
        agent_position=np.zeros(3),
        agent_rotation_matrix=rotation,
        target_world=np.asarray([2.0, 0.0, 0.0]),
        depth_m=depth,
        is_object_target=False,
    )
    assert right["action"] == "TURN_RIGHT"
    stop = waypoint_action(
        agent_position=np.zeros(3),
        agent_rotation_matrix=rotation,
        target_world=np.asarray([0.1, 0.0, -0.1]),
        depth_m=depth,
        is_object_target=True,
    )
    assert stop["action"] == "STOP"


def test_rgbd_occupancy_generates_sensor_frontiers() -> None:
    mapper = SensorOccupancyMap(
        OccupancyConfig(ray_stride_px=8, maximum_frontiers=5)
    )
    depth = np.full((64, 64), 2.0, dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    mapper.update(depth, pose, hfov_deg=90.0, agent_floor_y=-1.5)
    frontiers = mapper.frontiers(np.zeros(3, dtype=np.float32), pose)
    assert frontiers.ndim == 2
    assert frontiers.shape[1] == 3
    assert 1 <= len(frontiers) <= 5


def test_objectnav_category_prompts_match_official_episode_ids() -> None:
    assert objectnav_category_prompt("sofa") == "sofa"
    assert objectnav_category_prompt("plant") == "plant"
    assert objectnav_category_prompt("tv_monitor") == "tv_monitor"


def test_official_objectnav_metrics_require_stop_and_strict_threshold() -> None:
    no_stop = official_objectnav_metrics(
        initial_dtg_m=4.0,
        final_dtg_m=0.05,
        path_length_m=5.0,
        stop_called=False,
    )
    assert no_stop["success"] == 0.0
    boundary = official_objectnav_metrics(
        initial_dtg_m=4.0,
        final_dtg_m=0.10,
        path_length_m=5.0,
        stop_called=True,
    )
    assert boundary["success"] == 0.0
    success = official_objectnav_metrics(
        initial_dtg_m=4.0,
        final_dtg_m=0.05,
        path_length_m=5.0,
        stop_called=True,
    )
    assert success["success"] == 1.0
    assert success["spl"] == 0.8


def test_waypoint_commitment_does_not_redecide_every_step() -> None:
    assert waypoint_redecision_reason(
        has_target=True,
        is_object_target=True,
        target_distance_m=2.0,
        actions_since_decision=1,
        consecutive_collisions=0,
        nonprogress_actions=1,
        alternating_turn_actions=0,
    ) is None
    assert waypoint_redecision_reason(
        has_target=True,
        is_object_target=False,
        target_distance_m=0.4,
        actions_since_decision=5,
        consecutive_collisions=0,
        nonprogress_actions=0,
        alternating_turn_actions=0,
    ) == "frontier_reached"


def test_sensor_astar_routes_around_obstacle_without_navmesh() -> None:
    mapper = SensorOccupancyMap(OccupancyConfig(resolution_m=0.2))
    mapper.free = {(x, z) for x in range(8) for z in range(7)}
    mapper.occupied = {(3, z) for z in range(7) if z != 5}
    mapper.free.difference_update(mapper.occupied)
    plan = mapper.navigation_subgoal(
        np.asarray([0.1, 0.0, 0.1], dtype=np.float32),
        np.asarray([1.5, 0.0, 0.1], dtype=np.float32),
        obstacle_inflation_cells=0,
    )
    assert plan["status"] == "observed_free_astar"
    assert plan["uses_navmesh"] is False
    assert plan["path_cell_count"] > 8


def test_sensor_astar_never_drives_directly_across_disconnected_space() -> None:
    mapper = SensorOccupancyMap(OccupancyConfig(resolution_m=0.2))
    mapper.free = {(x, 0) for x in range(4)} | {(x, 0) for x in range(10, 14)}
    plan = mapper.navigation_subgoal(
        np.asarray([0.1, 0.0, 0.1], dtype=np.float32),
        np.asarray([2.5, 0.0, 0.1], dtype=np.float32),
        obstacle_inflation_cells=0,
    )
    assert plan["status"] == "observed_free_astar_partial_disconnected"
    assert plan["uses_navmesh"] is False
    assert plan["terminal_world"][0] < 1.0
    assert plan["target_snap_m"] > 1.0


def test_waypoint_controller_respects_half_turn_quantum_deadband() -> None:
    depth = np.full((90, 120), 3.0, dtype=np.float32)
    angle = np.deg2rad(14.9)
    target = np.asarray([np.sin(angle), 0.0, -np.cos(angle)], dtype=np.float32)
    result = waypoint_action(
        agent_position=np.zeros(3),
        agent_rotation_matrix=np.eye(3, dtype=np.float32),
        target_world=target,
        depth_m=depth,
        is_object_target=False,
        turn_threshold_deg=16.0,
    )
    assert result["action"] == "MOVE_FORWARD"

    angle = np.deg2rad(20.0)
    target = np.asarray([np.sin(angle), 0.0, -np.cos(angle)], dtype=np.float32)
    result = waypoint_action(
        agent_position=np.zeros(3),
        agent_rotation_matrix=np.eye(3, dtype=np.float32),
        target_world=target,
        depth_m=depth,
        is_object_target=False,
        turn_threshold_deg=16.0,
    )
    assert result["action"] == "TURN_RIGHT"


def test_waypoint_controller_rotates_at_zero_length_partial_endpoint() -> None:
    depth = np.full((90, 120), 3.0, dtype=np.float32)
    result = waypoint_action(
        agent_position=np.zeros(3),
        agent_rotation_matrix=np.eye(3, dtype=np.float32),
        target_world=np.zeros(3),
        depth_m=depth,
        is_object_target=False,
    )
    assert result["action"] == "TURN_LEFT"


def test_collision_feedback_marks_forward_cell_without_navmesh() -> None:
    mapper = SensorOccupancyMap(OccupancyConfig(resolution_m=0.2))
    mapper.free.add((0, -2))
    update = mapper.mark_collision(
        np.zeros(3, dtype=np.float32),
        np.eye(3, dtype=np.float32),
        attempted_forward_distance_m=0.25,
    )
    assert update["collision_cell"] == [0, -2]
    assert update["uses_navmesh"] is False
    assert (0, -2) in mapper.occupied
    assert (0, -2) not in mapper.free
