from __future__ import annotations

from nav3r.navigation import mtu3d_vlnce as MODULE


def test_vlnce_instruction_and_reference_path_are_read_verbatim() -> None:
    episode = {
        "instruction": {"instruction_text": "Turn left and stop near the rug. "},
        "reference_path": [[0, 0, 0], [1, 0, 0]],
    }
    assert MODULE.vlnce_instruction_text(episode) == "Turn left and stop near the rug."
    assert MODULE.vlnce_reference_path(episode) == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def test_vlnce_ndtw_uses_separate_dense_gt_by_episode_id() -> None:
    payload = {"17": {"locations": [[0, 0, 0], [0.25, 0, 0], [1, 0, 0]]}}
    assert MODULE.vlnce_ndtw_ground_truth(payload, 17) == [
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ]


def test_vlnce_ndtw_ignores_duplicate_turn_positions_like_official_measure() -> None:
    trajectory = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]]
    reference = [[0, 0, 0], [1, 0, 0]]
    assert MODULE.trajectory_dtw_distance(trajectory, reference) == 0.0
    metrics = MODULE.official_vlnce_metrics(
        initial_dtg_m=5.0,
        final_dtg_m=2.0,
        path_length_m=6.0,
        stop_called=True,
        success_distance_m=3.0,
        trajectory=trajectory,
        reference_path=reference,
        oracle_min_dtg_m=2.0,
    )
    assert metrics["success"] == 1.0
    assert metrics["spl"] == 5.0 / 6.0
    assert metrics["ndtw"] == 1.0
    assert metrics["sdtw"] == 1.0
    assert metrics["oracle_success"] == 1.0


def test_vlnce_success_and_sdtw_require_stop() -> None:
    metrics = MODULE.official_vlnce_metrics(
        initial_dtg_m=5.0,
        final_dtg_m=1.0,
        path_length_m=5.0,
        stop_called=False,
        success_distance_m=3.0,
        trajectory=[[0, 0, 0], [1, 0, 0]],
        reference_path=[[0, 0, 0], [1, 0, 0]],
        oracle_min_dtg_m=1.0,
    )
    assert metrics["success"] == 0.0
    assert metrics["spl"] == 0.0
    assert metrics["ndtw"] == 1.0
    assert metrics["sdtw"] == 0.0
    assert metrics["oracle_success"] == 1.0


def test_vlnce_teacher_uses_reachable_closest_synchronized_candidate() -> None:
    teacher = MODULE.select_vlnce_teacher_candidate(
        candidate_real_object_mask=[False, True, False],
        candidate_goal_geodesic_m=[4.0, 1.5, float("inf")],
    )
    assert teacher == {
        "target_candidate_index": 1,
        "decision_label": 1,
        "target_candidate_geodesic_m": 1.5,
    }
