from __future__ import annotations

import numpy as np
import pytest
import sys
import types

from nav3r.navigation.r2r_closed_loop import (
    EpisodeSettings,
    exact_dtw_euclidean,
    official_correctnav_sample_indices,
    prepare_official_correctnav_rgb,
    run_r2r_episode,
    summarize_episode_records,
    vlnce_ndtw_sdtw,
)


def _observation(step: int = 0):
    return {
        "rgb": np.full((8, 10, 3), step, dtype=np.uint8),
        "instruction": {"text": "walk to the chair"},
    }


class FakeEnv:
    def __init__(self, end_after: int):
        self.end_after = end_after
        self.steps = []
        self.episode_over = False
        self.sim = self

    def get_agent_state(self):
        position = np.asarray(
            [float(sum(action == 1 for action in self.steps)), 0.0, 0.0]
        )
        rotation = types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        sensor = types.SimpleNamespace(position=position, rotation=rotation)
        return types.SimpleNamespace(
            position=position, rotation=rotation, sensor_states={"rgb": sensor}
        )

    def step(self, action: int):
        self.steps.append(action)
        if action == 0 or len(self.steps) >= self.end_after:
            self.episode_over = True
        return _observation(len(self.steps))

    def get_metrics(self):
        success = float(self.episode_over and self.steps[-1] == 0)
        return {
            "success": success,
            "spl": 0.5 * success,
            "distance_to_goal": max(0.0, 4.0 - len(self.steps)),
            "collisions": {"count": sum(action == 1 for action in self.steps)},
        }


class FixedPolicy:
    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0

    def predict(self, images_rgb, instruction, prediction_horizon, **kwargs):
        self.calls += 1
        self.last_images_rgb = np.asarray(images_rgb)
        self.last_kwargs = kwargs
        return {
            "text": "fixed",
            "actions": self.actions,
            "slow_subgoal": {
                "text": "visible=1 dir_bin=4/8 dist=1-3m",
                "source": "test",
            },
        }


class FixedGeometry:
    def __init__(self, depth: float):
        self.depth = depth
        self.calls = 0

    def reconstruct(self, images_rgb):
        self.calls += 1
        points = np.zeros((40, 60, 3), dtype=np.float32)
        points[..., 2] = self.depth
        return {
            "current_points_camera": points,
            "current_confidence": np.ones((40, 60), dtype=np.float32),
            "runtime": {"frames": len(images_rgb)},
        }


REFERENCE_PATH = [[float(index), 0.0, 0.0] for index in range(11)]


def test_exact_vlnce_dtw_and_success_weighting() -> None:
    trajectory = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    reference = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    assert exact_dtw_euclidean(trajectory, reference) == 1.0
    metrics = vlnce_ndtw_sdtw(
        trajectory, reference, success_distance_m=3.0, success=1.0
    )
    assert metrics["ndtw"] == pytest.approx(np.exp(-1.0 / 6.0))
    assert metrics["sdtw"] == metrics["ndtw"]
    failed = vlnce_ndtw_sdtw(
        trajectory, reference, success_distance_m=3.0, success=0.0
    )
    assert failed["ndtw"] == metrics["ndtw"]
    assert failed["sdtw"] == 0.0


def test_official_mode_executes_four_actions_before_replanning():
    env = FakeEnv(end_after=4)
    policy = FixedPolicy(
        ["TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "TURN_LEFT"]
    )
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=policy,
        settings=EpisodeSettings(policy_mode="official4"),
        episode_id="1",
        reference_path=REFERENCE_PATH,
    )
    assert policy.calls == 1
    assert record["steps"] == 4
    assert env.steps == [2, 3, 1, 2]
    assert policy.last_images_rgb.shape == (1, 384, 384, 3)
    assert policy.last_kwargs["frame_timestamps_seconds"] == [0.0]
    assert policy.last_kwargs["video_duration_seconds"] == 1.0
    assert record["dtw_audit"]["trajectory_positions"] == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ]
    assert record["dtw_audit"]["trajectory_position_count"] == 2


def test_official_rgb_profile_matches_public_opencv_operations():
    cv2 = __import__("cv2")
    frames = np.zeros((1, 5, 7, 3), dtype=np.uint8)
    frames[0, ..., 0] = 11
    frames[0, ..., 1] = 22
    frames[0, ..., 2] = 33
    expected = cv2.resize(
        cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB), (384, 384)
    )
    actual = prepare_official_correctnav_rgb(frames)
    assert actual.shape == (1, 384, 384, 3)
    assert np.array_equal(actual[0], expected)


def test_official_history_sampling_uses_public_integer_truncation() -> None:
    assert official_correctnav_sample_indices(13, 12).tolist() == [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12
    ]


def test_single_mode_reobserves_after_each_action():
    env = FakeEnv(end_after=3)
    policy = FixedPolicy(["TURN_LEFT", "TURN_RIGHT"])
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=policy,
        settings=EpisodeSettings(policy_mode="single1"),
        episode_id="2",
        reference_path=REFERENCE_PATH,
    )
    assert policy.calls == 3
    assert record["inference_calls"] == 3
    assert env.steps == [2, 2, 2]


def test_zplusm_gate_blocks_close_forward_and_stops():
    env = FakeEnv(end_after=10)
    policy = FixedPolicy(["MOVE_FORWARD"])
    geometry = FixedGeometry(depth=0.3)
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=policy,
        geometry_provider=geometry,
        settings=EpisodeSettings(policy_mode="single1_zplusm"),
        episode_id="3",
        reference_path=REFERENCE_PATH,
    )
    assert geometry.calls == 1
    assert env.steps == [0]
    assert record["overrides"] == 1
    assert record["trace"][0]["approved_action"] == "STOP"


def test_zplusm_is_not_called_for_turns():
    env = FakeEnv(end_after=1)
    policy = FixedPolicy(["TURN_RIGHT"])
    geometry = FixedGeometry(depth=0.1)
    run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=policy,
        geometry_provider=geometry,
        settings=EpisodeSettings(policy_mode="single1_zplusm"),
        episode_id="4",
        reference_path=REFERENCE_PATH,
    )
    assert geometry.calls == 0
    assert env.steps == [3]


def test_max_step_stop_is_recorded_without_hidden_extra_action():
    env = FakeEnv(end_after=10)
    policy = FixedPolicy(["MOVE_FORWARD"])
    geometry = FixedGeometry(depth=2.0)
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=policy,
        geometry_provider=geometry,
        settings=EpisodeSettings(
            policy_mode="single1_zplusm",
            max_steps=2,
        ),
        episode_id="5",
        reference_path=REFERENCE_PATH,
    )
    assert env.steps == [1, 0]
    assert record["steps"] == 2
    assert record["trace"][-1]["forced_max_step_stop"] is True
    assert geometry.calls == 1


def test_trace_logs_identity_pose_goal_modalities_chunk_and_latency():
    env = FakeEnv(end_after=1)
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=FixedPolicy(["TURN_LEFT", "STOP"]),
        settings=EpisodeSettings(policy_mode="single1"),
        episode_id="logged",
        sample_identity="paired-sha",
        goal_positions=[[1.0, 2.0, 3.0]],
        reference_path=REFERENCE_PATH,
    )
    step = record["trace"][0]
    assert step["input_sample_identity"] == "paired-sha"
    assert np.asarray(step["input_pose_c2w"]).shape == (4, 4)
    assert np.asarray(step["result_pose_c2w"]).shape == (4, 4)
    assert step["goal_positions"] == [[1.0, 2.0, 3.0]]
    assert step["goal_positions_are_logging_only"] is True
    assert step["modality_validity"]["rgb"] is True
    assert step["modality_used"] == {
        "language": True,
        "rgb": True,
        "depth": False,
        "point": False,
    }
    assert step["predicted_action_chunk"] == ["TURN_LEFT", "STOP"]
    assert step["slow_subgoal"]["source"] == "test"
    assert step["end_to_end_seconds"] > 0.0


def test_video_includes_terminal_action_frame(tmp_path, monkeypatch):
    path = tmp_path / "episode.mp4"
    captured = {}

    def fake_mimsave(video_path, frames, **kwargs):
        captured["frames"] = list(frames)
        video_path.write_bytes(b"nonempty-mp4")

    package = types.ModuleType("imageio")
    module = types.ModuleType("imageio.v2")
    module.mimsave = fake_mimsave
    package.v2 = module
    monkeypatch.setitem(sys.modules, "imageio", package)
    monkeypatch.setitem(sys.modules, "imageio.v2", module)
    env = FakeEnv(end_after=1)
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=FixedPolicy(["STOP"]),
        settings=EpisodeSettings(policy_mode="single1"),
        episode_id="video",
        video_path=path,
        reference_path=REFERENCE_PATH,
    )
    assert record["video_bytes"] > 0
    assert len(captured["frames"]) == 2  # START and the terminal STOP action.


def test_summary_uses_only_complete_records():
    summary = summarize_episode_records(
        [
            {
                "status": "complete",
                "success": 1,
                "spl": 0.5,
                "ndtw": 0.75,
                "sdtw": 0.75,
                "distance_to_goal": 1.0,
                "oracle_success": 1,
                "collision_count": 2,
                "overrides": 1,
                "steps": 4,
                "inference_calls": 1,
                "reconstruction_calls": 1,
            },
            {"status": "error"},
        ]
    )
    assert summary["episodes_complete"] == 1
    assert summary["episodes_error"] == 1
    assert summary["sr"] == 1.0
    assert summary["mean_collisions"] == 2.0
