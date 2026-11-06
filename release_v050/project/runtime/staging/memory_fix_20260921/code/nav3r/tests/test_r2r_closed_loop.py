from __future__ import annotations

import numpy as np

from nav3r.navigation.r2r_closed_loop import (
    EpisodeSettings,
    run_r2r_episode,
    summarize_episode_records,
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

    def predict(self, images_rgb, instruction, prediction_horizon):
        self.calls += 1
        return {"text": "fixed", "actions": self.actions}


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
    )
    assert policy.calls == 1
    assert record["steps"] == 4
    assert env.steps == [2, 3, 1, 2]


def test_single_mode_reobserves_after_each_action():
    env = FakeEnv(end_after=3)
    policy = FixedPolicy(["TURN_LEFT", "TURN_RIGHT"])
    record = run_r2r_episode(
        env=env,
        initial_observation=_observation(),
        semantic_policy=policy,
        settings=EpisodeSettings(policy_mode="single1"),
        episode_id="2",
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
    )
    assert env.steps == [1, 0]
    assert record["steps"] == 2
    assert record["trace"][-1]["forced_max_step_stop"] is True
    assert geometry.calls == 1


def test_summary_uses_only_complete_records():
    summary = summarize_episode_records(
        [
            {
                "status": "complete",
                "success": 1,
                "spl": 0.5,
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
