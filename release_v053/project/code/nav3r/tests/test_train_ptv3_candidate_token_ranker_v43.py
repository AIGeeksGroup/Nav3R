from __future__ import annotations

from scripts.train_ptv3_candidate_token_ranker_v43 import (
    cap_rows_per_scene_episode_balanced,
    paired_scene_bootstrap,
    state_dict_sha256,
)

import torch


def rows(scene: str, episode: str, count: int) -> list[dict[str, object]]:
    return [
        {
            "scene_id": scene,
            "episode_identity_sha256": episode,
            "decision_index": index,
        }
        for index in range(count)
    ]


def test_v43_cap_balances_episodes_and_temporal_stages() -> None:
    values = rows("s", "a", 100) + rows("s", "b", 20) + rows("s", "c", 5)
    selected = cap_rows_per_scene_episode_balanced(values, 15)
    assert len(selected) == 15
    by_episode = {}
    for row in selected:
        by_episode.setdefault(row["episode_identity_sha256"], []).append(
            row["decision_index"]
        )
    assert set(by_episode) == {"a", "b", "c"}
    assert all(len(indices) == 5 for indices in by_episode.values())
    assert by_episode["a"][0] == 0 and by_episode["a"][-1] == 99
    assert by_episode["b"][0] == 0 and by_episode["b"][-1] == 19
    assert by_episode["c"] == [0, 1, 2, 3, 4]


def test_v43_cap_redistributes_short_episode_quota_deterministically() -> None:
    values = rows("s", "a", 1) + rows("s", "b", 20)
    first = cap_rows_per_scene_episode_balanced(values, 10)
    second = cap_rows_per_scene_episode_balanced(list(reversed(values)), 10)
    identity = lambda row: (
        row["episode_identity_sha256"], row["decision_index"]
    )
    assert len(first) == 10
    assert list(map(identity, first)) == list(map(identity, second))
    assert sum(row["episode_identity_sha256"] == "a" for row in first) == 1


def test_v43_cap_preserves_all_rows_below_limit_and_separates_scenes() -> None:
    values = rows("b", "x", 2) + rows("a", "y", 3)
    selected = cap_rows_per_scene_episode_balanced(values, 4)
    assert len(selected) == len(values)
    assert [row["scene_id"] for row in selected] == ["a", "a", "a", "b", "b"]


def test_v43_paired_audit_measures_prediction_and_logit_change() -> None:
    correct = {
        "records": [
            {
                "identity": "a:0",
                "scene": "s",
                "loss": 0.1,
                "correct": 1,
                "prediction": 1,
                "valid_logits": [0.0, 1.0],
            }
        ]
    }
    control = {
        "records": [
            {
                "identity": "a:0",
                "scene": "s",
                "loss": 0.5,
                "correct": 0,
                "prediction": 0,
                "valid_logits": [1.0, 0.0],
            }
        ]
    }
    result = paired_scene_bootstrap(correct, control, 7)
    assert result["prediction_change_rate"] == 1.0
    assert result["mean_paired_max_abs_logit_delta"] == 1.0


def test_v43_state_hash_changes_only_when_tensor_content_changes() -> None:
    state = {"weight": torch.tensor([[1.0, 2.0]])}
    before = state_dict_sha256(state)
    assert before == state_dict_sha256({"weight": state["weight"].clone()})
    state["weight"][0, 0] = 3.0
    assert before != state_dict_sha256(state)
