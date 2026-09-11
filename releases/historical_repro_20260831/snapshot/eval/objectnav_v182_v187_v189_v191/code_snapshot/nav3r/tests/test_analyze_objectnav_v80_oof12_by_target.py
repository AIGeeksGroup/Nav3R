from pathlib import Path

from scripts.analyze_objectnav_v80_oof12_by_target import read_labels, summarize


def test_target_type_label_inventory_and_summary(tmp_path: Path):
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "\n".join(
            (
                '{"episode_identity_sha256":"a","decision_index":0,'
                '"decision_label":1,"scene_id":"s"}',
                '{"episode_identity_sha256":"b","decision_index":1,'
                '"decision_label":0,"scene_id":"s"}',
            )
        )
        + "\n",
        encoding="utf-8",
    )
    by_identity, report = read_labels(labels)
    assert set(by_identity) == {"a:0", "b:1"}
    assert report["object_teacher_count"] == 1
    assert report["frontier_teacher_count"] == 1
    metrics = summarize(
        [
            {
                "scene": "s",
                "ground_correct": 1,
                "decision_correct": 1,
                "joint_correct": 1,
                "loss": 0.5,
            }
        ]
    )
    assert metrics["ground_accuracy"] == 1.0
    assert metrics["mean_loss"] == 0.5
