from scripts.analyze_candidate_causal_by_target_type_v77 import analyze


def _record(condition, identity, ground, loss):
    return {
        "condition": condition,
        "identity": identity,
        "loss": loss,
        "ground_correct": ground,
        "decision_correct": 1,
        "joint_correct": ground,
    }


def test_target_type_analysis_keeps_object_and_frontier_paired():
    labels = [
        {"episode_identity_sha256": "a", "decision_index": 0, "decision_label": 1},
        {"episode_identity_sha256": "b", "decision_index": 1, "decision_label": 0},
    ]
    records = [
        _record("correct", "a:0", 1, 1.0),
        _record("correct", "b:1", 0, 2.0),
        _record("semantic_shuffle", "a:0", 0, 3.0),
        _record("semantic_shuffle", "b:1", 1, 1.0),
    ]
    report = analyze(records, labels)
    assert report["conditions"]["correct"]["object"]["ground_accuracy"] == 1.0
    assert report["conditions"]["correct"]["frontier"]["ground_accuracy"] == 0.0
    assert (
        report["paired_vs_correct"]["semantic_shuffle"]["object"][
            "net_ground_corrections"
        ]
        == 1
    )
    assert (
        report["paired_vs_correct"]["semantic_shuffle"]["frontier"][
            "net_ground_corrections"
        ]
        == -1
    )

