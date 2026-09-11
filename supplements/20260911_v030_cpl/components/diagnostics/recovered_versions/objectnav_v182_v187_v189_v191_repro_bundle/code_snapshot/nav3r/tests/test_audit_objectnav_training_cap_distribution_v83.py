from scripts.audit_objectnav_training_cap_distribution_v83 import CAPS, class_counts


def test_cap_audit_class_counts_and_predeclared_caps():
    rows = [
        {"decision_label": 0, "decision_index": 0},
        {"decision_label": 1, "decision_index": 2},
    ]
    report = class_counts(rows)
    assert report["rows"] == 2
    assert report["object"] == 1
    assert report["frontier"] == 1
    assert report["decision_index"]["median"] == 1.0
    assert CAPS[0] == 5
    assert 64 in CAPS
