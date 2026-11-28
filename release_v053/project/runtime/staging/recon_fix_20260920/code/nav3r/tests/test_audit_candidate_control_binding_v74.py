from __future__ import annotations

from scripts.audit_candidate_control_binding_v74 import audit_local_memory
from nav3r.tests.test_train_online_candidate_local_v26 import local_fixture


def test_v74_controls_break_candidate_binding_and_preserve_other_modalities() -> None:
    local = local_fixture()
    local["local_point_locs"][0, 1, :, 1] += 0.4
    audit = audit_local_memory(local, seed=17)
    assert audit["coordinate_changed_candidate_count"] == 2
    assert audit["shell_changed_candidate_count"] == 2
    assert audit["semantic_changed_candidate_count"] == 2
    assert all(audit["coordinate_control_invariants"].values())
    assert all(audit["semantic_control_invariants"].values())
