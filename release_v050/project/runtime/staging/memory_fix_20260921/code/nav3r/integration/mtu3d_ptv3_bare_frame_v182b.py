"""Bare-frame (v182b) deployment-provenance contract for the Nav3R-new arm.

Program ``bare_frame_20260918``: the baseline is the BARE frozen MTU3D model.
The frozen point-free task adapter "v132" must not appear anywhere (no arm,
no training frame, no residual).  The v182 architecture (candidate-local PTv3
memory inserted once after MTU3D layer 3, before frozen layer 4, through the
zero-initialised quality gate) and the v183 arbitration rule are unchanged;
only the training recipe/data/selection are new.

This module is imported by ``scripts/mtu3d_objectnav_worker.py`` **only**
under ``--allow-v182b-bare-adapter`` and by
``scripts/build_v182b_deployment_provenance.py``.  It never changes the
behaviour of the original v182/v183 admission (``validate_v182_training_report``
and ``validate_v183_mechanism_report`` stay byte-identical).

Field contract for the NEW trainer modes (``objectnav_v182b_source`` /
``objectnav_v182b_gate``): the per-seed Phase-B ``training_report.json`` keeps
the original v182 keys and adds

* ``reference_frame``: ``"bare_mtu3d"``
* ``shared_task_adapter_checkpoint_sha256`` (and/or ``shared_task_adapter_sha256``): ``null``
* ``shared_point_free_task_adapter_used``: ``false``
* ``training_scenes`` / ``selection_scenes`` / ``confirmation_scenes``: the
  three-way scene partition of the trainer (``split_protocol``); confirmation
  scenes never enter the trainer and are disjoint from BOTH the training and
  the selection (checkpoint-/seed-selection) scenes
* ``v182_onpolicy_label_acceptance.rollout_policy``: ``"frozen_mtu3d_baseline"``
  with null collector point/task adapter SHAs
* ``teacher_label_sha256``: identity of the bare on-policy label set

Keys prefixed ``v182b_`` are accepted as aliases of the ``v182_`` keys.
Every check below is fail-closed: a missing key is a failure.

Binding (round 2): the v183 mechanism report is admitted only when it is bound
to the deployed adapter (``selected_gate_adapter_sha256``), its frozen Phase-A
source, the label set (``teacher_label_sha256``) and the confirmation scenes of
the training report, and when its ``evidence`` block (the offline gate
evaluator / probe run that produced the records) itself declares bare-frame
provenance.  ``pipeline_smoke_only=True`` (worker flag
``--v182b-pipeline-smoke-only``, chain-smoke only) keeps every structural and
binding check but waives the numeric gates and admits fixture reports; the
acceptance dicts then carry ``pipeline_smoke_only: true`` so no record produced
that way can be mistaken for evidence.

Exploratory best-seed path (2026-09-19, lead-approved, NOT confirmatory): when
the preregistered median seed fails, the lead may run a clearly labelled
exploratory 66-panel with the best seed.  ``exploratory=True`` (worker flag
``--allow-v182b-exploratory-provenance``) admits provenance whose aggregate /
mechanism report carry ``exploratory: true`` and ``confirmatory: false``:
the three-seed aggregate's EFFICACY direction checks
(``V182B_AGGREGATE_EFFICACY_CHECKS``) and the mechanism report's EFFICACY gates
(``V182B_MECHANISM_EXPLORATORY_WAIVED_GATES``: net rescue > 0, gain > 0,
scene-bootstrap ci95_low > 0) are waived and listed; every integrity, binding
and provenance check (record/scene floors, the t>=4 Decision-change limit,
PTv3-zero exact baseline, gate/source SHA binding, confirmation-scene subset,
bare frame, no v132, no fixture) stays.  Without the flag exploratory
provenance is refused exactly like any non-passing aggregate; with the flag
both acceptance dicts carry ``exploratory_best_seed: true`` and
``confirmatory: false`` plus the ``NOT_CONFIRMATORY`` banner, so every record
of such a run is self-labelling.

Decision-change gate mode (2026-09-19, E3_DECISIONS r5 clarification, NOT a
relaxed result threshold): the preregistered mechanism gate ``maximum_decision_
prediction_change_rate_from_decision_4 <= 0.02`` measures how often the point
branch's OWN Decision argmax differs from the baseline.  Under the bare-frame
R0 recipe (Decision CE weight 1) that rate is large by construction, and the
FIXED v183 rule rejects exactly those rows, so the deployed Decision tensor is
the bare baseline on every record.  A mechanism report may therefore declare
``decision_change_gate_mode``:

* ``"hard"`` (default; a report without the key is ``hard``): unchanged, the
  2 % limit is enforced;
* ``"descriptive"``: ONLY admitted together with ``exploratory=True`` (worker
  flag ``--allow-v182b-exploratory-provenance``); the report must quote the r5
  reason verbatim (``V182B_DECISION_CHANGE_DESCRIPTIVE_REASON``), record the
  t>=4 change rate with the threshold it would have been compared to
  (``decision_change_gate`` block), come from E4 evidence, and the HARD gate
  ``deployed_decision_exact_baseline_every_record`` (E4 per-row
  ``deployed_decision_logits_exact_baseline`` true on EVERY record, rate 1.0)
  is enforced instead.  In the default confirmatory path a descriptive-mode
  report is refused.  Both acceptance dicts echo the mode and the reason.
"""

from __future__ import annotations

import json
from typing import Any, Mapping


V182B_REFERENCE_FRAME = "bare_mtu3d"
V182B_ROLLOUT_POLICY = "frozen_mtu3d_baseline"
V182B_TRAINING_REPORT_SCHEMAS = (
    "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182",
    "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182b",
)
V182B_GATE_FUSION_MODES = ("objectnav_v182b_gate", "objectnav_v182_gate")
V182B_SOURCE_FUSION_MODES = ("objectnav_v182b_source", "objectnav_v182_source")
V182B_SOURCE_SCHEMAS = (
    "nav3r-mtu3d-ptv3-layer34-source/v182",
    "nav3r-mtu3d-ptv3-layer34-source/v182b",
)
V182B_AGGREGATE_SCHEMA = (
    "nav3r-objectnav-v182b-bare-layer34-three-seed-aggregate/v1"
)
V182B_MECHANISM_SCHEMA = (
    "nav3r-v182b-bare-heldout-active-class-risk-analysis/v1"
)
V182B_MECHANISM_ROLE = (
    "official_hm3d_train_heldout_mechanism_confirmation_bare_frame"
)
V182B_RUNTIME_ACCEPTANCE_SCHEMA = (
    "nav3r-v182b-bare-layer34-quality-runtime-acceptance/v1"
)
V183B_RUNTIME_ACCEPTANCE_SCHEMA = (
    "nav3r-v183-active-class-safe-bare-runtime-acceptance/v1"
)
V182B_SEED_SELECTION_RULE = (
    "largest_heldout_train_online_action_gain_then_lower_harm_"
    "then_larger_ground_gain"
)
V183_DEPLOYED_RULE = (
    "abstain_early_object_open_late_frontier_margin_at_least_0.025"
)
V183_FRONTIER_MARGIN_THRESHOLD = 0.025
V183_LAST_FORCED_FRONTIER_DECISION_INDEX = 3
SEEDS = (42, 123, 777)

# Where the mechanism records may come from (both replay the FIXED rule).
V182B_MECHANISM_EVIDENCE_SOURCES = (
    "e4_offline_gate_evaluation",  # scripts/evaluate_v182b_offline_gate.py output
    "frozen_gate_probe",  # scripts/probe_v182b_bare_active_class_risk.py output
)

# The v132 point-free task adapter of the ICRA submission.  Its checkpoint
# SHA256 and directory name must not appear in any bare-frame artifact.
V132_TASK_ADAPTER_SHA256 = (
    "ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45"
)
V132_FORBIDDEN_MARKERS = (
    V132_TASK_ADAPTER_SHA256,
    "objectnav_v132_goal_prompt",
    "best_objectnav_task_adapter.pt",
    "frozen_v175_bounded_source_policy",
)

# Preregistered mechanism-confirmation gates for the FIXED v183 rule replayed
# on bare-frame held-out official-train records (the rule itself is not
# re-selected; these gates only decide whether the fixed rule may be deployed
# on top of the new bare-frame adapter).
V182B_MECHANISM_GATES = {
    "minimum_record_count": 300,
    "minimum_scene_count": 10,
    "deployed_rule_net_rescue_strictly_positive": True,
    "deployed_rule_gain_over_baseline_strictly_positive": True,
    "deployed_rule_scene_bootstrap_ci95_low_strictly_positive": True,
    "maximum_decision_prediction_change_rate_from_decision_4": 0.02,
    "ptv3_zero_exact_baseline_every_record": True,
}
# Gates waived (and listed) under pipeline_smoke_only; everything else holds.
V182B_MECHANISM_SMOKE_WAIVED_GATES = (
    "minimum_record_count",
    "minimum_scene_count",
    "deployed_rule_net_rescue_strictly_positive",
    "deployed_rule_gain_over_baseline_strictly_positive",
    "deployed_rule_scene_bootstrap_ci95_low_strictly_positive",
    "maximum_decision_prediction_change_rate_from_decision_4",
)
# Never waived: schema/scope, v132 markers, binding to the deployed adapter/source/labels/scenes,
# evidence provenance, integrity flags (incl. PTv3-zero exact baseline every record).

# ---- exploratory best-seed path (NOT confirmatory) --------------------------
V182B_EXPLORATORY_SELECTED_BY = "exploratory_best_seed"
V182B_NOT_CONFIRMATORY_BANNER = (
    "NOT_CONFIRMATORY: exploratory best-seed deployment (the preregistered median "
    "seed failed the offline gate); efficacy gates waived and listed; this "
    "provenance and every record produced with it cannot support any claim and "
    "exist only to decide whether to continue"
)
# Efficacy (direction) checks of the three-seed aggregate that the exploratory
# path waives; every other aggregate check is an integrity/provenance check.
V182B_AGGREGATE_EFFICACY_CHECKS = (
    "mean_online_action_gain_strictly_positive",
    "at_least_two_of_three_online_action_gains_positive",
    "mean_ground_gain_nonnegative",
    "no_seed_online_action_below_baseline_by_more_than_half_pp",
    "aggregate_online_rescue_exceeds_harm",
)
# Efficacy gates of the mechanism report waived (and listed) by the exploratory
# path.  NOT waived: minimum_record_count, minimum_scene_count,
# maximum_decision_prediction_change_rate_from_decision_4,
# ptv3_zero_exact_baseline_every_record, and every binding/evidence/integrity check.
V182B_MECHANISM_EXPLORATORY_WAIVED_GATES = (
    "deployed_rule_net_rescue_strictly_positive",
    "deployed_rule_gain_over_baseline_strictly_positive",
    "deployed_rule_scene_bootstrap_ci95_low_strictly_positive",
)

# ---- Decision-change gate mode (E3_DECISIONS r5, 2026-09-19 09:10 UTC) -------
V182B_DECISION_CHANGE_GATE_MODES = ("hard", "descriptive")
V182B_DECISION_CHANGE_GATE_DEFAULT = "hard"
V182B_DECISION_CHANGE_GATE_NAME = "maximum_decision_prediction_change_rate_from_decision_4"
V182B_DEPLOYED_DECISION_EXACT_GATE = "deployed_decision_exact_baseline_every_record"
# Verbatim quote of E3_DECISIONS_20260918.md revision r5, section
# "部署完整性门的澄清（不是放宽结果阈值）" (sha256 c556b3b6becf07456714ff24d1c0e9bd4c8abefb83954f3377bf153263a54082).
V182B_DECISION_CHANGE_DESCRIPTIVE_REASON = (
    "探索性 provenance 构建在\"t≥4 点云分支 Decision 预测改变率 ≤ 2%\"上停下（种子 777 为 45.4%）。"
    "该 2% 沿用自旧 v132 参考系的 v183 机制报告（旧 v182 几乎不改 Decision）。"
    "在裸参考系下 R0 以权重 1 训练 Decision CE，点云分支的 Decision 预测本就大量偏离基线，"
    "而 v183 的规则正是\"Decision 类别不一致即回退\"；"
    "E4b 已逐行核验**部署输出的 Decision 与基线 100% 逐位相等**。"
    "澄清：硬门 = 部署 Decision 逐位等于基线（每条记录）；点云分支的 Decision 预测改变率改为描述性统计。"
    "该澄清以单独命名的选项实现（默认仍为旧的硬门），仅用于探索性包；确认性路径不变。"
)
V182B_DECISION_CHANGE_HARD_REASON = (
    "preregistered hard gate: t>=4 point-branch Decision-prediction change rate <= 2% "
    "(V182B_MECHANISM_GATES); the E3_DECISIONS r5 descriptive clarification is NOT applied"
)
V182B_DECISION_CHANGE_POLICY_SOURCE = {
    "document": "publication/bare_frame_program_20260918/E3_DECISIONS_20260918.md",
    "revision": "r5 (2026-09-19 09:10 UTC)",
    "section": "部署完整性门的澄清（不是放宽结果阈值）",
    "sha256": "c556b3b6becf07456714ff24d1c0e9bd4c8abefb83954f3377bf153263a54082",
}


def decision_change_gate_mode(payload: Mapping[str, Any]) -> str:
    """The declared Decision-change gate mode of an artifact (absent key == hard)."""
    mode = payload.get("decision_change_gate_mode", V182B_DECISION_CHANGE_GATE_DEFAULT)
    if mode not in V182B_DECISION_CHANGE_GATE_MODES:
        raise RuntimeError(
            f"unknown decision_change_gate_mode {mode!r} (expected one of {V182B_DECISION_CHANGE_GATE_MODES})"
        )
    return str(mode)


def _check_decision_change_gate_marking(payload: Mapping[str, Any], *, exploratory: bool, label: str) -> str:
    """Shared marking rule: descriptive mode is exploratory-only and must quote the r5 reason."""
    mode = decision_change_gate_mode(payload)
    if mode == "descriptive":
        if not exploratory:
            raise RuntimeError(
                f"v182b {label} uses the descriptive Decision-change gate mode (E3_DECISIONS r5, "
                "exploratory only); refused without --allow-v182b-exploratory-provenance"
            )
        if payload.get("decision_change_gate_reason") != V182B_DECISION_CHANGE_DESCRIPTIVE_REASON:
            raise RuntimeError(
                f"v182b {label} in descriptive Decision-change gate mode must quote the E3_DECISIONS r5 reason verbatim"
            )
    return mode


def _alias(report: Mapping[str, Any], key: str) -> Any:
    """Return ``v182b_<suffix>`` when present, else ``v182_<suffix>``."""
    if key.startswith("v182_"):
        alias = "v182b_" + key[len("v182_"):]
        if alias in report:
            return report.get(alias)
    return report.get(key)


def v132_markers_present(payload: Any) -> list[str]:
    """Return the forbidden v132 markers found in a JSON-serialisable payload."""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return [marker for marker in V132_FORBIDDEN_MARKERS if marker in text]


def _scene_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        raise RuntimeError("scene partition entries must be lists")
    return set(map(str, value))


def _fixture_flag(payload: Mapping[str, Any]) -> bool:
    return payload.get("synthetic_fixture") is True or payload.get(
        "pipeline_smoke_only"
    ) is True


def aggregate_integrity_checks(aggregate: Mapping[str, Any]) -> dict[str, bool]:
    """The aggregate's checks minus the efficacy direction checks (never waived)."""
    checks = aggregate.get("checks") or {}
    return {
        name: bool(value)
        for name, value in checks.items()
        if name not in V182B_AGGREGATE_EFFICACY_CHECKS
    }


def check_v182b_aggregate(
    aggregate: Mapping[str, Any],
    *,
    pipeline_smoke_only: bool = False,
    exploratory: bool = False,
) -> dict[str, Any]:
    """Fail closed on the bare-frame three-seed aggregate.

    ``exploratory=False`` (default): unchanged confirmatory admission, and an
    aggregate marked ``exploratory: true`` is refused.  ``exploratory=True``:
    requires the exploratory marking, lets the EFFICACY checks fail (they are
    listed in ``efficacy_checks_failed``) but requires every integrity check
    in ``checks`` to hold, and returns the ``exploratory_selection`` block
    (selected_by ``exploratory_best_seed``) instead of the predeclared rule.
    """
    if aggregate.get("schema") != V182B_AGGREGATE_SCHEMA:
        raise RuntimeError("v182b bare three-seed aggregate schema mismatch")
    if not exploratory and aggregate.get("exploratory") is True:
        raise RuntimeError(
            "v182b aggregate is exploratory (NOT_CONFIRMATORY); refused without "
            "--allow-v182b-exploratory-provenance"
        )
    # Descriptive Decision-change gate mode (E3_DECISIONS r5) is exploratory-only.
    _check_decision_change_gate_marking(aggregate, exploratory=exploratory, label="aggregate")
    if exploratory:
        if not (
            aggregate.get("exploratory") is True
            and aggregate.get("confirmatory") is False
            and aggregate.get("not_confirmatory_banner") == V182B_NOT_CONFIRMATORY_BANNER
        ):
            raise RuntimeError(
                "exploratory admission requires an aggregate marked exploratory=true, "
                "confirmatory=false with the NOT_CONFIRMATORY banner"
            )
        integrity = aggregate_integrity_checks(aggregate)
        if not integrity or not all(integrity.values()):
            raise RuntimeError(
                "v182b exploratory aggregate failed an integrity check: "
                f"{sorted(name for name, ok in integrity.items() if not ok)}"
            )
        listed = aggregate.get("efficacy_checks_waived_exploratory")
        if listed != list(V182B_AGGREGATE_EFFICACY_CHECKS):
            raise RuntimeError("v182b exploratory aggregate does not list the waived efficacy checks")
    elif aggregate.get("passed") is not True:
        raise RuntimeError("v182b bare three-seed direction aggregate did not pass")
    if aggregate.get("reference_frame") != V182B_REFERENCE_FRAME:
        raise RuntimeError("v182b aggregate is not in the bare MTU3D reference frame")
    if "shared_task_adapter_sha256" not in aggregate or aggregate.get(
        "shared_task_adapter_sha256"
    ) is not None:
        raise RuntimeError("v182b aggregate must declare shared_task_adapter_sha256=null")
    if aggregate.get("rollout_policy") != V182B_ROLLOUT_POLICY:
        raise RuntimeError("v182b aggregate rollout policy is not the bare frozen MTU3D")
    if _fixture_flag(aggregate) and not pipeline_smoke_only:
        raise RuntimeError("v182b aggregate is a synthetic dry-run fixture")
    markers = v132_markers_present(aggregate)
    if markers:
        raise RuntimeError(f"v182b aggregate carries v132 provenance markers: {markers}")
    if not aggregate.get("teacher_label_sha256"):
        raise RuntimeError("v182b aggregate lacks the shared teacher_label_sha256")
    confirmation = aggregate.get("confirmation_scenes")
    if not (isinstance(confirmation, list) and confirmation):
        raise RuntimeError("v182b aggregate lacks the common confirmation scenes")
    checks = aggregate.get("checks") or {}
    if checks.get("confirmation_disjoint_from_training_and_selection_all_seeds") is not True:
        raise RuntimeError(
            "v182b aggregate did not verify confirmation/selection/training disjointness"
        )
    selection = aggregate.get("predeclared_online_seed_selection") or {}
    if not (
        selection.get("rule") == V182B_SEED_SELECTION_RULE
        and selection.get("formal_hm3d_validation_used") is False
        and selection.get("selected_adapter_sha256")
    ):
        raise RuntimeError("v182b aggregate lacks the predeclared seed selection")
    if not exploratory:
        return dict(selection)
    exploratory_selection = aggregate.get("exploratory_selection") or {}
    if not (
        exploratory_selection.get("selected_by") == V182B_EXPLORATORY_SELECTED_BY
        and exploratory_selection.get("formal_hm3d_validation_used") is False
        and exploratory_selection.get("selected_adapter_sha256")
        and exploratory_selection.get("selected_seed") in SEEDS
        and exploratory_selection.get("preregistered_median_seed") in SEEDS
        and str(exploratory_selection.get("exploratory_reason") or "").strip()
    ):
        raise RuntimeError("v182b exploratory aggregate lacks a complete exploratory_selection block")
    return dict(exploratory_selection)


def validate_v182b_bare_training_report(
    report: Mapping[str, Any],
    *,
    adapter_sha256: str,
    aggregate: Mapping[str, Any],
    pipeline_smoke_only: bool = False,
    exploratory: bool = False,
) -> dict[str, Any]:
    """Admit only the selected frozen two-phase bare-frame v182b adapter.

    Mirrors ``validate_v182_training_report`` with the bare-frame semantics:
    no shared point-free task adapter anywhere, on-policy labels collected by
    the bare frozen MTU3D policy, an explicit bare reference frame, and a
    three-way scene partition whose confirmation scenes are disjoint from both
    the training and the selection scenes.
    """

    if report.get("schema") not in V182B_TRAINING_REPORT_SCHEMAS:
        raise RuntimeError("v182b training-report schema mismatch")
    if report.get("fusion_mode") not in V182B_GATE_FUSION_MODES or report.get(
        "status"
    ) != "phase1_ready":
        raise RuntimeError("v182b training report did not pass Phase-B safety gates")
    if report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v182b adapter/report checkpoint identity mismatch")
    if report.get("reference_frame") != V182B_REFERENCE_FRAME:
        raise RuntimeError("v182b training report is not in the bare MTU3D reference frame")
    if _fixture_flag(report) and not pipeline_smoke_only:
        raise RuntimeError("v182b training report is a synthetic dry-run fixture")
    task_keys = [
        key
        for key in ("shared_task_adapter_sha256", "shared_task_adapter_checkpoint_sha256")
        if key in report
    ]
    if not task_keys or any(report.get(key) is not None for key in task_keys):
        raise RuntimeError("v182b training report must declare a null shared task adapter")
    if report.get("shared_point_free_task_adapter_used") is not False:
        raise RuntimeError("v182b training report must declare no shared task adapter use")
    markers = v132_markers_present(report)
    if markers:
        raise RuntimeError(f"v182b training report carries v132 provenance markers: {markers}")
    for key in (
        "official_hm3d_train_only",
        "official_train_split_only",
        "controls_evaluated_only_after_checkpoint_freeze",
        "external_causal_evaluation_deferred",
    ):
        if report.get(key) is not True:
            raise RuntimeError(f"v182b required protocol flag failed: {key}")
    for key in (
        "formal_hm3d_validation_touched",
        "formal_validation_touched",
        "controls_used_for_training",
        "controls_used_for_checkpoint_selection",
        "external_used_for_training_or_checkpoint_selection",
        "point_modified_query_read_by_shared_task_adapter",
    ):
        if report.get(key) is not False:
            raise RuntimeError(f"v182b leakage flag failed: {key}")
    teacher_label_sha256 = report.get("teacher_label_sha256")
    if not teacher_label_sha256:
        raise RuntimeError("v182b training report lacks teacher_label_sha256")
    try:
        confirmation = _scene_set(report.get("confirmation_scenes"))
        training = _scene_set(report.get("training_scenes"))
        selection = _scene_set(report.get("selection_scenes"))
    except RuntimeError as error:
        raise RuntimeError(
            "v182b confirmation scenes are missing or overlap training/selection scenes"
        ) from error
    if not (
        confirmation
        and training
        and selection
        and not (confirmation & training)
        and not (confirmation & selection)
        and not (selection & training)
    ):
        raise RuntimeError(
            "v182b confirmation scenes are missing or overlap training/selection scenes"
        )
    labels = _alias(report, "v182_onpolicy_label_acceptance") or {}
    label_checks = labels.get("checks") or {}
    if not (
        labels.get("passed") is True
        and labels.get("rollout_policy") == V182B_ROLLOUT_POLICY
        and labels.get("labels_used_only_after_policy_action") is True
        and "collector_point_adapter_sha256" in labels
        and labels.get("collector_point_adapter_sha256") is None
        and "collector_shared_task_adapter_sha256" in labels
        and labels.get("collector_shared_task_adapter_sha256") is None
        and label_checks.get(
            "teacher_computed_after_action_and_never_controls_rollout"
        ) is True
    ):
        raise RuntimeError("v182b bare on-policy label provenance is incomplete")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v182b frozen/optimization integrity failed")
    dynamic = _alias(report, "v182_dynamic_layer34_source_audit") or {}
    if not (
        dynamic.get("passed") is True
        and dynamic.get("single_insertion_after_layer3_before_layer4") is True
        and dynamic.get("frozen_source_raw_query_delta_nonzero") is True
        and dynamic.get("trained_public_gate_nonzero") is True
        and dynamic.get("coordinate_changes_public_query_or_logits") is True
        and dynamic.get("ptv3_zero_public_query_delta_exact_zero") is True
        and dynamic.get("ptv3_zero_public_ground_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_public_decision_exact_cached_baseline") is True
    ):
        raise RuntimeError("v182b dynamic layer3->4 audit is incomplete")
    source = _alias(report, "v182_frozen_source_load") or {}
    source_sha = _alias(report, "v182_frozen_source_adapter_sha256")
    if not (
        source.get("schema") in V182B_SOURCE_SCHEMAS
        and source.get("complete") is True
        and source_sha
    ):
        raise RuntimeError("v182b frozen Phase-A source provenance is incomplete")
    seed_selection = check_v182b_aggregate(
        aggregate, pipeline_smoke_only=pipeline_smoke_only, exploratory=exploratory
    )
    seed = int(report.get("seed", -1))
    if not (
        int(seed_selection.get("selected_seed", -1)) == seed
        and seed_selection.get("selected_adapter_sha256") == adapter_sha256
    ):
        raise RuntimeError(
            "v182b adapter is not the exploratory selected seed"
            if exploratory
            else "v182b adapter is not the preregistered selected seed"
        )
    if _scene_set(aggregate.get("confirmation_scenes")) != confirmation:
        raise RuntimeError("v182b aggregate confirmation scenes differ from the report")
    if aggregate.get("teacher_label_sha256") != teacher_label_sha256:
        raise RuntimeError("v182b aggregate teacher_label_sha256 differs from the report")
    acceptance = {
        "schema": V182B_RUNTIME_ACCEPTANCE_SCHEMA,
        "reference_frame": V182B_REFERENCE_FRAME,
        "pipeline_smoke_only": bool(pipeline_smoke_only),
        "adapter_sha256": adapter_sha256,
        "source_adapter_sha256": str(source_sha),
        "teacher_label_sha256": str(teacher_label_sha256),
        "seed": seed,
        "fusion_mode": str(report.get("fusion_mode")),
        "training_report_schema": str(report.get("schema")),
        "shared_task_adapter_sha256": None,
        "v132_anywhere": False,
        "rollout_policy": V182B_ROLLOUT_POLICY,
        "bare_onpolicy_train_only": True,
        "training_scene_count": len(training),
        "selection_scene_count": len(selection),
        "confirmation_scene_count": len(confirmation),
        "confirmation_scenes": sorted(confirmation),
        "confirmation_disjoint_from_training_and_selection": True,
        "single_insertion_after_layer3_before_layer4": True,
        "candidate_local_ptv3_source": True,
        "candidate_reconstruction_quality_gate": True,
        "post_logit_residual_absent": True,
        "ptv3_zero_exact_frozen_baseline": True,
        "paired_objectnav_bare_baseline_eligible": True,
        "deferred_controls": ["coordinate", "semantic", "wrong_scene"],
    }
    if exploratory:
        acceptance.update(
            {
                "exploratory_best_seed": True,
                "confirmatory": False,
                "selected_by": V182B_EXPLORATORY_SELECTED_BY,
                "preregistered_median_seed": int(seed_selection["preregistered_median_seed"]),
                "exploratory_reason": str(seed_selection["exploratory_reason"]),
                "aggregate_efficacy_checks_failed": list(
                    aggregate.get("efficacy_checks_failed") or []
                ),
                "not_confirmatory_banner": V182B_NOT_CONFIRMATORY_BANNER,
            }
        )
    if "decision_change_gate_mode" in aggregate:
        # Echo the aggregate's declared mode (already checked: descriptive only under exploratory);
        # the mechanism-report validator requires the same mode when the binding carries it.
        acceptance["decision_change_gate_mode"] = decision_change_gate_mode(aggregate)
        acceptance["decision_change_gate_reason"] = str(aggregate.get("decision_change_gate_reason"))
    return acceptance


def validate_v182b_bare_mechanism_report(
    report: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    pipeline_smoke_only: bool = False,
    exploratory: bool = False,
) -> dict[str, Any]:
    """Fail closed on the bare-frame confirmation of the FIXED v183 rule.

    ``binding`` is the v182b runtime acceptance of the deployed adapter (or a
    dict with the same keys ``adapter_sha256``, ``source_adapter_sha256``,
    ``teacher_label_sha256``, ``confirmation_scenes``): the mechanism report
    must have been computed with exactly that gate, its frozen Phase-A source,
    the same label set, and only on those confirmation scenes.

    Unlike ``validate_v183_mechanism_report`` this does not pin the original
    record/scene counts or replay numbers (those belong to the v132 frame).
    It pins the preregistered gates in ``V182B_MECHANISM_GATES`` instead.

    ``exploratory=True`` (NOT confirmatory): the report must be marked
    ``exploratory: true`` / ``confirmatory: false`` and the binding must be an
    exploratory acceptance; the efficacy gates in
    ``V182B_MECHANISM_EXPLORATORY_WAIVED_GATES`` are waived and listed, every
    other gate, binding, evidence and integrity check holds.  Without the flag
    an exploratory report is refused.

    ``decision_change_gate_mode`` (E3_DECISIONS r5): ``hard`` (default, absent
    key) enforces the preregistered 2 % limit unchanged; ``descriptive`` is
    admitted only with ``exploratory=True`` and turns that limit into a
    recorded statistic while enforcing the HARD gate
    ``deployed_decision_exact_baseline_every_record`` instead (E4 per-row
    ``deployed_decision_logits_exact_baseline`` true on every record).
    """

    for key in ("adapter_sha256", "source_adapter_sha256", "teacher_label_sha256"):
        if not binding.get(key):
            raise RuntimeError(f"v182b mechanism binding lacks {key}")
    if not exploratory and report.get("exploratory") is True:
        raise RuntimeError(
            "v182b mechanism report is exploratory (NOT_CONFIRMATORY); refused without "
            "--allow-v182b-exploratory-provenance"
        )
    gate_mode = _check_decision_change_gate_marking(report, exploratory=exploratory, label="mechanism report")
    descriptive = gate_mode == "descriptive"
    if "decision_change_gate_mode" in binding and decision_change_gate_mode(binding) != gate_mode:
        raise RuntimeError(
            "v182b mechanism report Decision-change gate mode differs from the aggregate's "
            f"({gate_mode!r} vs {binding.get('decision_change_gate_mode')!r})"
        )
    if exploratory:
        if not (
            report.get("exploratory") is True
            and report.get("confirmatory") is False
            and report.get("not_confirmatory_banner") == V182B_NOT_CONFIRMATORY_BANNER
            and report.get("exploratory_waived_gates")
            == list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES)
        ):
            raise RuntimeError(
                "exploratory admission requires a mechanism report marked exploratory=true, "
                "confirmatory=false with the NOT_CONFIRMATORY banner and the waived-gate list"
            )
        if binding.get("exploratory_best_seed") is not True or binding.get("confirmatory") is not False:
            raise RuntimeError("v182b exploratory mechanism report requires an exploratory v182b acceptance as binding")
    bound_scenes = _scene_set(binding.get("confirmation_scenes"))
    if not bound_scenes:
        raise RuntimeError("v182b mechanism binding lacks confirmation scenes")
    if report.get("schema") != V182B_MECHANISM_SCHEMA:
        raise RuntimeError("v182b mechanism-report schema mismatch")
    if _fixture_flag(report) and not pipeline_smoke_only:
        raise RuntimeError("v182b mechanism report is a synthetic dry-run fixture")
    if not (
        report.get("role") == V182B_MECHANISM_ROLE
        and report.get("reference_frame") == V182B_REFERENCE_FRAME
        and report.get("rollout_policy") == V182B_ROLLOUT_POLICY
        and report.get("formal_hm3d_val_touched") is False
        and report.get("deployed_rule") == V183_DEPLOYED_RULE
        and report.get("rule_fixed_before_bare_frame_evidence") is True
        and report.get("rule_selected_from_this_report") is False
    ):
        raise RuntimeError("v182b mechanism-report scope drifted")
    markers = v132_markers_present(report)
    if markers:
        raise RuntimeError(f"v182b mechanism report carries v132 provenance markers: {markers}")
    # --- binding to the deployed adapter / source / labels / scenes ---------
    if report.get("selected_gate_adapter_sha256") != binding["adapter_sha256"]:
        raise RuntimeError("v182b mechanism report was computed for a different gate adapter")
    if report.get("selected_source_adapter_sha256") != binding["source_adapter_sha256"]:
        raise RuntimeError("v182b mechanism report was computed for a different Phase-A source")
    scenes = report.get("scenes")
    if not (isinstance(scenes, list) and scenes):
        raise RuntimeError("v182b mechanism report lacks its scene list")
    scene_set = set(map(str, scenes))
    if not scene_set <= bound_scenes:
        raise RuntimeError(
            "v182b mechanism report scenes are not a subset of the confirmation scenes"
        )
    record_count = int(report.get("record_count", -1))
    scene_count = int(report.get("scene_count", -1))
    if scene_count != len(scene_set):
        raise RuntimeError("v182b mechanism report scene_count does not match its scene list")
    rows = report.get("rows")
    if rows is not None and (not isinstance(rows, list) or len(rows) != record_count):
        raise RuntimeError("v182b mechanism report record_count does not match its rows")
    evidence = report.get("evidence") or {}
    if not (
        evidence.get("source") in V182B_MECHANISM_EVIDENCE_SOURCES
        and evidence.get("report_sha256")
        and evidence.get("records_sha256")
        and evidence.get("reference_frame") == V182B_REFERENCE_FRAME
        and evidence.get("rollout_policy") == V182B_ROLLOUT_POLICY
        and "shared_task_adapter_sha256" in evidence
        and evidence.get("shared_task_adapter_sha256") is None
        and "collector_point_adapter_sha256" in evidence
        and evidence.get("collector_point_adapter_sha256") is None
        and "collector_shared_task_adapter_sha256" in evidence
        and evidence.get("collector_shared_task_adapter_sha256") is None
        and evidence.get("gate_adapter_sha256") == binding["adapter_sha256"]
        and evidence.get("source_adapter_sha256") == binding["source_adapter_sha256"]
        and evidence.get("teacher_label_sha256") == binding["teacher_label_sha256"]
        and evidence.get("formal_hm3d_validation_touched") is False
        and evidence.get("label_acceptance_passed") is True
    ):
        raise RuntimeError("v182b mechanism evidence provenance is incomplete or unbound")
    if evidence.get("pipeline_smoke_only") is not False and not pipeline_smoke_only:
        raise RuntimeError("v182b mechanism evidence is a pipeline smoke, not evidence")
    if evidence.get("v132_markers"):
        raise RuntimeError("v182b mechanism evidence carries v132 provenance markers")
    # --- integrity + preregistered gates -----------------------------------
    integrity = report.get("integrity") or {}
    if not (
        integrity.get("three_conditions_exactly_present") is True
        and integrity.get("active_candidate_predictions_reproduced") is True
        and integrity.get("ptv3_zero_exact_baseline_every_record") is True
        and integrity.get("v183_rule_replays_force_baseline_on_decision_prediction_change")
        is True
        and integrity.get("decision_prediction_change_from_raw_decision_logits_argmax")
        is True
        and integrity.get("deployed_rule_replay_matches_runtime_every_record")
        in (True, None)
    ):
        raise RuntimeError("v182b mechanism-report integrity failed")
    if (
        evidence.get("source") == "e4_offline_gate_evaluation"
        and integrity.get("deployed_rule_replay_matches_runtime_every_record") is not True
    ):
        raise RuntimeError(
            "v182b mechanism report from the E4 evaluator must match the runtime rule"
        )
    mechanism = report.get("mechanism_acceptance") or {}
    if mechanism.get("ptv3_zero_exact_baseline_every_record") is not True:
        raise RuntimeError("v182b mechanism report lost the PTv3-zero exact baseline")
    gates = V182B_MECHANISM_GATES
    recorded = report.get("preregistered_gates")
    if recorded != gates:
        raise RuntimeError("v182b mechanism report does not echo the preregistered gates")
    replay = (report.get("predeclared_rule_replays") or {}).get(V183_DEPLOYED_RULE) or {}
    bootstrap = replay.get("scene_cluster_bootstrap") or {}
    change_rate = float(
        report.get("decision_prediction_change_rate_from_decision_4", 2.0)
    )
    gate_results = {
        "minimum_record_count": record_count >= gates["minimum_record_count"],
        "minimum_scene_count": scene_count >= gates["minimum_scene_count"],
        "deployed_rule_net_rescue_strictly_positive": int(replay.get("net_rescue", -1)) > 0,
        "deployed_rule_gain_over_baseline_strictly_positive": float(
            replay.get("gain_over_baseline", -1.0)
        )
        > 0.0,
        "deployed_rule_scene_bootstrap_ci95_low_strictly_positive": float(
            bootstrap.get("ci95_low", -1.0)
        )
        > 0.0
        and int(bootstrap.get("scene_count", -1)) == scene_count,
        "maximum_decision_prediction_change_rate_from_decision_4": change_rate
        <= gates["maximum_decision_prediction_change_rate_from_decision_4"],
        "ptv3_zero_exact_baseline_every_record": True,
    }
    waived = list(V182B_MECHANISM_SMOKE_WAIVED_GATES) if pipeline_smoke_only else []
    waived_exploratory = list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES) if exploratory else []
    descriptive_gates: list[str] = []
    descriptive_block = None
    if descriptive:
        # E3_DECISIONS r5: the t>=4 point-branch Decision-change rate is recorded, not enforced;
        # the HARD gate is the deployed Decision tensor being the bare baseline on EVERY record.
        block = report.get("decision_change_gate") or {}
        if not (
            block.get("mode") == "descriptive"
            and block.get("statistic") == "decision_prediction_change_rate_from_decision_4"
            and block.get("enforced") is False
            and float(block.get("value", -1.0)) == change_rate
            and float(block.get("preregistered_threshold", -1.0))
            == gates["maximum_decision_prediction_change_rate_from_decision_4"]
            and block.get("hard_gate_enforced_instead") == V182B_DEPLOYED_DECISION_EXACT_GATE
        ):
            raise RuntimeError(
                "v182b descriptive-mode mechanism report lacks a consistent decision_change_gate block "
                "(mode, statistic, value, preregistered_threshold, enforced=false, hard_gate_enforced_instead)"
            )
        if evidence.get("source") != "e4_offline_gate_evaluation":
            raise RuntimeError(
                "v182b descriptive Decision-change gate mode requires E4 evidence (per-row deployed Decision check)"
            )
        exact_rate = float(block.get("deployed_decision_exact_baseline_rate", -1.0))
        exact_count = int(block.get("deployed_decision_exact_baseline_count", -1))
        every_record = integrity.get(V182B_DEPLOYED_DECISION_EXACT_GATE) is True
        rows_exact = True
        if rows is not None:
            rows_exact = all(
                isinstance(row, Mapping) and row.get("deployed_decision_logits_exact_baseline") is True
                for row in rows
            )
        deployed_exact = bool(
            every_record and exact_rate == 1.0 and exact_count == record_count and rows_exact
        )
        gate_results[V182B_DEPLOYED_DECISION_EXACT_GATE] = deployed_exact
        descriptive_gates = [V182B_DECISION_CHANGE_GATE_NAME]
        descriptive_block = {
            "mode": "descriptive",
            "statistic": "decision_prediction_change_rate_from_decision_4",
            "value": change_rate,
            "preregistered_threshold": gates["maximum_decision_prediction_change_rate_from_decision_4"],
            "would_have_passed_threshold": gate_results[V182B_DECISION_CHANGE_GATE_NAME],
            "enforced": False,
            "hard_gate_enforced_instead": V182B_DEPLOYED_DECISION_EXACT_GATE,
            "deployed_decision_exact_baseline_rate": exact_rate,
            "deployed_decision_exact_baseline_count": exact_count,
            "record_count": record_count,
        }
    if exploratory and int(bootstrap.get("scene_count", -1)) != scene_count:
        # The ci95 gate is waived, but the bootstrap must still have been computed over the report's scenes.
        raise RuntimeError("v182b mechanism report bootstrap scene_count does not match its scene list")
    failed = [
        name
        for name, ok in gate_results.items()
        if not ok and name not in waived and name not in waived_exploratory and name not in descriptive_gates
    ]
    if failed:
        raise RuntimeError(
            f"v182b deployed-rule replay failed the preregistered gates: {failed}"
        )
    acceptance = {
        "schema": V183B_RUNTIME_ACCEPTANCE_SCHEMA,
        "reference_frame": V182B_REFERENCE_FRAME,
        "pipeline_smoke_only": bool(pipeline_smoke_only),
        "gates_waived_for_pipeline_smoke": waived,
        "underlying_early_fusion": "frozen_v182b_bare_layer3_to_layer4",
        "rule": V183_DEPLOYED_RULE,
        "rule_selected_in_bare_frame": False,
        "formal_hm3d_validation_used_for_rule_selection": False,
        "bound_adapter_sha256": binding["adapter_sha256"],
        "bound_source_adapter_sha256": binding["source_adapter_sha256"],
        "bound_teacher_label_sha256": binding["teacher_label_sha256"],
        "mechanism_scenes_subset_of_confirmation": True,
        "evidence_source": str(evidence.get("source")),
        "evidence_report_sha256": str(evidence.get("report_sha256")),
        "evidence_records_sha256": str(evidence.get("records_sha256")),
        "mechanism_scene_count": scene_count,
        "mechanism_record_count": record_count,
        "first_four_decisions_exact_baseline": True,
        "late_object_branch_open": True,
        "late_frontier_minimum_baseline_margin": V183_FRONTIER_MARGIN_THRESHOLD,
        "point_decision_class_change_rejected": True,
        "decision_logits_exact_frozen_baseline": True,
        "teacher_labels_used_at_deployment": False,
        "goal_coordinates_used": False,
        "mechanism_replay_rescue": int(replay["rescue"]),
        "mechanism_replay_harm": int(replay["harm"]),
        "mechanism_replay_gain": float(replay["gain_over_baseline"]),
        "mechanism_replay_ci95_low": float(bootstrap["ci95_low"]),
        "decision_prediction_change_rate_from_decision_4": change_rate,
        "preregistered_gates": dict(gates),
        "preregistered_gate_results": gate_results,
    }
    if exploratory:
        acceptance.update(
            {
                "exploratory_best_seed": True,
                "confirmatory": False,
                "gates_waived_for_exploratory": waived_exploratory,
                "efficacy_gates_failed_informational": [
                    name for name in waived_exploratory if not gate_results[name]
                ],
                "not_confirmatory_banner": V182B_NOT_CONFIRMATORY_BANNER,
            }
        )
    if "decision_change_gate_mode" in report:
        # Echo the declared mode (hard-mode legacy reports without the key keep the byte-identical acceptance).
        acceptance["decision_change_gate_mode"] = gate_mode
        acceptance["decision_change_gate_reason"] = str(report.get("decision_change_gate_reason"))
    if descriptive:
        acceptance.update(
            {
                "gates_descriptive_not_enforced": descriptive_gates,
                "hard_gate_enforced_instead": V182B_DEPLOYED_DECISION_EXACT_GATE,
                "deployed_decision_exact_baseline_every_record": True,
                "decision_change_gate": descriptive_block,
                "decision_change_gate_policy_source": dict(V182B_DECISION_CHANGE_POLICY_SOURCE),
            }
        )
    return acceptance
