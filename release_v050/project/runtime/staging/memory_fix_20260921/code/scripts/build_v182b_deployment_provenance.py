#!/usr/bin/env python3
"""Build the deployment provenance of a NEW bare-frame (v182b) adapter.

Given the three Phase-B (gate) training directories of the new bare-frame
trainer modes (``objectnav_v182b_source`` / ``objectnav_v182b_gate``), this
script produces, under ``--output-dir`` (a NEW ``R/ptv3/bare_*<date>*``
directory):

(a) ``deployment_provenance.json`` naming the selected seed's
    ``training_report.json`` (pass it as ``--adapter-report`` /
    ``OBJECTNAV_V26_ADAPTER_REPORT``) and its adapter checkpoint;
(b) ``v182b_three_seed_aggregate.json`` (pass as ``--v182-aggregate-report`` /
    ``OBJECTNAV_V182_AGGREGATE_REPORT``), modelled on
    ``aggregate_objectnav_v182_layer34_three_seed.py`` and
    ``R/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json`` but
    in the bare reference frame (no shared task adapter anywhere; confirmation
    scenes disjoint from BOTH training and selection scenes in every seed);
(c) ``v182b_bare_mechanism_report.json`` (pass as ``--v183-mechanism-report`` /
    ``OBJECTNAV_V183_MECHANISM_REPORT``), the bare-frame equivalent of
    ``staging/v183_active_class_safe_20260823/evidence/
    v182_heldout_active_class_risk_analysis.json``.  Its records come from ONE
    of two verified evidence sources, both run with the SELECTED seed's frozen
    gate on the confirmation scenes of the bare on-policy capture:

    * ``--e4-evaluation E4.json`` (preferred): the output of
      ``scripts/evaluate_v182b_offline_gate.py`` (E4).  Per row it records the
      REAL runtime rule (``apply_v183_active_class_safe_arbitration``) so the
      FIXED rule is not re-implemented: the report's replay must reproduce the
      recorded runtime decision on every record (integrity flag
      ``deployed_rule_replay_matches_runtime_every_record``), and the decision
      change comes from the runtime's raw decision-logit argmax.
    * ``--mechanism-records`` + ``--mechanism-preregistration`` +
      ``--mechanism-probe-report`` (all three mandatory): the frozen-gate probe
      (``scripts/probe_v182b_bare_active_class_risk.py``); the decision change
      is computed from the raw ``decision_logits`` argmax of the records.

    Every provenance fact written into the mechanism report's ``evidence``
    block (reference frame, rollout policy, null task/collector adapters, gate
    and source SHA, teacher_label_sha256, label acceptance, no formal-val
    touch, not a pipeline smoke) is VERIFIED from the evidence report, never
    copied from a hand-written file, and the worker re-checks the block and its
    binding to the deployed adapter at navigation start.

Every artifact is re-validated with the same functions the patched worker
uses under ``--allow-v182b-bare-adapter`` (``nav3r.integration.
mtu3d_ptv3_bare_frame_v182b``), so a mismatch is caught here, offline, and
never at navigation time.  The script never touches GPUs and never modifies
inputs.  ``--pipeline-smoke`` (chain-smoke tooling only) accepts fixture
reports / small E4 runs and marks every output ``pipeline_smoke_only``; such
provenance is refused by the package generator and by the worker unless it
runs with ``--v182b-pipeline-smoke-only``.

Exploratory best-seed path (2026-09-19, lead-approved, NOT confirmatory):
``--exploratory-seed SEED --exploratory-reason TEXT`` selects SEED instead of
the aggregate's predeclared seed, waives (and lists) the EFFICACY checks of the
three-seed aggregate (``V182B_AGGREGATE_EFFICACY_CHECKS``) and the EFFICACY
gates of the mechanism report (net rescue > 0, gain > 0, ci95_low > 0), and
keeps every integrity/binding/provenance check (>= 300 records, >= 10 scenes,
t>=4 Decision-change rate <= 2 %, PTv3-zero exact baseline, gate/source SHA
binding, confirmation-scene subset, bare frame, no v132, no fixture).  Every
artifact is marked ``exploratory: true``, ``confirmatory: false``,
``selected_by: exploratory_best_seed``, ``preregistered_median_seed`` (from the
E4 seed aggregate given with ``--e4-seed-aggregate``), ``exploratory_reason``
and the ``NOT_CONFIRMATORY`` banner; the worker admits it only under
``--allow-v182b-exploratory-provenance`` (launcher env
``OBJECTNAV_V182B_EXPLORATORY=1``).  ``--verify-e4-cache-sha256`` lets this
script verify the per-row training-cache SHA256 of the E4 label rows itself
when the E4 run was launched without ``--verify-cache-sha256`` (the
verification result is recorded in the evidence block).

``--decision-change-gate {hard,descriptive}`` (default ``hard``; E3_DECISIONS
r5, 2026-09-19): ``descriptive`` is allowed ONLY together with
``--exploratory-seed`` and ``--e4-evaluation``.  The preregistered mechanism
gate "t>=4 point-branch Decision-prediction change rate <= 2 %" then becomes a
DESCRIPTIVE statistic (value, the threshold it would have been compared to and
the mode are recorded in the mechanism report's ``decision_change_gate`` block)
and the HARD integrity gate ``deployed_decision_exact_baseline_every_record``
(E4 per-row ``checks.deployed_decision_logits_exact_baseline`` true on EVERY
record, rate 1.0) is enforced instead.  Every artifact (aggregate, mechanism
report, deployment_provenance.json) records ``decision_change_gate_mode`` and
``decision_change_gate_reason`` (the r5 text quoted verbatim); the worker admits
descriptive-mode artifacts only under ``--allow-v182b-exploratory-provenance``.
The confirmatory path (``hard``) is unchanged.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, pstdev
import sys
import time
from typing import Any, Callable

_HERE = Path(__file__).resolve()
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (  # noqa: E402
    SEEDS,
    V132_FORBIDDEN_MARKERS,
    V182B_AGGREGATE_EFFICACY_CHECKS,
    V182B_AGGREGATE_SCHEMA,
    V182B_DECISION_CHANGE_DESCRIPTIVE_REASON,
    V182B_DECISION_CHANGE_GATE_DEFAULT,
    V182B_DECISION_CHANGE_GATE_MODES,
    V182B_DECISION_CHANGE_GATE_NAME,
    V182B_DECISION_CHANGE_HARD_REASON,
    V182B_DECISION_CHANGE_POLICY_SOURCE,
    V182B_DEPLOYED_DECISION_EXACT_GATE,
    V182B_EXPLORATORY_SELECTED_BY,
    V182B_MECHANISM_EXPLORATORY_WAIVED_GATES,
    V182B_NOT_CONFIRMATORY_BANNER,
    V182B_GATE_FUSION_MODES,
    V182B_MECHANISM_GATES,
    V182B_MECHANISM_ROLE,
    V182B_MECHANISM_SCHEMA,
    V182B_REFERENCE_FRAME,
    V182B_ROLLOUT_POLICY,
    V182B_SEED_SELECTION_RULE,
    V182B_TRAINING_REPORT_SCHEMAS,
    V183_DEPLOYED_RULE,
    aggregate_integrity_checks,
    v132_markers_present,
    validate_v182b_bare_mechanism_report,
    validate_v182b_bare_training_report,
)

PROVENANCE_SCHEMA = "nav3r-v182b-bare-deployment-provenance/v2"
MECHANISM_PREREG_SCHEMA = (
    "nav3r-v182b-bare-heldout-active-class-risk-probe-preregistration/v1"
)
E4_EVALUATION_SCHEMAS = (
    "nav3r-bare-frame-v182b-offline-gate-evaluation/v1",
    "nav3r-bare-frame-v182b-offline-gate-evaluation/v2",
)
E4_SEED_AGGREGATE_SCHEMAS = (
    "nav3r-bare-frame-v182b-offline-gate-seed-aggregate/v1",
    "nav3r-bare-frame-v182b-offline-gate-seed-aggregate/v2",
)
MARGIN_THRESHOLDS = (0.0, 0.025, 0.05, 0.1, 0.25)
DEFAULT_ADAPTER_NAMES = ("best_adapter_v182b.pt", "best_adapter_v182.pt")
DEFAULT_SOURCE_NAMES = ("best_source_v182b.pt", "best_source_v182.pt")
PHASE_A_SOURCE_POLICIES = ("per_seed", "shared")
# Remote write rule: new directories must be named bare_*<token>*.  Updated
# together with the rule (CLI --write-rule-date-token overrides).
REMOTE_WRITE_RULE_DATE_TOKEN = "20260919"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path} (use --overwrite)")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _fixture(payload: dict[str, Any]) -> bool:
    return payload.get("synthetic_fixture") is True or payload.get("pipeline_smoke_only") is True


# --------------------------------------------------------------------------
# (b) three-seed aggregate, bare frame
# --------------------------------------------------------------------------


def _alias(report: dict[str, Any], key: str) -> Any:
    if key.startswith("v182_"):
        alias = "v182b_" + key[len("v182_"):]
        if alias in report:
            return report.get(alias)
    return report.get(key)


def _history_metric(row: dict[str, Any], name: str) -> float:
    for prefix in ("selection", "confirmation"):
        key = f"{prefix}_{name}"
        if key in row:
            return float(row[key])
    raise KeyError(f"history row lacks selection/confirmation metric {name}")


def _history_count(row: dict[str, Any], name: str) -> int:
    for prefix in ("selection", "confirmation"):
        key = f"{prefix}_{name}"
        if key in row:
            return int(row[key])
    return 0


def _selected_record(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    history = report.get("history") or []
    initial = [row for row in history if int(row.get("step", -1)) == 0]
    selected = [
        row
        for row in history
        if int(row.get("step", -1)) == int(report.get("best_step", -2))
    ]
    if len(initial) != 1 or len(selected) != 1:
        raise ValueError("v182b history lacks a unique step0 or selected checkpoint")
    return initial[0], selected[0]


def _scenes(report: dict[str, Any], key: str) -> set[str]:
    value = report.get(key)
    return set(map(str, value)) if isinstance(value, list) else set()


def aggregate_v182b(
    reports: list[dict[str, Any]], *, phase_a_source_policy: str = "per_seed"
) -> dict[str, Any]:
    """Bare-frame three-seed direction gate (same decision rules as v182).

    ``phase_a_source_policy``: ``per_seed`` (three distinct frozen Phase-A
    sources, as in v182) or ``shared`` (one preregistered Phase-A source reused
    by the three Phase-B seeds).  The policy is echoed in the aggregate.
    """
    if phase_a_source_policy not in PHASE_A_SOURCE_POLICIES:
        raise ValueError(f"phase_a_source_policy must be one of {PHASE_A_SOURCE_POLICIES}")
    if len(reports) != 3 or {int(row["seed"]) for row in reports} != set(SEEDS):
        raise ValueError("v182b aggregation requires exactly seeds 42/123/777")
    label_shas = {str(row.get("teacher_label_sha256")) for row in reports}
    confirmation_sets = {
        json.dumps(sorted(map(str, row.get("confirmation_scenes") or [])))
        for row in reports
    }
    source_shas: set[str] = set()
    seed_results: dict[str, Any] = {}
    for report in sorted(reports, key=lambda row: int(row["seed"])):
        if report.get("schema") not in V182B_TRAINING_REPORT_SCHEMAS:
            raise ValueError("v182b report schema drifted")
        if report.get("fusion_mode") not in V182B_GATE_FUSION_MODES:
            raise ValueError("v182b aggregation requires Phase-B quality-gate reports")
        initial, selected = _selected_record(report)
        source_sha = str(_alias(report, "v182_frozen_source_adapter_sha256"))
        source_shas.add(source_sha)
        metrics: dict[str, float] = {}
        for name in ("ground", "joint", "decision", "online_action"):
            key = f"{name}_accuracy"
            metrics[f"baseline_{name}_accuracy"] = _history_metric(initial, key)
            metrics[f"correct_{name}_accuracy"] = _history_metric(selected, key)
            metrics[f"{name}_gain"] = (
                _history_metric(selected, key) - _history_metric(initial, key)
            )
        dynamic = _alias(report, "v182_dynamic_layer34_source_audit") or {}
        labels = _alias(report, "v182_onpolicy_label_acceptance") or {}
        task_keys = [
            key
            for key in (
                "shared_task_adapter_sha256",
                "shared_task_adapter_checkpoint_sha256",
            )
            if key in report
        ]
        training = _scenes(report, "training_scenes")
        selection = _scenes(report, "selection_scenes")
        confirmation = _scenes(report, "confirmation_scenes")
        seed_results[str(int(report["seed"]))] = {
            "status": report.get("status"),
            "adapter_sha256": report.get("adapter_checkpoint_sha256"),
            "source_adapter_sha256": source_sha,
            "best_step": int(report["best_step"]),
            **metrics,
            "online_action_rescue_count": _history_count(
                selected, "online_action_rescue_count"
            ),
            "online_action_harm_count": _history_count(
                selected, "online_action_harm_count"
            ),
            "online_action_net_rescue_count": _history_count(
                selected, "online_action_net_rescue_count"
            ),
            "ptv3_zero_exact_baseline": all(
                dynamic.get(key) is True
                for key in (
                    "ptv3_zero_public_query_delta_exact_zero",
                    "ptv3_zero_public_ground_exact_cached_baseline",
                    "ptv3_zero_public_decision_exact_cached_baseline",
                )
            ),
            "frozen_integrity": (
                (report.get("overall_gates") or {}).get("frozen_integrity_passed")
                is True
            ),
            "dynamic_layer34_audit": dynamic.get("passed") is True,
            "onpolicy_label_acceptance": labels.get("passed") is True,
            "rollout_policy": labels.get("rollout_policy"),
            "reference_frame": report.get("reference_frame"),
            "shared_task_adapter_absent": bool(task_keys)
            and all(report.get(key) is None for key in task_keys)
            and report.get("shared_point_free_task_adapter_used") is False,
            "v132_markers": v132_markers_present(report),
            "formal_hm3d_validation_touched": report.get(
                "formal_hm3d_validation_touched"
            ),
            "controls_used_for_training": report.get("controls_used_for_training"),
            "controls_used_for_checkpoint_selection": report.get(
                "controls_used_for_checkpoint_selection"
            ),
            "training_scene_count": len(training),
            "selection_scene_count": len(selection),
            "confirmation_scene_count": len(confirmation),
            "scene_partition_declared": bool(training and selection and confirmation),
            "confirmation_disjoint_from_training_and_selection": bool(
                confirmation
                and selection
                and training
                and not (confirmation & training)
                and not (confirmation & selection)
                and not (selection & training)
            ),
        }

    online_gains = [seed_results[str(seed)]["online_action_gain"] for seed in SEEDS]
    ground_gains = [seed_results[str(seed)]["ground_gain"] for seed in SEEDS]
    joint_gains = [seed_results[str(seed)]["joint_gain"] for seed in SEEDS]
    valid_sources = not (source_shas & {"None", ""})
    checks = {
        "all_phase_b_reports_ready": all(
            row.get("status") == "phase1_ready" for row in reports
        ),
        "mean_online_action_gain_strictly_positive": mean(online_gains) > 0.0,
        "at_least_two_of_three_online_action_gains_positive": sum(
            value > 0.0 for value in online_gains
        ) >= 2,
        "mean_ground_gain_nonnegative": mean(ground_gains) >= 0.0,
        "no_seed_online_action_below_baseline_by_more_than_half_pp": (
            min(online_gains) >= -0.005
        ),
        "aggregate_online_rescue_exceeds_harm": sum(
            seed_results[str(seed)]["online_action_net_rescue_count"] for seed in SEEDS
        ) > 0,
        "ptv3_zero_exact_baseline_all_seeds": all(
            row["ptv3_zero_exact_baseline"] for row in seed_results.values()
        ),
        "frozen_integrity_all_seeds": all(
            row["frozen_integrity"] for row in seed_results.values()
        ),
        "dynamic_layer34_audit_all_seeds": all(
            row["dynamic_layer34_audit"] for row in seed_results.values()
        ),
        "onpolicy_labels_all_seeds": all(
            row["onpolicy_label_acceptance"] for row in seed_results.values()
        ),
        "phase_a_source_policy_satisfied": valid_sources
        and (
            len(source_shas) == 3
            if phase_a_source_policy == "per_seed"
            else len(source_shas) == 1
        ),
        "no_shared_task_adapter_all_seeds": all(
            row["shared_task_adapter_absent"] for row in seed_results.values()
        ),
        "bare_reference_frame_all_seeds": all(
            row["reference_frame"] == V182B_REFERENCE_FRAME
            for row in seed_results.values()
        ),
        "rollout_policy_frozen_mtu3d_baseline_all_seeds": all(
            row["rollout_policy"] == V182B_ROLLOUT_POLICY
            for row in seed_results.values()
        ),
        "no_v132_markers_all_seeds": all(
            not row["v132_markers"] for row in seed_results.values()
        ),
        "same_online_label_file_all_seeds": len(label_shas) == 1
        and not (label_shas & {"None", ""}),
        "same_confirmation_scenes_all_seeds": len(confirmation_sets) == 1
        and confirmation_sets != {"[]"},
        "scene_partition_declared_all_seeds": all(
            row["scene_partition_declared"] for row in seed_results.values()
        ),
        "confirmation_disjoint_from_training_and_selection_all_seeds": all(
            row["confirmation_disjoint_from_training_and_selection"]
            for row in seed_results.values()
        ),
        "formal_hm3d_validation_untouched_all_seeds": all(
            row["formal_hm3d_validation_touched"] is False
            for row in seed_results.values()
        ),
        "controls_unused_for_training_and_selection_all_seeds": all(
            row["controls_used_for_training"] is False
            and row["controls_used_for_checkpoint_selection"] is False
            for row in seed_results.values()
        ),
    }
    selected_seed = min(
        SEEDS,
        key=lambda seed: (
            -seed_results[str(seed)]["online_action_gain"],
            seed_results[str(seed)]["online_action_harm_count"],
            -seed_results[str(seed)]["ground_gain"],
            seed,
        ),
    )
    return {
        "schema": V182B_AGGREGATE_SCHEMA,
        "reference_frame": V182B_REFERENCE_FRAME,
        "rollout_policy": V182B_ROLLOUT_POLICY,
        "shared_task_adapter_sha256": None,
        "v132_anywhere": False,
        "passed": all(checks.values()),
        "checks": checks,
        "phase_a_source_policy": phase_a_source_policy,
        "distinct_phase_a_source_count": len(source_shas),
        "mean_ground_gain": mean(ground_gains),
        "std_ground_gain_population": pstdev(ground_gains),
        "mean_joint_gain": mean(joint_gains),
        "std_joint_gain_population": pstdev(joint_gains),
        "mean_online_action_gain": mean(online_gains),
        "std_online_action_gain_population": pstdev(online_gains),
        "positive_online_action_seed_count": sum(value > 0.0 for value in online_gains),
        "aggregate_online_net_rescue_minus_harm": sum(
            seed_results[str(seed)]["online_action_net_rescue_count"] for seed in SEEDS
        ),
        "seed_results": seed_results,
        "source_adapter_sha256_by_seed": {
            str(seed): seed_results[str(seed)]["source_adapter_sha256"] for seed in SEEDS
        },
        "teacher_label_sha256": next(iter(label_shas)),
        "confirmation_scenes": json.loads(next(iter(confirmation_sets))),
        "predeclared_online_seed_selection": {
            "rule": V182B_SEED_SELECTION_RULE,
            "formal_hm3d_validation_used": False,
            "selected_seed": selected_seed,
            "selected_adapter_sha256": seed_results[str(selected_seed)]["adapter_sha256"],
        },
        "controls_deferred_until_positive_correct_cloud_direction": [
            "coordinate_shuffle",
            "semantic_shuffle",
            "wrong_scene",
        ],
        "claim_scope": (
            "bare-frame checkpoint-selected official-HM3D-train scene-disjoint "
            "direction gate; independent closed-loop ObjectNav evidence (E5/E6) pending"
        ),
        "modelled_on": "scripts/aggregate_objectnav_v182_layer34_three_seed.py",
    }


# --------------------------------------------------------------------------
# (c) bare-frame mechanism report for the FIXED v183 rule
# --------------------------------------------------------------------------


def top2_margin(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    first, second = sorted((float(value) for value in values), reverse=True)[:2]
    return first - second


def decision_index(identity: str) -> int:
    return int(identity.rsplit(":", 1)[1])


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda index: float(values[index]))


def active_indices(row: dict[str, Any]) -> list[int]:
    """Active candidate index range of a probe record.

    MTU3D orders real-object queries first and frontier queries last (the
    worker/trainer build ``real_obj_pad_masks`` that way), so the active set of
    an object decision is the first ``count`` valid queries and that of a
    frontier decision the last ``count``.  When the record carries an explicit
    ``online_active_candidate_indices`` list it is used and must agree.
    """
    count = int(row["online_active_candidate_count"])
    total = len(row["valid_ground_logits"])
    if not 1 <= count <= total:
        raise RuntimeError("invalid active candidate count")
    if int(row["online_decision_prediction"]) == 1:
        indices = list(range(count))
    else:
        indices = list(range(total - count, total))
    explicit = row.get("online_active_candidate_indices")
    if explicit is not None and [int(value) for value in explicit] != indices:
        raise RuntimeError("recorded active candidate indices contradict the objects-first ordering")
    return indices


def scene_bootstrap(
    rows: list[dict[str, Any]],
    gain: Callable[[dict[str, Any]], float],
    *,
    seed: int,
    draws: int,
) -> dict[str, float | int]:
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[str(row["scene"])].append(row)
    scenes = sorted(by_scene)
    scene_sums = {
        scene: sum(gain(row) for row in scene_rows) for scene, scene_rows in by_scene.items()
    }
    scene_counts = {scene: len(scene_rows) for scene, scene_rows in by_scene.items()}
    observed = sum(scene_sums.values()) / sum(scene_counts.values())
    generator = random.Random(seed)
    samples = []
    for _ in range(draws):
        selected = [generator.choice(scenes) for _ in scenes]
        samples.append(
            sum(scene_sums[scene] for scene in selected)
            / sum(scene_counts[scene] for scene in selected)
        )
    samples.sort()
    return {
        "estimate": observed,
        "ci95_low": samples[int(0.025 * draws)],
        "ci95_high": samples[min(draws - 1, int(0.975 * draws))],
        "scene_count": len(scenes),
        "resamples": draws,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "row_count": 0,
            "prediction_change_count": 0,
            "rescue": 0,
            "harm": 0,
            "net_rescue": 0,
        }
    rescue = sum(int(row["rescue"]) for row in rows)
    harm = sum(int(row["harm"]) for row in rows)
    support = [
        float(row["flip_support_ratio"])
        for row in rows
        if row["active_prediction_changed"] and row.get("flip_support_ratio") is not None
    ]
    return {
        "row_count": len(rows),
        "prediction_change_count": sum(int(row["active_prediction_changed"]) for row in rows),
        "prediction_change_rate": mean(float(row["active_prediction_changed"]) for row in rows),
        "baseline_online_action_accuracy": mean(
            int(row["baseline_online_action_correct"]) for row in rows
        ),
        "v182b_online_action_accuracy": mean(
            int(row["correct_online_action_correct"]) for row in rows
        ),
        "gain": mean(
            int(row["correct_online_action_correct"])
            - int(row["baseline_online_action_correct"])
            for row in rows
        ),
        "rescue": rescue,
        "harm": harm,
        "net_rescue": rescue - harm,
        "mean_baseline_active_margin": mean(
            float(row["baseline_active_top2_margin"]) for row in rows
        ),
        "mean_flip_support_ratio": mean(support) if support else None,
    }


def rule_accept_flags(rows: list[dict[str, Any]], accept: Callable[[dict[str, Any]], bool]) -> list[bool]:
    # V183 publishes the frozen baseline decision logits; a point branch that
    # changes the object/frontier decision (raw argmax) is always rejected.
    return [bool(accept(row) and not row["decision_prediction_changed"]) for row in rows]


def rule_summary(
    rows: list[dict[str, Any]],
    accept: Callable[[dict[str, Any]], bool],
    *,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    flags = rule_accept_flags(rows, accept)

    def selected_correct(index: int) -> int:
        row = rows[index]
        key = "correct_online_action_correct" if flags[index] else "baseline_online_action_correct"
        return int(row[key])

    rescue = sum(
        int(not rows[i]["baseline_online_action_correct"] and selected_correct(i))
        for i in range(len(rows))
    )
    harm = sum(
        int(rows[i]["baseline_online_action_correct"] and not selected_correct(i))
        for i in range(len(rows))
    )
    gains = {id(rows[i]): selected_correct(i) - int(rows[i]["baseline_online_action_correct"]) for i in range(len(rows))}
    return {
        "open_rate": mean(float(flag) for flag in flags),
        "online_action_accuracy": mean(selected_correct(i) for i in range(len(rows))),
        "gain_over_baseline": mean(gains.values()),
        "rescue": rescue,
        "harm": harm,
        "net_rescue": rescue - harm,
        "scene_cluster_bootstrap": scene_bootstrap(
            rows, lambda row: gains[id(row)], seed=seed, draws=draws
        ),
    }


def deployed_rule_accept(row: dict[str, Any]) -> bool:
    return bool(
        row["decision_index"] > 3
        and (row["candidate_class"] == "object" or row["baseline_active_top2_margin"] >= 0.025)
    )


# ---- evidence: probe records -------------------------------------------------


def rows_from_probe_records(records_path: Path, *, allowed_scenes: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    conditions: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with Path(records_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            conditions[str(row["identity"])][str(row["condition"])] = row
    required = {"baseline", "correct", "ptv3_backbone_zero"}
    if not conditions or any(set(value) != required for value in conditions.values()):
        raise RuntimeError("probe records do not contain the three locked conditions")
    rows = []
    zero_exact = True
    for identity, triplet in sorted(conditions.items()):
        baseline = triplet["baseline"]
        correct = triplet["correct"]
        zero = triplet["ptv3_backbone_zero"]
        if any(str(value["scene"]) != str(baseline["scene"]) for value in triplet.values()):
            raise RuntimeError("condition scenes differ")
        if str(baseline["scene"]) not in allowed_scenes:
            raise RuntimeError(
                f"probe record scene {baseline['scene']} is not a confirmation scene"
            )
        decision_tensor_changed = baseline["decision_logits"] != correct["decision_logits"]
        # Runtime semantics (apply_v183_active_class_safe_arbitration): the
        # object/frontier decision is the RAW decision-logit argmax, without the
        # availability overrides of the online candidate mask.
        decision_prediction_changed = argmax(baseline["decision_logits"]) != argmax(
            correct["decision_logits"]
        )
        indices = active_indices(baseline)
        point_indices = active_indices(correct)
        base_logits = [float(value) for value in baseline["valid_ground_logits"]]
        point_logits = [float(value) for value in correct["valid_ground_logits"]]
        base_active = [base_logits[index] for index in indices]
        point_active = [point_logits[index] for index in point_indices]
        base_prediction = indices[argmax(base_active)]
        point_prediction = point_indices[argmax(point_active)]
        if base_prediction != int(baseline["online_candidate_prediction"]):
            raise RuntimeError("active baseline prediction was not reproduced")
        if point_prediction != int(correct["online_candidate_prediction"]):
            raise RuntimeError("active v182b prediction was not reproduced")
        residual = [point - base for point, base in zip(point_logits, base_logits)]
        margin = top2_margin(base_active)
        changed = base_prediction != point_prediction
        support = residual[point_prediction] - residual[base_prediction] if changed else 0.0
        index = decision_index(identity)
        row = {
            "identity": identity,
            "scene": str(baseline["scene"]),
            "decision_index": index,
            "decision_bucket": (
                "0_to_3_forced_frontier" if index <= 3 else ("4_to_7" if index <= 7 else "8_or_later")
            ),
            "candidate_class": (
                "object" if int(baseline["online_decision_prediction"]) == 1 else "frontier"
            ),
            "active_candidate_count": len(indices),
            "v182b_active_candidate_count": len(point_indices),
            "decision_logits_tensor_changed": decision_tensor_changed,
            "decision_prediction_changed": decision_prediction_changed,
            "online_decision_prediction_changed": int(baseline["online_decision_prediction"])
            != int(correct["online_decision_prediction"]),
            "baseline_active_top2_margin": margin,
            "v182b_active_top2_margin": top2_margin(point_active),
            "active_prediction_changed": changed,
            "baseline_prediction": base_prediction,
            "v182b_prediction": point_prediction,
            "flip_support": support,
            "flip_support_ratio": support / max(margin, 1e-12),
            "baseline_online_action_correct": int(baseline["online_action_correct"]),
            "correct_online_action_correct": int(correct["online_action_correct"]),
            "runtime_accept_point_branch": None,
            "runtime_deployed_online_action_correct": None,
        }
        row["rescue"] = bool(
            not row["baseline_online_action_correct"] and row["correct_online_action_correct"]
        )
        row["harm"] = bool(
            row["baseline_online_action_correct"] and not row["correct_online_action_correct"]
        )
        rows.append(row)
        zero_exact &= bool(
            zero["valid_ground_logits"] == baseline["valid_ground_logits"]
            and zero["decision_logits"] == baseline["decision_logits"]
            and zero["online_candidate_prediction"] == baseline["online_candidate_prediction"]
            and zero["online_action_correct"] == baseline["online_action_correct"]
        )
    integrity = {
        "three_conditions_exactly_present": True,
        "active_candidate_predictions_reproduced": True,
        "ptv3_zero_exact_baseline_every_record": zero_exact,
        "decision_prediction_change_from_raw_decision_logits_argmax": True,
        "deployed_rule_replay_matches_runtime_every_record": None,
        "runtime_rule_recorded": False,
        # The probe records carry no deployed Decision tensor check (E4 evidence only).
        V182B_DEPLOYED_DECISION_EXACT_GATE: None,
        "deployed_decision_exact_baseline_count": None,
    }
    return rows, integrity


# ---- evidence: E4 offline gate evaluation ----------------------------------


def rows_from_e4_records(records_path: Path, *, allowed_scenes: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    zero_exact = True
    predictions_consistent = True
    runtime_matches = True
    deployed_decision_exact_count = 0
    seen: set[str] = set()
    with Path(records_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            identity = str(record["identity"])
            if identity in seen:
                raise RuntimeError(f"duplicate E4 record {identity}")
            seen.add(identity)
            if str(record["scene"]) not in allowed_scenes:
                raise RuntimeError(f"E4 record scene {record['scene']} is not a confirmation scene")
            branches = record["branches"]
            baseline = branches["baseline"]
            public = branches["point_public"]
            deployed = branches["point_deployed_v183"]
            v183 = record["v183"]
            checks = record["checks"]
            index = int(record["decision_index"])
            if index != decision_index(identity):
                raise RuntimeError("E4 record decision index disagrees with its identity")
            accept = bool(v183["accept_point_branch"])
            # Reproduction check of the arbitration on the recorded predictions.
            expected = public if accept else baseline
            predictions_consistent &= (
                int(deployed["candidate_prediction"]) == int(expected["candidate_prediction"])
                and int(deployed["action_correct"]) == int(expected["action_correct"])
                and bool(deployed["decision_logits_exact_baseline"])
            )
            zero_exact &= bool(checks["ptv3_zero_exact_baseline"])
            # The deployed (v183-arbitrated) Decision tensor is the bare baseline on this record:
            # the E4 evaluator's per-row check, cross-checked against the deployed branch's own flag.
            deployed_decision_exact = bool(
                checks["deployed_decision_logits_exact_baseline"] is True
                and deployed["decision_logits_exact_baseline"] is True
            )
            deployed_decision_exact_count += int(deployed_decision_exact)
            changed = int(baseline["candidate_prediction"]) != int(public["candidate_prediction"])
            row = {
                "identity": identity,
                "scene": str(record["scene"]),
                "decision_index": index,
                "decision_bucket": (
                    "0_to_3_forced_frontier" if index <= 3 else ("4_to_7" if index <= 7 else "8_or_later")
                ),
                "candidate_class": "object" if bool(v183["online_choose_object"]) else "frontier",
                "active_candidate_count": None,
                "v182b_active_candidate_count": None,
                "decision_logits_tensor_changed": not bool(public["decision_logits_exact_baseline"]),
                "decision_prediction_changed": bool(v183["point_decision_prediction_changed"]),
                "online_decision_prediction_changed": int(baseline["online_decision_prediction"])
                != int(public["online_decision_prediction"]),
                "baseline_active_top2_margin": float(v183["active_top2_margin"]),
                "v182b_active_top2_margin": None,
                "active_prediction_changed": changed,
                "baseline_prediction": int(baseline["candidate_prediction"]),
                "v182b_prediction": int(public["candidate_prediction"]),
                "flip_support": None,
                "flip_support_ratio": None,
                "baseline_online_action_correct": int(baseline["action_correct"]),
                "correct_online_action_correct": int(public["action_correct"]),
                "runtime_accept_point_branch": accept,
                "runtime_deployed_online_action_correct": int(deployed["action_correct"]),
                "runtime_early_forced_frontier": bool(v183["early_forced_frontier"]),
                "runtime_frontier_margin_safe": bool(v183["frontier_margin_safe"]),
                "deployed_decision_logits_exact_baseline": deployed_decision_exact,
            }
            if float(v183["frontier_margin_threshold"]) != 0.025:
                raise RuntimeError("E4 record used a different frontier margin threshold")
            row["rescue"] = bool(
                not row["baseline_online_action_correct"] and row["correct_online_action_correct"]
            )
            row["harm"] = bool(
                row["baseline_online_action_correct"] and not row["correct_online_action_correct"]
            )
            replay = bool(deployed_rule_accept(row) and not row["decision_prediction_changed"])
            runtime_matches &= replay == accept
            rows.append(row)
    if not rows:
        raise RuntimeError("E4 records are empty")
    rows.sort(key=lambda row: row["identity"])
    integrity = {
        "three_conditions_exactly_present": True,  # baseline / point_public / ptv3-zero check per record
        "active_candidate_predictions_reproduced": predictions_consistent,
        "ptv3_zero_exact_baseline_every_record": zero_exact,
        "decision_prediction_change_from_raw_decision_logits_argmax": True,  # recorded by the runtime rule
        "deployed_rule_replay_matches_runtime_every_record": runtime_matches,
        "runtime_rule_recorded": True,
        V182B_DEPLOYED_DECISION_EXACT_GATE: deployed_decision_exact_count == len(rows),
        "deployed_decision_exact_baseline_count": deployed_decision_exact_count,
    }
    return rows, integrity


# ---- evidence provenance (verified, never declared) ------------------------


def verify_e4_cache_sha256(e4: dict[str, Any]) -> dict[str, Any]:
    """Verify sha256(training_cache_path) == training_cache_sha256 for every label
    row of the E4 evaluation's scenes (what evaluate_v182b_offline_gate.py does
    under --verify-cache-sha256).  Read-only; raises on the first drift."""
    data = e4.get("data") or {}
    label_paths = [Path(value) for value in (data.get("label_paths") or [])]
    if not label_paths:
        raise RuntimeError("E4 evidence: no label_paths to verify cache SHA256 against")
    scene_source = data.get("scene_source") or {}
    scenes_file = Path(scene_source.get("path") or "")
    if not scenes_file.is_file() or not scene_source.get("key"):
        raise RuntimeError("E4 evidence: scene_source missing; cannot restrict the cache verification")
    if sha256_file(scenes_file) != scene_source.get("sha256"):
        raise RuntimeError("E4 evidence: scene_source file drifted since the evaluation")
    scenes = set(map(str, load_json(scenes_file)[scene_source["key"]]))
    rows = 0
    missing = 0
    for label_path in label_paths:
        with label_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("scene_id")) not in scenes:
                    continue
                rows += 1
                expected = row.get("training_cache_sha256")
                if not expected:
                    missing += 1
                    continue
                if sha256_file(Path(row["training_cache_path"])) != expected:
                    raise RuntimeError(f"E4 evidence: cache SHA drifted for {row['training_cache_path']}")
    if rows == 0 or missing:
        raise RuntimeError(f"E4 evidence: cache verification covered {rows} rows with {missing} lacking an expected SHA")
    if int(data.get("rows_in_requested_scenes", -1)) != rows:
        raise RuntimeError("E4 evidence: verified row count differs from data.rows_in_requested_scenes")
    return {
        "verified_by": "build_v182b_deployment_provenance.py --verify-e4-cache-sha256",
        "label_paths": [str(path) for path in label_paths],
        "scenes_file": str(scenes_file),
        "scene_count": len(scenes),
        "rows_verified": rows,
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def verify_e4_evidence(
    e4_path: Path,
    e4: dict[str, Any],
    *,
    selected_adapter_sha256: str,
    selected_source_sha256: str,
    teacher_label_sha256: str,
    pipeline_smoke: bool,
    verify_cache_sha256: bool = False,
) -> tuple[dict[str, Any], Path]:
    def need(condition: bool, message: str) -> None:
        if not condition:
            raise RuntimeError(f"E4 evidence: {message}")

    need(e4.get("schema") in E4_EVALUATION_SCHEMAS, "schema mismatch")
    smoke = (
        bool(e4.get("pipeline_smoke_only"))
        or e4.get("numbers_meaningful") is not True
        or e4.get("confirmatory") is not True
        or (e4.get("scene_split") or {}).get("passed") is not True
    )
    need(
        not smoke or pipeline_smoke,
        "E4 output is not a confirmatory bare-frame evaluation (pipeline smoke, exploratory, "
        "numbers not meaningful, or scene split not passed)",
    )
    baseline = e4.get("baseline") or {}
    need(baseline.get("rollout_policy") == V182B_ROLLOUT_POLICY, "rollout policy is not the bare frozen MTU3D")
    need(baseline.get("v132_anywhere") is False and baseline.get("shared_task_adapter_loaded") is False, "task adapter present")
    checkpoints = e4.get("checkpoints") or {}
    gate = checkpoints.get("gate_checkpoint") or {}

    def frame_facts(entry: dict[str, Any]) -> dict[str, Any]:
        # E4 schema v1 keeps the frame facts at the entry's top level; v2 moves them into
        # ``frame_evidence`` (payload + label-acceptance + embedded-source frames).
        evidence_block = entry.get("frame_evidence") or {}
        holder = evidence_block if "shared_task_adapter_sha256" in evidence_block else entry
        return {
            "has_task_key": "shared_task_adapter_sha256" in holder,
            "task": holder.get("shared_task_adapter_sha256"),
            "reference_frame": evidence_block.get("reference_frame", entry.get("reference_frame")),
            "frame": evidence_block.get("frame", entry.get("frame")),
            "label_rollout_policy": evidence_block.get("label_acceptance_rollout_policy", V182B_ROLLOUT_POLICY),
            "embedded_source_frame": evidence_block.get("embedded_source_reference_frame", V182B_REFERENCE_FRAME),
        }

    gate_facts = frame_facts(gate)
    need(gate.get("sha256") == selected_adapter_sha256, "gate checkpoint is not the selected adapter")
    need(gate_facts["has_task_key"] and gate_facts["task"] is None, "gate carries a task-adapter identity")
    need(gate_facts["reference_frame"] == V182B_REFERENCE_FRAME and gate_facts["frame"] == "bare_frame", "gate is not bare-frame")
    need(gate_facts["label_rollout_policy"] == V182B_ROLLOUT_POLICY and gate_facts["embedded_source_frame"] == V182B_REFERENCE_FRAME, "gate label/source frame is not bare")
    need(gate.get("v182_frozen_source_adapter_sha256") == selected_source_sha256, "gate embeds a different Phase-A source")
    source = checkpoints.get("source_checkpoint")
    if source:
        source_facts = frame_facts(source)
        need(source.get("sha256") == selected_source_sha256, "source checkpoint differs from the selected source")
        need(source_facts["task"] is None and source_facts["frame"] == "bare_frame", "source is not bare-frame")
    need(checkpoints.get("frame") == "bare_frame", "checkpoint frame is not bare")
    data = e4.get("data") or {}
    need(data.get("teacher_label_sha256") == teacher_label_sha256, "teacher_label_sha256 differs from the aggregate")
    acceptance = data.get("label_acceptance") or {}
    label_checks = acceptance.get("checks") or {}
    need(
        acceptance.get("passed") is True
        and label_checks.get("rollout_policy_is_bare_frozen_mtu3d") is True
        and label_checks.get("collector_point_adapter_absent") is True
        and label_checks.get("collector_shared_task_adapter_absent") is True
        and label_checks.get("teacher_computed_after_action_and_never_controls_rollout") is True
        and label_checks.get("official_hm3d_train_only") is True,
        "label acceptance incomplete",
    )
    cache_verification = None
    if data.get("cache_sha256_verified") is True:
        cache_verification = {"verified_by": "evaluate_v182b_offline_gate.py --verify-cache-sha256"}
    elif verify_cache_sha256:
        cache_verification = verify_e4_cache_sha256(e4)
    need(
        cache_verification is not None,
        "cache sha256 not verified (E4 ran without --verify-cache-sha256; pass --verify-e4-cache-sha256 to verify here)",
    )
    method = e4.get("method") or {}
    need(method.get("formal_hm3d_validation_touched") is False, "formal validation touched")
    need(method.get("teacher_labels_used_for_branch_choice") is False and method.get("goal_coordinates_used") is False, "labels/goal used for branch choice")
    integrity = e4.get("integrity") or {}
    need(integrity.get("frozen_mtu3d_state_unchanged") is True and integrity.get("adapter_state_unchanged") is True, "frozen state changed during evaluation")
    flags = e4.get("flags") or {}
    need(flags.get("scenes_key") == "confirmation_scenes", "scene list was not the confirmation_scenes key")
    need(flags.get("allow_v132_frame_checkpoint_for_pipeline_smoke") is not True or pipeline_smoke, "v132 frame allowed")
    prereg = e4.get("preregistration") or {}
    need(prereg.get("verified") is True or pipeline_smoke, "E4 preregistration not verified")
    markers = v132_markers_present(e4)
    need(not markers or pipeline_smoke, f"v132 markers {markers}")
    records_path = Path(e4.get("records_path") or "")
    need(records_path.is_file(), f"records file missing: {records_path}")
    evidence = {
        "source": "e4_offline_gate_evaluation",
        "report_path": str(Path(e4_path).resolve()),
        "report_sha256": sha256_file(e4_path),
        "records_path": str(records_path.resolve()),
        "records_sha256": sha256_file(records_path),
        "reference_frame": V182B_REFERENCE_FRAME,
        "rollout_policy": V182B_ROLLOUT_POLICY,
        "shared_task_adapter_sha256": None,
        "collector_point_adapter_sha256": None,
        "collector_shared_task_adapter_sha256": None,
        "gate_adapter_sha256": selected_adapter_sha256,
        "source_adapter_sha256": selected_source_sha256,
        "teacher_label_sha256": teacher_label_sha256,
        "formal_hm3d_validation_touched": False,
        "label_acceptance_passed": True,
        "pipeline_smoke_only": smoke,
        "v132_markers": markers,
        "preregistration_verified": prereg.get("verified") is True,
        "preregistration_sha256": prereg.get("sha256"),
        "evaluator_role": e4.get("role"),
        "evaluator_confirmatory": e4.get("confirmatory") is True,
        "evaluator_scene_split_passed": (e4.get("scene_split") or {}).get("passed") is True,
        "runtime_rule_function": (method.get("branches") or {}).get("point_deployed_v183"),
        "bootstrap": e4.get("bootstrap"),
        "cache_sha256_verification": cache_verification,
    }
    return evidence, records_path


def verify_e4_seed_aggregate(
    aggregate_path: Path, *, e4_path: Path, selected_adapter_sha256: str
) -> dict[str, Any]:
    """The E4 seed aggregate (``evaluate_v182b_offline_gate.py --aggregate-seed-outputs``)
    that applied the preregistered MEDIAN-seed rule; it must list the given E4
    evaluation (by sha256) and name the selected adapter for it."""
    aggregate = load_json(aggregate_path)
    if aggregate.get("schema") not in E4_SEED_AGGREGATE_SCHEMAS:
        raise RuntimeError("E4 seed aggregate schema mismatch")
    if aggregate.get("confirmatory") is not True or aggregate.get("pipeline_smoke_only"):
        raise RuntimeError("E4 seed aggregate is not the confirmatory median-seed aggregate")
    e4_sha = sha256_file(e4_path)
    listed = [
        row
        for row in aggregate.get("seeds_ranked_by_net_rescue") or []
        if row.get("sha256") == e4_sha
    ]
    if len(listed) != 1 or listed[0].get("gate_checkpoint_sha256") != selected_adapter_sha256:
        raise RuntimeError("E4 seed aggregate does not list the given E4 evaluation for the selected adapter")
    selected = aggregate.get("selected_seed") or {}
    if int(selected.get("seed", -1)) not in SEEDS:
        raise RuntimeError("E4 seed aggregate lacks the preregistered median seed")
    return {
        "path": str(Path(aggregate_path).resolve()),
        "sha256": sha256_file(aggregate_path),
        "rule": aggregate.get("rule"),
        "preregistered_median_seed": int(selected["seed"]),
        "preregistered_median_adapter_sha256": selected.get("gate_checkpoint_sha256"),
        "every_seed_passed_decidable_thresholds": aggregate.get("every_seed_passed_decidable_thresholds"),
        "exploratory_seed_row": {
            key: listed[0].get(key)
            for key in ("seed", "net_rescue", "rescue", "harm", "net_rescue_ci95_low", "class_ground_delta_pp", "verdict_all_decidable_passed")
        },
    }


def verify_probe_evidence(
    *,
    records_path: Path,
    preregistration_path: Path,
    probe_report_path: Path,
    selected_adapter_sha256: str,
    selected_source_sha256: str,
    teacher_label_sha256: str,
    pipeline_smoke: bool,
) -> dict[str, Any]:
    def need(condition: bool, message: str) -> None:
        if not condition:
            raise RuntimeError(f"probe evidence: {message}")

    preregistration = load_json(preregistration_path)
    need(preregistration.get("schema") == MECHANISM_PREREG_SCHEMA, "preregistration schema mismatch")
    need(preregistration.get("created_before_probe_metrics") is True, "preregistration not created before the probe")
    need(_fixture(preregistration) is False or pipeline_smoke, "preregistration is a fixture")
    frozen = preregistration.get("frozen_model") or {}
    need(frozen.get("v182b_gate_adapter_sha256") == selected_adapter_sha256, "preregistration names a different gate adapter")
    need(frozen.get("v182b_source_adapter_sha256") == selected_source_sha256, "preregistration names a different Phase-A source")
    need((preregistration.get("data") or {}).get("rollout_policy") == V182B_ROLLOUT_POLICY, "preregistration is not on the bare on-policy capture")
    probe = load_json(probe_report_path)
    need(_fixture(probe) is False or pipeline_smoke, "probe report is a fixture")
    need(probe.get("diagnostic_loaded_selected_gate") is True, "probe did not load the selected gate")
    need(probe.get("diagnostic_gate_checkpoint_sha256") == selected_adapter_sha256, "probe loaded a different gate checkpoint")
    need(probe.get("reference_frame") == V182B_REFERENCE_FRAME and probe.get("diagnostic_reference_frame") == V182B_REFERENCE_FRAME, "probe is not bare-frame")
    need("diagnostic_shared_task_adapter_sha256" in probe and probe.get("diagnostic_shared_task_adapter_sha256") is None, "probe carries a task-adapter identity")
    task_keys = [k for k in ("shared_task_adapter_sha256", "shared_task_adapter_checkpoint_sha256") if k in probe]
    need(bool(task_keys) and all(probe.get(k) is None for k in task_keys) and probe.get("shared_point_free_task_adapter_used") is False, "probe used a shared task adapter")
    need(probe.get("fusion_mode") in V182B_GATE_FUSION_MODES, "probe fusion mode is not a v182b gate mode")
    need(probe.get("teacher_label_sha256") == teacher_label_sha256, "probe teacher_label_sha256 differs from the aggregate")
    need(_alias(probe, "v182_frozen_source_adapter_sha256") == selected_source_sha256, "probe frozen source differs from the selected source")
    labels = _alias(probe, "v182_onpolicy_label_acceptance") or {}
    need(
        labels.get("passed") is True
        and labels.get("rollout_policy") == V182B_ROLLOUT_POLICY
        and "collector_point_adapter_sha256" in labels
        and labels.get("collector_point_adapter_sha256") is None
        and "collector_shared_task_adapter_sha256" in labels
        and labels.get("collector_shared_task_adapter_sha256") is None
        and (labels.get("checks") or {}).get("teacher_computed_after_action_and_never_controls_rollout") is True,
        "probe label acceptance incomplete",
    )
    need(probe.get("formal_hm3d_validation_touched") is False and probe.get("formal_validation_touched") is False, "probe touched formal validation")
    markers = v132_markers_present(probe) + v132_markers_present(preregistration)
    need(not markers or pipeline_smoke, f"v132 markers {markers}")
    return {
        "source": "frozen_gate_probe",
        "report_path": str(Path(probe_report_path).resolve()),
        "report_sha256": sha256_file(probe_report_path),
        "records_path": str(Path(records_path).resolve()),
        "records_sha256": sha256_file(records_path),
        "preregistration_path": str(Path(preregistration_path).resolve()),
        "preregistration_sha256": sha256_file(preregistration_path),
        "reference_frame": V182B_REFERENCE_FRAME,
        "rollout_policy": V182B_ROLLOUT_POLICY,
        "shared_task_adapter_sha256": None,
        "collector_point_adapter_sha256": None,
        "collector_shared_task_adapter_sha256": None,
        "gate_adapter_sha256": selected_adapter_sha256,
        "source_adapter_sha256": selected_source_sha256,
        "teacher_label_sha256": teacher_label_sha256,
        "formal_hm3d_validation_touched": False,
        "label_acceptance_passed": True,
        "pipeline_smoke_only": bool(_fixture(probe) or _fixture(preregistration)),
        "v132_markers": markers,
        "preregistration_verified": True,
        "runtime_rule_function": None,
    }


def build_bare_mechanism_report(
    rows: list[dict[str, Any]],
    integrity: dict[str, Any],
    *,
    evidence: dict[str, Any],
    selected_adapter_sha256: str,
    selected_source_sha256: str,
    bootstrap_resamples: int = 10000,
    decision_change_gate_mode: str = V182B_DECISION_CHANGE_GATE_DEFAULT,
) -> dict[str, Any]:
    """Port of analyze_v182_active_class_risk.py with bare-frame provenance.

    ``decision_change_gate_mode``: ``hard`` (default) keeps the preregistered
    t>=4 Decision-change limit as a gate; ``descriptive`` (E3_DECISIONS r5,
    exploratory only; requires E4 evidence) records it and enforces the HARD
    gate ``deployed_decision_exact_baseline_every_record`` instead.
    """
    if decision_change_gate_mode not in V182B_DECISION_CHANGE_GATE_MODES:
        raise ValueError(f"decision_change_gate_mode must be one of {V182B_DECISION_CHANGE_GATE_MODES}")
    descriptive = decision_change_gate_mode == "descriptive"
    if descriptive and integrity.get(V182B_DEPLOYED_DECISION_EXACT_GATE) is None:
        raise ValueError("descriptive Decision-change gate mode requires E4 evidence (per-row deployed Decision check)")
    by_decision = {
        name: summarize([row for row in rows if row["decision_bucket"] == name])
        for name in ("0_to_3_forced_frontier", "4_to_7", "8_or_later")
    }
    margin_bins = {}
    bounds = (*MARGIN_THRESHOLDS, math.inf)
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        name = f"[{lower:g},{'inf' if math.isinf(upper) else f'{upper:g}'})"
        margin_bins[name] = summarize(
            [row for row in rows if lower <= row["baseline_active_top2_margin"] < upper]
        )
    rules = {
        "v182b_open_everywhere": rule_summary(
            rows, lambda row: True, seed=18200, draws=bootstrap_resamples
        ),
        "hard_abstain_decision_0_to_3": rule_summary(
            rows, lambda row: row["decision_index"] > 3, seed=18201, draws=bootstrap_resamples
        ),
    }
    for offset, threshold in enumerate(MARGIN_THRESHOLDS[1:], start=2):
        rules[f"allow_only_margin_at_least_{threshold:g}"] = rule_summary(
            rows,
            lambda row, threshold=threshold: row["baseline_active_top2_margin"] >= threshold,
            seed=18200 + offset,
            draws=bootstrap_resamples,
        )
        rules[f"abstain_early_and_allow_margin_at_least_{threshold:g}"] = rule_summary(
            rows,
            lambda row, threshold=threshold: (
                row["decision_index"] > 3 and row["baseline_active_top2_margin"] >= threshold
            ),
            seed=18300 + offset,
            draws=bootstrap_resamples,
        )
    for offset, threshold in enumerate((0.025, 0.05), start=20):
        rules[f"abstain_early_object_open_late_frontier_margin_at_least_{threshold:g}"] = (
            rule_summary(
                rows,
                lambda row, threshold=threshold: (
                    row["decision_index"] > 3
                    and (
                        row["candidate_class"] == "object"
                        or row["baseline_active_top2_margin"] >= threshold
                    )
                ),
                seed=18300 + offset,
                draws=bootstrap_resamples,
            )
        )
    assert V183_DEPLOYED_RULE in rules
    late_rows = [row for row in rows if row["decision_index"] >= 4]
    change_rate_late = (
        mean(float(row["decision_prediction_changed"]) for row in late_rows) if late_rows else 0.0
    )
    early = by_decision["0_to_3_forced_frontier"]
    low_margin = summarize([row for row in rows if row["baseline_active_top2_margin"] < 0.05])
    deployed = rules[V183_DEPLOYED_RULE]
    runtime_rows = [row for row in rows if row["runtime_accept_point_branch"] is not None]
    runtime_summary = None
    if runtime_rows:
        runtime_summary = {
            "row_count": len(runtime_rows),
            "open_rate": mean(float(row["runtime_accept_point_branch"]) for row in runtime_rows),
            "rescue": sum(
                int(not row["baseline_online_action_correct"] and row["runtime_deployed_online_action_correct"])
                for row in runtime_rows
            ),
            "harm": sum(
                int(row["baseline_online_action_correct"] and not row["runtime_deployed_online_action_correct"])
                for row in runtime_rows
            ),
        }
        runtime_summary["net_rescue"] = runtime_summary["rescue"] - runtime_summary["harm"]
    zero_exact = bool(integrity["ptv3_zero_exact_baseline_every_record"])
    gates = dict(V182B_MECHANISM_GATES)
    gate_results = {
        "record_count_at_least_floor": len(rows) >= gates["minimum_record_count"],
        "scene_count_at_least_floor": len({row["scene"] for row in rows})
        >= gates["minimum_scene_count"],
        "deployed_rule_net_rescue_strictly_positive": deployed["net_rescue"] > 0,
        "deployed_rule_gain_over_baseline_strictly_positive": deployed["gain_over_baseline"]
        > 0.0,
        "deployed_rule_scene_bootstrap_ci95_low_strictly_positive": deployed[
            "scene_cluster_bootstrap"
        ]["ci95_low"]
        > 0.0,
        "decision_prediction_change_rate_from_decision_4_within_limit": change_rate_late
        <= gates["maximum_decision_prediction_change_rate_from_decision_4"],
        "ptv3_zero_exact_baseline_every_record": zero_exact,
    }
    # Descriptive readout of the t>=4 point-branch Decision-change rate (recorded in BOTH modes;
    # enforced as a gate only in hard mode).
    deployed_exact_count = integrity.get("deployed_decision_exact_baseline_count")
    by_class = {}
    for name in ("object", "frontier"):
        subset = [row for row in late_rows if row["candidate_class"] == name]
        by_class[name] = {
            "rows": len(subset),
            "changed": sum(int(row["decision_prediction_changed"]) for row in subset),
            "rate": (mean(float(row["decision_prediction_changed"]) for row in subset) if subset else 0.0),
        }
    decision_change_gate = {
        "mode": decision_change_gate_mode,
        "statistic": "decision_prediction_change_rate_from_decision_4",
        "value": change_rate_late,
        "rows_from_decision_4": len(late_rows),
        "changed_rows_from_decision_4": sum(int(row["decision_prediction_changed"]) for row in late_rows),
        "by_candidate_class_from_decision_4": by_class,
        "preregistered_threshold": gates["maximum_decision_prediction_change_rate_from_decision_4"],
        "would_have_passed_threshold": gate_results["decision_prediction_change_rate_from_decision_4_within_limit"],
        "enforced": not descriptive,
        "hard_gate_enforced_instead": V182B_DEPLOYED_DECISION_EXACT_GATE if descriptive else None,
        "deployed_decision_exact_baseline_rate": (
            (int(deployed_exact_count) / len(rows)) if deployed_exact_count is not None and rows else None
        ),
        "deployed_decision_exact_baseline_count": deployed_exact_count,
        "policy_source": dict(V182B_DECISION_CHANGE_POLICY_SOURCE),
    }
    if descriptive:
        gate_results[V182B_DEPLOYED_DECISION_EXACT_GATE] = bool(
            integrity.get(V182B_DEPLOYED_DECISION_EXACT_GATE) is True
            and decision_change_gate["deployed_decision_exact_baseline_rate"] == 1.0
        )
    enforced_gate_results = {
        name: ok
        for name, ok in gate_results.items()
        if not (descriptive and name == "decision_prediction_change_rate_from_decision_4_within_limit")
    }
    mechanism = {
        "forced_frontier_abstention_supported": early["net_rescue"] <= 0,
        "low_margin_trust_region_supported": low_margin["net_rescue"] <= 0,
        "ptv3_zero_exact_baseline_every_record": zero_exact,
        "deployed_rule_gates_passed": all(enforced_gate_results.values()),
        "deployed_rule_replay_matches_runtime_every_record": integrity.get(
            "deployed_rule_replay_matches_runtime_every_record"
        ),
    }
    if descriptive:
        mechanism["deployed_rule_gates_passed_including_descriptive_statistic"] = all(gate_results.values())
        mechanism[V182B_DEPLOYED_DECISION_EXACT_GATE] = gate_results[V182B_DEPLOYED_DECISION_EXACT_GATE]
    return {
        "schema": V182B_MECHANISM_SCHEMA,
        "role": V182B_MECHANISM_ROLE,
        "reference_frame": V182B_REFERENCE_FRAME,
        "rollout_policy": V182B_ROLLOUT_POLICY,
        "formal_hm3d_val_touched": False,
        "deployed_rule": V183_DEPLOYED_RULE,
        "rule_fixed_before_bare_frame_evidence": True,
        "rule_selected_from_this_report": False,
        "rule_origin": (
            "staging/v183_active_class_safe_20260823/evidence/"
            "v182_heldout_active_class_risk_analysis.json (v132 frame, rule selection); "
            "this report only confirms the fixed rule in the bare frame"
        ),
        "selected_gate_adapter_sha256": selected_adapter_sha256,
        "selected_source_adapter_sha256": selected_source_sha256,
        "evidence": evidence,
        "records_sha256": evidence["records_sha256"],
        "records_path": evidence["records_path"],
        "record_count": len(rows),
        "scene_count": len({row["scene"] for row in rows}),
        "scenes": sorted({row["scene"] for row in rows}),
        "integrity": {
            **integrity,
            "v182b_decision_logits_tensor_changed_count": sum(
                int(row["decision_logits_tensor_changed"]) for row in rows
            ),
            "v182b_decision_prediction_changed_count": sum(
                int(row["decision_prediction_changed"]) for row in rows
            ),
            "online_decision_prediction_changed_count": sum(
                int(row["online_decision_prediction_changed"]) for row in rows
            ),
            "v183_rule_replays_force_baseline_on_decision_prediction_change": True,
            "active_set_ordering_assumption": (
                "objects-first/frontiers-last MTU3D query order (probe path; checked "
                "against the recorded online predictions and, when present, the "
                "recorded active indices); the E4 path uses the runtime's own margin"
            ),
        },
        "decision_prediction_change_rate_from_decision_4": change_rate_late,
        "decision_rows_from_decision_4": len(late_rows),
        "decision_change_gate_mode": decision_change_gate_mode,
        "decision_change_gate_reason": (
            V182B_DECISION_CHANGE_DESCRIPTIVE_REASON if descriptive else V182B_DECISION_CHANGE_HARD_REASON
        ),
        "decision_change_gate": decision_change_gate,
        "overall": summarize(rows),
        "by_decision_bucket": by_decision,
        "by_candidate_class": {
            name: summarize([row for row in rows if row["candidate_class"] == name])
            for name in ("frontier", "object")
        },
        "by_baseline_active_margin_bin": margin_bins,
        "low_margin_below_0_05": low_margin,
        "predeclared_rule_replays": rules,
        "runtime_rule_recorded_summary": runtime_summary,
        "mechanism_acceptance": mechanism,
        "preregistered_gates": gates,
        "preregistered_gate_results": gate_results,
        "rows": rows,
    }


MECHANISM_EXPLANATION = """\
What must be computed for the bare-frame v183 mechanism report (c):

Preferred (E4 offline gate evaluator, records the REAL runtime rule per row):
1. Preregister the E4 evaluation BEFORE any confirmation-scene metric exists
   (scripts/preregister_v182b_offline_gate.py) with the selected seed's gate.
2. Run scripts/evaluate_v182b_offline_gate.py with --gate-checkpoint <selected
   best_adapter> [--source-checkpoint <its Phase-A source>] on the bare
   on-policy capture labels (teacher_labels_complete600.jsonl of
   R/objectnav_hm3d_v2/bare_onpolicy_capture_train600_r*_<date>) restricted to
   the CONFIRMATION scenes of the selected training report (--scenes <report>
   --scenes-key confirmation_scenes) and --preregistration <that file>.
3. Re-run this script with --e4-evaluation <E4 output .json>.

Fallback (frozen-gate probe, all three inputs mandatory):
1. Write <probe_dir>/preregistration.json with schema '%(prereg)s',
   created_before_probe_metrics=true, data.rollout_policy='%(policy)s',
   frozen_model.v182b_gate_adapter_sha256=<selected seed adapter sha>,
   frozen_model.v182b_source_adapter_sha256=<its Phase-A source sha>.
2. scripts/probe_v182b_bare_active_class_risk.py --gate-checkpoint <best_adapter>
   --trainer scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py --
   --fusion-mode objectnav_v182b_gate ... --steps 1 --selection-interval 1
   --bridge-learning-rate 1e-30 --gate-learning-rate 1e-30 (confirmation split
   of the formal Phase-B runs, NO --shared-task-adapter) -> final_causal_records.jsonl
   + training_report.json (diagnostic_* keys).
3. Re-run this script with --mechanism-records <probe_dir>/final_causal_records.jsonl
   --mechanism-preregistration <probe_dir>/preregistration.json
   --mechanism-probe-report <probe_dir>/training_report.json.

In both cases the FIXED rule '%(rule)s' is replayed (never re-selected), the
evidence provenance is verified from the evaluator/probe report (bare frame,
frozen_mtu3d_baseline labels, null task/collector adapters, selected gate and
source SHA, same teacher_label_sha256 as the aggregate, no formal-val touch,
not a pipeline smoke), and the preregistered gates %(gates)s decide admission.
"""


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_seed_dirs(values: list[str]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for value in values:
        seed, _, path = value.partition("=")
        if not path:
            raise SystemExit(f"--seed-dir expects SEED=DIR, got {value!r}")
        out[int(seed)] = Path(path)
    return out


def find_named(directory: Path, names: tuple[str, ...], label: str) -> Path:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{label} not found in {directory} (tried {names})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed-dir", action="append", default=[], help="SEED=DIR of a Phase-B (gate) run: DIR/training_report.json + DIR/best_adapter_v182b.pt|best_adapter_v182.pt; exactly seeds 42,123,777")
    parser.add_argument("--source-dir", action="append", default=[], help="optional SEED=DIR of the Phase-A source run; its best_source checkpoint sha must equal the gate report's frozen-source sha")
    parser.add_argument("--phase-a-source-policy", choices=PHASE_A_SOURCE_POLICIES, default="per_seed", help="per_seed: three distinct frozen Phase-A sources (v182 default); shared: one preregistered Phase-A source reused by the three Phase-B seeds. Echoed in the aggregate (check phase_a_source_policy_satisfied)")
    parser.add_argument("--output-dir", type=Path, help="NEW R/ptv3/bare_*<date>* directory for the provenance artifacts (required unless --explain-mechanism)")
    parser.add_argument("--e4-evaluation", type=Path, help="PREFERRED mechanism evidence: output JSON of scripts/evaluate_v182b_offline_gate.py run with the selected gate on the confirmation scenes")
    parser.add_argument("--mechanism-records", type=Path, help="fallback evidence: final_causal_records.jsonl of the selected-seed frozen-gate probe on the confirmation scenes (requires --mechanism-preregistration and --mechanism-probe-report)")
    parser.add_argument("--mechanism-preregistration", type=Path, help="probe preregistration written before the probe ran (mandatory with --mechanism-records)")
    parser.add_argument("--mechanism-probe-report", type=Path, help="training_report.json of the probe run (mandatory with --mechanism-records; verified: bare frame, null task adapter, bare labels, selected gate/source, same teacher_label_sha256)")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--explain-mechanism", action="store_true", help="print what must be computed for the mechanism report and exit")
    parser.add_argument("--allow-synthetic-fixture", action="store_true", help="dry-run only: accept reports marked synthetic_fixture=true (the provenance is then marked synthetic and unusable for deployment)")
    parser.add_argument("--pipeline-smoke", action="store_true", help="chain-smoke tooling only: accept pipeline-smoke evidence (small E4 runs, fixture reports) and mark every output pipeline_smoke_only=true; refused by the package generator; the worker admits it only with --v182b-pipeline-smoke-only")
    parser.add_argument("--exploratory-seed", type=int, choices=SEEDS, help="EXPLORATORY best-seed path (NOT confirmatory): select this seed instead of the aggregate's predeclared seed; waives (and lists) the aggregate's efficacy direction checks and the mechanism efficacy gates net_rescue>0 / gain>0 / ci95_low>0; keeps every integrity/binding/provenance check (>=300 records, >=10 scenes, t>=4 Decision-change rate <=2%%, PTv3-zero exact, SHA binding, confirmation-scene subset, bare frame, no v132); every artifact is marked exploratory=true, confirmatory=false, selected_by=exploratory_best_seed with the NOT_CONFIRMATORY banner; requires --exploratory-reason; the worker admits it only with --allow-v182b-exploratory-provenance")
    parser.add_argument("--exploratory-reason", help="mandatory with --exploratory-seed: the lead's reason, recorded verbatim in every artifact")
    parser.add_argument("--e4-seed-aggregate", type=Path, help="with --exploratory-seed and --e4-evaluation: the E4 seed aggregate (evaluate_v182b_offline_gate.py --aggregate-seed-outputs) that applied the preregistered MEDIAN-seed rule; its selected seed is recorded as preregistered_median_seed")
    parser.add_argument("--verify-e4-cache-sha256", action="store_true", help="verify sha256(training_cache_path) == training_cache_sha256 for every E4 label row here when the E4 run was launched without --verify-cache-sha256 (read-only; result recorded in the evidence block)")
    parser.add_argument("--decision-change-gate", choices=V182B_DECISION_CHANGE_GATE_MODES, default=V182B_DECISION_CHANGE_GATE_DEFAULT, help="hard (default): the preregistered mechanism gate 't>=4 point-branch Decision-prediction change rate <= 2%%' is enforced (confirmatory path, unchanged). descriptive (E3_DECISIONS r5; ONLY with --exploratory-seed and --e4-evaluation): that rate is recorded as a descriptive statistic (value, the threshold it would have been compared to, mode) and the HARD integrity gate 'deployed_decision_exact_baseline_every_record' (E4 per-row checks.deployed_decision_logits_exact_baseline true on EVERY record, rate 1.0) is enforced instead; every artifact records decision_change_gate_mode and the r5 reason verbatim; the worker admits such artifacts only with --allow-v182b-exploratory-provenance")
    parser.add_argument("--write-rule-date-token", default=REMOTE_WRITE_RULE_DATE_TOKEN, help="token that --output-dir must contain (remote write rule bare_*<token>*)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def selected_report_path(seed_dirs: dict[int, Path], seed: int) -> Path:
    return (seed_dirs[seed] / "training_report.json").resolve()


def check_decision_change_gate_args(args: argparse.Namespace) -> str:
    """Validate --decision-change-gate against the other flags (fail closed).

    ``descriptive`` (E3_DECISIONS r5) is exploratory-only and needs E4 evidence
    (the per-row deployed Decision check exists only in the E4 records).
    """
    mode = getattr(args, "decision_change_gate", V182B_DECISION_CHANGE_GATE_DEFAULT)
    if mode not in V182B_DECISION_CHANGE_GATE_MODES:
        raise SystemExit(f"--decision-change-gate must be one of {V182B_DECISION_CHANGE_GATE_MODES}")
    if mode == "descriptive":
        if args.exploratory_seed is None:
            raise SystemExit(
                "--decision-change-gate descriptive is allowed ONLY together with --exploratory-seed "
                "(E3_DECISIONS r5: exploratory packages only; the confirmatory path keeps the hard gate)"
            )
        if args.e4_evaluation is None:
            raise SystemExit(
                "--decision-change-gate descriptive requires --e4-evaluation (the hard gate "
                "deployed_decision_exact_baseline_every_record needs the E4 per-row deployed Decision check)"
            )
    return str(mode)


def main() -> int:
    args = parse_args()
    if args.explain_mechanism:
        print(
            MECHANISM_EXPLANATION
            % {
                "prereg": MECHANISM_PREREG_SCHEMA,
                "policy": V182B_ROLLOUT_POLICY,
                "rule": V183_DEPLOYED_RULE,
                "gates": json.dumps(V182B_MECHANISM_GATES),
            }
        )
        return 0
    if args.output_dir is None:
        raise SystemExit("--output-dir is required")
    seed_dirs = parse_seed_dirs(args.seed_dir)
    if set(seed_dirs) != set(SEEDS):
        raise SystemExit(f"--seed-dir must name exactly seeds {SEEDS}, got {sorted(seed_dirs)}")
    source_dirs = parse_seed_dirs(args.source_dir)
    out_dir = args.output_dir
    token = args.write_rule_date_token
    if not (out_dir.name.startswith("bare_") and token in out_dir.name):
        raise SystemExit(f"--output-dir must be a NEW directory named bare_*{token}* (remote write rule)")
    if args.e4_evaluation is not None and args.mechanism_records is not None:
        raise SystemExit("give either --e4-evaluation or --mechanism-records, not both")
    if args.mechanism_records is not None and (
        args.mechanism_preregistration is None or args.mechanism_probe_report is None
    ):
        raise SystemExit("--mechanism-records requires --mechanism-preregistration AND --mechanism-probe-report")
    smoke_mode = bool(args.allow_synthetic_fixture or args.pipeline_smoke)
    exploratory = args.exploratory_seed is not None
    if exploratory and not str(args.exploratory_reason or "").strip():
        raise SystemExit("--exploratory-seed requires --exploratory-reason")
    if args.exploratory_reason and not exploratory:
        raise SystemExit("--exploratory-reason is only valid with --exploratory-seed")
    if args.e4_seed_aggregate is not None and not (exploratory and args.e4_evaluation is not None):
        raise SystemExit("--e4-seed-aggregate is only valid with --exploratory-seed and --e4-evaluation")
    if exploratory and args.e4_evaluation is not None and args.e4_seed_aggregate is None:
        raise SystemExit("--exploratory-seed with --e4-evaluation requires --e4-seed-aggregate (source of preregistered_median_seed)")
    gate_mode = check_decision_change_gate_args(args)
    descriptive_gate = gate_mode == "descriptive"
    gate_reason = V182B_DECISION_CHANGE_DESCRIPTIVE_REASON if descriptive_gate else V182B_DECISION_CHANGE_HARD_REASON
    if exploratory:
        print(f"*** {V182B_NOT_CONFIRMATORY_BANNER} ***", file=sys.stderr)
    if descriptive_gate:
        print(
            "*** Decision-change gate mode DESCRIPTIVE (E3_DECISIONS r5): the t>=4 point-branch Decision-change "
            f"rate is recorded, not enforced; HARD gate enforced instead: {V182B_DEPLOYED_DECISION_EXACT_GATE} ***",
            file=sys.stderr,
        )

    reports: dict[int, dict[str, Any]] = {}
    adapters: dict[int, Path] = {}
    synthetic = False
    for seed, directory in sorted(seed_dirs.items()):
        report_path = directory / "training_report.json"
        report = load_json(report_path)
        if int(report.get("seed", -1)) != seed:
            raise SystemExit(f"{report_path} is seed {report.get('seed')}, expected {seed}")
        if _fixture(report):
            if not smoke_mode:
                raise SystemExit(f"{report_path} is a synthetic/pipeline-smoke fixture; refuse without --allow-synthetic-fixture/--pipeline-smoke")
            synthetic = True
        adapter_path = Path(report.get("adapter_checkpoint") or "")
        if not adapter_path.is_file():
            adapter_path = find_named(directory, DEFAULT_ADAPTER_NAMES, "gate adapter checkpoint")
        observed_sha = sha256_file(adapter_path)
        if report.get("adapter_checkpoint_sha256") != observed_sha:
            raise SystemExit(
                f"seed {seed}: adapter_checkpoint_sha256 {report.get('adapter_checkpoint_sha256')} "
                f"!= sha256({adapter_path}) {observed_sha}"
            )
        if seed in source_dirs:
            source_path = find_named(source_dirs[seed], DEFAULT_SOURCE_NAMES, "Phase-A source checkpoint")
            source_sha = sha256_file(source_path)
            if _alias(report, "v182_frozen_source_adapter_sha256") != source_sha:
                raise SystemExit(f"seed {seed}: frozen source sha != sha256({source_path})")
        reports[seed] = report
        adapters[seed] = adapter_path

    aggregate = aggregate_v182b([reports[seed] for seed in SEEDS], phase_a_source_policy=args.phase_a_source_policy)
    if synthetic:
        aggregate["synthetic_fixture"] = True
    if args.pipeline_smoke:
        aggregate["pipeline_smoke_only"] = True
    aggregate["exploratory"] = exploratory
    aggregate["confirmatory"] = not exploratory
    aggregate["decision_change_gate_mode"] = gate_mode
    aggregate["decision_change_gate_reason"] = gate_reason
    integrity_checks = aggregate_integrity_checks(aggregate)
    efficacy_checks = {name: bool(aggregate["checks"][name]) for name in V182B_AGGREGATE_EFFICACY_CHECKS}
    aggregate_admissible = aggregate["passed"]
    if exploratory:
        # ``passed`` stays the truthful all-checks value; only the efficacy checks are waived.
        aggregate.update(
            {
                "not_confirmatory_banner": V182B_NOT_CONFIRMATORY_BANNER,
                "integrity_checks_passed": all(integrity_checks.values()),
                "efficacy_checks_passed": all(efficacy_checks.values()),
                "efficacy_checks_failed": sorted(name for name, ok in efficacy_checks.items() if not ok),
                "efficacy_checks_waived_exploratory": list(V182B_AGGREGATE_EFFICACY_CHECKS),
                "exploratory_selection": {
                    "selected_by": V182B_EXPLORATORY_SELECTED_BY,
                    "formal_hm3d_validation_used": False,
                    "selected_seed": int(args.exploratory_seed),
                    "selected_adapter_sha256": aggregate["seed_results"][str(int(args.exploratory_seed))]["adapter_sha256"],
                    "preregistered_median_seed": None,  # filled from the E4 seed aggregate below
                    "predeclared_rule_seed": int(aggregate["predeclared_online_seed_selection"]["selected_seed"]),
                    "predeclared_rule_seed_overridden": True,
                    "exploratory_reason": str(args.exploratory_reason),
                },
            }
        )
        aggregate_admissible = all(integrity_checks.values())
    print(json.dumps({"aggregate_checks": aggregate["checks"], "passed": aggregate["passed"], "phase_a_source_policy": args.phase_a_source_policy,
                      "exploratory": exploratory, "integrity_checks_passed": all(integrity_checks.values()),
                      "efficacy_checks_failed": sorted(name for name, ok in efficacy_checks.items() if not ok)}, indent=2))
    if not aggregate_admissible:
        write_json(out_dir / "v182b_three_seed_aggregate.FAILED.json", aggregate, overwrite=args.overwrite)
        print("three-seed direction gate FAILED" + (" (integrity check; exploratory mode never waives integrity)" if exploratory else "") + "; no deployment provenance written", file=sys.stderr)
        return 3
    # Nothing is written until every input (aggregate, selected report, evidence) has been verified.
    pending_writes: list[tuple[Path, Any]] = [(out_dir / "v182b_three_seed_aggregate.json", aggregate)]
    selection = aggregate["exploratory_selection"] if exploratory else aggregate["predeclared_online_seed_selection"]
    selected_seed = int(selection["selected_seed"])
    e4_seed_aggregate = None
    if exploratory and args.e4_seed_aggregate is not None:
        e4_seed_aggregate = verify_e4_seed_aggregate(
            args.e4_seed_aggregate, e4_path=args.e4_evaluation,
            selected_adapter_sha256=aggregate["seed_results"][str(selected_seed)]["adapter_sha256"],
        )
        selection["preregistered_median_seed"] = e4_seed_aggregate["preregistered_median_seed"]
        selection["preregistered_median_seed_source"] = {"path": e4_seed_aggregate["path"], "sha256": e4_seed_aggregate["sha256"], "rule": e4_seed_aggregate["rule"]}
        selection["exploratory_seed_e4_row"] = e4_seed_aggregate["exploratory_seed_row"]
    elif exploratory:
        # probe-evidence exploratory path: the only preregistered selection available is the aggregate's own rule
        selection["preregistered_median_seed"] = int(aggregate["predeclared_online_seed_selection"]["selected_seed"])
        selection["preregistered_median_seed_source"] = {"rule": V182B_SEED_SELECTION_RULE}
    selected_report = reports[selected_seed]
    selected_adapter = adapters[selected_seed]
    selected_adapter_sha = sha256_file(selected_adapter)
    selected_source_sha = str(_alias(selected_report, "v182_frozen_source_adapter_sha256"))
    teacher_label_sha = str(aggregate["teacher_label_sha256"])

    # Self-check with the exact worker admission function (smoke mode mirrors
    # the worker's --v182b-pipeline-smoke-only).
    acceptance = validate_v182b_bare_training_report(
        selected_report, adapter_sha256=selected_adapter_sha, aggregate=aggregate, pipeline_smoke_only=smoke_mode,
        exploratory=exploratory,
    )
    if synthetic:
        acceptance["synthetic_fixture"] = True

    mechanism_path = None
    mechanism_acceptance = None
    evidence = None
    if args.e4_evaluation is not None or args.mechanism_records is not None:
        confirmation = set(map(str, selected_report.get("confirmation_scenes") or []))
        if args.e4_evaluation is not None:
            e4 = load_json(args.e4_evaluation)
            evidence, records_path = verify_e4_evidence(
                args.e4_evaluation, e4,
                selected_adapter_sha256=selected_adapter_sha, selected_source_sha256=selected_source_sha,
                teacher_label_sha256=teacher_label_sha, pipeline_smoke=args.pipeline_smoke,
                verify_cache_sha256=args.verify_e4_cache_sha256,
            )
            rows, integrity = rows_from_e4_records(records_path, allowed_scenes=confirmation)
        else:
            evidence = verify_probe_evidence(
                records_path=args.mechanism_records, preregistration_path=args.mechanism_preregistration,
                probe_report_path=args.mechanism_probe_report,
                selected_adapter_sha256=selected_adapter_sha, selected_source_sha256=selected_source_sha,
                teacher_label_sha256=teacher_label_sha, pipeline_smoke=args.pipeline_smoke,
            )
            rows, integrity = rows_from_probe_records(args.mechanism_records, allowed_scenes=confirmation)
        mechanism = build_bare_mechanism_report(
            rows, integrity, evidence=evidence,
            selected_adapter_sha256=selected_adapter_sha, selected_source_sha256=selected_source_sha,
            bootstrap_resamples=args.bootstrap_resamples, decision_change_gate_mode=gate_mode,
        )
        if synthetic:
            mechanism["synthetic_fixture"] = True
        if args.pipeline_smoke:
            mechanism["pipeline_smoke_only"] = True
        mechanism["exploratory"] = exploratory
        mechanism["confirmatory"] = not exploratory
        gate_results = mechanism["preregistered_gate_results"]
        # Names in ``preregistered_gate_results`` (builder) -> names in V182B_MECHANISM_GATES (validator).
        gate_alias = {
            "record_count_at_least_floor": "minimum_record_count",
            "scene_count_at_least_floor": "minimum_scene_count",
            "decision_prediction_change_rate_from_decision_4_within_limit": V182B_DECISION_CHANGE_GATE_NAME,
        }
        # Descriptive mode (E3_DECISIONS r5): the change-rate statistic is recorded, never enforced;
        # the deployed-Decision-exact gate (added to gate_results by the report builder) is enforced.
        descriptive_names = {"decision_prediction_change_rate_from_decision_4_within_limit"} if descriptive_gate else set()
        integrity_gate_results = {
            name: ok for name, ok in gate_results.items()
            if gate_alias.get(name, name) not in V182B_MECHANISM_EXPLORATORY_WAIVED_GATES and name not in descriptive_names
        }
        if exploratory:
            mechanism.update(
                {
                    "not_confirmatory_banner": V182B_NOT_CONFIRMATORY_BANNER,
                    "exploratory_waived_gates": list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES),
                    "exploratory_integrity_gate_results": integrity_gate_results,
                    "exploratory_efficacy_gates_failed": sorted(
                        name for name, ok in gate_results.items()
                        if not ok and gate_alias.get(name, name) in V182B_MECHANISM_EXPLORATORY_WAIVED_GATES
                    ),
                    "exploratory_selected_seed": selected_seed,
                    "preregistered_median_seed": selection.get("preregistered_median_seed"),
                    "exploratory_reason": str(args.exploratory_reason),
                }
            )
            if descriptive_gate:
                mechanism["exploratory_descriptive_statistics"] = sorted(descriptive_names)
            mechanism["mechanism_acceptance"]["deployed_rule_integrity_gates_passed"] = all(integrity_gate_results.values())
        gate_ok = (
            mechanism["mechanism_acceptance"]["deployed_rule_gates_passed"]
            or args.pipeline_smoke
            or (exploratory and all(integrity_gate_results.values()))
        )
        name = "v182b_bare_mechanism_report.json" if gate_ok else "v182b_bare_mechanism_report.FAILED.json"
        mechanism_path = out_dir / name
        print(json.dumps({"mechanism_evidence_source": evidence["source"], "mechanism_gates": mechanism["preregistered_gate_results"],
                          "exploratory": exploratory,
                          "decision_change_gate_mode": gate_mode,
                          "decision_change_gate": {k: v for k, v in mechanism["decision_change_gate"].items() if k != "policy_source"},
                          "exploratory_integrity_gate_results": integrity_gate_results if exploratory else None,
                          "deployed_rule": mechanism["predeclared_rule_replays"][V183_DEPLOYED_RULE],
                          "runtime_rule_recorded_summary": mechanism["runtime_rule_recorded_summary"],
                          "decision_prediction_change_rate_from_decision_4": mechanism["decision_prediction_change_rate_from_decision_4"],
                          "integrity": mechanism["integrity"]}, indent=2, default=str))
        if not gate_ok:
            write_json(mechanism_path, mechanism, overwrite=args.overwrite)
            failed_names = sorted(name for name, ok in (integrity_gate_results if exploratory else gate_results).items() if not ok)
            print(f"mechanism gates FAILED {failed_names}; v183 must not be deployed on this adapter (aggregate not written)"
                  + ("; exploratory mode waives only the efficacy gates, never integrity gates" if exploratory else ""), file=sys.stderr)
            return 4
        mechanism_acceptance = validate_v182b_bare_mechanism_report(
            mechanism, binding=acceptance, pipeline_smoke_only=smoke_mode, exploratory=exploratory
        )
        pending_writes.append((mechanism_path, mechanism))
    else:
        print(
            "NOTE: no mechanism evidence supplied (--e4-evaluation or --mechanism-records); v183 cannot be "
            "enabled until the bare mechanism report exists. Run with --explain-mechanism for the recipe.",
            file=sys.stderr,
        )

    for path, payload in pending_writes:
        write_json(path, payload, overwrite=args.overwrite)
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "created": time.time(),
        "reference_frame": V182B_REFERENCE_FRAME,
        "synthetic_fixture": synthetic,
        "pipeline_smoke_only": bool(args.pipeline_smoke),
        "exploratory": exploratory,
        "confirmatory": not exploratory,
        **(
            {
                "not_confirmatory_banner": V182B_NOT_CONFIRMATORY_BANNER,
                "selected_by": V182B_EXPLORATORY_SELECTED_BY,
                "preregistered_median_seed": selection.get("preregistered_median_seed"),
                "preregistered_median_seed_source": selection.get("preregistered_median_seed_source"),
                "e4_seed_aggregate": e4_seed_aggregate,
                "exploratory_reason": str(args.exploratory_reason),
                "aggregate_efficacy_checks_failed": aggregate["efficacy_checks_failed"],
                "aggregate_efficacy_checks_waived": list(V182B_AGGREGATE_EFFICACY_CHECKS),
                "mechanism_efficacy_gates_waived": list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES),
            }
            if exploratory
            else {"selected_by": "predeclared_online_seed_selection"}
        ),
        "v132_anywhere": False,
        "decision_change_gate_mode": gate_mode,
        "decision_change_gate_reason": gate_reason,
        "decision_change_gate": (
            {k: v for k, v in mechanism["decision_change_gate"].items() if k != "by_candidate_class_from_decision_4"}
            if mechanism_path is not None
            else {"mode": gate_mode, "note": "no mechanism report built"}
        ),
        "phase_a_source_policy": args.phase_a_source_policy,
        "selected_seed": selected_seed,
        "adapter_report": {"path": str(selected_report_path(seed_dirs, selected_seed)), "sha256": sha256_file(selected_report_path(seed_dirs, selected_seed))},
        "adapter_checkpoint": {"path": str(selected_adapter.resolve()), "sha256": selected_adapter_sha},
        "source_adapter_sha256": selected_source_sha,
        "teacher_label_sha256": teacher_label_sha,
        "confirmation_scenes": sorted(map(str, selected_report.get("confirmation_scenes") or [])),
        "aggregate_report": {"path": str((out_dir / "v182b_three_seed_aggregate.json").resolve()), "sha256": sha256_file(out_dir / "v182b_three_seed_aggregate.json")},
        "mechanism_report": (
            {"path": str(mechanism_path.resolve()), "sha256": sha256_file(mechanism_path), "evidence_source": evidence["source"], "evidence_report_sha256": evidence["report_sha256"]}
            if mechanism_path is not None
            else None
        ),
        "per_seed": {
            str(seed): {
                "report": str((seed_dirs[seed] / "training_report.json").resolve()),
                "report_sha256": sha256_file(seed_dirs[seed] / "training_report.json"),
                "adapter": str(adapters[seed].resolve()),
                "adapter_sha256": sha256_file(adapters[seed]),
            }
            for seed in SEEDS
        },
        "worker_runtime_acceptance_preview": acceptance,
        "v183_runtime_acceptance_preview": mechanism_acceptance,
        "launcher_environment": {
            "OBJECTNAV_V26_TASK_ADAPTER": "",
            "OBJECTNAV_V182B_BARE_ADAPTER": "1",
            "OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY": "1" if args.pipeline_smoke else "0",
            "OBJECTNAV_V182B_EXPLORATORY": "1" if exploratory else "0",
            "OBJECTNAV_V26_ADAPTER_REPORT": str(selected_report_path(seed_dirs, selected_seed)),
            "OBJECTNAV_V182_AGGREGATE_REPORT": str((out_dir / "v182b_three_seed_aggregate.json").resolve()),
            "OBJECTNAV_V183_ACTIVE_CLASS_SAFE": "1" if mechanism_path is not None else "0",
            "OBJECTNAV_V183_MECHANISM_REPORT": str(mechanism_path.resolve()) if mechanism_path is not None else "",
            "launcher_positional_adapter": str(selected_adapter.resolve()),
        },
        "forbidden_markers_checked": list(V132_FORBIDDEN_MARKERS),
    }
    write_json(out_dir / "deployment_provenance.json", provenance, overwrite=args.overwrite)
    print(json.dumps({k: v for k, v in provenance.items() if k not in {"worker_runtime_acceptance_preview", "v183_runtime_acceptance_preview", "per_seed"}}, indent=2))
    if exploratory:
        print(f"*** {V182B_NOT_CONFIRMATORY_BANNER} ***", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
