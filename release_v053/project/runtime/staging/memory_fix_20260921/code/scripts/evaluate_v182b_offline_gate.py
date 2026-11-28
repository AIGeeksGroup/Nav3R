#!/usr/bin/env python3
"""E4: one-shot offline gate evaluator for bare-frame v182 checkpoints.

Bare-frame program (2026-09-18).  The baseline is the BARE frozen MTU3D
(no v132 task adapter anywhere: no arm, no training frame, no residual).  This
script evaluates a v182 candidate-local source (phase A) and/or quality gate
(phase B) checkpoint against decision caches collected under the bare policy
(``rollout_policy == "frozen_mtu3d_baseline"``) and reports, per teacher row
and aggregated over an explicit scene list, how the deployed point branch
(v182 public gate + v183 active-class-safe arbitration) compares with the
cached bare baseline.

Forward path.  The frozen MTU3D is built exactly as the v44 trainer builds it
(``MTU3D_QUERY_ONLY=1``, ``MTU3D_OFFLINE_CHECKPOINT_INIT=1``, ``build_model``
+ ``load_original_mtu3d_checkpoint``) and wrapped in the runtime
``MTU3DPTV3Layer34QualityV182System`` with the public constructor arguments
used for training and deployment.  Rows are read with the trainer's helpers
(``read_labels`` / ``load_decision``), branch outputs come from
``forward_public_from_local_memory`` (gate_mode ``raw`` and ``public``), the
deployed branch is ``apply_v183_active_class_safe_arbitration`` and the
metrics are the trainer's ``grounding_metrics`` / ``online_action_metrics`` /
``multi_positive_listwise_loss``.  The PTv3-zero control mirrors the worker's
``apply_candidate_local_control(local, "ptv3_backbone_zero")`` (zero only
``local_backbone_features``) through the trainer's ``zero_ptv3_backbone``.

Baseline.  The baseline is the cached ``baseline_ground_logits`` /
``baseline_decision_logits`` of each decision cache, which are asserted to be
raw bare MTU3D logits (``baseline_logits_source`` raw, ``rollout_policy``
frozen_mtu3d_baseline, no collector point/task adapter SHA).  A fresh
adapter-free forward of the frozen MTU3D is additionally REQUIRED to
reproduce those cached tensors bitwise: the first row that fails aborts the
run (``--skip-fresh-baseline-check`` is allowed only outside the confirmatory
role and then fails the corresponding preregistered threshold).

Roles.  ``bare_frame_offline_gate_evaluation`` (confirmatory) requires a
verified ``--preregistration`` that pins the evaluator, labels, scene list,
cache root, row cap, reused code modules and the evaluated seed checkpoints;
it also requires the requested scenes to be a subset of the checkpoint's
declared ``confirmation_scenes`` and disjoint from its training/selection
scenes (read from the training report beside the checkpoint or from
``--training-report``), and the checkpoint to have been trained on the same
label digest.  ``exploratory_unpreregistered`` (``--exploratory-unpreregistered``)
relaxes the preregistration requirement and is never citable as
confirmation.  ``pipeline_smoke_only`` is entered only through
``--allow-v132-frame-checkpoint-for-pipeline-smoke`` and its numbers are
meaningless by construction.

Arbitration variants.  ``--extra-arbitration-variants object_only`` adds a
candidate rule tweak (point Ground accepted only when the bare baseline active
class is object; frontier decisions always baseline) as per-row fields
(``records[].variants.<name>``), a separate ``variants`` block with the same
subset aggregation, and a separate Markdown table.  Variants are built only
from the v183 module's own per-row masks, are labelled exploratory candidate
method changes, never enter the preregistered thresholds/verdict/seed
selection, and (confirmatory role) must be pinned by the preregistration's
``extra_arbitration_variants``.  Without the flag the output is unchanged.

Nothing here reads teacher labels to choose a branch; labels are used only
for scoring after every branch output is fixed.  No goal coordinates are read.
Formal HM3D validation is never touched.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np


E4_SCHEMA = "nav3r-bare-frame-v182b-offline-gate-evaluation/v2"
E4_AGGREGATE_SCHEMA = "nav3r-bare-frame-v182b-offline-gate-seed-aggregate/v2"
PREREGISTRATION_SCHEMA = "nav3r-bare-frame-v182b-offline-gate-preregistration/v2"
BARE_ROLLOUT_POLICY = "frozen_mtu3d_baseline"
BARE_REFERENCE_FRAME = "bare_mtu3d"
BARE_BASELINE_LOGITS_SOURCE = "raw_frozen_mtu3d_or_declared_collection_policy"
CACHE_SCHEMA = "nav3r-online-candidate-local-decision-cache/v26"
TEACHER_SCHEMA = "nav3r-objectnav-training-teacher/v86"
V182_SOURCE_SCHEMA = "nav3r-mtu3d-ptv3-layer34-source/v182"
V182_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-layer34-quality-gate-adapter/v182"
ROLE_SMOKE = "pipeline_smoke_only"
ROLE_EXPLORATORY = "exploratory_unpreregistered"
ROLE_CONFIRMATORY = "bare_frame_offline_gate_evaluation"
FRAME_BARE = "bare_frame"
FRAME_V132 = "v132_task_adapter_frame"
FRAME_UNKNOWN = "unknown_frame"
DECISION_BUCKETS = (("0_to_3", 0, 3), ("4_to_11", 4, 11), ("12_plus", 12, None))
BRANCHES = ("baseline", "point_raw", "point_public", "point_deployed_v183")
COMPARISONS = (
    ("point_deployed_v183", "baseline"),
    ("point_public", "baseline"),
    ("point_raw", "baseline"),
)
PRIMARY_COMPARISON = ("point_deployed_v183", "baseline")
DELTA_METRICS = ("class_ground_correct", "action_correct", "nll", "mrr")
# Code reused by the evaluator (relative to --project-root); the preregistration
# pins their SHA256 and the evaluator verifies them before evaluating.
CODE_FILES = (
    "scripts/evaluate_v182b_offline_gate.py",
    "scripts/preregister_v182b_offline_gate.py",
    "scripts/train_online_candidate_local_ptv3_mtu3d_v26.py",
    "scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py",
    "scripts/train_ptv3_candidate_token_ranker_v43.py",
    "nav3r/integration/mtu3d_ptv3_pretrained_ranker_fusion_v44.py",
    "nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py",
    "nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py",
    "nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py",
    "nav3r/integration/mtu3d_ptv3_ground_score_residual_v161.py",
    "nav3r/integration/mtu3d_ptv3_candidate_memory_v77.py",
    "nav3r/integration/mtu3d_ptv3_candidate_memory.py",
    "nav3r/integration/mtu3d_ptv3_bridge.py",
)
DEFAULT_THRESHOLDS = {
    "net_rescue_minus_harm_scene_bootstrap_ci95_low_gt_0": {
        "subset": "eligible",
        "comparison": "point_deployed_v183_minus_baseline",
        "statistic": "net_rescue_count",
        "rule": "ci95_low > 0",
    },
    "class_ground_top1_delta_pp_at_least_1": {
        "subset": "eligible",
        "comparison": "point_deployed_v183_minus_baseline",
        "statistic": "class_ground_correct_delta_pp",
        "rule": ">= 1.0",
        "minimum_pp": 1.0,
    },
    "semantic_top1_delta_pp_at_least_minus_1": {
        "rule": ">= -1.0",
        "not_applicable": True,
        "reason": "offline ObjectNav gate evaluation carries no semantic Top1 metric",
    },
    "decision_logits_unchanged_100pct": {
        "subset": "all",
        "statistic": "deployed_decision_logits_exact_baseline_rate",
        "rule": "== 1.0",
        "note": (
            "checks the v183 rule application (deployed decision logits are the exact bare baseline); "
            "the informative model statistic is subsets.<name>.branches.point_public.decision_argmax_agreement_rate"
        ),
    },
    "ptv3_zero_bitwise_baseline_every_row": {
        "subset": "all",
        "statistic": "ptv3_zero_exact_baseline_rate",
        "rule": "== 1.0",
    },
    "step0_zero_gate_public_exact_baseline_every_row": {
        "subset": "all",
        "statistic": "zero_gate_public_exact_baseline_rate",
        "rule": "== 1.0",
    },
    "fresh_bare_baseline_reproduces_cache_every_row": {
        "subset": "all",
        "statistic": "fresh_baseline_exact_cached_rate",
        "rule": "== 1.0",
        "note": "an adapter-free frozen MTU3D forward must reproduce every cached baseline bitwise; the evaluator aborts on the first mismatch",
    },
    "seed_selection": {
        "rule": "deploy the MEDIAN seed by net rescue (rescue - harm) count on the eligible subset",
        "aggregator": "evaluate_v182b_offline_gate.py --aggregate-seed-outputs",
    },
}
RATE_THRESHOLD_STATISTICS = {
    "deployed_decision_logits_exact_baseline_rate",
    "ptv3_zero_exact_baseline_rate",
    "zero_gate_public_exact_baseline_rate",
    "fresh_baseline_exact_cached_rate",
}
# Candidate arbitration-rule tweaks reported ALONGSIDE the deployed v183 readout
# when requested with --extra-arbitration-variants (default none).  A variant
# never enters the preregistered thresholds, the verdict or the seed selection.
# Every variant is built ONLY from the per-row masks the v183 module itself
# computed (nav3r_v183_* outputs of apply_v183_active_class_safe_arbitration,
# which come from online_mtu3d_candidate_class_mask / _masked_top2_margin of
# mtu3d_ptv3_joint_action_fusion_v166); nothing is re-derived here.
ARBITRATION_VARIANTS = {
    "object_only": {
        "rule": (
            "the deployed v183 rule with its late-frontier margin clause removed: the first 4 decisions are baseline, "
            "a v182 Decision-class prediction change rejects the point branch, and the point (v182 public) Ground is "
            "accepted ONLY when the bare baseline active class is object (nav3r_v183_online_choose_object); frontier "
            "decisions always keep the baseline Ground; decision logits are the exact bare baseline tensor"
        ),
        "accept_point_branch": "~nav3r_v183_early_forced_frontier & ~nav3r_v183_point_decision_prediction_changed & nav3r_v183_online_choose_object",
        "differs_from_deployed_on": (
            "late frontier-active decisions whose baseline active top-2 margin >= V183_FRONTIER_MARGIN_THRESHOLD "
            "(deployed accepts the point Ground, the variant keeps the baseline Ground)"
        ),
        "mask_source": "nav3r.integration.mtu3d_ptv3_active_class_safe_v183.apply_v183_active_class_safe_arbitration",
    },
}
VARIANT_STATUS = "exploratory_candidate_method_change"
VARIANT_CHECKS = (
    "decision_logits_exact_baseline",
    "ground_exact_baseline_when_rejected",
    "ground_exact_public_when_accepted",
    "accept_implies_deployed_accept",
    "ground_exact_baseline_when_frontier_active",
)


# --------------------------------------------------------------------------- #
# Small utilities that must work without the project on sys.path (dry-run).
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def combined_label_sha256(paths: Sequence[Path]) -> tuple[list[str], str]:
    """Same digest-of-digests convention as the v44 trainer."""

    files = [sha256_file(path) for path in paths]
    digest = hashlib.sha256()
    for value in files:
        digest.update(value.encode("ascii"))
    return files, digest.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_sha256_map(project_root: Path) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in CODE_FILES:
        path = Path(project_root) / name
        out[name] = sha256_file(path) if path.is_file() else None
    return out


def load_scene_list(spec: str, key: str) -> tuple[list[str], dict[str, Any]]:
    """Read the scene list from a JSON list, a JSON dict key, or inline ids."""

    path = Path(spec)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            scenes = [str(value) for value in payload]
            source = {"path": str(path.resolve()), "sha256": sha256_file(path), "key": None}
        elif isinstance(payload, dict):
            if key not in payload or not isinstance(payload[key], list):
                raise ValueError(f"scene list key {key!r} is absent or not a list in {path}")
            scenes = [str(value) for value in payload[key]]
            source = {"path": str(path.resolve()), "sha256": sha256_file(path), "key": key}
        else:
            raise ValueError(f"unsupported scene list JSON in {path}")
    else:
        scenes = [value.strip() for value in spec.split(",") if value.strip()]
        source = {"path": None, "sha256": None, "key": None, "inline": True}
    if not scenes:
        raise ValueError("scene list is empty")
    if len(set(scenes)) != len(scenes):
        raise ValueError("scene list contains duplicates")
    source["scene_count"] = len(scenes)
    source["scene_list_sha256"] = canonical_sha256(sorted(scenes))
    return sorted(scenes), source


def decision_bucket(index: int) -> str:
    for name, low, high in DECISION_BUCKETS:
        if index >= low and (high is None or index <= high):
            return name
    raise ValueError(f"decision index {index} has no bucket")


def read_training_report(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: training report is not a JSON object")
    return dict(payload)


def training_report_scene_split(report: Mapping[str, Any]) -> dict[str, list[str] | None]:
    out: dict[str, list[str] | None] = {}
    for key in ("training_scenes", "selection_scenes", "confirmation_scenes"):
        value = report.get(key)
        out[key] = sorted({str(item) for item in value}) if isinstance(value, list) else None
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--project-root", type=Path, default=None,
        help="staging code root (S); put on sys.path for nav3r/ and scripts/ (required unless --aggregate-seed-outputs)",
    )
    parser.add_argument(
        "--mtu3d-root", type=Path, default=None,
        help="MTU3D third-party root (default: <project-root>/third_party/MTU3D)",
    )
    parser.add_argument(
        "--stage2-checkpoint", type=Path, default=None,
        help="original frozen MTU3D stage-2 checkpoint (required unless --dry-run)",
    )
    parser.add_argument(
        "--stage2-checkpoint-profile", choices=("ovon", "sg3d", "pretrain_all"), default="ovon",
        help="checkpoint profile passed to load_original_mtu3d_checkpoint (as the trainer)",
    )
    parser.add_argument(
        "--sonata-checkpoint", type=Path, default=None,
        help="frozen Sonata/PTv3 checkpoint; used only to verify SHA provenance of caches and adapters",
    )
    parser.add_argument(
        "--source-checkpoint", type=Path, default=None,
        help="phase-A best_source_v182.pt (schema nav3r-mtu3d-ptv3-layer34-source/v182)",
    )
    parser.add_argument(
        "--gate-checkpoint", type=Path, default=None,
        help="phase-B best_adapter_v182.pt; implies its embedded frozen source when --source-checkpoint is absent",
    )
    parser.add_argument(
        "--training-report", type=Path, action="append", default=None,
        help=(
            "training_report.json of an evaluated checkpoint (repeatable; matched to the checkpoint by its "
            "adapter_checkpoint_sha256). Default: training_report.json beside each checkpoint. Provides the "
            "training/selection/confirmation scene split for the disjointness check"
        ),
    )
    parser.add_argument(
        "--label", type=Path, action="append", default=None,
        help="teacher_labels_complete*.jsonl (repeatable; required unless --aggregate-seed-outputs)",
    )
    parser.add_argument(
        "--cache-root", type=Path, default=None,
        help="directory that must contain every training_cache_path referenced by the labels (required unless --aggregate-seed-outputs)",
    )
    parser.add_argument(
        "--scenes", type=str, default=None,
        help="JSON list file, or a JSON dict (e.g. training_report.json) read at --scenes-key, or inline comma-separated ids",
    )
    parser.add_argument(
        "--scenes-key", type=str, default="confirmation_scenes",
        help="key read from a JSON dict passed to --scenes (default confirmation_scenes)",
    )
    parser.add_argument(
        "--minimum-decision-index", type=int, default=4,
        help="rows with decision_index >= this form the 'eligible' subset used by the preregistered thresholds (default 4)",
    )
    parser.add_argument(
        "--maximum-decisions-per-scene", type=int, default=0,
        help="0 = evaluate every row of the requested scenes; >0 = cap with the trainer's cap_rows_per_scene_episode_balanced (pinned by the preregistration)",
    )
    parser.add_argument("--output", type=Path, required=True, help="new JSON output path (must not exist)")
    parser.add_argument(
        "--markdown", type=Path, default=None,
        help="Markdown summary path (default: --output with .md suffix; must not exist)",
    )
    parser.add_argument(
        "--records-output", type=Path, default=None,
        help="JSONL with one record per evaluated row (default: --output with .records.jsonl; must not exist)",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--preregistration", type=Path, default=None,
        help=(
            "preregistration JSON written by preregister_v182b_offline_gate.py (schema "
            f"{PREREGISTRATION_SCHEMA}); required for the confirmatory role. Evaluator/label/scene-list/code SHAs, "
            "cache root, row cap, bootstrap parameters and seed-checkpoint membership are verified; its thresholds are applied. "
            "With --aggregate-seed-outputs: the aggregated outputs must be exactly the preregistered seed set"
        ),
    )
    parser.add_argument(
        "--exploratory-unpreregistered", action="store_true",
        help=(
            "run without a preregistration (or with relaxed checks); the output role is exploratory_unpreregistered "
            "and is never citable as confirmation. Without this flag a bare-frame evaluation requires --preregistration"
        ),
    )
    parser.add_argument(
        "--allow-scene-overlap-for-exploration", action="store_true",
        help=(
            "requires --exploratory-unpreregistered: record instead of refuse when the requested scenes are not a subset "
            "of the checkpoint's confirmation_scenes, overlap its training/selection scenes, or the label digest differs"
        ),
    )
    parser.add_argument(
        "--allow-v132-frame-checkpoint-for-pipeline-smoke", action="store_true",
        help="accept adapters trained in the historical v132 frame (shared_task_adapter_sha256 set). Numbers are then meaningless; output is marked pipeline_smoke_only",
    )
    parser.add_argument(
        "--skip-fresh-baseline-check", action="store_true",
        help=(
            "skip the extra adapter-free frozen MTU3D forward that must reproduce the cached baseline bitwise "
            "(forbidden in the confirmatory role; the fresh-baseline threshold then fails)"
        ),
    )
    parser.add_argument(
        "--skip-zero-gate-check", action="store_true",
        help=(
            "skip the step-0 check that the public branch with a zeroed score head reproduces the baseline bitwise "
            "(forbidden in the confirmatory role; the step-0 threshold then fails)"
        ),
    )
    parser.add_argument(
        "--verify-cache-sha256", action="store_true",
        help="also verify each cache file against training_cache_sha256 in the label row",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate labels, caches, scenes, checkpoints, scene split and preregistration on CPU, print counts, write nothing",
    )
    parser.add_argument(
        "--aggregate-seed-outputs", type=Path, nargs="+", default=None,
        help="instead of evaluating, aggregate several E4 output JSONs and select the MEDIAN seed by net rescue",
    )
    parser.add_argument(
        "--allow-smoke-outputs", action="store_true",
        help="--aggregate-seed-outputs only: accept pipeline_smoke_only outputs (the aggregate is then marked pipeline_smoke_only)",
    )
    parser.add_argument(
        "--extra-arbitration-variants", type=str, default=None,
        help=(
            "comma-separated candidate arbitration-rule variants reported ALONGSIDE the preregistered deployed v183 "
            f"readout (supported: {', '.join(sorted(ARBITRATION_VARIANTS))}; default none). Each variant adds per-row "
            "fields (records[].variants.<name>), a separate 'variants' block of the output JSON with the same subset "
            "aggregation (Ground/Action accuracy, rescue/harm/net, scene-cluster bootstrap deltas vs baseline and vs "
            "deployed, acceptance rate, NLL/MRR) and a separate Markdown table; labelled exploratory candidate method "
            "change. The deployed readout, thresholds and verdict are unaffected. In the confirmatory role every "
            "variant must be pinned by the preregistration's extra_arbitration_variants (preregister_v182b_offline_gate.py). "
            "Evaluation only (the aggregate summarizes whatever variants the seed outputs carry)"
        ),
    )
    args = parser.parse_args(argv)
    requested_variants = [item.strip() for item in (args.extra_arbitration_variants or "").split(",") if item.strip()]
    unknown_variants = sorted({item for item in requested_variants if item not in ARBITRATION_VARIANTS})
    if unknown_variants:
        parser.error(f"unsupported --extra-arbitration-variants {unknown_variants}; supported: {sorted(ARBITRATION_VARIANTS)}")
    args.extra_arbitration_variants = list(dict.fromkeys(requested_variants))
    if args.extra_arbitration_variants and args.aggregate_seed_outputs is not None:
        parser.error("--extra-arbitration-variants applies to evaluation only, not to --aggregate-seed-outputs")
    if args.aggregate_seed_outputs is None:
        for name in ("project_root", "label", "cache_root", "scenes"):
            if getattr(args, name) is None:
                parser.error(f"--{name.replace('_', '-')} is required unless --aggregate-seed-outputs")
    if args.mtu3d_root is None and args.project_root is not None:
        args.mtu3d_root = args.project_root / "third_party" / "MTU3D"
    if args.markdown is None:
        args.markdown = args.output.with_suffix(".md")
    if args.records_output is None:
        args.records_output = args.output.with_suffix(".records.jsonl")
    if args.aggregate_seed_outputs is None:
        if args.source_checkpoint is None and args.gate_checkpoint is None:
            parser.error("at least one of --source-checkpoint / --gate-checkpoint is required")
        if not args.dry_run:
            for name in ("stage2_checkpoint", "sonata_checkpoint"):
                if getattr(args, name) is None:
                    parser.error(f"--{name.replace('_', '-')} is required unless --dry-run")
        if args.allow_smoke_outputs:
            parser.error("--allow-smoke-outputs applies to --aggregate-seed-outputs only")
    if args.allow_scene_overlap_for_exploration and not args.exploratory_unpreregistered:
        parser.error("--allow-scene-overlap-for-exploration requires --exploratory-unpreregistered")
    if args.minimum_decision_index < 0:
        parser.error("--minimum-decision-index must be non-negative")
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    if args.maximum_decisions_per_scene < 0:
        parser.error("--maximum-decisions-per-scene must be non-negative")
    return args


def refuse_existing(paths: Sequence[Path]) -> None:
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output(s): {existing}")


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def import_helpers(args: argparse.Namespace):
    sys.path[:0] = [str(args.project_root.resolve()), str(args.mtu3d_root.resolve())]
    from scripts import train_online_candidate_local_ptv3_mtu3d_v26 as v26  # noqa: E402

    return v26


def bare_row_checks(rows: list[dict[str, Any]], cache_root: Path) -> dict[str, Any]:
    root = cache_root.resolve()
    checks = {
        "teacher_schema_is_official_v86": all(row.get("schema") == TEACHER_SCHEMA for row in rows),
        "official_hm3d_train_only": all(
            row.get("split") == "train" and row.get("training_collection_role") == "official_train"
            for row in rows
        ),
        "rollout_policy_is_bare_frozen_mtu3d": all(
            row.get("rollout_policy") == BARE_ROLLOUT_POLICY for row in rows
        ),
        "collector_point_adapter_absent": all(
            row.get("collector_point_adapter_sha256") in (None, "") for row in rows
        ),
        "collector_shared_task_adapter_absent": all(
            row.get("collector_shared_task_adapter_sha256") in (None, "") for row in rows
        ),
        "teacher_computed_after_action_and_never_controls_rollout": all(
            row.get("computed_after_policy_decision") is True
            and row.get("used_to_control_rollout") is False
            and row.get("teacher_coordinates_used_for_control") is False
            for row in rows
        ),
        "goal_coordinates_absent": all(
            row.get("goal_coordinates_in_training_cache") is False
            and row.get("teacher_coordinates_in_label_artifact") is False
            for row in rows
        ),
        "every_cache_under_cache_root": all(
            root in Path(str(row["training_cache_path"])).resolve().parents for row in rows
        ),
    }
    return {"checks": checks, "passed": all(checks.values())}


def payload_provenance_checks(payload: Mapping[str, Any], *, stage2_sha: str | None, sonata_sha: str | None) -> dict[str, Any]:
    frozen = payload.get("frozen_checkpoint_sha256") or {}
    checks = {
        "cache_schema_v26": payload.get("schema") == CACHE_SCHEMA,
        "rollout_policy_is_bare_frozen_mtu3d": payload.get("rollout_policy") == BARE_ROLLOUT_POLICY,
        "baseline_logits_source_is_raw": payload.get("baseline_logits_source") == BARE_BASELINE_LOGITS_SOURCE,
        "collector_point_adapter_absent": payload.get("collector_point_adapter_sha256") in (None, ""),
        "collector_shared_task_adapter_absent": payload.get("collector_shared_task_adapter_sha256") in (None, ""),
        "captured_before_policy_decision": payload.get("captured_before_policy_decision") is True,
        "goal_coordinates_absent": payload.get("goal_coordinates_in_artifact") is False,
        "reconstruction_quality_present": isinstance(payload.get("reconstruction_quality"), Mapping),
        "frozen_mtu3d_stage2_sha_matches": stage2_sha is None or frozen.get("mtu3d_stage2") == stage2_sha,
        "frozen_sonata_sha_matches": sonata_sha is None or frozen.get("sonata_ptv3") == sonata_sha,
    }
    return {"checks": checks, "passed": all(checks.values())}


def read_rows(args: argparse.Namespace, v26, scenes: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels = [path.resolve() for path in args.label]
    all_rows = v26.read_labels(labels, allowed_rollout_policies={BARE_ROLLOUT_POLICY})
    label_acceptance = bare_row_checks(all_rows, args.cache_root)
    if not label_acceptance["passed"]:
        raise RuntimeError(f"bare-frame label acceptance failed: {label_acceptance['checks']}")
    observed_scenes = sorted({str(row["scene_id"]) for row in all_rows})
    missing = sorted(set(scenes) - set(observed_scenes))
    if missing:
        raise RuntimeError(f"requested scenes have no label rows: {missing}")
    requested = set(scenes)
    rows = [row for row in all_rows if str(row["scene_id"]) in requested]
    cap_report = None
    if args.maximum_decisions_per_scene > 0:
        from scripts.train_ptv3_candidate_token_ranker_v43 import cap_rows_per_scene_episode_balanced

        before = len(rows)
        rows = cap_rows_per_scene_episode_balanced(rows, args.maximum_decisions_per_scene)
        cap_report = {
            "rule": "cap_rows_per_scene_episode_balanced",
            "maximum_decisions_per_scene": args.maximum_decisions_per_scene,
            "rows_before": before,
            "rows_after": len(rows),
        }
    rows.sort(key=lambda row: (str(row["scene_id"]), str(row["episode_identity_sha256"]), int(row["decision_index"])))
    if args.verify_cache_sha256:
        for row in rows:
            expected = row.get("training_cache_sha256")
            if expected and sha256_file(Path(row["training_cache_path"])) != expected:
                raise RuntimeError(f"cache SHA drifted for {row['training_cache_path']}")
    label_files, label_digest = combined_label_sha256(labels)
    summary = {
        "label_paths": [str(path) for path in labels],
        "teacher_label_file_sha256": label_files,
        "teacher_label_sha256": label_digest,
        "label_acceptance": label_acceptance,
        "all_label_rows": len(all_rows),
        "all_label_scenes": len(observed_scenes),
        "requested_scene_count": len(scenes),
        "rows_in_requested_scenes": len(rows),
        "cap": cap_report,
        "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene),
        "cache_sha256_verified": bool(args.verify_cache_sha256),
    }
    return rows, summary


def row_counts(rows: list[dict[str, Any]], minimum_decision_index: int) -> dict[str, Any]:
    by_class = {"object": 0, "frontier": 0}
    by_bucket = {name: 0 for name, _, _ in DECISION_BUCKETS}
    eligible = 0
    for row in rows:
        by_class["object" if int(row["decision_label"]) == 1 else "frontier"] += 1
        by_bucket[decision_bucket(int(row["decision_index"]))] += 1
        eligible += int(int(row["decision_index"]) >= minimum_decision_index)
    return {
        "rows": len(rows),
        "scenes": len({str(row["scene_id"]) for row in rows}),
        "episodes": len({str(row["episode_identity_sha256"]) for row in rows}),
        "eligible_rows": eligible,
        "by_teacher_class": by_class,
        "by_decision_bucket": by_bucket,
    }


def frame_of(payload: Mapping[str, Any], *, embedded: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Positive bare-frame identification.

    Historical v182 adapters carry the frozen v132 task-adapter SHA
    (``shared_task_adapter_sha256``).  Bare-frame (v182b) adapters carry None
    there AND declare ``reference_frame == "bare_mtu3d"`` on the payload, on
    its on-policy label acceptance and on the embedded frozen source, with the
    bare rollout policy on the label acceptance and the collector.  Anything
    else is an unknown frame and is refused.
    """

    acceptance = payload.get("v182_onpolicy_label_acceptance") or {}
    evidence = {
        "shared_task_adapter_sha256": payload.get("shared_task_adapter_sha256"),
        "reference_frame": payload.get("reference_frame"),
        "label_acceptance_reference_frame": acceptance.get("reference_frame"),
        "label_acceptance_rollout_policy": acceptance.get("rollout_policy"),
        "collector_rollout_policy": payload.get("collector_rollout_policy"),
        "embedded_source_reference_frame": None if embedded is None else embedded.get("reference_frame"),
    }
    if evidence["shared_task_adapter_sha256"]:
        frame = FRAME_V132
    else:
        bare = (
            evidence["reference_frame"] == BARE_REFERENCE_FRAME
            and evidence["label_acceptance_reference_frame"] == BARE_REFERENCE_FRAME
            and evidence["label_acceptance_rollout_policy"] == BARE_ROLLOUT_POLICY
            and evidence["collector_rollout_policy"] == BARE_ROLLOUT_POLICY
            and (embedded is None or evidence["embedded_source_reference_frame"] == BARE_REFERENCE_FRAME)
        )
        frame = FRAME_BARE if bare else FRAME_UNKNOWN
    evidence["frame"] = frame
    return evidence


def locate_training_report(checkpoint_path: Path, checkpoint_sha: str, explicit: Sequence[Path] | None) -> dict[str, Any]:
    """Find the training report whose adapter_checkpoint_sha256 names this checkpoint."""

    candidates: list[Path] = [Path(p).resolve() for p in (explicit or [])]
    beside = checkpoint_path.parent / "training_report.json"
    if beside.is_file():
        candidates.append(beside.resolve())
    seen: set[str] = set()
    for candidate in candidates:
        if str(candidate) in seen:
            continue
        seen.add(str(candidate))
        try:
            report = read_training_report(candidate)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"{candidate}: unreadable training report: {error}") from error
        if report.get("adapter_checkpoint_sha256") == checkpoint_sha:
            return {
                "path": str(candidate),
                "sha256": sha256_file(candidate),
                "fusion_mode": report.get("fusion_mode"),
                "reference_frame": report.get("reference_frame"),
                "seed": report.get("seed"),
                "teacher_label_sha256": report.get("teacher_label_sha256"),
                "scene_split": training_report_scene_split(report),
                "matched_by": "adapter_checkpoint_sha256",
            }
    return {"path": None, "sha256": None, "scene_split": None, "matched_by": None, "candidates_checked": sorted(seen)}


def load_checkpoint_payloads(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    stage2_sha = sha256_file(args.stage2_checkpoint) if args.stage2_checkpoint else None
    sonata_sha = sha256_file(args.sonata_checkpoint) if args.sonata_checkpoint else None
    report: dict[str, Any] = {
        "source_checkpoint": None,
        "gate_checkpoint": None,
        "stage2_checkpoint_sha256": stage2_sha,
        "sonata_checkpoint_sha256": sonata_sha,
        "frame": None,
    }
    source_state = None
    gate_state = None
    frames = []

    def common_checks(payload: Mapping[str, Any], path: Path) -> dict[str, Any]:
        checks = {
            "mtu3d_stage2_sha_matches": stage2_sha is None or payload.get("mtu3d_stage2_checkpoint_sha256") == stage2_sha,
            "sonata_sha_matches": sonata_sha is None or payload.get("sonata_checkpoint_sha256") == sonata_sha,
        }
        if not all(checks.values()):
            raise RuntimeError(f"{path}: frozen checkpoint identity drift: {checks}")
        return checks

    def confirmation_of(payload: Mapping[str, Any]) -> list[str] | None:
        value = payload.get("confirmation_scenes")
        return sorted({str(item) for item in value}) if isinstance(value, list) else None

    if args.source_checkpoint is not None:
        path = args.source_checkpoint.resolve()
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema") != V182_SOURCE_SCHEMA:
            raise RuntimeError(f"{path}: not a v182 phase-A source checkpoint")
        source_state = {name: torch.as_tensor(value).detach().cpu().clone() for name, value in payload["state_dict"].items()}
        frame = frame_of(payload)
        frames.append(frame["frame"])
        sha = sha256_file(path)
        report["source_checkpoint"] = {
            "path": str(path),
            "sha256": sha,
            "schema": payload.get("schema"),
            "best_step": payload.get("best_step"),
            "seed": payload.get("seed"),
            "parameter_count": int(sum(v.numel() for v in source_state.values())),
            "tensor_count": len(source_state),
            "teacher_label_sha256": payload.get("teacher_label_sha256"),
            "split_protocol": payload.get("split_protocol"),
            "confirmation_scenes": confirmation_of(payload),
            "frame_evidence": frame,
            "frame": frame["frame"],
            "training_report": locate_training_report(path, sha, args.training_report),
            "checks": common_checks(payload, path),
        }
    if args.gate_checkpoint is not None:
        path = args.gate_checkpoint.resolve()
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema") != V182_ADAPTER_SCHEMA:
            raise RuntimeError(f"{path}: not a v182 phase-B gate checkpoint")
        gate_state = {name: torch.as_tensor(value).detach().cpu().clone() for name, value in payload["state_dict"].items()}
        embedded = payload.get("frozen_v182_layer34_source") or {}
        if not (embedded.get("schema") == V182_SOURCE_SCHEMA and isinstance(embedded.get("state_dict"), Mapping)):
            raise RuntimeError(f"{path}: embedded frozen phase-A source is incomplete")
        embedded_state = {name: torch.as_tensor(value).detach().cpu().clone() for name, value in embedded["state_dict"].items()}
        frame = frame_of(payload, embedded=embedded)
        frames.append(frame["frame"])
        embedded_matches_source = None
        if source_state is not None:
            embedded_matches_source = set(embedded_state) == set(source_state) and all(
                torch.equal(embedded_state[name], source_state[name]) for name in source_state
            )
            if not embedded_matches_source:
                raise RuntimeError("gate checkpoint embeds a different frozen source than --source-checkpoint")
            if report["source_checkpoint"]["sha256"] != payload.get("v182_frozen_source_adapter_sha256"):
                raise RuntimeError("gate checkpoint's v182_frozen_source_adapter_sha256 differs from --source-checkpoint")
        else:
            source_state = embedded_state
        sha = sha256_file(path)
        report["gate_checkpoint"] = {
            "path": str(path),
            "sha256": sha,
            "schema": payload.get("schema"),
            "best_step": payload.get("best_step"),
            "seed": payload.get("seed"),
            "parameter_count": int(sum(v.numel() for v in gate_state.values())),
            "tensor_count": len(gate_state),
            "teacher_label_sha256": payload.get("teacher_label_sha256"),
            "split_protocol": payload.get("split_protocol"),
            "confirmation_scenes": confirmation_of(payload),
            "v182_frozen_source_adapter_sha256": payload.get("v182_frozen_source_adapter_sha256"),
            "embedded_source_tensor_count": len(embedded_state),
            "embedded_source_matches_source_checkpoint": embedded_matches_source,
            "frame_evidence": frame,
            "frame": frame["frame"],
            "training_report": locate_training_report(path, sha, args.training_report),
            "checks": common_checks(payload, path),
        }
    frame_set = sorted(set(frames))
    report["frame"] = frame_set[0] if len(frame_set) == 1 else frame_set
    if FRAME_UNKNOWN in frames:
        raise RuntimeError(
            "checkpoint frame could not be identified positively as bare (requires reference_frame == "
            f"{BARE_REFERENCE_FRAME!r} on the payload, its v182_onpolicy_label_acceptance and its embedded source, "
            f"and rollout policy {BARE_ROLLOUT_POLICY!r} on the label acceptance and collector); refusing"
        )
    if FRAME_V132 in frames and not args.allow_v132_frame_checkpoint_for_pipeline_smoke:
        raise RuntimeError(
            "checkpoint was trained in the historical v132 task-adapter frame; the bare-frame "
            "program forbids it. Pass --allow-v132-frame-checkpoint-for-pipeline-smoke only for a "
            "pipeline smoke whose numbers are declared meaningless."
        )
    if len(frame_set) != 1:
        raise RuntimeError(f"source and gate checkpoints come from different frames: {frame_set}")
    report["pipeline_smoke_only"] = FRAME_V132 in frames
    report["gate_loaded"] = gate_state is not None
    report["source_loaded"] = source_state is not None
    return {"report": report, "source_state": source_state, "gate_state": gate_state}


def determine_role(args: argparse.Namespace, checkpoints_report: Mapping[str, Any]) -> str:
    if checkpoints_report["pipeline_smoke_only"]:
        return ROLE_SMOKE
    if args.exploratory_unpreregistered:
        return ROLE_EXPLORATORY
    return ROLE_CONFIRMATORY


def check_scene_split(scenes: Sequence[str], checkpoints_report: Mapping[str, Any], label_sha256: str, *, role: str, allow_overlap: bool) -> dict[str, Any]:
    """Requested scenes must be confirmation scenes of every evaluated checkpoint.

    Violations abort the run in the confirmatory role and, unless
    ``--allow-scene-overlap-for-exploration`` is given, in the exploratory role.
    In the pipeline smoke role they are recorded only (the numbers are
    meaningless by construction there).
    """

    requested = set(str(item) for item in scenes)
    per_checkpoint: dict[str, Any] = {}
    violations: list[str] = []
    confirmation_sets: list[tuple[str, tuple[str, ...]]] = []
    for kind in ("source_checkpoint", "gate_checkpoint"):
        entry = checkpoints_report.get(kind)
        if not entry:
            continue
        declared = entry.get("confirmation_scenes")
        report_info = entry.get("training_report") or {}
        split = report_info.get("scene_split") or {}
        training = set(split.get("training_scenes") or [])
        selection = set(split.get("selection_scenes") or [])
        report_confirmation = split.get("confirmation_scenes")
        item = {
            "checkpoint_sha256": entry.get("sha256"),
            "payload_declares_confirmation_scenes": declared is not None,
            "payload_confirmation_scene_count": None if declared is None else len(declared),
            "requested_subset_of_payload_confirmation": None if declared is None else requested <= set(declared),
            "requested_equals_payload_confirmation": None if declared is None else requested == set(declared),
            "requested_not_in_payload_confirmation": None if declared is None else sorted(requested - set(declared)),
            "training_report_path": report_info.get("path"),
            "training_report_sha256": report_info.get("sha256"),
            "training_report_found": report_info.get("path") is not None,
            "training_scene_count": None if split.get("training_scenes") is None else len(training),
            "selection_scene_count": None if split.get("selection_scenes") is None else len(selection),
            "requested_overlap_training": sorted(requested & training),
            "requested_overlap_selection": sorted(requested & selection),
            "report_confirmation_matches_payload": (
                None if (declared is None or report_confirmation is None) else set(report_confirmation) == set(declared)
            ),
            "checkpoint_teacher_label_sha256": entry.get("teacher_label_sha256"),
            "teacher_label_sha256_matches_evaluated_labels": entry.get("teacher_label_sha256") == label_sha256,
        }
        prefix = kind.replace("_checkpoint", "")
        if declared is None:
            violations.append(f"{prefix}: checkpoint payload declares no confirmation_scenes list (not a v182b bare-frame partition)")
        elif not item["requested_subset_of_payload_confirmation"]:
            violations.append(f"{prefix}: requested scenes are not a subset of the checkpoint's confirmation_scenes: {item['requested_not_in_payload_confirmation']}")
        else:
            confirmation_sets.append((prefix, tuple(sorted(declared))))
        if not item["training_report_found"]:
            violations.append(f"{prefix}: no training_report.json with adapter_checkpoint_sha256 == checkpoint SHA was found (pass --training-report)")
        else:
            if split.get("training_scenes") is None or split.get("selection_scenes") is None:
                violations.append(f"{prefix}: training report lacks training_scenes/selection_scenes lists")
            if item["requested_overlap_training"]:
                violations.append(f"{prefix}: requested scenes overlap the checkpoint's training scenes: {item['requested_overlap_training']}")
            if item["requested_overlap_selection"]:
                violations.append(f"{prefix}: requested scenes overlap the checkpoint's selection scenes: {item['requested_overlap_selection']}")
            if item["report_confirmation_matches_payload"] is False:
                violations.append(f"{prefix}: training report confirmation_scenes differ from the checkpoint payload's")
        if not item["teacher_label_sha256_matches_evaluated_labels"]:
            violations.append(f"{prefix}: checkpoint teacher_label_sha256 {entry.get('teacher_label_sha256')} != evaluated label digest {label_sha256}")
        per_checkpoint[kind] = item
    if len({value for _, value in confirmation_sets}) > 1:
        violations.append("source and gate checkpoints declare different confirmation_scenes")
    enforced = role == ROLE_CONFIRMATORY or (role == ROLE_EXPLORATORY and not allow_overlap)
    result = {
        "requested_scene_count": len(requested),
        "per_checkpoint": per_checkpoint,
        "violations": violations,
        "passed": not violations,
        "enforced": enforced,
        "rule": (
            "requested scenes must be a subset of every evaluated checkpoint's declared confirmation_scenes, "
            "disjoint from its training and selection scenes (training report matched by adapter_checkpoint_sha256), "
            "with the checkpoint trained on the evaluated label digest"
        ),
    }
    if violations and enforced:
        raise RuntimeError("scene split check failed (requested scenes are not clean confirmation scenes): " + "; ".join(violations))
    return result


def verify_preregistration(args: argparse.Namespace, *, label_sha256: str, scene_source: Mapping[str, Any], checkpoints_report: Mapping[str, Any], role: str) -> dict[str, Any] | None:
    if args.preregistration is None:
        if role == ROLE_CONFIRMATORY:
            raise RuntimeError(
                "a bare-frame confirmation evaluation requires --preregistration (write it with "
                "preregister_v182b_offline_gate.py BEFORE any confirmation-scene evaluation); pass "
                "--exploratory-unpreregistered for a non-citable exploratory run"
            )
        return None
    path = args.preregistration.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != PREREGISTRATION_SCHEMA:
        raise RuntimeError(f"preregistration schema mismatch: {payload.get('schema')!r} != {PREREGISTRATION_SCHEMA!r}")
    recorded_code = payload.get("code_sha256") or {}
    current_code = code_sha256_map(args.project_root)
    code_mismatches = sorted(
        name for name in set(recorded_code) | set(CODE_FILES)
        if recorded_code.get(name) != current_code.get(name)
    )
    seed_checkpoints = payload.get("seed_checkpoints") or {}
    source_sha = (checkpoints_report.get("source_checkpoint") or {}).get("sha256")
    gate_sha = (checkpoints_report.get("gate_checkpoint") or {}).get("sha256")
    matched_seed = None
    for name, entry in seed_checkpoints.items():
        entry_source = (entry.get("source_checkpoint") or {}).get("sha256")
        entry_gate = (entry.get("gate_checkpoint") or {}).get("sha256")
        source_ok = source_sha is None or source_sha == entry_source
        gate_ok = gate_sha is None or gate_sha == entry_gate
        if source_ok and gate_ok:
            matched_seed = name
            break
    report_mismatches: list[str] = []
    if matched_seed is not None:
        entry = seed_checkpoints[matched_seed]
        for kind in ("source_checkpoint", "gate_checkpoint"):
            evaluated = checkpoints_report.get(kind)
            if not evaluated:
                continue  # not evaluated (e.g. gate-only run uses the embedded source)
            pinned = ((entry.get(kind) or {}).get("training_report") or {}).get("sha256")
            observed = (evaluated.get("training_report") or {}).get("sha256")
            if pinned is not None and observed != pinned:
                report_mismatches.append(kind)
    checks = {
        "evaluator_sha256_matches": payload.get("evaluator_sha256") == sha256_file(Path(__file__)),
        "teacher_label_sha256_matches": payload.get("teacher_label_sha256") == label_sha256,
        "scene_list_sha256_matches": (payload.get("scene_list") or {}).get("scene_list_sha256") == scene_source.get("scene_list_sha256"),
        "cache_root_matches": payload.get("cache_root") == str(args.cache_root.resolve()),
        "minimum_decision_index_matches": int(payload.get("minimum_decision_index", -1)) == int(args.minimum_decision_index),
        "maximum_decisions_per_scene_matches": int(payload.get("maximum_decisions_per_scene", -1)) == int(args.maximum_decisions_per_scene),
        "bootstrap_replicates_match": int((payload.get("bootstrap") or {}).get("replicates", -1)) == int(args.bootstrap_replicates),
        "bootstrap_seed_matches": int((payload.get("bootstrap") or {}).get("seed", -1)) == int(args.seed),
        "code_sha256_matches": not code_mismatches,
        "seed_checkpoints_declared": bool(seed_checkpoints),
        "evaluated_checkpoints_are_preregistered_seed": (matched_seed is not None) if seed_checkpoints else None,
        "training_reports_match_preregistered": not report_mismatches,
        "created_before_confirmation_evaluation": payload.get("created_before_confirmation_evaluation") is True,
    }
    required = {name for name, value in checks.items() if value is False}
    if role == ROLE_CONFIRMATORY and not checks["seed_checkpoints_declared"]:
        required.add("seed_checkpoints_declared")
    if required:
        raise RuntimeError(
            f"preregistration verification failed: {sorted(required)}; code mismatches: {code_mismatches}; "
            f"training report mismatches: {report_mismatches}; checks: {checks}"
        )
    out = {
        "path": str(path),
        "sha256": sha256_file(path),
        "checks": checks,
        "code_sha256_mismatches": code_mismatches,
        "matched_seed": matched_seed,
        "preregistered_seed_names": sorted(seed_checkpoints),
        "verified": True,
        "thresholds": payload.get("thresholds"),
    }
    # Arbitration variants: the confirmatory role may report only variants the
    # preregistration pinned (extra_arbitration_variants).  Preregistrations
    # written before the field existed pin none.  Recorded only when relevant so
    # that a run without variants is unchanged.
    pinned_variants = [str(item) for item in (payload.get("extra_arbitration_variants") or [])]
    requested_variants = list(args.extra_arbitration_variants or [])
    not_pinned = [item for item in requested_variants if item not in pinned_variants]
    if not_pinned and role == ROLE_CONFIRMATORY:
        raise RuntimeError(
            f"arbitration variant(s) {not_pinned} are not pinned by the preregistration's extra_arbitration_variants "
            f"{pinned_variants}; pin them with preregister_v182b_offline_gate.py --extra-arbitration-variants "
            "--variant-decision-rule BEFORE any confirmation-scene evaluation, or run --exploratory-unpreregistered"
        )
    if requested_variants or pinned_variants:
        out["arbitration_variants"] = {
            "requested": requested_variants,
            "preregistered": pinned_variants,
            "not_preregistered": not_pinned,
            "enforced": role == ROLE_CONFIRMATORY,
            "variant_decision_rule": payload.get("variant_decision_rule"),
        }
    return out


def enforce_role_requirements(args: argparse.Namespace, role: str) -> None:
    if role != ROLE_CONFIRMATORY:
        return
    if args.preregistration is None:
        raise RuntimeError(
            "a bare-frame confirmation evaluation requires --preregistration (write it with "
            "preregister_v182b_offline_gate.py BEFORE any confirmation-scene evaluation); pass "
            "--exploratory-unpreregistered for a non-citable exploratory run"
        )
    problems = []
    if args.skip_fresh_baseline_check:
        problems.append("--skip-fresh-baseline-check")
    if args.skip_zero_gate_check:
        problems.append("--skip-zero-gate-check")
    if args.allow_scene_overlap_for_exploration:
        problems.append("--allow-scene-overlap-for-exploration")
    if problems:
        raise RuntimeError(
            f"{problems} are forbidden in the confirmatory role; pass --exploratory-unpreregistered for a non-citable run"
        )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class FusionWriteProbe:
    """Forward hook on the layer-3 write: ||out - query|| / ||query|| per candidate."""

    def __init__(self) -> None:
        self.last: dict[str, float] | None = None

    def reset(self) -> None:
        self.last = None

    def __call__(self, module, inputs, output) -> None:  # noqa: ANN001
        import torch

        query = inputs[0]
        memory = inputs[1]
        valid = memory["query_valid"].bool().reshape(-1)
        delta = (output - query).float().reshape(-1, query.shape[-1])
        base = query.float().reshape(-1, query.shape[-1])
        relative = delta.norm(dim=-1) / base.norm(dim=-1).clamp_min(1e-12)
        relative = relative[valid]
        self.last = {
            "relative_write_norm_mean": float(relative.mean().detach().cpu()) if relative.numel() else 0.0,
            "relative_write_norm_max": float(relative.max().detach().cpu()) if relative.numel() else 0.0,
            "written_candidate_count": int((relative > 0).sum().detach().cpu()),
        }


def build_system(args: argparse.Namespace, checkpoints: Mapping[str, Any], v26) -> dict[str, Any]:
    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        load_original_mtu3d_checkpoint,
    )
    from nav3r.integration.mtu3d_ptv3_layer34_quality_gate_v182 import (
        MTU3DPTV3Layer34QualityV182System,
        _is_quality_gate_parameter,
        configure_v182_gate_training,
        load_frozen_v182_source,
    )
    from nav3r.integration.mtu3d_ptv3_pretrained_ranker_fusion_v44 import tensor_state_sha256

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA device requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    device = torch.device(args.device)

    cfg = OmegaConf.load(args.mtu3d_root / "configs/embodied-pq3d-final/embodied_vle.yaml")
    navigation_model = build_model(cfg)
    checkpoint_report = load_original_mtu3d_checkpoint(
        navigation_model,
        args.stage2_checkpoint,
        allowed_missing_keys=(
            MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS
            if args.stage2_checkpoint_profile in {"ovon", "sg3d"}
            else ()
        ),
    )
    checkpoint_report["declared_profile"] = args.stage2_checkpoint_profile
    navigation_model.eval().to(device)
    # Exact public constructor used by the v44 trainer and the deployment worker.
    system = MTU3DPTV3Layer34QualityV182System(
        v26.CachedFrozenPTV3(),
        navigation_model,
        point_feature_dim=1088,
        semantic_feature_dim=768,
        layer_index=2,
        attention_rank=64,
        lora_rank=8,
        quality_rank=16,
        quality_hidden_dim=32,
    ).to(device)
    source_load = load_frozen_v182_source(system, checkpoints["source_state"])
    trainable_report = configure_v182_gate_training(system)
    gate_load = {"loaded": False, "parameter_names": []}
    if checkpoints["gate_state"] is not None:
        state = checkpoints["gate_state"]
        named = dict(system.named_parameters())
        expected = {
            name for name in named
            if name.startswith("point_memory_adapter.") and _is_quality_gate_parameter(name)
        }
        if set(state) != expected:
            raise RuntimeError(
                "v182 gate topology drifted: "
                f"missing={sorted(expected - set(state))[:4]}, unexpected={sorted(set(state) - expected)[:4]}"
            )
        with torch.no_grad():
            for name in sorted(expected):
                value = torch.as_tensor(state[name])
                if value.shape != named[name].shape:
                    raise RuntimeError(f"v182 gate tensor shape drifted: {name}")
                named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
        gate_load = {"loaded": True, "parameter_names": sorted(expected), "parameter_count": int(sum(named[n].numel() for n in expected))}
    for parameter in system.parameters():
        parameter.requires_grad = False
    system.eval()
    probe = FusionWriteProbe()
    hook = system.point_memory_adapter.fusion.register_forward_hook(probe)
    adapter_state = {name: p.detach() for name, p in system.named_parameters() if name.startswith("point_memory_adapter.")}
    gate_zero = all(
        bool(p.detach().abs().max().item() == 0.0)
        for name, p in system.named_parameters()
        if name.startswith("point_memory_adapter.") and ".quality_score_up." in f".{name}"
    )
    architecture = {k: v for k, v in system.point_memory_adapter.audit().items() if k not in {"gate_audit", "last_forward"}}
    return {
        "system": system,
        "device": device,
        "probe": probe,
        "hook": hook,
        "report": {
            "mtu3d_checkpoint_load": checkpoint_report,
            "v182_source_load": source_load,
            "v182_gate_load": gate_load,
            "trainable_boundary": {
                "phase": trainable_report.get("phase"),
                "gate_parameter_count": trainable_report.get("trainable_parameter_count"),
            },
            "quality_score_head_is_zero": gate_zero,
            "architecture": architecture,
            "frozen_mtu3d_state_sha256_before": v26.frozen_module_state_sha256(system.navigation_model),
            "adapter_state_sha256_before": tensor_state_sha256(adapter_state),
            "torch_version": torch.__version__,
            "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "deterministic_algorithms": True,
            "flash_and_mem_efficient_sdp_disabled": bool(torch.cuda.is_available()),
        },
    }


# --------------------------------------------------------------------------- #
# Per-row evaluation
# --------------------------------------------------------------------------- #


def class_reciprocal_rank(logits, targets) -> float:
    """1/rank of the best positive among teacher-class candidates (ties optimistic)."""

    import torch

    values = logits[0]
    candidate_class = targets["ground_candidate_mask"][0].bool() & torch.isfinite(values)
    positive = targets["ground_mask"][0].bool() & candidate_class
    if not bool(positive.any()):
        raise ValueError("no finite positive candidate in teacher class")
    best_positive = values.masked_fill(~positive, -torch.inf).max()
    rank = 1 + int((candidate_class & (values > best_positive)).sum().item())
    return 1.0 / float(rank)


def branch_metrics(output: Mapping[str, Any], *, batch, targets, baseline, decision_index: int, grounding_metrics, online_action_metrics, listwise_loss) -> dict[str, Any]:
    import torch

    ground = grounding_metrics(output["ground_logits"], batch, targets)
    action = online_action_metrics(
        output["ground_logits"], output["decision_logits"], batch, targets, decision_index=decision_index
    )
    return {
        "class_ground_correct": int(ground["class_ground_correct"]),
        "global_ground_correct": int(ground["global_ground_correct"]),
        "class_ground_prediction": int(ground["class_ground_prediction"]),
        "action_correct": int(action["online_action_correct"]),
        "candidate_correct": int(action["online_candidate_correct"]),
        "candidate_prediction": int(action["online_candidate_prediction"]),
        "online_decision_prediction": int(action["online_decision_prediction"]),
        "online_decision_correct": int(action["online_decision_correct"]),
        "nll": float(listwise_loss(output["ground_logits"], targets).detach().cpu()),
        "mrr": class_reciprocal_rank(output["ground_logits"], targets),
        "decision_argmax_agrees_baseline": int(
            output["decision_logits"].argmax(dim=-1).item() == baseline["decision_logits"].argmax(dim=-1).item()
        ),
        "decision_logits_exact_baseline": bool(torch.equal(output["decision_logits"], baseline["decision_logits"])),
        "ground_logits_exact_baseline": bool(torch.equal(output["ground_logits"], baseline["ground_logits"])),
        "ground_max_abs_delta_vs_baseline": float(
            torch.nan_to_num((output["ground_logits"] - baseline["ground_logits"]).abs(), nan=0.0, posinf=0.0, neginf=0.0).max().detach().cpu()
        ),
    }


def apply_arbitration_variant(name: str, *, baseline: Mapping[str, Any], point_output: Mapping[str, Any], deployed_output: Mapping[str, Any]) -> dict[str, Any]:
    """Candidate arbitration tweak built ONLY from the v183 module's own per-row masks.

    ``deployed_output`` is the return value of
    ``apply_v183_active_class_safe_arbitration`` for the same row; its
    ``nav3r_v183_*`` tensors (early-forced-frontier, Decision-class change,
    online object choice) are reused as computed there.  As in v183 the
    published decision logits are the exact bare baseline tensor.
    """

    import torch

    if name not in ARBITRATION_VARIANTS:
        raise ValueError(f"unknown arbitration variant {name!r}")
    early_forced_frontier = deployed_output["nav3r_v183_early_forced_frontier"].bool().reshape(-1)
    decision_changed = deployed_output["nav3r_v183_point_decision_prediction_changed"].bool().reshape(-1)
    choose_object = deployed_output["nav3r_v183_online_choose_object"].bool().reshape(-1)
    if name == "object_only":
        accept = ~early_forced_frontier & ~decision_changed & choose_object
    else:  # pragma: no cover - guarded by the membership test above
        raise ValueError(name)
    output = dict(point_output)
    selected_ground = torch.where(accept[:, None], point_output["ground_logits"], baseline["ground_logits"])
    output["ground_logits"] = selected_ground
    output["og3d_logits"] = selected_ground
    output["decision_logits"] = baseline["decision_logits"]
    output["nav3r_variant_name"] = name
    output["nav3r_variant_accept_point_branch"] = accept
    return output


def variant_record(name: str, output: Mapping[str, Any], *, baseline_metrics: Mapping[str, Any], deployed_accepted: bool, deployed_output: Mapping[str, Any], public_output: Mapping[str, Any], metric_args: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    metrics = branch_metrics(output, **metric_args)
    accepted = bool(output["nav3r_variant_accept_point_branch"].reshape(-1)[0].item())
    choose_object = bool(deployed_output["nav3r_v183_online_choose_object"].reshape(-1)[0].item())
    return {
        "accept_point_branch": accepted,
        "accept_differs_from_deployed": accepted != deployed_accepted,
        "branch": metrics,
        "rescue": int(not baseline_metrics["action_correct"] and metrics["action_correct"]),
        "harm": int(baseline_metrics["action_correct"] and not metrics["action_correct"]),
        "ground_rescue": int(not baseline_metrics["class_ground_correct"] and metrics["class_ground_correct"]),
        "ground_harm": int(baseline_metrics["class_ground_correct"] and not metrics["class_ground_correct"]),
        "checks": {
            "decision_logits_exact_baseline": metrics["decision_logits_exact_baseline"],
            "ground_exact_baseline_when_rejected": True if accepted else metrics["ground_logits_exact_baseline"],
            "ground_exact_public_when_accepted": (
                bool(torch.equal(output["ground_logits"], public_output["ground_logits"])) if accepted else True
            ),
            "accept_implies_deployed_accept": (not accepted) or deployed_accepted,
            "ground_exact_baseline_when_frontier_active": True if choose_object else metrics["ground_logits_exact_baseline"],
        },
    }


def evaluate_rows(args: argparse.Namespace, rows: list[dict[str, Any]], model: Mapping[str, Any], v26, *, stage2_sha: str, sonata_sha: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import apply_v183_active_class_safe_arbitration
    from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import grounding_metrics, online_action_metrics

    system = model["system"]
    device = model["device"]
    probe: FusionWriteProbe = model["probe"]
    fusion = system.point_memory_adapter.fusion
    score_head = fusion.quality_score_up
    variants = list(args.extra_arbitration_variants or [])
    records: list[dict[str, Any]] = []
    started = time.time()

    def add_goal(local: Mapping[str, Any]) -> dict[str, Any]:
        # v182 (like v68+) forbids a learned category embedding; the same-forward
        # frozen prompt tokens already live in the cached local memory.
        output = v26.clone_tensors(dict(local))
        if "goal_category_index" in output:
            raise RuntimeError("v182 forbids a learned category embedding")
        return output

    def point_forward(batch, memory, baseline, *, gate_mode: str) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        probe.reset()
        output = system.forward_public_from_local_memory(batch, memory, baseline_output=baseline, gate_mode=gate_mode)
        return output, probe.last, fusion.last_gate_audit()

    with torch.no_grad():
        for position, row in enumerate(rows):
            identity = f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
            payload = v26.load_payload(row)
            provenance = payload_provenance_checks(payload, stage2_sha=stage2_sha, sonata_sha=sonata_sha)
            if not provenance["passed"]:
                raise RuntimeError(f"bare cache provenance failed for {row['training_cache_path']}: {provenance['checks']}")
            del payload
            batch, local, targets, cached = v26.load_decision(row, device)
            decision_index = int(row["decision_index"])
            baseline = {key: value for key, value in cached.items()}

            fresh_baseline_exact = None
            if not args.skip_fresh_baseline_check:
                fresh = system.navigation_model(v26.clone_tensors(batch))
                ground_exact = bool(torch.equal(fresh["ground_logits"], baseline["ground_logits"]))
                decision_exact = bool(torch.equal(fresh["decision_logits"], baseline["decision_logits"]))
                fresh_baseline_exact = ground_exact and decision_exact
                if not fresh_baseline_exact:
                    ground_delta = float(torch.nan_to_num((fresh["ground_logits"] - baseline["ground_logits"]).abs(), nan=0.0, posinf=0.0, neginf=0.0).max().item())
                    decision_delta = float((fresh["decision_logits"] - baseline["decision_logits"]).abs().max().item())
                    raise RuntimeError(
                        "the cached bare baseline is NOT reproduced bitwise by an adapter-free forward of the frozen "
                        f"MTU3D for row {identity} ({row['training_cache_path']}): ground_exact={ground_exact} "
                        f"(max|delta| {ground_delta:.3e}), decision_exact={decision_exact} (max|delta| {decision_delta:.3e}). "
                        "The cache's baseline is not the bare frozen MTU3D reference frame (wrong stage-2 checkpoint at "
                        "capture, different kernel path, or mislabeled cache); refusing to evaluate against it"
                    )
                del fresh

            memory = add_goal(local)
            raw_output, raw_write, raw_gate_audit = point_forward(batch, memory, baseline, gate_mode="raw")
            public_output, public_write, public_gate_audit = point_forward(batch, memory, baseline, gate_mode="public")
            deployed_output = apply_v183_active_class_safe_arbitration(
                batch=batch, baseline_output=baseline, point_output=public_output, decision_index=decision_index
            )

            zero_memory = add_goal(v26.zero_ptv3_backbone(local))
            zero_raw, _, _ = point_forward(batch, zero_memory, baseline, gate_mode="raw")
            zero_public, _, _ = point_forward(batch, zero_memory, baseline, gate_mode="public")
            ptv3_zero_raw_exact = bool(v26.logits_bitwise_equal(zero_raw, baseline))
            ptv3_zero_public_exact = bool(v26.logits_bitwise_equal(zero_public, baseline))

            zero_gate_exact = None
            if not args.skip_zero_gate_check:
                saved = (score_head.weight.detach().clone(), score_head.bias.detach().clone())
                score_head.weight.zero_()
                score_head.bias.zero_()
                try:
                    zero_gate_output, _, _ = point_forward(batch, memory, baseline, gate_mode="public")
                    zero_gate_exact = bool(v26.logits_bitwise_equal(zero_gate_output, baseline))
                finally:
                    score_head.weight.copy_(saved[0])
                    score_head.bias.copy_(saved[1])

            metric_args = dict(
                batch=batch, targets=targets, baseline=baseline, decision_index=decision_index,
                grounding_metrics=grounding_metrics, online_action_metrics=online_action_metrics,
                listwise_loss=v26.multi_positive_listwise_loss,
            )
            branches = {
                "baseline": branch_metrics(baseline, **metric_args),
                "point_raw": branch_metrics(raw_output, **metric_args),
                "point_public": branch_metrics(public_output, **metric_args),
                "point_deployed_v183": branch_metrics(deployed_output, **metric_args),
            }
            accepted = record_accept(deployed_output)
            record = {
                "identity": identity,
                "scene": str(row["scene_id"]),
                "episode": str(row["episode_identity_sha256"]),
                "decision_index": decision_index,
                "decision_bucket": decision_bucket(decision_index),
                "eligible": bool(decision_index >= args.minimum_decision_index),
                "teacher_class": "object" if int(row["decision_label"]) == 1 else "frontier",
                "object_category": row.get("object_category"),
                "candidate_count": int(batch["query_pad_masks"].bool().sum().item()),
                "object_candidate_count": int((batch["query_pad_masks"].bool() & batch["real_obj_pad_masks"].bool()).sum().item()),
                "positive_count": int(targets["ground_mask"].sum().item()),
                "branches": branches,
                "v183": {
                    "accept_point_branch": accepted,
                    "online_choose_object": bool(deployed_output["nav3r_v183_online_choose_object"].reshape(-1)[0].item()),
                    "active_top2_margin": float(deployed_output["nav3r_v183_active_top2_margin"].reshape(-1)[0].item()),
                    "early_forced_frontier": bool(deployed_output["nav3r_v183_early_forced_frontier"].reshape(-1)[0].item()),
                    "point_decision_prediction_changed": bool(deployed_output["nav3r_v183_point_decision_prediction_changed"].reshape(-1)[0].item()),
                    "frontier_margin_safe": bool(deployed_output["nav3r_v183_frontier_margin_safe"].reshape(-1)[0].item()),
                    "frontier_margin_threshold": float(deployed_output["nav3r_v183_frontier_margin_threshold"]),
                },
                "gate_audit_public": {
                    key: public_gate_audit.get(key)
                    for key in ("active_candidate_count", "nonzero_candidate_count", "mean_abs_gate", "mean_reconstruction_quality", "max_abs_source_delta", "max_abs_public_delta")
                },
                "gate_audit_raw": {key: raw_gate_audit.get(key) for key in ("active_candidate_count", "max_abs_source_delta", "max_abs_public_delta")},
                "layer3_write_raw": raw_write,
                "layer3_write_public": public_write,
                "checks": {
                    "fresh_baseline_exact_cached": fresh_baseline_exact,
                    "ptv3_zero_raw_exact_baseline": ptv3_zero_raw_exact,
                    "ptv3_zero_public_exact_baseline": ptv3_zero_public_exact,
                    "ptv3_zero_exact_baseline": bool(ptv3_zero_raw_exact and ptv3_zero_public_exact),
                    "zero_gate_public_exact_baseline": zero_gate_exact,
                    "deployed_decision_logits_exact_baseline": branches["point_deployed_v183"]["decision_logits_exact_baseline"],
                    "deployed_ground_exact_baseline_when_rejected": (
                        True if accepted else branches["point_deployed_v183"]["ground_logits_exact_baseline"]
                    ),
                    "deployed_ground_exact_public_when_accepted": (
                        bool(torch.equal(deployed_output["ground_logits"], public_output["ground_logits"])) if accepted else True
                    ),
                },
            }
            record["rescue"] = int(not branches["baseline"]["action_correct"] and branches["point_deployed_v183"]["action_correct"])
            record["harm"] = int(branches["baseline"]["action_correct"] and not branches["point_deployed_v183"]["action_correct"])
            record["ground_rescue"] = int(not branches["baseline"]["class_ground_correct"] and branches["point_deployed_v183"]["class_ground_correct"])
            record["ground_harm"] = int(branches["baseline"]["class_ground_correct"] and not branches["point_deployed_v183"]["class_ground_correct"])
            if variants:
                record["variants"] = {
                    name: variant_record(
                        name,
                        apply_arbitration_variant(name, baseline=baseline, point_output=public_output, deployed_output=deployed_output),
                        baseline_metrics=branches["baseline"], deployed_accepted=accepted, deployed_output=deployed_output,
                        public_output=public_output, metric_args=metric_args,
                    )
                    for name in variants
                }
            records.append(record)
            if (position + 1) % 50 == 0 or position + 1 == len(rows):
                elapsed = time.time() - started
                print(f"[e4] {position + 1}/{len(rows)} rows, {elapsed:.0f}s elapsed", flush=True)
    return records, {
        "seconds": time.time() - started,
        "fresh_baseline_check": "skipped" if args.skip_fresh_baseline_check else "enforced_every_row_abort_on_mismatch",
        "zero_gate_check": "skipped" if args.skip_zero_gate_check else "every_row",
    }


def record_accept(deployed_output: Mapping[str, Any]) -> bool:
    return bool(deployed_output["nav3r_v183_accept_point_branch"].reshape(-1)[0].item())


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def subset_filters(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    subsets: dict[str, list[dict[str, Any]]] = {
        "all": list(records),
        "eligible": [r for r in records if r["eligible"]],
    }
    for klass in ("object", "frontier"):
        subsets[f"class_{klass}"] = [r for r in records if r["teacher_class"] == klass]
        subsets[f"class_{klass}_eligible"] = [r for r in records if r["teacher_class"] == klass and r["eligible"]]
    for name, _, _ in DECISION_BUCKETS:
        subsets[f"bucket_{name}"] = [r for r in records if r["decision_bucket"] == name]
        for klass in ("object", "frontier"):
            subsets[f"bucket_{name}_class_{klass}"] = [r for r in records if r["decision_bucket"] == name and r["teacher_class"] == klass]
    return subsets


def mean_or_none(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def scene_cluster_bootstrap(values_by_scene: Mapping[str, Sequence[float]], *, replicates: int, seed: int, statistic: str) -> dict[str, Any]:
    """Paired scene-cluster bootstrap of a mean (ratio of sums) or a total (sum)."""

    scenes = sorted(values_by_scene)
    if not scenes:
        return {"scene_count": 0, "estimate": None, "ci95_low": None, "ci95_high": None, "replicates": 0}
    sums = np.asarray([float(np.sum(values_by_scene[s])) for s in scenes], dtype=np.float64)
    counts = np.asarray([float(len(values_by_scene[s])) for s in scenes], dtype=np.float64)
    if statistic == "mean":
        estimate = float(sums.sum() / counts.sum())
    elif statistic == "sum":
        estimate = float(sums.sum())
    else:
        raise ValueError(statistic)
    generator = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    chunk = 20000
    for start in range(0, replicates, chunk):
        size = min(chunk, replicates - start)
        indices = generator.integers(0, len(scenes), size=(size, len(scenes)))
        numerator = sums[indices].sum(axis=1)
        if statistic == "mean":
            samples[start:start + size] = numerator / counts[indices].sum(axis=1)
        else:
            samples[start:start + size] = numerator
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "scene_count": len(scenes),
        "row_count": int(counts.sum()),
        "estimate": estimate,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "replicates": int(replicates),
        "seed": int(seed),
        "method": "percentile scene-cluster bootstrap, scenes resampled with replacement",
        "statistic": statistic,
    }


def summarize_subset(records: list[dict[str, Any]], *, replicates: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "row_count": len(records),
        "scene_count": len({r["scene"] for r in records}),
        "episode_count": len({r["episode"] for r in records}),
    }
    if not records:
        return out
    out["branches"] = {branch: branch_summary([r["branches"][branch] for r in records]) for branch in BRANCHES}
    out["v183"] = {
        "acceptance_rate": mean_or_none([int(r["v183"]["accept_point_branch"]) for r in records]),
        "accepted_count": int(sum(int(r["v183"]["accept_point_branch"]) for r in records)),
        "online_choose_object_rate": mean_or_none([int(r["v183"]["online_choose_object"]) for r in records]),
        "early_forced_frontier_rate": mean_or_none([int(r["v183"]["early_forced_frontier"]) for r in records]),
        "point_decision_prediction_changed_rate": mean_or_none([int(r["v183"]["point_decision_prediction_changed"]) for r in records]),
        "frontier_margin_safe_rate": mean_or_none([int(r["v183"]["frontier_margin_safe"]) for r in records]),
        "mean_active_top2_margin": mean_or_none([r["v183"]["active_top2_margin"] for r in records]),
    }
    out["rescue_harm"] = {
        "rescue": int(sum(r["rescue"] for r in records)),
        "harm": int(sum(r["harm"] for r in records)),
        "net_rescue": int(sum(r["rescue"] - r["harm"] for r in records)),
        "ground_rescue": int(sum(r["ground_rescue"] for r in records)),
        "ground_harm": int(sum(r["ground_harm"] for r in records)),
        "ground_net_rescue": int(sum(r["ground_rescue"] - r["ground_harm"] for r in records)),
        "action_prediction_change_rate": mean_or_none([
            int(r["branches"]["point_deployed_v183"]["candidate_prediction"] != r["branches"]["baseline"]["candidate_prediction"]) for r in records
        ]),
    }
    out["checks"] = {
        "fresh_baseline_exact_cached_rate": mean_or_none([int(bool(r["checks"]["fresh_baseline_exact_cached"])) for r in records if r["checks"]["fresh_baseline_exact_cached"] is not None]),
        "ptv3_zero_exact_baseline_rate": mean_or_none([int(r["checks"]["ptv3_zero_exact_baseline"]) for r in records]),
        "zero_gate_public_exact_baseline_rate": mean_or_none([int(bool(r["checks"]["zero_gate_public_exact_baseline"])) for r in records if r["checks"]["zero_gate_public_exact_baseline"] is not None]),
        "deployed_decision_logits_exact_baseline_rate": mean_or_none([int(r["checks"]["deployed_decision_logits_exact_baseline"]) for r in records]),
        "deployed_ground_exact_baseline_when_rejected_rate": mean_or_none([int(r["checks"]["deployed_ground_exact_baseline_when_rejected"]) for r in records]),
        "deployed_ground_exact_public_when_accepted_rate": mean_or_none([int(r["checks"]["deployed_ground_exact_public_when_accepted"]) for r in records]),
    }
    out["layer3_write"] = {
        "raw_relative_norm_mean": mean_or_none([r["layer3_write_raw"]["relative_write_norm_mean"] for r in records if r["layer3_write_raw"]]),
        "raw_relative_norm_max": max([r["layer3_write_raw"]["relative_write_norm_max"] for r in records if r["layer3_write_raw"]], default=None),
        "public_relative_norm_mean": mean_or_none([r["layer3_write_public"]["relative_write_norm_mean"] for r in records if r["layer3_write_public"]]),
        "public_relative_norm_max": max([r["layer3_write_public"]["relative_write_norm_max"] for r in records if r["layer3_write_public"]], default=None),
        "public_mean_abs_gate": mean_or_none([r["gate_audit_public"]["mean_abs_gate"] for r in records if r["gate_audit_public"].get("mean_abs_gate") is not None]),
        "public_mean_reconstruction_quality": mean_or_none([r["gate_audit_public"]["mean_reconstruction_quality"] for r in records if r["gate_audit_public"].get("mean_reconstruction_quality") is not None]),
    }
    deltas: dict[str, Any] = {}
    for treated, control in COMPARISONS:
        deltas[f"{treated}_minus_{control}"] = paired_delta_block(
            records, lambda r, t=treated: r["branches"][t], lambda r, c=control: r["branches"][c],
            replicates=replicates, seed=seed,
        )
    out["deltas"] = deltas
    return out


def paired_delta_block(records: list[dict[str, Any]], treated_of, control_of, *, replicates: int, seed: int) -> dict[str, Any]:
    """Scene-cluster bootstrap of treated minus control per-row metrics (mean deltas, pp, net rescue)."""

    entry: dict[str, Any] = {}
    for metric in DELTA_METRICS:
        by_scene: dict[str, list[float]] = {}
        for r in records:
            by_scene.setdefault(r["scene"], []).append(float(treated_of(r)[metric] - control_of(r)[metric]))
        boot = scene_cluster_bootstrap(by_scene, replicates=replicates, seed=seed, statistic="mean")
        entry[metric] = boot
        if metric in {"class_ground_correct", "action_correct"}:
            entry[f"{metric}_delta_pp"] = {
                "estimate": 100.0 * boot["estimate"],
                "ci95_low": 100.0 * boot["ci95_low"],
                "ci95_high": 100.0 * boot["ci95_high"],
            }
    rescue_by_scene: dict[str, list[float]] = {}
    for r in records:
        rescue = int(not control_of(r)["action_correct"] and treated_of(r)["action_correct"])
        harm = int(control_of(r)["action_correct"] and not treated_of(r)["action_correct"])
        rescue_by_scene.setdefault(r["scene"], []).append(float(rescue - harm))
    entry["net_rescue_count"] = scene_cluster_bootstrap(rescue_by_scene, replicates=replicates, seed=seed, statistic="sum")
    entry["net_rescue_rate"] = scene_cluster_bootstrap(rescue_by_scene, replicates=replicates, seed=seed, statistic="mean")
    return entry


def branch_summary(metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "class_ground_accuracy": mean_or_none([m["class_ground_correct"] for m in metrics]),
        "global_ground_accuracy": mean_or_none([m["global_ground_correct"] for m in metrics]),
        "action_accuracy": mean_or_none([m["action_correct"] for m in metrics]),
        "candidate_accuracy": mean_or_none([m["candidate_correct"] for m in metrics]),
        "online_decision_accuracy": mean_or_none([m["online_decision_correct"] for m in metrics]),
        "mean_nll": mean_or_none([m["nll"] for m in metrics]),
        "mean_mrr": mean_or_none([m["mrr"] for m in metrics]),
        "decision_argmax_agreement_rate": mean_or_none([m["decision_argmax_agrees_baseline"] for m in metrics]),
        "decision_logits_exact_baseline_rate": mean_or_none([int(m["decision_logits_exact_baseline"]) for m in metrics]),
        "ground_logits_exact_baseline_rate": mean_or_none([int(m["ground_logits_exact_baseline"]) for m in metrics]),
    }


def summarize_variant_subset(records: list[dict[str, Any]], name: str, *, replicates: int, seed: int) -> dict[str, Any]:
    """Same subset aggregation as ``summarize_subset`` for one arbitration variant (vs baseline and vs deployed)."""

    out: dict[str, Any] = {
        "row_count": len(records),
        "scene_count": len({r["scene"] for r in records}),
        "episode_count": len({r["episode"] for r in records}),
    }
    if not records:
        return out
    entries = [r["variants"][name] for r in records]
    out["branch"] = branch_summary([e["branch"] for e in entries])
    out["arbitration"] = {
        "acceptance_rate": mean_or_none([int(e["accept_point_branch"]) for e in entries]),
        "accepted_count": int(sum(int(e["accept_point_branch"]) for e in entries)),
        "deployed_acceptance_rate": mean_or_none([int(r["v183"]["accept_point_branch"]) for r in records]),
        "accept_differs_from_deployed_count": int(sum(int(e["accept_differs_from_deployed"]) for e in entries)),
        "accept_differs_from_deployed_rate": mean_or_none([int(e["accept_differs_from_deployed"]) for e in entries]),
    }
    out["rescue_harm"] = {
        "rescue": int(sum(e["rescue"] for e in entries)),
        "harm": int(sum(e["harm"] for e in entries)),
        "net_rescue": int(sum(e["rescue"] - e["harm"] for e in entries)),
        "ground_rescue": int(sum(e["ground_rescue"] for e in entries)),
        "ground_harm": int(sum(e["ground_harm"] for e in entries)),
        "ground_net_rescue": int(sum(e["ground_rescue"] - e["ground_harm"] for e in entries)),
        "action_prediction_change_rate": mean_or_none([
            int(e["branch"]["candidate_prediction"] != r["branches"]["baseline"]["candidate_prediction"]) for r, e in zip(records, entries)
        ]),
    }
    out["checks"] = {f"{key}_rate": mean_or_none([int(bool(e["checks"][key])) for e in entries]) for key in VARIANT_CHECKS}
    out["deltas"] = {
        f"{name}_minus_baseline": paired_delta_block(
            records, lambda r: r["variants"][name]["branch"], lambda r: r["branches"]["baseline"], replicates=replicates, seed=seed,
        ),
        f"{name}_minus_point_deployed_v183": paired_delta_block(
            records, lambda r: r["variants"][name]["branch"], lambda r: r["branches"]["point_deployed_v183"], replicates=replicates, seed=seed,
        ),
    }
    return out


def evaluate_thresholds(summary: Mapping[str, Any], thresholds: Mapping[str, Any], *, skipped_statistics: Mapping[str, bool] | None = None) -> dict[str, Any]:
    eligible = summary["subsets"].get("eligible") or {}
    everything = summary["subsets"].get("all") or {}
    primary = f"{PRIMARY_COMPARISON[0]}_minus_{PRIMARY_COMPARISON[1]}"
    eligible_deltas = (eligible.get("deltas") or {}).get(primary) or {}
    skipped = dict(skipped_statistics or {})
    verdict: dict[str, Any] = {}

    def rate(container: Mapping[str, Any], key: str) -> float | None:
        return (container.get("checks") or {}).get(key)

    for name, spec in thresholds.items():
        if spec.get("not_applicable"):
            verdict[name] = {"passed": None, "not_applicable": True, "reason": spec.get("reason")}
            continue
        if name == "seed_selection":
            verdict[name] = {"passed": None, "deferred_to_seed_aggregate": True}
            continue
        statistic = spec.get("statistic")
        if statistic == "net_rescue_count":
            boot = eligible_deltas.get("net_rescue_count") or {}
            low = boot.get("ci95_low")
            verdict[name] = {"passed": (low is not None and low > 0.0), "ci95_low": low, "estimate": boot.get("estimate")}
        elif statistic == "class_ground_correct_delta_pp":
            value = (eligible_deltas.get("class_ground_correct_delta_pp") or {}).get("estimate")
            minimum = float(spec.get("minimum_pp", 1.0))
            verdict[name] = {"passed": (value is not None and value >= minimum), "value_pp": value, "minimum_pp": minimum}
        elif statistic in RATE_THRESHOLD_STATISTICS:
            value = rate(everything, statistic)
            entry = {"passed": (value is not None and value == 1.0), "rate": value}
            if skipped.get(statistic):
                entry["check_skipped"] = True
            verdict[name] = entry
        else:
            verdict[name] = {"passed": None, "unknown_statistic": statistic}
    decidable = [v["passed"] for v in verdict.values() if v.get("passed") is not None]
    verdict["all_decidable_passed"] = bool(decidable) and all(decidable)
    return verdict


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def fmt_ci(entry: Mapping[str, Any] | None, *, scale: float = 1.0, digits: int = 1) -> str:
    if not entry or entry.get("estimate") is None:
        return "n/a"
    return f"{scale * entry['estimate']:+.{digits}f} [{scale * entry['ci95_low']:+.{digits}f}, {scale * entry['ci95_high']:+.{digits}f}]"


def markdown_report(result: Mapping[str, Any]) -> str:
    split = result.get("scene_split") or {}
    prereg = result.get("preregistration") or {}
    lines = [
        f"# E4 offline gate evaluation ({result['role']})",
        "",
        f"- schema: `{result['schema']}`; created {result['created_utc']}; confirmatory: **{result['confirmatory']}**",
        f"- baseline: bare frozen MTU3D cached logits (`rollout_policy={BARE_ROLLOUT_POLICY}`); v132 anywhere: **no**; fresh adapter-free MTU3D forward reproduced every cached baseline bitwise: **{result['timing'].get('fresh_baseline_check')}**",
        f"- source: `{(result['checkpoints'].get('source_checkpoint') or {}).get('path')}` (frame {(result['checkpoints'].get('source_checkpoint') or {}).get('frame')})",
        f"- gate: `{(result['checkpoints'].get('gate_checkpoint') or {}).get('path')}` (frame {(result['checkpoints'].get('gate_checkpoint') or {}).get('frame')})",
        f"- rows: {result['data']['counts']['rows']} in {result['data']['counts']['scenes']} scenes; eligible (decision_index >= {result['minimum_decision_index']}): {result['data']['counts']['eligible_rows']}",
        f"- scene split: passed={split.get('passed')} enforced={split.get('enforced')}; violations: {split.get('violations') or 'none'}",
        f"- preregistration: {'verified ' + str(prereg.get('sha256')) + ' (seed ' + str(prereg.get('matched_seed')) + ')' if prereg else 'NONE (' + result['thresholds_source'] + ')'}",
        f"- bootstrap: {result['bootstrap']['replicates']} scene-cluster replicates, seed {result['bootstrap']['seed']}",
    ]
    if result.get("pipeline_smoke_only"):
        lines.append("- **PIPELINE SMOKE ONLY**: the adapter was trained in the historical v132 frame; numbers are meaningless.")
    if result["role"] == ROLE_EXPLORATORY:
        lines.append("- **EXPLORATORY**: not preregistered as confirmation; never citable as the confirmation result.")
    if result.get("variants"):
        lines.append(
            f"- arbitration variants (EXPLORATORY candidate method change, separate section below; deployed readout unchanged): "
            f"{', '.join(result['variants'])}"
        )
    lines += ["", "## Accuracy by subset (deployed = v182 public gate + v183 arbitration)", ""]
    lines.append("| subset | n | scenes | Ground base | Ground raw | Ground public | Ground deployed | Action base | Action deployed | rescue | harm | net | dGround pp [CI95] | dAction pp [CI95] | net rescue [CI95] | accept % | NLL base -> deployed | MRR base -> deployed |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|---|")
    order = ["all", "eligible", "class_object_eligible", "class_frontier_eligible", "class_object", "class_frontier", "bucket_0_to_3", "bucket_4_to_11", "bucket_12_plus"]
    primary = f"{PRIMARY_COMPARISON[0]}_minus_{PRIMARY_COMPARISON[1]}"
    for name in order:
        subset = result["subsets"].get(name)
        if not subset or not subset.get("row_count"):
            lines.append(f"| {name} | 0 | 0 | | | | | | | | | | | | | | | |")
            continue
        b = subset["branches"]
        d = subset["deltas"][primary]
        rh = subset["rescue_harm"]
        lines.append(
            f"| {name} | {subset['row_count']} | {subset['scene_count']} | {fmt_pct(b['baseline']['class_ground_accuracy'])} | {fmt_pct(b['point_raw']['class_ground_accuracy'])} | {fmt_pct(b['point_public']['class_ground_accuracy'])} | {fmt_pct(b['point_deployed_v183']['class_ground_accuracy'])} | "
            f"{fmt_pct(b['baseline']['action_accuracy'])} | {fmt_pct(b['point_deployed_v183']['action_accuracy'])} | {rh['rescue']} | {rh['harm']} | {rh['net_rescue']} | "
            f"{fmt_ci(d['class_ground_correct'], scale=100.0)} | {fmt_ci(d['action_correct'], scale=100.0)} | {fmt_ci(d['net_rescue_count'], digits=1)} | {fmt_pct(subset['v183']['acceptance_rate'])} | "
            f"{b['baseline']['mean_nll']:.3f} -> {b['point_deployed_v183']['mean_nll']:.3f} | {b['baseline']['mean_mrr']:.3f} -> {b['point_deployed_v183']['mean_mrr']:.3f} |"
        )
    lines += ["", "## Integrity checks (all rows)", ""]
    checks = result["subsets"]["all"]["checks"]
    lines.append("| check | rate |")
    lines.append("|---|---:|")
    for key, value in checks.items():
        lines.append(f"| {key} | {'n/a' if value is None else f'{value:.4f}'} |")
    public = result["subsets"]["all"]["branches"]["point_public"]["decision_argmax_agreement_rate"]
    lines.append(f"| point_public decision_argmax_agreement_rate (model statistic) | {public:.4f} |")
    lines += ["", f"## {'Preregistered' if prereg else 'Default (NOT preregistered)'} thresholds", ""]
    lines.append("| threshold | passed | detail |")
    lines.append("|---|---|---|")
    for key, value in result["verdict"].items():
        if key == "all_decidable_passed":
            continue
        detail = {k: v for k, v in value.items() if k != "passed"}
        lines.append(f"| {key} | {value.get('passed')} | {json.dumps(detail, sort_keys=True)} |")
    lines.append(f"| all_decidable_passed | {result['verdict']['all_decidable_passed']} | |")
    lines.append("")
    lines.append(f"Layer-3 write relative norm (all rows): raw mean {result['subsets']['all']['layer3_write']['raw_relative_norm_mean']}, public mean {result['subsets']['all']['layer3_write']['public_relative_norm_mean']}; MTU3D state unchanged: {result['integrity']['frozen_mtu3d_state_unchanged']}; adapter state unchanged: {result['integrity']['adapter_state_unchanged']}.")
    if result.get("variants"):
        lines += markdown_variant_sections(result)
    return "\n".join(lines) + "\n"


def markdown_variant_sections(result: Mapping[str, Any]) -> list[str]:
    order = ["all", "eligible", "class_object_eligible", "class_frontier_eligible", "class_object", "class_frontier", "bucket_0_to_3", "bucket_4_to_11", "bucket_12_plus"]
    lines = ["", "## Arbitration variants (EXPLORATORY candidate method change; NOT the preregistered deployed readout)", ""]
    lines.append(
        "These rows judge a candidate tweak of the arbitration rule. They are reported alongside the preregistered deployed "
        "(v183) readout above, which is unchanged; they never enter the thresholds, the verdict or the seed selection."
    )
    for name, block in result["variants"].items():
        lines += [
            "",
            f"### variant `{name}`",
            "",
            f"- rule: {block['definition']['rule']}",
            f"- accept_point_branch: `{block['definition']['accept_point_branch']}` (masks from {block['definition']['mask_source']})",
            f"- status: {block['status']}; pinned by the preregistration's extra_arbitration_variants: **{block['preregistered_in_variant_list']}**; "
            f"variant_decision_rule: {block.get('variant_decision_rule') or 'none recorded'}",
            "",
            "| subset | n | scenes | Ground base | Ground deployed | Ground variant | Action base | Action deployed | Action variant | rescue | harm | net | dGround pp vs base [CI95] | dAction pp vs base [CI95] | net rescue vs base [CI95] | net rescue vs deployed [CI95] | accept % (deployed %) | NLL base -> variant | MRR base -> variant |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|---|",
        ]
        for subset_name in order:
            subset = block["subsets"].get(subset_name)
            deployed = (result["subsets"].get(subset_name) or {}).get("branches")
            if not subset or not subset.get("row_count") or not deployed:
                lines.append(f"| {subset_name} | 0 | 0 | | | | | | | | | | | | | | | | |")
                continue
            b = subset["branch"]
            base = deployed["baseline"]
            dep = deployed["point_deployed_v183"]
            d_base = subset["deltas"][f"{name}_minus_baseline"]
            d_dep = subset["deltas"][f"{name}_minus_point_deployed_v183"]
            rh = subset["rescue_harm"]
            arb = subset["arbitration"]
            lines.append(
                f"| {subset_name} | {subset['row_count']} | {subset['scene_count']} | {fmt_pct(base['class_ground_accuracy'])} | {fmt_pct(dep['class_ground_accuracy'])} | {fmt_pct(b['class_ground_accuracy'])} | "
                f"{fmt_pct(base['action_accuracy'])} | {fmt_pct(dep['action_accuracy'])} | {fmt_pct(b['action_accuracy'])} | {rh['rescue']} | {rh['harm']} | {rh['net_rescue']} | "
                f"{fmt_ci(d_base['class_ground_correct'], scale=100.0)} | {fmt_ci(d_base['action_correct'], scale=100.0)} | {fmt_ci(d_base['net_rescue_count'], digits=1)} | {fmt_ci(d_dep['net_rescue_count'], digits=1)} | "
                f"{fmt_pct(arb['acceptance_rate'])} ({fmt_pct(arb['deployed_acceptance_rate'])}) | {base['mean_nll']:.3f} -> {b['mean_nll']:.3f} | {base['mean_mrr']:.3f} -> {b['mean_mrr']:.3f} |"
            )
        checks = block["subsets"]["all"].get("checks") or {}
        lines.append("")
        lines.append(f"Variant checks (all rows): {json.dumps(checks, sort_keys=True)}")
    return lines


# --------------------------------------------------------------------------- #
# Seed aggregation (median seed by net rescue)
# --------------------------------------------------------------------------- #


def seed_variant_entry(name: str, block: Mapping[str, Any]) -> dict[str, Any] | None:
    """Eligible-subset summary of one arbitration variant in one seed output (None when undefined)."""

    eligible = (block.get("subsets") or {}).get("eligible") or {}
    if not eligible.get("row_count"):
        return None
    vs_base = (eligible.get("deltas") or {}).get(f"{name}_minus_baseline") or {}
    vs_deployed = (eligible.get("deltas") or {}).get(f"{name}_minus_point_deployed_v183") or {}
    net = vs_base.get("net_rescue_count") or {}
    net_dep = vs_deployed.get("net_rescue_count") or {}
    ground = vs_base.get("class_ground_correct_delta_pp") or {}
    if net.get("ci95_low") is None or ground.get("estimate") is None:
        return None
    return {
        "net_rescue": int(eligible["rescue_harm"]["net_rescue"]),
        "rescue": int(eligible["rescue_harm"]["rescue"]),
        "harm": int(eligible["rescue_harm"]["harm"]),
        "net_rescue_ci95_low": float(net["ci95_low"]),
        "net_rescue_ci95_high": float(net["ci95_high"]),
        "class_ground_delta_pp": float(ground["estimate"]),
        "class_ground_delta_pp_ci95_low": float(ground["ci95_low"]),
        "class_ground_delta_pp_ci95_high": float(ground["ci95_high"]),
        "acceptance_rate": eligible["arbitration"]["acceptance_rate"],
        "accept_differs_from_deployed_count": int(eligible["arbitration"]["accept_differs_from_deployed_count"]),
        "net_rescue_vs_deployed": None if net_dep.get("estimate") is None else float(net_dep["estimate"]),
        "net_rescue_vs_deployed_ci95_low": net_dep.get("ci95_low"),
        "net_rescue_vs_deployed_ci95_high": net_dep.get("ci95_high"),
        "preregistered_in_variant_list": block.get("preregistered_in_variant_list"),
        "variant_decision_rule": block.get("variant_decision_rule"),
    }


def fmt_vs_deployed(row: Mapping[str, Any]) -> str:
    if row.get("net_rescue_vs_deployed") is None:
        return "n/a"
    return f"{row['net_rescue_vs_deployed']:+.1f} [{row['net_rescue_vs_deployed_ci95_low']:+.1f}, {row['net_rescue_vs_deployed_ci95_high']:+.1f}]"


def summarize_seed_variants(entries: Sequence[Mapping[str, Any]], variant_rows: Mapping[str, Mapping[str, Any]], *, preregistered_variants: Sequence[str] | None) -> dict[str, Any] | None:
    """Exploratory per-variant seed summary (median seed by variant net rescue); never touches the preregistered selection."""

    names = sorted({name for rows in variant_rows.values() for name in rows})
    if not names:
        return None
    per_variant: dict[str, Any] = {}
    for name in names:
        ranked = []
        missing = []
        for e in entries:
            row = (variant_rows.get(e["path"]) or {}).get(name)
            if row is None:
                missing.append(e["path"])
                continue
            ranked.append({"seed": e["seed"], "identity_sha256": e["identity_sha256"], "path": e["path"], **row})
        ranked.sort(key=lambda r: (r["net_rescue"], r["class_ground_delta_pp"], str(r["seed"])))
        median = ranked[(len(ranked) - 1) // 2] if ranked else None
        per_variant[name] = {
            "seed_count": len(ranked),
            "outputs_missing_variant": missing,
            "seeds_ranked_by_variant_net_rescue": ranked,
            "median_seed_by_variant_net_rescue": median,
            "every_seed_net_rescue_ci95_low_gt_0": bool(ranked) and all(r["net_rescue_ci95_low"] > 0.0 for r in ranked),
            "preregistered_in_variant_list": None if preregistered_variants is None else name in set(preregistered_variants),
        }
    return {
        "status": VARIANT_STATUS,
        "label": (
            "EXPLORATORY candidate-method-change readout: median seed by VARIANT net rescue on the eligible subset "
            "(same tie-breaks as the preregistered rule); reported alongside selected_seed and never affecting it, "
            "every_seed_passed_decidable_thresholds or any threshold"
        ),
        "affects_preregistered_verdict_or_selected_seed": False,
        "preregistered_variants": None if preregistered_variants is None else list(preregistered_variants),
        "per_variant": per_variant,
    }


def aggregate_seed_outputs(paths: Sequence[Path], output: Path, markdown: Path, *, preregistration: Path | None, allow_smoke_outputs: bool) -> dict[str, Any]:
    refuse_existing([output, markdown])
    entries = []
    variant_rows: dict[str, dict[str, Any]] = {}
    primary = f"{PRIMARY_COMPARISON[0]}_minus_{PRIMARY_COMPARISON[1]}"
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != E4_SCHEMA:
            raise RuntimeError(f"{path}: not an E4 evaluation output of schema {E4_SCHEMA}")
        if payload.get("pipeline_smoke_only") and not allow_smoke_outputs:
            raise RuntimeError(f"{path}: pipeline_smoke_only output; pass --allow-smoke-outputs to aggregate smoke outputs")
        variant_rows[str(Path(path).resolve())] = {
            name: row for name, block in (payload.get("variants") or {}).items()
            if (row := seed_variant_entry(name, block)) is not None
        }
        eligible = payload["subsets"]["eligible"]
        if not eligible.get("row_count"):
            raise RuntimeError(f"{path}: eligible subset is empty; net rescue and Ground delta are undefined")
        ground_delta = eligible["deltas"][primary]["class_ground_correct_delta_pp"]["estimate"]
        net_low = eligible["deltas"][primary]["net_rescue_count"]["ci95_low"]
        if ground_delta is None or net_low is None:
            raise RuntimeError(f"{path}: undefined eligible-subset deltas")
        gate = payload["checkpoints"].get("gate_checkpoint") or {}
        source = payload["checkpoints"].get("source_checkpoint") or {}
        entries.append({
            "path": str(Path(path).resolve()),
            "sha256": sha256_file(Path(path)),
            "role": payload.get("role"),
            "seed": (gate or source).get("seed"),
            "gate_checkpoint_sha256": gate.get("sha256"),
            "source_checkpoint_sha256": source.get("sha256"),
            "identity_sha256": gate.get("sha256") or source.get("sha256"),
            "net_rescue": int(eligible["rescue_harm"]["net_rescue"]),
            "rescue": int(eligible["rescue_harm"]["rescue"]),
            "harm": int(eligible["rescue_harm"]["harm"]),
            "eligible_rows": int(eligible["row_count"]),
            "net_rescue_ci95_low": float(net_low),
            "class_ground_delta_pp": float(ground_delta),
            "verdict_all_decidable_passed": bool(payload["verdict"]["all_decidable_passed"]),
            "scene_list_sha256": payload["data"]["scene_source"]["scene_list_sha256"],
            "teacher_label_sha256": payload["data"]["teacher_label_sha256"],
            "minimum_decision_index": int(payload["minimum_decision_index"]),
            "maximum_decisions_per_scene": int(payload["data"].get("maximum_decisions_per_scene", 0)),
            "preregistration_sha256": (payload.get("preregistration") or {}).get("sha256"),
            "preregistered_seed_name": (payload.get("preregistration") or {}).get("matched_seed"),
            "pipeline_smoke_only": bool(payload.get("pipeline_smoke_only")),
        })
    if len(entries) < 1:
        raise RuntimeError("no seed outputs given")
    problems = []
    for key in ("scene_list_sha256", "teacher_label_sha256", "minimum_decision_index", "maximum_decisions_per_scene", "preregistration_sha256"):
        if len({e[key] for e in entries}) != 1:
            problems.append(f"seed outputs differ in {key}: {[e[key] for e in entries]}")
    seeds = [e["seed"] for e in entries]
    if any(seed is None for seed in seeds) or len(set(seeds)) != len(seeds):
        problems.append(f"seed ids must be present and distinct: {seeds}")
    identities = [e["identity_sha256"] for e in entries]
    if any(value is None for value in identities) or len(set(identities)) != len(identities):
        problems.append("evaluated checkpoints must be distinct (identical gate/source SHA256 given twice)")
    if len({e["path"] for e in entries}) != len(entries):
        problems.append("the same output file was given twice")
    prereg_report = None
    preregistered_variants = None
    if preregistration is not None:
        payload = json.loads(Path(preregistration).read_text(encoding="utf-8"))
        if payload.get("schema") != PREREGISTRATION_SCHEMA:
            problems.append("preregistration schema mismatch")
        preregistered_variants = [str(item) for item in (payload.get("extra_arbitration_variants") or [])]
        prereg_sha = sha256_file(Path(preregistration))
        if any(e["preregistration_sha256"] != prereg_sha for e in entries):
            problems.append("every seed output must have been evaluated under this exact preregistration (preregistration.sha256)")
        declared = payload.get("seed_checkpoints") or {}
        if not declared:
            problems.append("preregistration declares no seed_checkpoints")
        matched: dict[str, str] = {}
        for e in entries:
            names = [
                name for name, entry in declared.items()
                if (e["gate_checkpoint_sha256"] is None or (entry.get("gate_checkpoint") or {}).get("sha256") == e["gate_checkpoint_sha256"])
                and (e["source_checkpoint_sha256"] is None or (entry.get("source_checkpoint") or {}).get("sha256") == e["source_checkpoint_sha256"])
            ]
            if len(names) != 1:
                problems.append(f"{e['path']}: matches {len(names)} preregistered seed entries (expected exactly 1)")
            else:
                matched[e["path"]] = names[0]
        if set(matched.values()) != set(declared):
            problems.append(f"aggregated outputs are not exactly the preregistered seed set: matched {sorted(set(matched.values()))} vs declared {sorted(declared)}")
        prereg_report = {"path": str(Path(preregistration).resolve()), "sha256": prereg_sha, "declared_seed_names": sorted(declared), "matched": matched}
    else:
        if any(e["role"] == ROLE_CONFIRMATORY for e in entries):
            problems.append("confirmatory seed outputs must be aggregated with --preregistration")
    if problems:
        raise RuntimeError("seed aggregation refused: " + "; ".join(problems))
    ranked = sorted(entries, key=lambda e: (e["net_rescue"], e["class_ground_delta_pp"], str(e["seed"])))
    median = ranked[(len(ranked) - 1) // 2]
    smoke = any(e["pipeline_smoke_only"] for e in entries)
    if smoke:
        role = ROLE_SMOKE
    elif preregistration is not None and all(e["role"] == ROLE_CONFIRMATORY for e in entries):
        role = ROLE_CONFIRMATORY
    else:
        role = ROLE_EXPLORATORY
    result = {
        "schema": E4_AGGREGATE_SCHEMA,
        "created_utc": utc_now(),
        "role": role,
        "confirmatory": role == ROLE_CONFIRMATORY,
        "pipeline_smoke_only": smoke,
        "rule": "deploy the MEDIAN seed by net rescue (rescue - harm) count on the eligible subset; ties broken by class Ground delta then seed id; lower median for an even count",
        "seed_count": len(entries),
        "seeds_ranked_by_net_rescue": ranked,
        "selected_seed": median,
        "every_seed_passed_decidable_thresholds": all(bool(e["verdict_all_decidable_passed"]) for e in entries),
        "preregistration": prereg_report,
    }
    variants = summarize_seed_variants(entries, variant_rows, preregistered_variants=preregistered_variants)
    if variants is not None:
        result["variants"] = variants
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [f"# E4 seed aggregate ({role})", "", "| seed | net rescue | rescue | harm | net CI95 low | dGround pp | passed |", "|---|---:|---:|---:|---:|---:|---|"]
    for e in ranked:
        lines.append(f"| {e['seed']} | {e['net_rescue']} | {e['rescue']} | {e['harm']} | {e['net_rescue_ci95_low']} | {e['class_ground_delta_pp']:.2f} | {e['verdict_all_decidable_passed']} |")
    lines += ["", f"Selected (median by net rescue): seed {median['seed']} ({median['identity_sha256']}); every seed passed decidable thresholds: {result['every_seed_passed_decidable_thresholds']}", ""]
    if variants is not None:
        lines += ["", "## Arbitration variants (EXPLORATORY candidate method change; does NOT affect the selected seed or any threshold)", ""]
        for name, block in variants["per_variant"].items():
            median_variant = block["median_seed_by_variant_net_rescue"]
            lines += [
                f"### variant `{name}` (pinned by preregistration: {block['preregistered_in_variant_list']})",
                "",
                "| seed | variant net rescue | rescue | harm | net CI95 [low, high] | dGround pp [CI95] | accept % | net rescue vs deployed [CI95] |",
                "|---|---:|---:|---:|---|---|---:|---|",
            ]
            for r in block["seeds_ranked_by_variant_net_rescue"]:
                lines.append(
                    f"| {r['seed']} | {r['net_rescue']} | {r['rescue']} | {r['harm']} | [{r['net_rescue_ci95_low']}, {r['net_rescue_ci95_high']}] | "
                    f"{r['class_ground_delta_pp']:+.2f} [{r['class_ground_delta_pp_ci95_low']:+.2f}, {r['class_ground_delta_pp_ci95_high']:+.2f}] | {fmt_pct(r['acceptance_rate'])} | "
                    f"{fmt_vs_deployed(r)} |"
                )
            if median_variant is not None:
                lines.append("")
                lines.append(
                    f"Median seed by `{name}` net rescue (exploratory, candidate method change): seed {median_variant['seed']} "
                    f"({median_variant['identity_sha256']}), net rescue {median_variant['net_rescue']} "
                    f"[{median_variant['net_rescue_ci95_low']}, {median_variant['net_rescue_ci95_high']}]; every seed CI95 low > 0: {block['every_seed_net_rescue_ci95_low_gt_0']}"
                )
            if block["outputs_missing_variant"]:
                lines.append(f"Outputs lacking this variant: {block['outputs_missing_variant']}")
            lines.append("")
    markdown.write_text("\n".join(lines), encoding="utf-8")
    summary = {"role": role, "selected_seed": median["seed"], "net_rescue": median["net_rescue"], "output": str(output)}
    if variants is not None:
        summary["variants_exploratory"] = {
            name: None if block["median_seed_by_variant_net_rescue"] is None else {
                "median_seed": block["median_seed_by_variant_net_rescue"]["seed"],
                "net_rescue": block["median_seed_by_variant_net_rescue"]["net_rescue"],
            }
            for name, block in variants["per_variant"].items()
        }
    print(json.dumps(summary, indent=2))
    return result


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.aggregate_seed_outputs is not None:
        aggregate_seed_outputs(
            args.aggregate_seed_outputs, args.output, args.markdown,
            preregistration=args.preregistration, allow_smoke_outputs=args.allow_smoke_outputs,
        )
        return
    if not args.dry_run:
        refuse_existing([args.output, args.markdown, args.records_output])
    v26 = import_helpers(args)
    scenes, scene_source = load_scene_list(args.scenes, args.scenes_key)
    rows, data_summary = read_rows(args, v26, scenes)
    counts = row_counts(rows, args.minimum_decision_index)
    checkpoints = load_checkpoint_payloads(args)
    role = determine_role(args, checkpoints["report"])
    enforce_role_requirements(args, role)
    scene_split = check_scene_split(
        scenes, checkpoints["report"], data_summary["teacher_label_sha256"],
        role=role, allow_overlap=args.allow_scene_overlap_for_exploration,
    )
    preregistration = verify_preregistration(
        args, label_sha256=data_summary["teacher_label_sha256"], scene_source=scene_source,
        checkpoints_report=checkpoints["report"], role=role,
    )
    thresholds = (preregistration or {}).get("thresholds") or DEFAULT_THRESHOLDS
    stage2_sha = checkpoints["report"]["stage2_checkpoint_sha256"]
    sonata_sha = checkpoints["report"]["sonata_checkpoint_sha256"]
    flags = {
        "project_root": str(args.project_root.resolve()),
        "mtu3d_root": str(args.mtu3d_root.resolve()),
        "stage2_checkpoint": None if args.stage2_checkpoint is None else str(args.stage2_checkpoint.resolve()),
        "stage2_checkpoint_profile": args.stage2_checkpoint_profile,
        "sonata_checkpoint": None if args.sonata_checkpoint is None else str(args.sonata_checkpoint.resolve()),
        "source_checkpoint": None if args.source_checkpoint is None else str(args.source_checkpoint.resolve()),
        "gate_checkpoint": None if args.gate_checkpoint is None else str(args.gate_checkpoint.resolve()),
        "training_report": None if args.training_report is None else [str(p.resolve()) for p in args.training_report],
        "label": [str(p.resolve()) for p in args.label],
        "cache_root": str(args.cache_root.resolve()),
        "scenes": args.scenes,
        "scenes_key": args.scenes_key,
        "minimum_decision_index": args.minimum_decision_index,
        "maximum_decisions_per_scene": args.maximum_decisions_per_scene,
        "output": str(args.output.resolve()),
        "markdown": str(args.markdown.resolve()),
        "records_output": str(args.records_output.resolve()),
        "bootstrap_replicates": args.bootstrap_replicates,
        "seed": args.seed,
        "device": args.device,
        "preregistration": None if args.preregistration is None else str(args.preregistration.resolve()),
        "exploratory_unpreregistered": bool(args.exploratory_unpreregistered),
        "allow_scene_overlap_for_exploration": bool(args.allow_scene_overlap_for_exploration),
        "allow_v132_frame_checkpoint_for_pipeline_smoke": bool(args.allow_v132_frame_checkpoint_for_pipeline_smoke),
        "skip_fresh_baseline_check": bool(args.skip_fresh_baseline_check),
        "skip_zero_gate_check": bool(args.skip_zero_gate_check),
        "verify_cache_sha256": bool(args.verify_cache_sha256),
        "dry_run": bool(args.dry_run),
        "extra_arbitration_variants": list(args.extra_arbitration_variants),
    }

    if args.dry_run:
        sample_checks = []
        seen_scenes: set[str] = set()
        for row in rows:
            if row["scene_id"] in seen_scenes:
                continue
            seen_scenes.add(row["scene_id"])
            payload = v26.load_payload(row)
            sample_checks.append({"scene": row["scene_id"], **payload_provenance_checks(payload, stage2_sha=stage2_sha, sonata_sha=sonata_sha)})
        report = {
            "schema": E4_SCHEMA + "/dry-run",
            "role": "dry_run_input_validation",
            "evaluation_role": role,
            "confirmatory": role == ROLE_CONFIRMATORY,
            "flags": flags,
            "data": {**data_summary, "scene_source": scene_source, "counts": counts},
            "checkpoints": checkpoints["report"],
            "scene_split": scene_split,
            "preregistration": preregistration,
            "thresholds_source": "preregistration" if preregistration else "default_not_preregistered",
            "first_row_per_scene_cache_provenance": sample_checks,
            "all_sampled_caches_passed": all(item["passed"] for item in sample_checks),
            "gpu_used": False,
        }
        if args.extra_arbitration_variants:
            report["arbitration_variants"] = {name: dict(ARBITRATION_VARIANTS[name]) for name in args.extra_arbitration_variants}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["all_sampled_caches_passed"]:
            raise SystemExit(2)
        return

    model = build_system(args, checkpoints, v26)
    records, timing = evaluate_rows(args, rows, model, v26, stage2_sha=stage2_sha, sonata_sha=sonata_sha)
    model["hook"].remove()
    from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import (
        V183_FRONTIER_MARGIN_THRESHOLD,
        V183_LAST_FORCED_FRONTIER_DECISION_INDEX,
        V183_RULE_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_pretrained_ranker_fusion_v44 import tensor_state_sha256

    system = model["system"]
    integrity = {
        "frozen_mtu3d_state_sha256_after": v26.frozen_module_state_sha256(system.navigation_model),
        "adapter_state_sha256_after": tensor_state_sha256({n: p.detach() for n, p in system.named_parameters() if n.startswith("point_memory_adapter.")}),
    }
    integrity["frozen_mtu3d_state_unchanged"] = integrity["frozen_mtu3d_state_sha256_after"] == model["report"]["frozen_mtu3d_state_sha256_before"]
    integrity["adapter_state_unchanged"] = integrity["adapter_state_sha256_after"] == model["report"]["adapter_state_sha256_before"]

    subsets = {name: summarize_subset(items, replicates=args.bootstrap_replicates, seed=args.seed) for name, items in subset_filters(records).items()}
    result: dict[str, Any] = {
        "schema": E4_SCHEMA,
        "role": role,
        "confirmatory": role == ROLE_CONFIRMATORY,
        "pipeline_smoke_only": bool(checkpoints["report"]["pipeline_smoke_only"]),
        "numbers_meaningful": not bool(checkpoints["report"]["pipeline_smoke_only"]),
        "created_utc": utc_now(),
        "baseline": {
            "definition": "cached raw bare frozen MTU3D logits (baseline_ground_logits / baseline_decision_logits)",
            "rollout_policy": BARE_ROLLOUT_POLICY,
            "baseline_logits_source": BARE_BASELINE_LOGITS_SOURCE,
            "v132_anywhere": False,
            "shared_task_adapter_loaded": False,
            "fresh_adapter_free_forward_reproduces_cache": timing["fresh_baseline_check"],
        },
        "method": {
            "system": "MTU3DPTV3Layer34QualityV182System(point_feature_dim=1088, semantic_feature_dim=768, layer_index=2, attention_rank=64, lora_rank=8, quality_rank=16, quality_hidden_dim=32)",
            "branches": {
                "point_raw": "forward_public_from_local_memory(gate_mode='raw')",
                "point_public": "forward_public_from_local_memory(gate_mode='public'): tanh(score)*Q_recon*has_local_ptv3",
                "point_deployed_v183": (
                    f"apply_v183_active_class_safe_arbitration(public): first {V183_LAST_FORCED_FRONTIER_DECISION_INDEX + 1} decisions baseline; "
                    f"Decision-class agreement; object branch active or frontier margin >= {V183_FRONTIER_MARGIN_THRESHOLD}; decision logits exact baseline"
                ),
            },
            "v183_rule": {
                "schema": V183_RULE_SCHEMA,
                "source": "nav3r.integration.mtu3d_ptv3_active_class_safe_v183.apply_v183_active_class_safe_arbitration",
                "frontier_margin_threshold": float(V183_FRONTIER_MARGIN_THRESHOLD),
                "last_forced_frontier_decision_index": int(V183_LAST_FORCED_FRONTIER_DECISION_INDEX),
                "eligible_subset_matches_v183_first_eligible_index": int(args.minimum_decision_index) == int(V183_LAST_FORCED_FRONTIER_DECISION_INDEX) + 1,
            },
            "ptv3_zero_control": "zero local_backbone_features only (worker apply_candidate_local_control 'ptv3_backbone_zero' == trainer zero_ptv3_backbone)",
            "metrics": "trainer grounding_metrics (teacher-class top1), online_action_metrics (deployed class rule), multi_positive_listwise_loss (NLL of positive set within teacher class), class MRR",
            "teacher_labels_used_for_branch_choice": False,
            "goal_coordinates_used": False,
            "formal_hm3d_validation_touched": False,
        },
        "flags": flags,
        "minimum_decision_index": args.minimum_decision_index,
        "bootstrap": {"replicates": args.bootstrap_replicates, "seed": args.seed},
        "data": {**data_summary, "scene_source": scene_source, "counts": counts, "cache_root": str(args.cache_root.resolve())},
        "checkpoints": checkpoints["report"],
        "scene_split": scene_split,
        "model": model["report"],
        "integrity": integrity,
        "preregistration": preregistration,
        "thresholds": thresholds,
        "thresholds_source": "preregistration" if preregistration else "default_not_preregistered",
        "code_sha256": code_sha256_map(args.project_root),
        "subsets": subsets,
        "timing": timing,
        "environment": {
            "python": platform.python_version(),
            "evaluator_sha256": sha256_file(Path(__file__)),
            "evaluator_path": str(Path(__file__).resolve()),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "records_path": str(args.records_output.resolve()),
    }
    if args.extra_arbitration_variants:
        # Separate block; the preregistered readout above and the verdict below never read it.
        pinned_info = (preregistration or {}).get("arbitration_variants") or {}
        pinned = set(pinned_info.get("preregistered") or [])
        result["variants"] = {
            name: {
                "definition": dict(ARBITRATION_VARIANTS[name]),
                "status": VARIANT_STATUS,
                "affects_preregistered_thresholds_verdict_or_seed_selection": False,
                "reported_alongside": "point_deployed_v183 (the preregistered deployed readout in result.subsets, unchanged)",
                "preregistered_in_variant_list": name in pinned,
                "variant_decision_rule": pinned_info.get("variant_decision_rule"),
                "subsets": {
                    subset: summarize_variant_subset(items, name, replicates=args.bootstrap_replicates, seed=args.seed)
                    for subset, items in subset_filters(records).items()
                },
            }
            for name in args.extra_arbitration_variants
        }
    result["verdict"] = evaluate_thresholds(
        result, thresholds,
        skipped_statistics={
            "fresh_baseline_exact_cached_rate": bool(args.skip_fresh_baseline_check),
            "zero_gate_public_exact_baseline_rate": bool(args.skip_zero_gate_check),
        },
    )
    refuse_existing([args.output, args.markdown, args.records_output])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.records_output.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with args.markdown.open("x", encoding="utf-8") as stream:
        stream.write(markdown_report(result))
    print(markdown_report(result))
    print(json.dumps({"role": role, "output": str(args.output), "markdown": str(args.markdown), "records": str(args.records_output), "verdict": result["verdict"]}, indent=2))


if __name__ == "__main__":
    main()
