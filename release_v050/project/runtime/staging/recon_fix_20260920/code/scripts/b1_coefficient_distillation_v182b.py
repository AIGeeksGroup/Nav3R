#!/usr/bin/env python3
"""B1 decisive offline test: coefficient distillation in the v182b layer-3 write basis.

Bare-frame program (2026-09-19), method-change candidate B1 (rank 8 -> 32).
Question: can the adapter's INPUT predict the label-oracle residual
coefficients in the adapter's own 9-dimensional output basis?  If yes, the
learned rank-8 span is not the bottleneck (keep rank 8); if not, a wider span
is a candidate only when a wider oracle span is both much better AND still
predictable from the input.

What runs (one R0S2 seed per invocation; nothing deployed changes):

* frozen MTU3D + the v182b source/gate system are built EXACTLY as the E4
  evaluator builds them (``evaluate_v182b_offline_gate.build_system``); rows
  are read with the trainer's ``read_labels`` / ``load_decision``; caches must
  be bare (``rollout_policy == frozen_mtu3d_baseline``) and every cached
  baseline must be reproduced bitwise by an adapter-free forward;
* the layer-3 write basis ``B9`` is ``orth([fusion.output_up.weight |
  fusion.rank_value_direction])`` (768 x 9), the definition of diagnosis C
  (``causal_interface.py``); ``random9`` is a seeded random orthonormal 9-span;
  ``full768`` is the unconstrained residual; ``span32`` = ``B9`` + the top
  extra principal directions of the full-768 oracle residuals of TRAINING rows;
* ORACLE (per row, per span): coefficients ``c`` per candidate are optimised
  against the teacher-class multi-positive listwise NLL of the Ground logits
  under the frozen layer 4 + heads (a "tail" forward that is verified to
  reproduce the full forward bitwise on every row), with the write restricted
  to valid candidates that own local PTv3 points and its Frobenius norm capped
  at ``write_norm_fraction`` (3 %) of the layer-3 query norm; 30 projected
  normalized gradient steps, best-NLL iterate (zero included) retained -- the
  exact procedure of diagnosis C (``--oracle-optimizer adam`` is an
  alternative, off by default);
* PREDICTOR: a small MLP from the adapter's per-candidate fused shell context
  (768, before ``output_up``) and the baseline candidate state ``q3`` (768) to
  the oracle coefficients (MSE), trained on TRAINING-scene rows (an inner
  scene holdout picks the epoch), evaluated on the SELECTION scenes only
  (confirmation scenes are never read).  Recovery ratio
  ``R = (Ground_pred - Ground_base) / (Ground_oracle - Ground_base)`` with a
  scene-cluster bootstrap CI.  Controls: ``q3``-only and context-only inputs,
  a constant mean coefficient, the adapter's ACTUAL public write (as deployed,
  and rescaled to the same 3 % budget), ``random9`` and ``span32`` predictors;
* per-row cosines between the adapter's actual public write and the oracle
  writes / the first descent direction (as C did).

The decision rule and every parameter are pinned by ``preregister_b1_test.py``
BEFORE the run; this script refuses to run without a verified preregistration
whose pinned parameters equal the command line.  Labels are used only inside
the oracle objective and for scoring; no label reaches the predictor's input.
No goal coordinates are read.  Formal HM3D validation is never touched.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np


B1_SCHEMA = "nav3r-bare-frame-v182b-b1-coefficient-distillation/v1"
B1_PREREGISTRATION_SCHEMA = "nav3r-bare-frame-v182b-b1-coefficient-distillation-preregistration/v1"
BARE_ROLLOUT_POLICY = "frozen_mtu3d_baseline"
B1_CODE_FILES = (
    "scripts/b1_coefficient_distillation_v182b.py",
    "scripts/preregister_b1_test.py",
)
ORACLE_SPANS = ("span9", "random9", "full768")  # pass 1; span32 is pass 2
PREDICTOR_INPUTS = {
    "context_q3": ("context", "q3"),
    "q3_only": ("q3",),
    "context_only": ("context",),
}
PREDICTOR_ARMS = (
    ("pred_span9", "span9", "context_q3"),
    ("pred_span9_q3_only", "span9", "q3_only"),
    ("pred_span9_context_only", "span9", "context_only"),
    ("pred_random9", "random9", "context_q3"),
    ("pred_span32", "span32", "context_q3"),
)
# Secondary twin of every predicted/constant arm: the same label-free direction
# with its magnitude set to the row's write budget (the oracle spends the
# whole budget; MSE regression shrinks magnitudes when the per-candidate
# signal is weak).  The preregistered verdict uses the as-is arms only.
SCALED_SUFFIX = "_scaled_to_cap"
ALL_PREDICTOR_ARMS = tuple(PREDICTOR_ARMS) + tuple((arm + SCALED_SUFFIX, span, inp) for arm, span, inp in PREDICTOR_ARMS)
CONSTANT_ARMS = (("mean_coef_span9", "span9"), ("mean_coef_span9" + SCALED_SUFFIX, "span9"))
ORACLE_ARMS = ("oracle_span9", "oracle_random9", "oracle_full768", "oracle_span32")
ACTUAL_ARMS = ("actual_public", "actual_public_capped")
RECOVERY_PAIRS = {
    "pred_span9": "oracle_span9",
    "pred_span9_q3_only": "oracle_span9",
    "pred_span9_context_only": "oracle_span9",
    "mean_coef_span9": "oracle_span9",
    "actual_public_capped": "oracle_span9",
    "actual_public": "oracle_span9",
    "pred_random9": "oracle_random9",
    "pred_span32": "oracle_span32",
}
RECOVERY_PAIRS.update({arm + SCALED_SUFFIX: oracle for arm, oracle in list(RECOVERY_PAIRS.items()) if arm.startswith(("pred_", "mean_coef_"))})
METRIC_KEYS = ("class_ground_correct", "global_ground_correct", "nll", "mrr", "action_fixed_decision_correct", "action_new_decision_correct", "decision_argmax_changed")
SUBSETS = ("all", "eligible", "class_object", "class_frontier", "class_object_eligible", "class_frontier_eligible")
DEFAULT_PREDICTOR_SEEDS = (42, 123, 777)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def mean_or_none(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def quantiles(values: Sequence[float]) -> dict[str, float] | None:
    if not len(values):
        return None
    q = np.quantile(np.asarray(values, dtype=np.float64), [0.0, 0.25, 0.5, 0.75, 1.0])
    return {"min": float(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "max": float(q[4]), "mean": float(np.mean(values))}


def read_split_file(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("training_scenes", "selection_scenes", "confirmation_scenes"):
        if not isinstance(payload.get(key), list) or not payload[key]:
            raise ValueError(f"{path}: split file lacks a non-empty {key} list")
    parts = {key: sorted({str(item) for item in payload[key]}) for key in ("training_scenes", "selection_scenes", "confirmation_scenes")}
    if set(parts["training_scenes"]) & set(parts["selection_scenes"]) or set(parts["training_scenes"]) & set(parts["confirmation_scenes"]) or set(parts["selection_scenes"]) & set(parts["confirmation_scenes"]):
        raise ValueError(f"{path}: split partitions overlap")
    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path),
        "schema": payload.get("schema"),
        "partitions": parts,
        "partition_scene_list_sha256": {key: canonical_sha256(value) for key, value in parts.items()},
        "counts": {key: len(value) for key, value in parts.items()},
    }


def b1_code_sha256_map(project_root: Path, evaluator_code_files: Sequence[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in tuple(evaluator_code_files) + B1_CODE_FILES:
        path = Path(project_root) / name
        out[name] = sha256_file(path) if path.is_file() else None
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, required=True, help="staging code root (S); put on sys.path for nav3r/ and scripts/")
    parser.add_argument("--mtu3d-root", type=Path, default=None, help="MTU3D third-party root (default: <project-root>/third_party/MTU3D)")
    parser.add_argument("--stage2-checkpoint", type=Path, required=True, help="original frozen MTU3D stage-2 checkpoint")
    parser.add_argument("--stage2-checkpoint-profile", choices=("ovon", "sg3d", "pretrain_all"), default="ovon")
    parser.add_argument("--sonata-checkpoint", type=Path, required=True, help="frozen Sonata/PTv3 checkpoint (SHA provenance of caches/adapters only)")
    parser.add_argument("--source-checkpoint", type=Path, required=True, help="phase-A best_source_v182b.pt of the evaluated seed")
    parser.add_argument("--gate-checkpoint", type=Path, required=True, help="phase-B best_adapter_v182b.pt of the evaluated seed")
    parser.add_argument("--training-report", type=Path, action="append", default=None, help="training_report.json candidates (matched by adapter_checkpoint_sha256)")
    parser.add_argument("--label", type=Path, action="append", required=True, help="teacher_labels_complete*.jsonl (repeatable)")
    parser.add_argument("--cache-root", type=Path, required=True, help="directory that must contain every training_cache_path")
    parser.add_argument("--scene-split-file", type=Path, required=True, help="explicit scene split JSON (training_scenes / selection_scenes / confirmation_scenes); confirmation scenes are never read")
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96, help="trainer cap (cap_rows_per_scene_episode_balanced) applied per partition; 0 = every row")
    parser.add_argument("--write-norm-fraction", type=float, default=0.03, help="oracle/predicted write Frobenius-norm cap as a fraction of ||q3||_F (diagnosis C rho)")
    parser.add_argument("--oracle-steps", type=int, default=30, help="number of oracle update steps (31 evaluations incl. the zero write, as C)")
    parser.add_argument("--oracle-step-fraction", type=float, default=0.2, help="normalized step length as a fraction of the norm cap (C: radius/5)")
    parser.add_argument("--oracle-optimizer", choices=("projected_normalized_gd", "adam"), default="projected_normalized_gd", help="C's projected normalized gradient descent (default) or projected Adam with the same first-step length")
    parser.add_argument("--span32-extra-directions", type=int, default=23, help="extra principal directions added to the 9-dim basis (span32 = 9 + 23)")
    parser.add_argument("--random-span-dim", type=int, default=9)
    parser.add_argument("--random-span-seed", type=int, default=20260917, help="seed of the random orthonormal control span (C used 20260917)")
    parser.add_argument("--oracle-rows-per-batch", type=int, default=16, help="rows optimised together in one padded forward (padding is masked; every selected write is re-scored unbatched; step-0 logits are checked against the unbatched baseline on every row)")
    parser.add_argument("--predictor-hidden", type=int, default=256)
    parser.add_argument("--predictor-layers", type=int, default=2, help="number of hidden layers of the MLP")
    parser.add_argument("--predictor-epochs", type=int, default=40)
    parser.add_argument("--predictor-lr", type=float, default=1e-3)
    parser.add_argument("--predictor-weight-decay", type=float, default=1e-4)
    parser.add_argument("--predictor-batch-candidates", type=int, default=1024)
    parser.add_argument("--predictor-inner-holdout-scenes", type=int, default=10, help="training scenes held out (by hash) to pick the epoch; never the selection scenes")
    parser.add_argument("--predictor-seeds", type=str, default=",".join(str(s) for s in DEFAULT_PREDICTOR_SEEDS), help="comma-separated predictor init seeds; the primary readout is the MEDIAN seed by R on the primary subset")
    parser.add_argument("--primary-subset", choices=SUBSETS, default="all", help="subset of the selection rows on which the preregistered rule is applied")
    parser.add_argument("--recovery-threshold", type=float, default=0.30)
    parser.add_argument("--span32-oracle-gain-minimum-pp", type=float, default=10.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260919, help="global seed (torch/numpy/bootstrap)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke-rows", type=int, default=0, help=">0: pipeline smoke on at most this many rows per partition (round-robin over scenes); must equal the preregistration's smoke_rows; numbers are not citable")
    parser.add_argument("--preregistration", type=Path, required=True, help="preregistration JSON written by preregister_b1_test.py (required; verified)")
    parser.add_argument("--output-dir", type=Path, required=True, help="output directory (the preregistration must live inside it)")
    parser.add_argument("--tag", type=str, required=True, help="output basename, e.g. seed777 (must be a preregistered seed name)")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="validate inputs, split, checkpoints and preregistration on CPU; print counts; write nothing")
    args = parser.parse_args(argv)
    if args.mtu3d_root is None:
        args.mtu3d_root = args.project_root / "third_party" / "MTU3D"
    if args.maximum_decisions_per_scene < 0 or args.smoke_rows < 0:
        parser.error("row caps must be non-negative")
    if not 0.0 < args.write_norm_fraction < 1.0:
        parser.error("--write-norm-fraction must be in (0, 1)")
    if args.oracle_rows_per_batch < 1:
        parser.error("--oracle-rows-per-batch must be positive")
    if args.oracle_steps < 1 or args.span32_extra_directions < 1 or args.random_span_dim < 1:
        parser.error("oracle steps / span sizes must be positive")
    if args.predictor_layers < 1 or args.predictor_hidden < 1 or args.predictor_epochs < 1 or args.predictor_batch_candidates < 1:
        parser.error("invalid predictor hyperparameters")
    if args.predictor_inner_holdout_scenes < 1:
        parser.error("--predictor-inner-holdout-scenes must be positive")
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    seeds = [int(item) for item in args.predictor_seeds.split(",") if item.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("--predictor-seeds must be a non-empty list of distinct integers")
    args.predictor_seed_list = seeds
    return args


def pinned_parameters(args: argparse.Namespace) -> dict[str, Any]:
    """Every numeric/design parameter that the preregistration must pin."""

    return {
        "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene),
        "write_norm_fraction": float(args.write_norm_fraction),
        "oracle_steps": int(args.oracle_steps),
        "oracle_step_fraction": float(args.oracle_step_fraction),
        "oracle_optimizer": str(args.oracle_optimizer),
        "span32_extra_directions": int(args.span32_extra_directions),
        "random_span_dim": int(args.random_span_dim),
        "random_span_seed": int(args.random_span_seed),
        "oracle_rows_per_batch": int(args.oracle_rows_per_batch),
        "predictor_hidden": int(args.predictor_hidden),
        "predictor_layers": int(args.predictor_layers),
        "predictor_epochs": int(args.predictor_epochs),
        "predictor_lr": float(args.predictor_lr),
        "predictor_weight_decay": float(args.predictor_weight_decay),
        "predictor_batch_candidates": int(args.predictor_batch_candidates),
        "predictor_inner_holdout_scenes": int(args.predictor_inner_holdout_scenes),
        "predictor_seeds": [int(s) for s in args.predictor_seed_list],
        "primary_subset": str(args.primary_subset),
        "recovery_threshold": float(args.recovery_threshold),
        "span32_oracle_gain_minimum_pp": float(args.span32_oracle_gain_minimum_pp),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "seed": int(args.seed),
        "smoke_rows": int(args.smoke_rows),
    }


def refuse_existing(paths: Sequence[Path]) -> None:
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output(s): {existing}")


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def import_helpers(args: argparse.Namespace):
    sys.path[:0] = [str(args.project_root.resolve()), str(args.mtu3d_root.resolve())]
    from scripts import evaluate_v182b_offline_gate as e4  # noqa: E402
    from scripts import train_online_candidate_local_ptv3_mtu3d_v26 as v26  # noqa: E402

    return e4, v26


def smoke_subsample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Round-robin over scenes (sorted) so a smoke still exercises several clusters."""

    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    # deterministic hash order inside a scene so early, middle and late
    # decisions are all exercised (sorted order would pick only index 0-3)
    for scene_rows in by_scene.values():
        scene_rows.sort(key=lambda row: stable_int(f"B1-smoke:{row['episode_identity_sha256']}:{int(row['decision_index'])}"))
    scenes = sorted(by_scene)
    chosen: list[dict[str, Any]] = []
    position = 0
    while len(chosen) < limit and any(position < len(by_scene[s]) for s in scenes):
        for scene in scenes:
            if position < len(by_scene[scene]) and len(chosen) < limit:
                chosen.append(by_scene[scene][position])
        position += 1
    return chosen


def read_rows(args: argparse.Namespace, e4, v26, split: Mapping[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    labels = [path.resolve() for path in args.label]
    all_rows = v26.read_labels(labels, allowed_rollout_policies={BARE_ROLLOUT_POLICY})
    acceptance = e4.bare_row_checks(all_rows, args.cache_root)
    if not acceptance["passed"]:
        raise RuntimeError(f"bare-frame label acceptance failed: {acceptance['checks']}")
    observed = {str(row["scene_id"]) for row in all_rows}
    partitions = split["partitions"]
    missing = {key: sorted(set(value) - observed) for key, value in partitions.items()}
    if missing["training_scenes"] or missing["selection_scenes"]:
        raise RuntimeError(f"split scenes without label rows: {missing}")
    from scripts.train_ptv3_candidate_token_ranker_v43 import cap_rows_per_scene_episode_balanced

    out: dict[str, list[dict[str, Any]]] = {}
    caps: dict[str, Any] = {}
    for name, key in (("training", "training_scenes"), ("selection", "selection_scenes")):
        wanted = set(partitions[key])
        rows = [row for row in all_rows if str(row["scene_id"]) in wanted]
        before = len(rows)
        if args.maximum_decisions_per_scene > 0:
            rows = cap_rows_per_scene_episode_balanced(rows, args.maximum_decisions_per_scene)
        rows.sort(key=lambda row: (str(row["scene_id"]), str(row["episode_identity_sha256"]), int(row["decision_index"])))
        after_cap = len(rows)
        if args.smoke_rows > 0:
            rows = smoke_subsample(rows, args.smoke_rows)
        out[name] = rows
        caps[name] = {"rows_before_cap": before, "rows_after_cap": after_cap, "rows_used": len(rows), "scenes_used": len({str(r["scene_id"]) for r in rows})}
    confirmation = set(partitions["confirmation_scenes"])
    for name, rows in out.items():
        if any(str(row["scene_id"]) in confirmation for row in rows):
            raise RuntimeError(f"{name} rows include confirmation scenes; refusing")
    if set(str(r["scene_id"]) for r in out["training"]) & set(str(r["scene_id"]) for r in out["selection"]):
        raise RuntimeError("training and selection rows share scenes; refusing")
    label_files, label_digest = e4.combined_label_sha256(labels)
    summary = {
        "label_paths": [str(path) for path in labels],
        "teacher_label_file_sha256": label_files,
        "teacher_label_sha256": label_digest,
        "label_acceptance": acceptance,
        "all_label_rows": len(all_rows),
        "all_label_scenes": len(observed),
        "confirmation_scenes_read": False,
        "cap": {"rule": "cap_rows_per_scene_episode_balanced", "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene), **caps},
        "smoke_rows": int(args.smoke_rows),
    }
    return out, summary


def check_checkpoint_split(checkpoints_report: Mapping[str, Any], split: Mapping[str, Any], label_sha256: str) -> dict[str, Any]:
    """The evaluated checkpoints must have been trained on exactly this split and label digest."""

    per: dict[str, Any] = {}
    violations: list[str] = []
    for kind in ("source_checkpoint", "gate_checkpoint"):
        entry = checkpoints_report.get(kind)
        if not entry:
            continue
        report = entry.get("training_report") or {}
        rsplit = report.get("scene_split") or {}
        item = {
            "training_report_found": report.get("path") is not None,
            "training_report_sha256": report.get("sha256"),
            "training_scenes_equal": rsplit.get("training_scenes") == split["partitions"]["training_scenes"],
            "selection_scenes_equal": rsplit.get("selection_scenes") == split["partitions"]["selection_scenes"],
            "confirmation_scenes_equal": rsplit.get("confirmation_scenes") == split["partitions"]["confirmation_scenes"],
            "teacher_label_sha256_matches": entry.get("teacher_label_sha256") == label_sha256,
            "frame": entry.get("frame"),
        }
        for name, ok in item.items():
            if ok is False:
                violations.append(f"{kind}: {name}")
        per[kind] = item
    if violations:
        raise RuntimeError("checkpoint/split consistency failed: " + "; ".join(violations))
    return {"per_checkpoint": per, "passed": True}


def verify_preregistration(args: argparse.Namespace, e4, *, label_sha256: str, split: Mapping[str, Any], checkpoints_report: Mapping[str, Any]) -> dict[str, Any]:
    path = args.preregistration.resolve()
    if path.parent != args.output_dir.resolve():
        raise RuntimeError("the preregistration must live inside --output-dir")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != B1_PREREGISTRATION_SCHEMA:
        raise RuntimeError(f"preregistration schema mismatch: {payload.get('schema')!r}")
    recorded_code = payload.get("code_sha256") or {}
    current_code = b1_code_sha256_map(args.project_root, e4.CODE_FILES)
    code_mismatches = sorted(name for name in set(recorded_code) | set(current_code) if recorded_code.get(name) != current_code.get(name))
    pinned = payload.get("parameters") or {}
    ours = pinned_parameters(args)
    parameter_mismatches = sorted(key for key in set(pinned) | set(ours) if pinned.get(key) != ours.get(key))
    seeds = payload.get("seed_checkpoints") or {}
    source_sha = (checkpoints_report.get("source_checkpoint") or {}).get("sha256")
    gate_sha = (checkpoints_report.get("gate_checkpoint") or {}).get("sha256")
    entry = seeds.get(args.tag)
    seed_ok = bool(entry) and (entry.get("source_checkpoint") or {}).get("sha256") == source_sha and (entry.get("gate_checkpoint") or {}).get("sha256") == gate_sha
    report_ok = True
    if entry:
        for kind in ("source_checkpoint", "gate_checkpoint"):
            pinned_report = ((entry.get(kind) or {}).get("training_report") or {}).get("sha256")
            observed = ((checkpoints_report.get(kind) or {}).get("training_report") or {}).get("sha256")
            if pinned_report is not None and pinned_report != observed:
                report_ok = False
    checks = {
        "test_script_sha256_matches": payload.get("test_script_sha256") == sha256_file(Path(__file__)),
        "code_sha256_matches": not code_mismatches,
        "teacher_label_sha256_matches": payload.get("teacher_label_sha256") == label_sha256,
        "scene_split_file_sha256_matches": (payload.get("scene_split_file") or {}).get("sha256") == split["sha256"],
        "cache_root_matches": payload.get("cache_root") == str(args.cache_root.resolve()),
        "parameters_match": not parameter_mismatches,
        "tag_is_preregistered_seed": bool(entry),
        "evaluated_checkpoints_match_preregistered_seed": seed_ok,
        "training_reports_match_preregistered": report_ok,
        "created_before_run": payload.get("created_before_run") is True,
        "role_matches": (payload.get("role") == ("pipeline_smoke_only" if args.smoke_rows > 0 else "decisive_offline_test")),
    }
    failed = sorted(name for name, ok in checks.items() if not ok)
    if failed:
        raise RuntimeError(f"preregistration verification failed: {failed}; code mismatches: {code_mismatches}; parameter mismatches: {parameter_mismatches}")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "checks": checks,
        "verified": True,
        "role": payload.get("role"),
        "decision_rule": payload.get("decision_rule"),
        "thresholds": payload.get("thresholds"),
        "preregistered_seed_names": sorted(seeds),
        "matched_seed": args.tag,
    }


# --------------------------------------------------------------------------- #
# Model access: layer-3 capture and the frozen tail (layer 4 + heads)
# --------------------------------------------------------------------------- #


class EncoderCapture:
    """Capture what the frozen tail needs: encoder inputs and the layer-3 output."""

    def __init__(self, navigation_model) -> None:
        import torch

        self.torch = torch
        self.nav = navigation_model
        self.encoder = navigation_model.unified_encoder
        layers = self.encoder.unified_encoder
        if len(layers) != 4 or int(getattr(self.encoder, "num_blocks", 1)) != 1:
            raise RuntimeError("B1 requires the one-block four-layer MTU3D encoder")
        if getattr(self.encoder, "use_self_mask", False):
            raise RuntimeError("B1 tail assumes use_self_mask == False (per-layer attention masks are not captured)")
        self.layer3 = layers[2]
        self.layer4 = layers[3]
        self.input_dict = None
        self.pairwise_locs = None
        self.mask_head = None
        self.q3 = None
        self.handles = [
            self.encoder.register_forward_pre_hook(self._pre),
            self.layer3.register_forward_hook(self._post3),
        ]

    def _pre(self, module, args):  # noqa: ANN001
        input_dict, pairwise_locs = args[0], args[1]
        self.mask_head = args[2] if len(args) > 2 else None
        self.input_dict = {key: self._clone(value) for key, value in input_dict.items() if not str(key).startswith("_")}
        self.pairwise_locs = self._clone(pairwise_locs)

    def _post3(self, module, inputs, output):  # noqa: ANN001
        self.q3 = output.detach().clone()

    def _clone(self, value):
        torch = self.torch
        if torch.is_tensor(value):
            return value.detach().clone()
        if isinstance(value, list):
            return [self._clone(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._clone(item) for item in value)
        if isinstance(value, dict):
            return {key: self._clone(item) for key, item in value.items()}
        return value

    def reset(self) -> None:
        self.input_dict = None
        self.pairwise_locs = None
        self.mask_head = None
        self.q3 = None

    def snapshot(self) -> dict[str, Any]:
        if self.input_dict is None or self.q3 is None:
            raise RuntimeError("encoder capture is empty; run a forward first")
        if self.mask_head is not None:
            raise RuntimeError("B1 tail assumes no mask head in the unified encoder")
        return {"input_dict": self.input_dict, "pairwise_locs": self.pairwise_locs, "q3": self.q3}

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def tail_forward(nav, state: Mapping[str, Any], q3_modified, query_pad_masks, *, heads: Sequence[str] = ("ground", "decision")) -> dict[str, Any]:
    """Frozen layer 4 + task heads applied to a (modified) layer-3 output.

    Mirrors ``QueryMaskEncoder.forward`` for i == 3 (no pre-spatial hook, no
    mask head, ``use_self_mask`` False) followed by the head loop of
    ``Query3DVLE.forward``.  The candidate-local adapter is applied AFTER the
    layer-3 module in the original loop, so adding a write to ``q3`` here is
    exactly the adapter's insertion point.  ``heads`` restricts the heads that
    are evaluated (the oracle objective needs only ``ground``); ``query_cls``
    is never consumed by navigation and is skipped.  Batched inputs (B > 1)
    are supported (see ``collate_rows``).
    """

    layer4 = nav.unified_encoder.unified_encoder[3]
    q4 = layer4(q3_modified, state["input_dict"], state["pairwise_locs"], nav3r_pre_spatial_hook=None, nav3r_layer_index=3, nav3r_point_memory=None)
    out: dict[str, Any] = {}
    wanted = set(heads)
    for head in nav.heads:
        if head == "ground" and head in wanted:
            logits = nav.ground_head(q4, query_pad_masks)
            out["ground_logits"] = logits
            out["og3d_logits"] = logits
        elif head == "decision" and head in wanted:
            out["decision_logits"] = nav.decision_head(q4, query_pad_masks)
        elif head in ("ground", "decision", "query_cls"):
            continue
        else:
            raise RuntimeError(f"unknown MTU3D head {head!r}")
    return out


class FusionCapture:
    """Capture the fusion input/output (actual write) of the adapter forward."""

    def __init__(self, fusion) -> None:
        self.fusion = fusion
        self.query_in = None
        self.query_out = None
        self.handle = fusion.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):  # noqa: ANN001
        self.query_in = inputs[0].detach().clone()
        self.query_out = output.detach().clone()

    def remove(self) -> None:
        self.handle.remove()


def orthonormal_basis(matrix, *, tolerance: float = 1e-6):
    """Orthonormal basis of the column span (SVD, as diagnosis C)."""

    import torch

    u, s, _ = torch.linalg.svd(matrix.double(), full_matrices=False)
    rank = int((s > s.max() * tolerance).sum().item())
    return u[:, :rank].to(matrix.dtype).contiguous(), rank, s[:rank].to(matrix.dtype)


def build_bases(system, *, random_dim: int, random_seed: int, device) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    fusion = system.point_memory_adapter.fusion
    raw = torch.cat([fusion.output_up.weight.detach().float(), fusion.rank_value_direction.detach().float()[:, None]], dim=1)  # 768 x 9
    span9, rank9, singular = orthonormal_basis(raw)
    if rank9 != raw.shape[1]:
        raise RuntimeError(f"adapter write basis is rank-deficient: rank {rank9} of {raw.shape[1]} columns")
    generator = torch.Generator(device="cpu").manual_seed(int(random_seed))
    random_raw = torch.randn(raw.shape[0], int(random_dim), generator=generator)
    random_basis = torch.linalg.qr(random_raw)[0].to(device=device, dtype=torch.float32).contiguous()
    bases = {"span9": span9.to(device), "random9": random_basis, "full768": None}
    hidden = int(raw.shape[0])
    report = {
        "definition": "orth([fusion.output_up.weight (768x8) | fusion.rank_value_direction (768x1)]) via SVD, tolerance 1e-6 (diagnosis C causal_interface.py)",
        "hidden_size": hidden,
        "output_up_shape": list(fusion.output_up.weight.shape),
        "rank_value_direction_norm": float(fusion.rank_value_direction.detach().float().norm().item()),
        "output_up_column_norms": [float(v) for v in fusion.output_up.weight.detach().float().norm(dim=0).tolist()],
        "span9_rank": rank9,
        "span9_singular_values": [float(v) for v in singular.tolist()],
        "random_span": {"dim": int(random_dim), "seed": int(random_seed), "method": "QR of CPU torch.randn(768, dim)"},
        "random_span9_overlap_with_span9": float((random_basis.T @ span9.to(device)).norm().item() ** 2 / random_dim),
        "full768": "unconstrained (identity)",
    }
    return bases, report


# --------------------------------------------------------------------------- #
# Oracle optimisation in coefficient space
# --------------------------------------------------------------------------- #


def optimise_oracles(*, tail, q3, mask, bases: Sequence[Any], eps: float, steps: int, step_fraction: float, optimizer: str, loss_fn) -> list[dict[str, Any]]:
    """Per-candidate coefficients c_j (N x K_j) for several independent spans at once.

    For span j: ``delta_j = mask * (c_j @ B_j.T)`` (``B_j`` None -> identity,
    ``c_j`` is N x 768).  All spans are optimised in ONE batched forward of the
    frozen tail (row j of the batch carries ``q3 + delta_j``); the objectives
    are independent, so the gradient of the summed loss w.r.t. ``c_j`` is the
    gradient of span j's own loss.  Each span takes projected normalized
    gradient steps of length ``eps * step_fraction`` and is projected onto the
    Frobenius ball of radius ``eps``; the best-NLL iterate (the zero write
    included) is retained -- diagnosis C's procedure in coefficient space
    (identical iterates for orthonormal bases, up to batched-kernel rounding).
    ``tail(Q)`` maps a [B, N, 768] tensor to ``{"ground_logits": [B, N]}``;
    ``loss_fn`` scores one [1, N] logit row.
    """

    import torch

    n, hidden = q3.shape
    dims = [hidden if basis is None else int(basis.shape[1]) for basis in bases]
    coefs = [torch.zeros(n, k, device=q3.device, dtype=torch.float32) for k in dims]

    def delta_of(coef, basis):
        write = coef if basis is None else coef @ basis.T
        return write * mask

    def losses_of(current):
        stacked = torch.stack([q3 + delta_of(c, b).to(q3.dtype) for c, b in zip(current, bases)], dim=0)
        logits = tail(stacked)["ground_logits"]
        return [loss_fn(logits[j:j + 1]) for j in range(len(bases))]

    best = [c.clone() for c in coefs]
    best_loss = [math.inf] * len(bases)
    best_step = [0] * len(bases)
    initial = [None] * len(bases)
    step_length = float(eps) * float(step_fraction)
    adam = None
    if optimizer == "adam":
        for c in coefs:
            c.requires_grad_(True)
        masked = max(int(mask.sum().item()), 1)
        adam = torch.optim.Adam([{"params": [c], "lr": step_length / math.sqrt(masked * k)} for c, k in zip(coefs, dims)])
    for step in range(int(steps) + 1):
        if optimizer != "adam":
            coefs = [c.detach().requires_grad_(True) for c in coefs]
        losses = losses_of(coefs)
        for j, loss in enumerate(losses):
            value = float(loss.detach())
            if initial[j] is None:
                initial[j] = value
            if value < best_loss[j]:
                best_loss[j] = value
                best[j] = coefs[j].detach().clone()
                best_step[j] = step
        if step == int(steps):
            break
        total = torch.stack(losses).sum()
        if optimizer == "adam":
            adam.zero_grad(set_to_none=True)
            total.backward()
            with torch.no_grad():
                for c in coefs:
                    c.grad.mul_(mask)
                adam.step()
                for c in coefs:
                    c.mul_(mask)
                    c.mul_(torch.clamp(eps / c.norm().clamp_min(1e-12), max=1.0))
        else:
            grads = torch.autograd.grad(total, coefs)
            with torch.no_grad():
                updated = []
                for c, g in zip(coefs, grads):
                    g = g * mask
                    c = c.detach() - step_length * g / g.norm().clamp_min(1e-12)
                    c = c * mask
                    c = c * torch.clamp(eps / c.norm().clamp_min(1e-12), max=1.0)
                    updated.append(c)
                coefs = updated
    results = []
    for j, basis in enumerate(bases):
        coef = best[j].detach()
        delta = delta_of(coef, basis).detach()
        norm = float(delta.norm().item())
        if norm > float(eps) * 1.0001:
            raise RuntimeError(f"oracle write norm {norm} exceeds the cap {eps}")
        if basis is not None:
            back = (delta @ basis) @ basis.T
            if not torch.allclose(delta, back, atol=3e-5, rtol=3e-5):
                raise RuntimeError("oracle write left its span")
        results.append({
            "coefficients": coef,
            "delta": delta,
            "initial_nll": float(initial[j]),
            "selected_nll": float(best_loss[j]),
            "selected_step": int(best_step[j]),
            "write_norm": norm,
        })
    return results


def optimise_oracle(*, tail, q3, mask, basis, eps: float, steps: int, step_fraction: float, optimizer: str, loss_fn) -> dict[str, Any]:
    """Single-span convenience wrapper (``tail`` takes [N, 768] and returns [1, N] logits)."""

    batched = lambda stacked: tail(stacked[0])  # noqa: E731
    return optimise_oracles(tail=batched, q3=q3, mask=mask, bases=[basis], eps=eps, steps=steps, step_fraction=step_fraction, optimizer=optimizer, loss_fn=loss_fn)[0]


def cap_write(delta, mask, eps: float):
    import torch

    delta = delta * mask
    norm = delta.norm().clamp_min(1e-12)
    scale = torch.clamp(eps / norm, max=1.0)
    return delta * scale, float(norm.item()), float(scale.item())


def scale_write_to_cap(delta, mask, eps: float):
    """Same direction, magnitude equal to the row's budget (zero stays zero)."""

    delta = delta * mask
    norm = float(delta.norm().item())
    if norm <= 0.0:
        return delta, 0.0, 0.0
    scale = eps / norm
    return delta * scale, norm, scale


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def arm_metrics(output: Mapping[str, Any], *, batch, targets, baseline, decision_index: int, grounding_metrics, online_action_metrics, listwise_loss, class_reciprocal_rank) -> dict[str, Any]:
    import torch

    ground = grounding_metrics(output["ground_logits"], batch, targets)
    fixed = online_action_metrics(output["ground_logits"], baseline["decision_logits"], batch, targets, decision_index=decision_index)
    fresh = online_action_metrics(output["ground_logits"], output["decision_logits"], batch, targets, decision_index=decision_index)
    return {
        "class_ground_correct": int(ground["class_ground_correct"]),
        "global_ground_correct": int(ground["global_ground_correct"]),
        "class_ground_prediction": int(ground["class_ground_prediction"]),
        "nll": float(listwise_loss(output["ground_logits"], targets).detach().cpu()),
        "mrr": float(class_reciprocal_rank(output["ground_logits"], targets)),
        "action_fixed_decision_correct": int(fixed["online_action_correct"]),
        "candidate_fixed_decision_correct": int(fixed["online_candidate_correct"]),
        "action_new_decision_correct": int(fresh["online_action_correct"]),
        "decision_argmax_changed": int(output["decision_logits"].argmax(dim=-1).item() != baseline["decision_logits"].argmax(dim=-1).item()),
        "ground_logits_exact_baseline": bool(torch.equal(output["ground_logits"], baseline["ground_logits"])),
    }


def cosine(a, b) -> float | None:
    import torch

    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    if float(a.norm()) == 0.0 or float(b.norm()) == 0.0:
        return None
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-12).item())


# --------------------------------------------------------------------------- #
# Per-row pass 1: capture, checks, actual write, pass-1 oracles
# --------------------------------------------------------------------------- #


def capture_rows(args: argparse.Namespace, rows_by_partition: Mapping[str, list[dict[str, Any]]], model: Mapping[str, Any], bases: Mapping[str, Any], e4, v26, *, stage2_sha: str, sonata_sha: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-row capture: bitwise baseline checks, frozen-tail checks, actual write, first gradient."""

    import torch
    from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import grounding_metrics, online_action_metrics

    system = model["system"]
    device = model["device"]
    nav = system.navigation_model
    fusion = system.point_memory_adapter.fusion
    capture = EncoderCapture(nav)
    fusion_capture = FusionCapture(fusion)
    metric_kwargs_static = dict(grounding_metrics=grounding_metrics, online_action_metrics=online_action_metrics, listwise_loss=v26.multi_positive_listwise_loss, class_reciprocal_rank=e4.class_reciprocal_rank)

    # One torch.load per row: load_decision re-reads the payload that the
    # provenance check already loaded, so memoise the last payload by path.
    original_load_payload = v26.load_payload
    memo: dict[str, Any] = {}

    def memo_load_payload(row):  # noqa: ANN001
        key = str(row["training_cache_path"])
        if memo.get("key") != key:
            memo.clear()
            memo["key"] = key
            memo["payload"] = original_load_payload(row)
        return memo["payload"]

    v26.load_payload = memo_load_payload
    states: list[dict[str, Any]] = []
    timing = {"load_s": 0.0, "forward_s": 0.0}
    tail_exact_public_count = 0
    started = time.time()
    total = sum(len(v) for v in rows_by_partition.values())
    position = 0
    span9 = bases["span9"]
    try:
        for partition in ("training", "selection"):
            for row in rows_by_partition[partition]:
                position += 1
                identity = f"{row['episode_identity_sha256']}:{int(row['decision_index'])}"
                t0 = time.time()
                payload = v26.load_payload(row)
                provenance = e4.payload_provenance_checks(payload, stage2_sha=stage2_sha, sonata_sha=sonata_sha)
                if not provenance["passed"]:
                    raise RuntimeError(f"bare cache provenance failed for {row['training_cache_path']}: {provenance['checks']}")
                batch, local, targets, cached = v26.load_decision(row, device)
                memo.clear()
                timing["load_s"] += time.time() - t0
                decision_index = int(row["decision_index"])
                baseline = dict(cached)
                query_pad_masks = batch["query_pad_masks"].bool().clone()

                t0 = time.time()
                with torch.no_grad():
                    capture.reset()
                    fresh = nav(v26.clone_tensors(batch))
                    if not (torch.equal(fresh["ground_logits"], baseline["ground_logits"]) and torch.equal(fresh["decision_logits"], baseline["decision_logits"])):
                        raise RuntimeError(f"cached bare baseline NOT reproduced bitwise by the adapter-free frozen MTU3D forward for {identity}; refusing")
                    state = capture.snapshot()
                    q3 = state["q3"][0]  # N x 768 (pre-adapter layer-3 output)
                    tail_out = tail_forward(nav, state, state["q3"], query_pad_masks)
                    if not (torch.equal(tail_out["ground_logits"], baseline["ground_logits"]) and torch.equal(tail_out["decision_logits"], baseline["decision_logits"])):
                        raise RuntimeError(f"frozen tail (layer 4 + heads) does not reproduce the baseline bitwise for {identity}; refusing")
                    memory = v26.clone_tensors(dict(local))
                    if "goal_category_index" in memory:
                        raise RuntimeError("v182 forbids a learned category embedding")
                    capture.reset()
                    public = system.forward_public_from_local_memory(batch, memory, baseline_output=baseline, gate_mode="public")
                    if not torch.equal(fusion_capture.query_in, state["q3"]):
                        raise RuntimeError(f"fusion input differs from the captured layer-3 output for {identity}")
                    public_write = (fusion_capture.query_out - fusion_capture.query_in)[0].float()
                    context = fusion.last_numeric_tensors["context"][0].detach().float().clone()
                    _, _, content_active = fusion.last_quality_tensors()
                    content_active = content_active[0].bool().clone()
                    gate_audit = fusion.last_gate_audit()
                    tail_public = tail_forward(nav, state, state["q3"] + public_write[None].to(state["q3"].dtype), query_pad_masks)
                    tail_exact_public = bool(torch.equal(tail_public["ground_logits"], public["ground_logits"]))
                    if not torch.allclose(tail_public["ground_logits"].nan_to_num(neginf=-1e30), public["ground_logits"].nan_to_num(neginf=-1e30), atol=1e-3, rtol=1e-4):
                        raise RuntimeError(f"frozen tail applied to q3 + actual public write does not match the adapter forward for {identity}")
                    tail_exact_public_count += int(tail_exact_public)

                valid = batch["query_pad_masks"][0].bool()
                has_points = local["local_point_mask"][0].bool().any(dim=-1) & valid
                mask = has_points.float()[:, None]
                eps = float(args.write_norm_fraction) * float(q3.norm().item())
                metric_kwargs = dict(batch=batch, targets=targets, baseline=baseline, decision_index=decision_index, **metric_kwargs_static)

                # first gradient at the zero write (C's gradient audit)
                zero = torch.zeros_like(q3, requires_grad=True)
                loss0 = v26.multi_positive_listwise_loss(tail_forward(nav, state, (q3 + zero * mask)[None], query_pad_masks, heads=("ground",))["ground_logits"], targets)
                grad0 = (torch.autograd.grad(loss0, zero)[0] * mask).detach()
                grad0_norm = float(grad0.norm().item())
                grad0_in_span9 = float(((grad0 @ span9) @ span9.T).norm().item() / grad0_norm) if grad0_norm > 0 else 0.0

                with torch.no_grad():
                    arms: dict[str, Any] = {"baseline": arm_metrics(baseline, **metric_kwargs)}
                    public_masked = public_write * mask
                    arms["actual_public"] = {**arm_metrics(public, **metric_kwargs), "relative_write_norm": float(public_masked.norm().item()) / max(float(q3.norm().item()), 1e-12)}
                    capped, public_norm, public_scale = cap_write(public_write, mask, eps)
                    out = tail_forward(nav, state, (q3 + capped.to(q3.dtype))[None], query_pad_masks)
                    arms["actual_public_capped"] = {**arm_metrics(out, **metric_kwargs), "relative_write_norm": float(capped.norm().item()) / max(float(q3.norm().item()), 1e-12), "scale_applied": public_scale}
                    in_span9 = (public_masked @ span9) @ span9.T
                    public_norm_value = float(public_masked.norm().item())
                    actual_public_in_span9_fraction = float(in_span9.norm().item()) / public_norm_value if public_norm_value > 0 else None
                timing["forward_s"] += time.time() - t0

                record = {
                    "identity": identity,
                    "scene": str(row["scene_id"]),
                    "episode": str(row["episode_identity_sha256"]),
                    "partition": partition,
                    "decision_index": decision_index,
                    "decision_bucket": e4.decision_bucket(decision_index),
                    "eligible": bool(decision_index >= 4),
                    "teacher_class": "object" if int(row["decision_label"]) == 1 else "frontier",
                    "object_category": row.get("object_category"),
                    "candidate_count": int(valid.sum().item()),
                    "candidate_slots": int(q3.shape[0]),
                    "masked_candidate_count": int(has_points.sum().item()),
                    "positive_count": int(targets["ground_mask"].sum().item()),
                    "positive_with_points_count": int((targets["ground_mask"][0].bool() & has_points).sum().item()),
                    "q3_frobenius_norm": float(q3.norm().item()),
                    "write_norm_cap": eps,
                    "content_active_equals_mask": bool(torch.equal(content_active, has_points)),
                    "gate_audit_public": {key: gate_audit.get(key) for key in ("active_candidate_count", "nonzero_candidate_count", "mean_abs_gate", "mean_reconstruction_quality")},
                    "gradient_audit": {"first_gradient_norm": grad0_norm, "span9_gradient_fraction": grad0_in_span9},
                    "actual_public_in_span9_fraction": actual_public_in_span9_fraction,
                    "cosines": {"public_vs_descent_direction": cosine(public_masked, -grad0)},
                    "arms": arms,
                    "checks": {"fresh_baseline_exact_cached": True, "tail_exact_baseline": True, "tail_exact_actual_public": tail_exact_public, "batched_step0_max_abs_deviation": {}},
                }
                states.append({
                    "record": record,
                    "row": row,
                    "state": state,
                    "query_pad_masks": query_pad_masks,
                    "batch": batch,
                    "targets": targets,
                    "baseline": baseline,
                    "q3": q3.detach(),
                    "context": context,
                    "mask": mask,
                    "eps": eps,
                    "public_write": public_write.detach(),
                    "metric_kwargs": metric_kwargs,
                    "coefficients": {},
                    "deltas": {},
                })
                del payload, local, memory, public, fresh, grad0, zero
                if position % args.progress_every == 0 or position == total:
                    elapsed = time.time() - started
                    print(f"[b1 capture] {position}/{total} rows ({partition}), {elapsed:.0f}s elapsed, {elapsed / position:.2f}s/row", flush=True)
    finally:
        v26.load_payload = original_load_payload
        capture.remove()
        fusion_capture.remove()
    timing["seconds"] = time.time() - started
    timing["tail_exact_actual_public_rate"] = tail_exact_public_count / max(total, 1)
    return states, timing


# --------------------------------------------------------------------------- #
# Row-batched oracle optimisation (padding is masked; results re-scored unbatched)
# --------------------------------------------------------------------------- #


def _pad_rows(tensors: Sequence[Any], length: int, *, fill, repeat: int):
    """Stack [1, L_r, ...] tensors into [len * repeat, length, ...] with ``fill`` padding."""

    import torch

    first = tensors[0]
    trailing = tuple(first.shape[2:])
    out = torch.full((len(tensors) * repeat, length, *trailing), fill, dtype=first.dtype, device=first.device)
    for r, tensor in enumerate(tensors):
        if tensor.shape[0] != 1:
            raise RuntimeError(f"expected a B=1 tensor, got {tuple(tensor.shape)}")
        for j in range(repeat):
            out[r * repeat + j, : tensor.shape[1]] = tensor[0]
    return out


def collate_rows(items: Sequence[Mapping[str, Any]], span_count: int) -> tuple[dict[str, Any], Any, int]:
    """Pad several captured rows to common candidate/memory lengths (masks make padding inert).

    Padded memory tokens get key-padding True (PyTorch semantics, as the
    encoder builds them); padded candidate slots get ``query_pad_masks`` False
    and zero positions, so they never receive attention weight and their
    logits are masked to -inf by the ground head.  Each row is repeated
    ``span_count`` times (row r, span j -> batch index r * span_count + j).
    """

    import torch

    keys = list(items[0]["state"]["input_dict"].keys())
    for item in items:
        if list(item["state"]["input_dict"].keys()) != keys:
            raise RuntimeError("encoder input keys differ across rows; cannot batch")
    input_dict: dict[str, Any] = {}
    for key in keys:
        entries = [item["state"]["input_dict"][key] for item in items]
        if not all(isinstance(entry, (list, tuple)) and len(entry) == 3 for entry in entries):
            raise RuntimeError(f"unexpected encoder input structure for {key!r}")
        container = type(entries[0])
        feats = [entry[0] for entry in entries]
        masks = [entry[1] for entry in entries]
        poss = [entry[2] for entry in entries]
        if any(mask.dim() != 2 for mask in masks):
            raise RuntimeError(f"3-D attention masks for {key!r} are not supported by row batching")
        length = max(int(feat.shape[1]) for feat in feats)
        feat = _pad_rows(feats, length, fill=0.0, repeat=span_count)
        mask = _pad_rows(masks, length, fill=True, repeat=span_count)
        if all(pos is None for pos in poss):
            pos = None
        elif any(pos is None for pos in poss):
            raise RuntimeError(f"mixed None/tensor positions for {key!r}")
        else:
            pos = _pad_rows(poss, length, fill=0.0, repeat=span_count)
        input_dict[key] = container((feat, mask, pos))
    n_max = max(int(item["q3"].shape[0]) for item in items)
    pairwise = torch.zeros((len(items) * span_count, n_max, n_max, int(items[0]["state"]["pairwise_locs"].shape[-1])), dtype=items[0]["state"]["pairwise_locs"].dtype, device=items[0]["q3"].device)
    query_pad = torch.zeros((len(items) * span_count, n_max), dtype=torch.bool, device=items[0]["q3"].device)
    for r, item in enumerate(items):
        n = int(item["q3"].shape[0])
        for j in range(span_count):
            pairwise[r * span_count + j, :n, :n] = item["state"]["pairwise_locs"][0]
            query_pad[r * span_count + j, :n] = item["query_pad_masks"][0]
    return {"input_dict": input_dict, "pairwise_locs": pairwise}, query_pad, n_max


def optimise_oracles_rows(*, nav, items: Sequence[Mapping[str, Any]], bases: Sequence[Any], steps: int, step_fraction: float, optimizer: str, loss_fn) -> list[list[dict[str, Any]]]:
    """Diagnosis-C oracle for several rows x several spans in one padded forward per step.

    Row r, span j: ``delta = mask_r * (c_rj @ B_j.T)`` (``B_j`` None ->
    identity), projected normalized gradient steps of length
    ``eps_r * step_fraction`` inside the Frobenius ball of radius ``eps_r``,
    best-NLL iterate (zero write included).  The objectives are independent
    (padding never receives attention weight), so the gradient of the summed
    loss w.r.t. ``c_rj`` is the gradient of that row/span's own loss.  The
    step-0 logits of every row are compared with its unbatched baseline
    logits (max abs deviation returned; > 1e-3 aborts).  ``loss_fn(logits,
    targets)`` scores one [1, N_r] logit row.
    """

    import torch

    span_count = len(bases)
    collated, query_pad, n_max = collate_rows(items, span_count)
    hidden = int(items[0]["q3"].shape[1])
    dims = [hidden if basis is None else int(basis.shape[1]) for basis in bases]
    device = items[0]["q3"].device
    coefs = [[torch.zeros(int(item["q3"].shape[0]), k, device=device) for k in dims] for item in items]
    eps = [float(item["eps"]) for item in items]

    def delta_of(coef, basis, item):
        write = coef if basis is None else coef @ basis.T
        return write * item["mask"]

    def forward(current):
        rows = []
        for r, item in enumerate(items):
            n = int(item["q3"].shape[0])
            for j, basis in enumerate(bases):
                q = item["q3"] + delta_of(current[r][j], basis, item).to(item["q3"].dtype)
                rows.append(torch.nn.functional.pad(q, (0, 0, 0, n_max - n)))
        stacked = torch.stack(rows, dim=0)
        return tail_forward(nav, collated, stacked, query_pad, heads=("ground",))["ground_logits"]

    def losses_of(logits):
        out = []
        for r, item in enumerate(items):
            n = int(item["q3"].shape[0])
            out.append([loss_fn(logits[r * span_count + j: r * span_count + j + 1, :n], item["targets"]) for j in range(span_count)])
        return out

    best = [[c.clone() for c in row] for row in coefs]
    best_loss = [[math.inf] * span_count for _ in items]
    best_step = [[0] * span_count for _ in items]
    initial = [[None] * span_count for _ in items]
    step0_deviation = [0.0] * len(items)
    adam = None
    if optimizer == "adam":
        groups = []
        for r, item in enumerate(items):
            masked = max(int(item["mask"].sum().item()), 1)
            for j, k in enumerate(dims):
                coefs[r][j].requires_grad_(True)
                groups.append({"params": [coefs[r][j]], "lr": eps[r] * float(step_fraction) / math.sqrt(masked * k)})
        adam = torch.optim.Adam(groups)
    for step in range(int(steps) + 1):
        if optimizer != "adam":
            coefs = [[c.detach().requires_grad_(True) for c in row] for row in coefs]
        logits = forward(coefs)
        if step == 0:
            with torch.no_grad():
                for r, item in enumerate(items):
                    n = int(item["q3"].shape[0])
                    reference = item["baseline"]["ground_logits"][0].nan_to_num(neginf=-1e30)
                    for j in range(span_count):
                        deviation = float((logits[r * span_count + j, :n].detach().nan_to_num(neginf=-1e30) - reference).abs().max().item())
                        step0_deviation[r] = max(step0_deviation[r], deviation)
                    if step0_deviation[r] > 1e-3:
                        raise RuntimeError(f"row-batched frozen tail deviates from the unbatched baseline by {step0_deviation[r]} for {item['record']['identity']}")
        losses = losses_of(logits)
        for r in range(len(items)):
            for j in range(span_count):
                value = float(losses[r][j].detach())
                if initial[r][j] is None:
                    initial[r][j] = value
                if value < best_loss[r][j]:
                    best_loss[r][j] = value
                    best[r][j] = coefs[r][j].detach().clone()
                    best_step[r][j] = step
        if step == int(steps):
            break
        total = torch.stack([loss for row in losses for loss in row]).sum()
        flat = [c for row in coefs for c in row]
        if optimizer == "adam":
            adam.zero_grad(set_to_none=True)
            total.backward()
            with torch.no_grad():
                for r, item in enumerate(items):
                    for j in range(span_count):
                        c = coefs[r][j]
                        c.grad.mul_(item["mask"])
                adam.step()
                for r, item in enumerate(items):
                    for j in range(span_count):
                        c = coefs[r][j]
                        c.mul_(item["mask"])
                        c.mul_(torch.clamp(eps[r] / c.norm().clamp_min(1e-12), max=1.0))
        else:
            grads = torch.autograd.grad(total, flat)
            with torch.no_grad():
                updated = []
                index = 0
                for r, item in enumerate(items):
                    row = []
                    for j in range(span_count):
                        g = grads[index] * item["mask"]
                        index += 1
                        c = coefs[r][j].detach() - eps[r] * float(step_fraction) * g / g.norm().clamp_min(1e-12)
                        c = c * item["mask"]
                        c = c * torch.clamp(eps[r] / c.norm().clamp_min(1e-12), max=1.0)
                        row.append(c)
                    updated.append(row)
                coefs = updated
    results: list[list[dict[str, Any]]] = []
    for r, item in enumerate(items):
        row_results = []
        for j, basis in enumerate(bases):
            coef = best[r][j].detach()
            delta = delta_of(coef, basis, item).detach()
            norm = float(delta.norm().item())
            if norm > eps[r] * 1.0001:
                raise RuntimeError(f"oracle write norm {norm} exceeds the cap {eps[r]}")
            if basis is not None:
                back = (delta @ basis) @ basis.T
                if not torch.allclose(delta, back, atol=3e-5, rtol=3e-5):
                    raise RuntimeError("oracle write left its span")
            row_results.append({
                "coefficients": coef,
                "delta": delta,
                "initial_nll": float(initial[r][j]),
                "selected_nll": float(best_loss[r][j]),
                "selected_step": int(best_step[r][j]),
                "write_norm": norm,
                "batched_step0_max_abs_deviation": step0_deviation[r],
            })
        results.append(row_results)
    return results


def run_oracles(args: argparse.Namespace, states: list[dict[str, Any]], model: Mapping[str, Any], span_names: Sequence[str], bases: Mapping[str, Any], v26, *, label: str) -> dict[str, Any]:
    """Row-batched oracles for ``span_names`` on every state, then unbatched re-scoring."""

    import torch

    nav = model["system"].navigation_model
    started = time.time()
    optimise_seconds = 0.0
    group = int(args.oracle_rows_per_batch)
    for start in range(0, len(states), group):
        items = states[start:start + group]
        t0 = time.time()
        results = optimise_oracles_rows(nav=nav, items=items, bases=[bases[name] for name in span_names], steps=args.oracle_steps, step_fraction=args.oracle_step_fraction, optimizer=args.oracle_optimizer, loss_fn=v26.multi_positive_listwise_loss)
        optimise_seconds += time.time() - t0
        with torch.no_grad():
            for item, row_results in zip(items, results):
                q3 = item["q3"]
                public_masked = item["public_write"] * item["mask"]
                for name, result in zip(span_names, row_results):
                    out = tail_forward(nav, item["state"], (q3 + result["delta"].to(q3.dtype))[None], item["query_pad_masks"])
                    item["record"]["arms"][f"oracle_{name}"] = {**arm_metrics(out, **item["metric_kwargs"]), "initial_nll": result["initial_nll"], "selected_nll": result["selected_nll"], "selected_step": result["selected_step"], "relative_write_norm": result["write_norm"] / max(float(q3.norm().item()), 1e-12)}
                    item["record"]["cosines"][f"public_vs_oracle_{name}"] = cosine(public_masked, result["delta"])
                    item["record"]["checks"]["batched_step0_max_abs_deviation"][name] = result["batched_step0_max_abs_deviation"]
                    item["coefficients"][name] = result["coefficients"]
                    if name == "full768":
                        item["deltas"][name] = result["delta"]
                    if name == "span9":
                        item["record"]["cosines"]["public_coefficients_vs_oracle_span9_coefficients"] = cosine(public_masked @ bases["span9"], result["coefficients"])
                if "span9" in span_names and "full768" in span_names:
                    item["record"]["cosines"]["oracle_span9_vs_oracle_full768"] = cosine(item["coefficients"]["span9"] @ bases["span9"].T * item["mask"], item["deltas"]["full768"])
        done = min(start + group, len(states))
        if (start // group) % max(1, args.progress_every // group) == 0 or done == len(states):
            elapsed = time.time() - started
            print(f"[b1 oracle {label}] {done}/{len(states)} rows, {elapsed:.0f}s elapsed, {elapsed / done:.3f}s/row", flush=True)
    deviations = [item["record"]["checks"]["batched_step0_max_abs_deviation"][name] for item in states for name in span_names]
    return {"seconds": time.time() - started, "optimise_seconds": optimise_seconds, "spans": list(span_names), "rows_per_batch": group, "batched_step0_max_abs_deviation": max(deviations) if deviations else None}


# --------------------------------------------------------------------------- #
# span32 construction
# --------------------------------------------------------------------------- #


def build_span32(states: Sequence[Mapping[str, Any]], span9, *, extra: int, device) -> tuple[Any, dict[str, Any]]:
    import torch

    hidden = int(span9.shape[0])
    moment = torch.zeros(hidden, hidden, device=device, dtype=torch.float64)
    energy_total = 0.0
    energy_span9 = 0.0
    count = 0
    for item in states:
        if item["record"]["partition"] != "training":
            continue
        delta = item["deltas"]["full768"].float()
        keep = item["mask"][:, 0] > 0
        residual = delta[keep]
        if residual.numel() == 0:
            continue
        in_span = (residual @ span9) @ span9.T
        complement = residual - in_span
        moment += complement.double().T @ complement.double()
        energy_total += float((residual ** 2).sum().item())
        energy_span9 += float((in_span ** 2).sum().item())
        count += int(keep.sum().item())
    if count == 0:
        raise RuntimeError("no training candidates to build span32 from")
    eigenvalues, eigenvectors = torch.linalg.eigh(moment)
    order = torch.argsort(eigenvalues, descending=True)
    top = eigenvectors[:, order[:extra]].float()
    combined = torch.cat([span9, top], dim=1)
    q, _ = torch.linalg.qr(combined.double())
    span32 = q.float().contiguous()
    overlap = float((top.T @ span9).norm().item())
    total_complement = float(eigenvalues.clamp_min(0).sum().item())
    explained = float(eigenvalues[order[:extra]].clamp_min(0).sum().item()) / max(total_complement, 1e-12)
    report = {
        "definition": f"span9 + top {extra} eigenvectors of the uncentered second-moment matrix of the span9-complement of the full-768 oracle residuals on TRAINING candidates with local points; QR re-orthonormalised",
        "training_candidates": count,
        "dim": int(span32.shape[1]),
        "full768_oracle_energy_fraction_in_span9": energy_span9 / max(energy_total, 1e-12),
        "extra_directions_explained_fraction_of_complement_energy": explained,
        "top_extra_overlap_with_span9": overlap,
        "eigenvalue_spectrum_top40": [float(v) for v in eigenvalues[order[:40]].tolist()],
        "orthonormality_error": float((span32.T @ span32 - torch.eye(span32.shape[1], device=device)).abs().max().item()),
    }
    return span32, report


# --------------------------------------------------------------------------- #
# Predictors
# --------------------------------------------------------------------------- #


def inner_holdout_scenes(training_scenes: Sequence[str], count: int) -> list[str]:
    ranked = sorted(training_scenes, key=lambda scene: stable_int("B1-inner-holdout:" + scene))
    return sorted(ranked[:count])


def make_mlp(in_dim: int, hidden: int, layers: int, out_dim: int):
    import torch.nn as nn

    modules: list = []
    width = in_dim
    for _ in range(layers):
        modules += [nn.Linear(width, hidden), nn.GELU()]
        width = hidden
    modules.append(nn.Linear(width, out_dim))
    return nn.Sequential(*modules)


def candidate_features(item: Mapping[str, Any], inputs: Sequence[str]):
    import torch

    keep = item["mask"][:, 0] > 0
    parts = []
    for name in inputs:
        parts.append(item[name][keep].float())
    return torch.cat(parts, dim=-1), keep


def train_predictor(args: argparse.Namespace, states: Sequence[Mapping[str, Any]], *, span: str, inputs: Sequence[str], seed: int, holdout: set[str], device) -> dict[str, Any]:
    import torch

    train_x, train_y, val_x, val_y = [], [], [], []
    for item in states:
        if item["record"]["partition"] != "training":
            continue
        x, keep = candidate_features(item, inputs)
        if x.shape[0] == 0:
            continue
        y = item["coefficients"][span][keep].float()
        if item["record"]["scene"] in holdout:
            val_x.append(x)
            val_y.append(y)
        else:
            train_x.append(x)
            train_y.append(y)
    if not train_x or not val_x:
        raise RuntimeError("predictor training needs both inner-train and inner-holdout candidates")
    train_x = torch.cat(train_x)
    train_y = torch.cat(train_y)
    val_x = torch.cat(val_x)
    val_y = torch.cat(val_y)
    x_mean = train_x.mean(dim=0, keepdim=True)
    x_std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    y_scale = float(train_y.pow(2).mean().sqrt().clamp_min(1e-12).item())
    torch.manual_seed(int(seed))
    model = make_mlp(int(train_x.shape[1]), args.predictor_hidden, args.predictor_layers, int(train_y.shape[1])).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.predictor_lr, weight_decay=args.predictor_weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = math.inf
    best_epoch = -1
    curve = []

    def evaluate(x, y) -> float:
        model.eval()
        with torch.no_grad():
            pred = model((x - x_mean) / x_std)
            return float(torch.nn.functional.mse_loss(pred, y / y_scale).item())

    initial_val = evaluate(val_x, val_y)
    zero_val = float((val_y / y_scale).pow(2).mean().item())
    curve.append({"epoch": 0, "inner_val_mse": initial_val, "train_mse": evaluate(train_x, train_y)})
    if initial_val < best_val:
        best_val, best_epoch = initial_val, 0
    for epoch in range(1, int(args.predictor_epochs) + 1):
        model.train()
        order = torch.randperm(train_x.shape[0], generator=generator).to(device)
        for start in range(0, order.numel(), int(args.predictor_batch_candidates)):
            index = order[start:start + int(args.predictor_batch_candidates)]
            optimiser.zero_grad(set_to_none=True)
            pred = model((train_x[index] - x_mean) / x_std)
            loss = torch.nn.functional.mse_loss(pred, train_y[index] / y_scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
        val = evaluate(val_x, val_y)
        curve.append({"epoch": epoch, "inner_val_mse": val, "train_mse": evaluate(train_x, train_y)})
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_scale": y_scale,
        "inputs": list(inputs),
        "span": span,
        "seed": int(seed),
        "report": {
            "span": span,
            "inputs": list(inputs),
            "seed": int(seed),
            "train_candidates": int(train_x.shape[0]),
            "inner_val_candidates": int(val_x.shape[0]),
            "input_dim": int(train_x.shape[1]),
            "output_dim": int(train_y.shape[1]),
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "y_scale_rms": y_scale,
            "best_epoch": best_epoch,
            "best_inner_val_mse_normalised": best_val,
            "inner_val_mse_zero_predictor_normalised": zero_val,
            "inner_val_explained_fraction": 1.0 - best_val / max(zero_val, 1e-12),
            "curve": curve,
        },
    }


def predict_coefficients(predictor: Mapping[str, Any], item: Mapping[str, Any]):
    import torch

    x, keep = candidate_features(item, predictor["inputs"])
    n = item["mask"].shape[0]
    out = torch.zeros(n, predictor["model"][-1].out_features, device=x.device)
    if x.shape[0]:
        with torch.no_grad():
            out[keep] = predictor["model"]((x - predictor["x_mean"]) / predictor["x_std"]) * predictor["y_scale"]
    return out


def evaluate_predictors(args: argparse.Namespace, states: list[dict[str, Any]], model: Mapping[str, Any], bases: Mapping[str, Any], predictors: Mapping[tuple[str, int], Mapping[str, Any]], constants: Mapping[str, Any], e4, v26) -> dict[str, Any]:
    import torch
    from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import grounding_metrics, online_action_metrics

    nav = model["system"].navigation_model
    started = time.time()
    selection = [item for item in states if item["record"]["partition"] == "selection"]
    for item in selection:
        q3 = item["q3"]
        tail = lambda q, s=item["state"], m=item["query_pad_masks"]: tail_forward(nav, s, q[None], m)  # noqa: E731
        metric_kwargs = dict(batch=item["batch"], targets=item["targets"], baseline=item["baseline"], decision_index=item["record"]["decision_index"], grounding_metrics=grounding_metrics, online_action_metrics=online_action_metrics, listwise_loss=v26.multi_positive_listwise_loss, class_reciprocal_rank=e4.class_reciprocal_rank)
        item["record"]["predictor_arms"] = {}
        with torch.no_grad():
            for (arm, span, input_name), seed_map in predictors.items():
                basis = bases[span]
                for seed, predictor in seed_map.items():
                    coef = predict_coefficients(predictor, item)
                    raw_write = coef @ basis.T
                    for suffix, writer in (("", cap_write), (SCALED_SUFFIX, scale_write_to_cap)):
                        delta, raw_norm, scale = writer(raw_write, item["mask"], item["eps"])
                        out = tail(q3 + delta.to(q3.dtype))
                        metrics = arm_metrics(out, **metric_kwargs)
                        metrics["relative_write_norm"] = float(delta.norm().item()) / max(float(q3.norm().item()), 1e-12)
                        metrics["uncapped_relative_write_norm"] = raw_norm / max(float(q3.norm().item()), 1e-12)
                        metrics["cap_scale_applied"] = scale
                        metrics["coefficient_cosine_vs_oracle"] = cosine(coef, item["coefficients"][span])
                        metrics["write_cosine_vs_oracle"] = cosine(delta, (item["coefficients"][span] @ basis.T) * item["mask"])
                        item["record"]["predictor_arms"].setdefault(arm + suffix, {})[str(seed)] = metrics
            for arm, span in CONSTANT_ARMS:
                basis = bases[span]
                coef = constants[span][None, :].expand(item["mask"].shape[0], -1)
                writer = scale_write_to_cap if arm.endswith(SCALED_SUFFIX) else cap_write
                delta, raw_norm, scale = writer(coef @ basis.T, item["mask"], item["eps"])
                out = tail(q3 + delta.to(q3.dtype))
                metrics = arm_metrics(out, **metric_kwargs)
                metrics["relative_write_norm"] = float(delta.norm().item()) / max(float(q3.norm().item()), 1e-12)
                metrics["cap_scale_applied"] = scale
                item["record"]["arms"][arm] = metrics
    return {"seconds": time.time() - started, "selection_rows": len(selection)}


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def subset_of(records: Sequence[Mapping[str, Any]], name: str) -> list[Mapping[str, Any]]:
    if name == "all":
        return list(records)
    if name == "eligible":
        return [r for r in records if r["eligible"]]
    if name.startswith("class_"):
        klass = name.split("_")[1]
        rows = [r for r in records if r["teacher_class"] == klass]
        if name.endswith("_eligible"):
            rows = [r for r in rows if r["eligible"]]
        return rows
    raise ValueError(name)


def arm_values(record: Mapping[str, Any], arm: str, seed: str | None) -> Mapping[str, Any] | None:
    if arm in record.get("arms", {}):
        return record["arms"][arm]
    predictor = record.get("predictor_arms", {}).get(arm)
    if predictor is None:
        return None
    if seed is None:
        return None
    return predictor.get(seed)


def summarise_arm(records: Sequence[Mapping[str, Any]], arm: str, seed: str | None) -> dict[str, Any] | None:
    values = [arm_values(r, arm, seed) for r in records]
    values = [v for v in values if v is not None]
    if not values:
        return None
    out = {"row_count": len(values)}
    for key in METRIC_KEYS:
        out[key + "_mean"] = mean_or_none([float(v[key]) for v in values if key in v])
    for key in ("relative_write_norm", "selected_step", "coefficient_cosine_vs_oracle", "write_cosine_vs_oracle", "cap_scale_applied"):
        items = [float(v[key]) for v in values if v.get(key) is not None]
        if items:
            out[key + "_mean"] = float(np.mean(items))
    return out


def bootstrap_ratio(numerator_by_scene: Mapping[str, float], denominator_by_scene: Mapping[str, float], *, replicates: int, seed: int) -> dict[str, Any]:
    """Scene-cluster percentile bootstrap of a ratio of sums (R = num / den)."""

    scenes = sorted(numerator_by_scene)
    num = np.asarray([numerator_by_scene[s] for s in scenes], dtype=np.float64)
    den = np.asarray([denominator_by_scene[s] for s in scenes], dtype=np.float64)
    estimate = float(num.sum() / den.sum()) if den.sum() > 0 else None
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(scenes), size=(replicates, len(scenes)))
    num_s = num[indices].sum(axis=1)
    den_s = den[indices].sum(axis=1)
    valid = den_s > 0
    samples = num_s[valid] / den_s[valid]
    if samples.size == 0:
        return {"estimate": estimate, "ci95_low": None, "ci95_high": None, "scene_count": len(scenes), "replicates": replicates, "invalid_replicates": int((~valid).sum())}
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"estimate": estimate, "ci95_low": float(low), "ci95_high": float(high), "scene_count": len(scenes), "replicates": int(replicates), "invalid_replicates": int((~valid).sum()), "method": "percentile scene-cluster bootstrap of the ratio of scene sums"}


def paired_delta(records: Sequence[Mapping[str, Any]], treated: str, control: str, *, seed_key: str | None, metric: str, replicates: int, seed: int, scene_cluster_bootstrap) -> dict[str, Any] | None:
    by_scene: dict[str, list[float]] = {}
    for r in records:
        t = arm_values(r, treated, seed_key)
        c = arm_values(r, control, None)
        if t is None or c is None:
            return None
        by_scene.setdefault(r["scene"], []).append(float(t[metric]) - float(c[metric]))
    boot = scene_cluster_bootstrap(by_scene, replicates=replicates, seed=seed, statistic="mean")
    if metric in {"class_ground_correct", "global_ground_correct", "action_fixed_decision_correct", "action_new_decision_correct"}:
        boot["delta_pp"] = {"estimate": 100.0 * boot["estimate"], "ci95_low": 100.0 * boot["ci95_low"], "ci95_high": 100.0 * boot["ci95_high"]}
    return boot


def recovery(records: Sequence[Mapping[str, Any]], arm: str, oracle: str, *, seed_key: str | None, replicates: int, seed: int) -> dict[str, Any] | None:
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    for r in records:
        t = arm_values(r, arm, seed_key)
        o = arm_values(r, oracle, None)
        b = r["arms"]["baseline"]
        if t is None or o is None:
            return None
        num[r["scene"]] = num.get(r["scene"], 0.0) + float(t["class_ground_correct"]) - float(b["class_ground_correct"])
        den[r["scene"]] = den.get(r["scene"], 0.0) + float(o["class_ground_correct"]) - float(b["class_ground_correct"])
    out = bootstrap_ratio(num, den, replicates=replicates, seed=seed)
    out["definition"] = f"R = (Ground_{arm} - Ground_baseline) / (Ground_{oracle} - Ground_baseline), teacher-class top-1, sums over rows"
    return out


def summarise(records: Sequence[Mapping[str, Any]], *, predictor_seeds: Sequence[int], replicates: int, seed: int, scene_cluster_bootstrap) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in SUBSETS:
        rows = subset_of(records, name)
        entry: dict[str, Any] = {"row_count": len(rows), "scene_count": len({r["scene"] for r in rows})}
        if not rows:
            out[name] = entry
            continue
        arms: dict[str, Any] = {}
        for arm in ("baseline",) + ORACLE_ARMS + ACTUAL_ARMS + tuple(a for a, _ in CONSTANT_ARMS):
            summary = summarise_arm(rows, arm, None)
            if summary is not None:
                arms[arm] = summary
        for arm, _, _ in ALL_PREDICTOR_ARMS:
            for s in predictor_seeds:
                summary = summarise_arm(rows, arm, str(s))
                if summary is not None:
                    arms[f"{arm}@seed{s}"] = summary
        entry["arms"] = arms
        deltas: dict[str, Any] = {}
        recoveries: dict[str, Any] = {}
        for arm in ORACLE_ARMS + ACTUAL_ARMS + tuple(a for a, _ in CONSTANT_ARMS):
            if arm not in arms:
                continue
            deltas[f"{arm}_minus_baseline"] = {metric: paired_delta(rows, arm, "baseline", seed_key=None, metric=metric, replicates=replicates, seed=seed, scene_cluster_bootstrap=scene_cluster_bootstrap) for metric in ("class_ground_correct", "nll", "mrr", "action_fixed_decision_correct")}
            if arm in RECOVERY_PAIRS:
                recoveries[arm] = recovery(rows, arm, RECOVERY_PAIRS[arm], seed_key=None, replicates=replicates, seed=seed)
        if "oracle_span32" in arms and "oracle_span9" in arms:
            deltas["oracle_span32_minus_oracle_span9"] = {"class_ground_correct": paired_delta(rows, "oracle_span32", "oracle_span9", seed_key=None, metric="class_ground_correct", replicates=replicates, seed=seed, scene_cluster_bootstrap=scene_cluster_bootstrap)}
        if "oracle_span9" in arms and "oracle_random9" in arms:
            deltas["oracle_span9_minus_oracle_random9"] = {"class_ground_correct": paired_delta(rows, "oracle_span9", "oracle_random9", seed_key=None, metric="class_ground_correct", replicates=replicates, seed=seed, scene_cluster_bootstrap=scene_cluster_bootstrap)}
        for arm, _, _ in ALL_PREDICTOR_ARMS:
            per_seed = {}
            for s in predictor_seeds:
                key = str(s)
                if f"{arm}@seed{s}" not in arms:
                    continue
                per_seed[key] = {
                    "delta_vs_baseline": {metric: paired_delta(rows, arm, "baseline", seed_key=key, metric=metric, replicates=replicates, seed=seed, scene_cluster_bootstrap=scene_cluster_bootstrap) for metric in ("class_ground_correct", "nll", "mrr", "action_fixed_decision_correct")},
                    "recovery": recovery(rows, arm, RECOVERY_PAIRS[arm], seed_key=key, replicates=replicates, seed=seed),
                }
            if per_seed:
                estimates = {k: v["recovery"]["estimate"] for k, v in per_seed.items() if v["recovery"] and v["recovery"]["estimate"] is not None}
                median_seed = None
                if estimates:
                    ordered = sorted(estimates.items(), key=lambda kv: (kv[1], int(kv[0])))
                    median_seed = ordered[(len(ordered) - 1) // 2][0]
                deltas[f"{arm}_minus_baseline"] = {"per_seed": per_seed, "median_seed_by_recovery": median_seed}
                recoveries[arm] = {"per_seed": {k: v["recovery"] for k, v in per_seed.items()}, "median_seed": median_seed, "median": per_seed[median_seed]["recovery"] if median_seed else None, "seed_estimates": estimates}
        entry["deltas"] = deltas
        entry["recovery"] = recoveries
        out[name] = entry
    return out


def distribution_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("public_vs_oracle_span9", "public_vs_oracle_random9", "public_vs_oracle_full768", "public_vs_oracle_span32", "public_vs_descent_direction", "oracle_span9_vs_oracle_full768", "public_coefficients_vs_oracle_span9_coefficients"):
        values = [r["cosines"].get(key) for r in records]
        values = [float(v) for v in values if v is not None]
        out[key] = {**(quantiles(values) or {}), "count": len(values), "positive_fraction": mean_or_none([float(v > 0) for v in values])}
    out["span9_gradient_fraction"] = quantiles([r["gradient_audit"]["span9_gradient_fraction"] for r in records])
    out["first_gradient_norm"] = quantiles([r["gradient_audit"]["first_gradient_norm"] for r in records])
    out["actual_public_relative_write_norm"] = quantiles([r["arms"]["actual_public"]["relative_write_norm"] for r in records])
    out["actual_public_in_span9_fraction"] = quantiles([r["actual_public_in_span9_fraction"] for r in records if r["actual_public_in_span9_fraction"] is not None])
    out["masked_candidate_fraction"] = quantiles([r["masked_candidate_count"] / max(r["candidate_count"], 1) for r in records])
    out["content_active_equals_mask_rate"] = mean_or_none([float(r["content_active_equals_mask"]) for r in records])
    out["positive_with_points_fraction"] = mean_or_none([float(r["positive_with_points_count"] > 0) for r in records])
    return out


def apply_decision_rule(selection_summary: Mapping[str, Any], *, primary_subset: str, recovery_threshold: float, gain_minimum_pp: float) -> dict[str, Any]:
    subset = selection_summary.get(primary_subset) or {}
    rec = subset.get("recovery") or {}
    deltas = subset.get("deltas") or {}

    def median_recovery(arm: str) -> dict[str, Any] | None:
        block = rec.get(arm)
        if not block:
            return None
        return block.get("median")

    r9 = median_recovery("pred_span9")
    r32 = median_recovery("pred_span32")
    gain = ((deltas.get("oracle_span32_minus_oracle_span9") or {}).get("class_ground_correct") or {}).get("delta_pp")
    r9_est = None if not r9 else r9.get("estimate")
    r32_est = None if not r32 else r32.get("estimate")
    gain_est = None if not gain else gain.get("estimate")
    median_seed_32 = (rec.get("pred_span32") or {}).get("median_seed")
    pred32_delta = None
    if median_seed_32:
        pred32_delta = ((((deltas.get("pred_span32_minus_baseline") or {}).get("per_seed") or {}).get(median_seed_32) or {}).get("delta_vs_baseline") or {}).get("class_ground_correct", {}).get("delta_pp")
    keep_rank8 = r9_est is not None and r9_est >= recovery_threshold
    span32_gain_ok = gain_est is not None and gain_est >= gain_minimum_pp
    span32_recovery_ok = r32_est is not None and r32_est >= recovery_threshold
    span32_ci_low_positive = bool(pred32_delta and pred32_delta.get("ci95_low") is not None and pred32_delta["ci95_low"] > 0)
    r9_scaled = median_recovery("pred_span9" + SCALED_SUFFIX)
    r32_scaled = median_recovery("pred_span32" + SCALED_SUFFIX)
    r9_scaled_est = None if not r9_scaled else r9_scaled.get("estimate")
    r32_scaled_est = None if not r32_scaled else r32_scaled.get("estimate")
    scaled_keep = r9_scaled_est is not None and r9_scaled_est >= recovery_threshold
    scaled_propose = (not scaled_keep) and span32_gain_ok and r32_scaled_est is not None and r32_scaled_est >= recovery_threshold

    def f3(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    if keep_rank8:
        verdict = "keep_rank_8"
        reason = f"span9 recovery R = {f3(r9_est)} >= {recovery_threshold}: the adapter's input predicts the oracle coefficients in its own 9-dim span well enough; rank is not the bottleneck"
    elif span32_gain_ok and span32_recovery_ok:
        verdict = "propose_rank_increase_method_change_to_lead"
        reason = f"span9 recovery R = {f3(r9_est)} < {recovery_threshold}, span32 oracle beats span9 oracle by {f3(gain_est)} pp >= {gain_minimum_pp} and span32 recovery R = {f3(r32_est)} >= {recovery_threshold}"
    else:
        verdict = "rank_increase_not_supported"
        reason = f"span9 recovery R = {f3(r9_est)} < {recovery_threshold} and the widened span does not satisfy both conditions (gain {f3(gain_est)} pp >= {gain_minimum_pp}: {span32_gain_ok}; span32 R = {f3(r32_est)} >= {recovery_threshold}: {span32_recovery_ok}); the input->direction mapping, not the rank, is the limiting factor"
    return {
        "primary_subset": primary_subset,
        "rule": (
            f"keep rank 8 if median-seed span9 recovery R >= {recovery_threshold}; otherwise propose rank increase (METHOD change, lead decides) "
            f"only if span32 oracle Ground - span9 oracle Ground >= {gain_minimum_pp} pp AND median-seed span32 recovery R >= {recovery_threshold}; "
            "point estimates decide, CIs are reported; program doc section 8 additionally requires an offline CI lower bound > 0 for any method change to enter"
        ),
        "span9_recovery": r9,
        "span32_recovery": r32,
        "secondary_scaled_to_cap": {
            "note": "same predicted direction, magnitude set to the row budget (label-free); NOT the preregistered verdict input",
            "span9_recovery": r9_scaled,
            "span32_recovery": r32_scaled,
            "verdict_if_scaled_arms_were_used": "keep_rank_8" if scaled_keep else ("propose_rank_increase_method_change_to_lead" if scaled_propose else "rank_increase_not_supported"),
        },
        "span32_minus_span9_oracle_ground_pp": gain,
        "pred_span32_ground_delta_vs_baseline_pp": pred32_delta,
        "conditions": {
            "span9_recovery_at_least_threshold": keep_rank8,
            "span32_oracle_gain_at_least_minimum": span32_gain_ok,
            "span32_recovery_at_least_threshold": span32_recovery_ok,
            "span9_recovery_ci95_low_at_least_threshold": bool(r9 and r9.get("ci95_low") is not None and r9["ci95_low"] >= recovery_threshold),
            "span32_recovery_ci95_low_at_least_threshold": bool(r32 and r32.get("ci95_low") is not None and r32["ci95_low"] >= recovery_threshold),
            "pred_span32_ground_delta_ci95_low_gt_0": span32_ci_low_positive,
        },
        "verdict": verdict,
        "reason": reason,
        "fragile": (keep_rank8 and not bool(r9 and r9.get("ci95_low") is not None and r9["ci95_low"] >= recovery_threshold)) or (verdict == "propose_rank_increase_method_change_to_lead" and not span32_ci_low_positive),
    }


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def fmt_pp(block: Mapping[str, Any] | None) -> str:
    if not block or block.get("estimate") is None:
        return "n/a"
    return f"{block['estimate']:+.1f} [{block['ci95_low']:+.1f}, {block['ci95_high']:+.1f}]"


def fmt_ratio(block: Mapping[str, Any] | None) -> str:
    if not block or block.get("estimate") is None:
        return "n/a"
    if block.get("ci95_low") is None:
        return f"{block['estimate']:.3f}"
    return f"{block['estimate']:.3f} [{block['ci95_low']:.3f}, {block['ci95_high']:.3f}]"


def markdown_report(result: Mapping[str, Any]) -> str:
    lines = [f"# B1 coefficient distillation ({result['role']}) - {result['tag']}", ""]
    lines.append(f"- schema `{result['schema']}`; created {result['created_utc']}; numbers citable: **{result['numbers_meaningful']}**")
    ck = result["checkpoints"]
    lines.append(f"- source `{ck['source_checkpoint']['path']}` (seed {ck['source_checkpoint'].get('seed')}); gate `{ck['gate_checkpoint']['path']}`; frame {ck['frame']}")
    d = result["data"]
    lines.append(f"- rows: training {d['counts']['training']['rows']} ({d['counts']['training']['scenes']} scenes), selection {d['counts']['selection']['rows']} ({d['counts']['selection']['scenes']} scenes); confirmation scenes read: {d['confirmation_scenes_read']}; cap {d['cap']['maximum_decisions_per_scene']}/scene")
    b = result["bases"]
    lines.append(f"- write basis: span9 rank {b['span9_rank']} (output_up 768x8 + rank_value_direction); random9 seed {b['random_span']['seed']}; span32 = span9 + {result['span32']['dim'] - b['span9_rank']} PCs (full768 oracle energy already in span9: {100 * result['span32']['full768_oracle_energy_fraction_in_span9']:.1f} %, extra PCs explain {100 * result['span32']['extra_directions_explained_fraction_of_complement_energy']:.1f} % of the complement)")
    o = result["oracle"]
    lines.append(f"- oracle: {o['optimizer']}, {o['steps']} steps of {o['step_fraction']} x cap, cap = {100 * o['write_norm_fraction']:.0f} % of ||q3||_F, best-NLL iterate (zero included), write restricted to valid candidates with local PTv3 points")
    lines.append(f"- preregistration verified: {result['preregistration']['sha256']}; predictor seeds {result['predictor']['seeds']}, primary readout = median seed by R on subset `{result['decision']['primary_subset']}`")
    lines.append(f"- timing: capture {result['timing']['capture']['seconds']:.0f}s, oracles pass1 {result['timing']['pass1']['seconds']:.0f}s, span32 pass {result['timing']['pass2']['seconds']:.0f}s, predictors {result['timing']['predictors_seconds']:.0f}s, evaluation {result['timing']['evaluation']['seconds']:.0f}s, total {result['timing']['total_seconds']:.0f}s ({result['parameters']['oracle_rows_per_batch']} rows per oracle batch)")
    lines.append("")
    dec = result["decision"]
    lines.append(f"## Verdict: **{dec['verdict']}**{' (fragile: CI does not clear the threshold)' if dec['fragile'] else ''}")
    lines.append("")
    lines.append(f"- {dec['reason']}")
    lines.append(f"- span9 R (median seed): {fmt_ratio(dec['span9_recovery'])}; span32 R: {fmt_ratio(dec['span32_recovery'])}; span32 - span9 oracle Ground: {fmt_pp(dec['span32_minus_span9_oracle_ground_pp'])} pp; pred_span32 Ground vs baseline: {fmt_pp(dec['pred_span32_ground_delta_vs_baseline_pp'])} pp")
    sec = dec["secondary_scaled_to_cap"]
    lines.append(f"- secondary (direction only, magnitude = budget; not the verdict input): span9 R {fmt_ratio(sec['span9_recovery'])}, span32 R {fmt_ratio(sec['span32_recovery'])}; verdict if these were used: {sec['verdict_if_scaled_arms_were_used']}")
    lines.append(f"- rule: {dec['rule']}")
    lines.append("")
    for partition in ("selection", "training"):
        summary = result["summary"][partition]
        lines.append(f"## {partition.capitalize()} rows: oracle and actual-write arms (teacher-class Ground top-1)")
        lines.append("")
        lines.append("| subset | n | scenes | baseline | actual public | actual public capped | oracle span9 | oracle random9 | oracle span32 | oracle full768 | span9 dGround pp [CI] | span32 - span9 pp [CI] | span9 - random9 pp [CI] | NLL base -> span9 -> full768 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
        for name in SUBSETS:
            s = summary.get(name) or {}
            arms = s.get("arms") or {}
            if not arms:
                continue
            g = lambda arm: fmt_pct((arms.get(arm) or {}).get("class_ground_correct_mean"))  # noqa: E731
            deltas = s.get("deltas") or {}
            lines.append(
                f"| {name} | {s['row_count']} | {s['scene_count']} | {g('baseline')} | {g('actual_public')} | {g('actual_public_capped')} | {g('oracle_span9')} | {g('oracle_random9')} | {g('oracle_span32')} | {g('oracle_full768')} | "
                f"{fmt_pp((deltas.get('oracle_span9_minus_baseline') or {}).get('class_ground_correct', {}).get('delta_pp'))} | {fmt_pp((deltas.get('oracle_span32_minus_oracle_span9') or {}).get('class_ground_correct', {}).get('delta_pp'))} | {fmt_pp((deltas.get('oracle_span9_minus_oracle_random9') or {}).get('class_ground_correct', {}).get('delta_pp'))} | "
                f"{(arms.get('baseline') or {}).get('nll_mean', float('nan')):.3f} -> {(arms.get('oracle_span9') or {}).get('nll_mean', float('nan')):.3f} -> {(arms.get('oracle_full768') or {}).get('nll_mean', float('nan')):.3f} |"
            )
        lines.append("")
    summary = result["summary"]["selection"]
    lines.append("## Selection rows: predicted-coefficient writes (never seen by the predictor)")
    lines.append("")
    lines.append("| subset | arm | seed | Ground | dGround pp vs base [CI] | R [CI] | coef cos vs oracle | write rel norm | NLL | MRR |")
    lines.append("|---|---|---|---:|---|---|---:|---:|---:|---:|")
    for name in SUBSETS:
        s = summary.get(name) or {}
        arms = s.get("arms") or {}
        if not arms:
            continue
        rec = s.get("recovery") or {}
        deltas = s.get("deltas") or {}
        for arm, _, _ in ALL_PREDICTOR_ARMS:
            block = rec.get(arm) or {}
            for seed_key, r in (block.get("per_seed") or {}).items():
                a = arms.get(f"{arm}@seed{seed_key}") or {}
                dd = ((deltas.get(f"{arm}_minus_baseline") or {}).get("per_seed") or {}).get(seed_key, {}).get("delta_vs_baseline", {})
                marker = " (median)" if block.get("median_seed") == seed_key else ""
                lines.append(f"| {name} | {arm} | {seed_key}{marker} | {fmt_pct(a.get('class_ground_correct_mean'))} | {fmt_pp((dd.get('class_ground_correct') or {}).get('delta_pp'))} | {fmt_ratio(r)} | {a.get('coefficient_cosine_vs_oracle_mean', float('nan')):.3f} | {a.get('relative_write_norm_mean', float('nan')):.4f} | {a.get('nll_mean', float('nan')):.3f} | {a.get('mrr_mean', float('nan')):.3f} |")
        for arm in ("mean_coef_span9", "mean_coef_span9" + SCALED_SUFFIX, "actual_public_capped", "actual_public"):
            a = arms.get(arm) or {}
            dd = deltas.get(f"{arm}_minus_baseline") or {}
            lines.append(f"| {name} | {arm} | - | {fmt_pct(a.get('class_ground_correct_mean'))} | {fmt_pp((dd.get('class_ground_correct') or {}).get('delta_pp'))} | {fmt_ratio(rec.get(arm))} | - | {a.get('relative_write_norm_mean', float('nan')):.4f} | {a.get('nll_mean', float('nan')):.3f} | {a.get('mrr_mean', float('nan')):.3f} |")
    lines.append("")
    lines.append("## Predictor fits (inner scene holdout of the training partition)")
    lines.append("")
    lines.append("| arm | span | inputs | seed | train cands | holdout cands | best epoch | holdout MSE (norm.) | zero-predictor MSE | explained |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for entry in result["predictor"]["fits"]:
        lines.append(f"| {entry['arm']} | {entry['span']} | {'+'.join(entry['inputs'])} | {entry['seed']} | {entry['train_candidates']} | {entry['inner_val_candidates']} | {entry['best_epoch']} | {entry['best_inner_val_mse_normalised']:.4f} | {entry['inner_val_mse_zero_predictor_normalised']:.4f} | {100 * entry['inner_val_explained_fraction']:.1f} % |")
    lines.append("")
    lines.append("## Actual write vs oracle (all rows)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(result["distributions"]["all"], indent=2))
    lines.append("```")
    lines.append("")
    lines.append(f"Integrity: frozen MTU3D state unchanged {result['integrity']['frozen_mtu3d_state_unchanged']}; adapter state unchanged {result['integrity']['adapter_state_unchanged']}; fresh baseline exact on every row: {result['integrity']['fresh_baseline_exact_every_row']}; frozen tail exact baseline on every row: {result['integrity']['tail_exact_baseline_every_row']}; tail(q3 + actual public write) bitwise equal to the adapter forward: {100 * result['integrity']['tail_exact_actual_public_rate']:.1f} % of rows (allclose enforced on all); row-batched step-0 logits vs unbatched baseline max abs deviation {result['integrity']['batched_step0_max_abs_deviation']:.2e}.")
    lines.append("")
    lines.append("Limits: label-oracle writes are feasibility references, not a deployable model; R measures how much of the oracle's Ground gain a per-candidate MLP from (context, q3) recovers on unseen selection scenes under the same norm budget; the 3 % budget, 30 steps and the listwise NLL objective are inherited from diagnosis C; the selection scenes were used for the v182b checkpoint selection (not for this predictor) and are not confirmation scenes.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.time()
    e4, v26 = import_helpers(args)
    output_dir = args.output_dir.resolve()
    outputs = {
        "json": output_dir / f"{args.tag}.json",
        "markdown": output_dir / f"{args.tag}.md",
        "records": output_dir / f"{args.tag}.records.jsonl",
        "predictors": output_dir / f"{args.tag}.predictors.pt",
    }
    if not args.dry_run:
        refuse_existing(list(outputs.values()))
    split = read_split_file(args.scene_split_file)
    rows_by_partition, data_summary = read_rows(args, e4, v26, split)
    checkpoint_args = SimpleNamespace(
        source_checkpoint=args.source_checkpoint, gate_checkpoint=args.gate_checkpoint, stage2_checkpoint=args.stage2_checkpoint,
        sonata_checkpoint=args.sonata_checkpoint, training_report=args.training_report, allow_v132_frame_checkpoint_for_pipeline_smoke=False,
    )
    checkpoints = e4.load_checkpoint_payloads(checkpoint_args)
    if checkpoints["report"]["pipeline_smoke_only"] or checkpoints["report"]["frame"] != e4.FRAME_BARE:
        raise RuntimeError("B1 requires bare-frame v182b checkpoints")
    if not checkpoints["report"]["gate_loaded"]:
        raise RuntimeError("B1 requires the phase-B gate checkpoint (its public write is compared with the oracle)")
    split_check = check_checkpoint_split(checkpoints["report"], split, data_summary["teacher_label_sha256"])
    preregistration = verify_preregistration(args, e4, label_sha256=data_summary["teacher_label_sha256"], split=split, checkpoints_report=checkpoints["report"])
    role = "pipeline_smoke_only" if args.smoke_rows > 0 else "decisive_offline_test"
    counts = {name: e4.row_counts(rows, 4) for name, rows in rows_by_partition.items()}
    flags = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items() if key != "predictor_seed_list"}
    flags["label"] = [str(p) for p in args.label]
    flags["training_report"] = None if args.training_report is None else [str(p) for p in args.training_report]

    if args.dry_run:
        report = {
            "schema": B1_SCHEMA + "/dry-run",
            "role": role,
            "flags": flags,
            "data": {**data_summary, "counts": counts, "split": {k: v for k, v in split.items() if k != "partitions"}},
            "checkpoints": checkpoints["report"],
            "checkpoint_split_check": split_check,
            "preregistration": preregistration,
            "gpu_used": False,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    import torch

    build_args = SimpleNamespace(device=args.device, seed=args.seed, mtu3d_root=args.mtu3d_root, stage2_checkpoint=args.stage2_checkpoint, stage2_checkpoint_profile=args.stage2_checkpoint_profile)
    model = e4.build_system(build_args, checkpoints, v26)
    model["hook"].remove()  # E4's write probe is not needed here
    # The oracle needs autograd through frozen layer 4 + heads; keep the
    # deterministic setting but do not abort on a backward kernel that lacks a
    # deterministic implementation (forward numerics are unchanged).
    torch.use_deterministic_algorithms(True, warn_only=True)
    system = model["system"]
    device = model["device"]
    from nav3r.integration.mtu3d_ptv3_pretrained_ranker_fusion_v44 import tensor_state_sha256

    bases, basis_report = build_bases(system, random_dim=args.random_span_dim, random_seed=args.random_span_seed, device=device)
    stage2_sha = checkpoints["report"]["stage2_checkpoint_sha256"]
    sonata_sha = checkpoints["report"]["sonata_checkpoint_sha256"]
    states, capture_timing = capture_rows(args, rows_by_partition, model, bases, e4, v26, stage2_sha=stage2_sha, sonata_sha=sonata_sha)
    pass1_timing = run_oracles(args, states, model, ORACLE_SPANS, bases, v26, label="pass1 span9+random9+full768")
    span32, span32_report = build_span32(states, bases["span9"], extra=args.span32_extra_directions, device=device)
    bases = dict(bases)
    bases["span32"] = span32
    pass2_timing = run_oracles(args, states, model, ("span32",), bases, v26, label="pass2 span32")
    for item in states:
        item["deltas"].clear()  # full-768 writes are no longer needed

    training_scenes = sorted({item["record"]["scene"] for item in states if item["record"]["partition"] == "training"})
    holdout = set(inner_holdout_scenes(training_scenes, min(args.predictor_inner_holdout_scenes, max(len(training_scenes) - 1, 1))))
    t0 = time.time()
    predictors: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    fits: list[dict[str, Any]] = []
    for arm, span, input_name in PREDICTOR_ARMS:
        for seed in args.predictor_seed_list:
            predictor = train_predictor(args, states, span=span, inputs=PREDICTOR_INPUTS[input_name], seed=seed, holdout=holdout, device=device)
            predictors.setdefault((arm, span, input_name), {})[seed] = predictor
            fits.append({"arm": arm, **predictor["report"]})
            print(f"[b1 predictor] {arm} seed {seed}: best epoch {predictor['report']['best_epoch']}, holdout MSE {predictor['report']['best_inner_val_mse_normalised']:.4f} (zero {predictor['report']['inner_val_mse_zero_predictor_normalised']:.4f})", flush=True)
    constants: dict[str, Any] = {}
    for _, span in CONSTANT_ARMS:
        stack = torch.cat([item["coefficients"][span][item["mask"][:, 0] > 0] for item in states if item["record"]["partition"] == "training" and item["record"]["scene"] not in holdout])
        constants[span] = stack.mean(dim=0)
    predictors_seconds = time.time() - t0
    evaluation_timing = evaluate_predictors(args, states, model, bases, predictors, constants, e4, v26)

    records = [item["record"] for item in states]
    integrity = {
        "frozen_mtu3d_state_sha256_after": v26.frozen_module_state_sha256(system.navigation_model),
        "adapter_state_sha256_after": tensor_state_sha256({n: p.detach() for n, p in system.named_parameters() if n.startswith("point_memory_adapter.")}),
    }
    integrity["frozen_mtu3d_state_unchanged"] = integrity["frozen_mtu3d_state_sha256_after"] == model["report"]["frozen_mtu3d_state_sha256_before"]
    integrity["adapter_state_unchanged"] = integrity["adapter_state_sha256_after"] == model["report"]["adapter_state_sha256_before"]
    integrity["fresh_baseline_exact_every_row"] = all(r["checks"]["fresh_baseline_exact_cached"] for r in records)
    integrity["tail_exact_baseline_every_row"] = all(r["checks"]["tail_exact_baseline"] for r in records)
    integrity["tail_exact_actual_public_rate"] = capture_timing["tail_exact_actual_public_rate"]
    integrity["batched_step0_max_abs_deviation"] = max(v for v in (pass1_timing["batched_step0_max_abs_deviation"], pass2_timing["batched_step0_max_abs_deviation"]) if v is not None)
    if not (integrity["frozen_mtu3d_state_unchanged"] and integrity["adapter_state_unchanged"]):
        raise RuntimeError("frozen state drifted during the B1 run")

    summary = {
        partition: summarise([r for r in records if r["partition"] == partition], predictor_seeds=args.predictor_seed_list, replicates=args.bootstrap_replicates, seed=args.seed, scene_cluster_bootstrap=e4.scene_cluster_bootstrap)
        for partition in ("training", "selection")
    }
    decision = apply_decision_rule(summary["selection"], primary_subset=args.primary_subset, recovery_threshold=args.recovery_threshold, gain_minimum_pp=args.span32_oracle_gain_minimum_pp)
    result = {
        "schema": B1_SCHEMA,
        "role": role,
        "tag": args.tag,
        "numbers_meaningful": role == "decisive_offline_test",
        "created_utc": utc_now(),
        "purpose": "B1 decisive offline test: can the adapter input predict the label-oracle residual coefficients in the adapter's 9-dim layer-3 write span? Diagnostic only; nothing deployed changes.",
        "flags": flags,
        "parameters": pinned_parameters(args),
        "data": {**data_summary, "counts": counts, "split": {k: v for k, v in split.items() if k != "partitions"}, "confirmation_scenes_read": False, "inner_holdout_scenes": sorted(holdout)},
        "checkpoints": checkpoints["report"],
        "checkpoint_split_check": split_check,
        "preregistration": preregistration,
        "model": model["report"],
        "bases": basis_report,
        "span32": span32_report,
        "oracle": {
            "optimizer": args.oracle_optimizer,
            "steps": int(args.oracle_steps),
            "step_fraction": float(args.oracle_step_fraction),
            "write_norm_fraction": float(args.write_norm_fraction),
            "objective": "trainer multi_positive_listwise_loss (teacher-class multi-positive listwise NLL of Ground logits) under the frozen tail (layer 4 + heads)",
            "mask": "valid candidates whose local PTv3 neighbourhood is non-empty (query_valid & local_point_mask.any)",
            "best_iterate_rule": "lowest NLL over the zero write and every iterate (as diagnosis C)",
            "tail": f"layer 4 + ground/decision heads applied to the captured layer-3 output; verified bitwise against the full baseline forward on every row and allclose against the adapter forward for q3 + actual public write; oracles are optimised {args.oracle_rows_per_batch} rows x all spans per padded ground-only forward (padding masked; step-0 logits of every row checked against its unbatched baseline, max abs deviation recorded); final metrics of every selected write come from an unbatched forward",
        },
        "predictor": {
            "inputs": {name: list(values) for name, values in PREDICTOR_INPUTS.items()},
            "architecture": f"MLP {args.predictor_layers} x {args.predictor_hidden} GELU, per-candidate, inputs standardised by training statistics, targets divided by their training RMS, MSE, AdamW lr {args.predictor_lr} wd {args.predictor_weight_decay}, batch {args.predictor_batch_candidates} candidates, {args.predictor_epochs} epochs, best inner-holdout epoch",
            "seeds": [int(s) for s in args.predictor_seed_list],
            "inner_holdout_scenes": sorted(holdout),
            "arms": [{"arm": arm, "span": span, "inputs": list(PREDICTOR_INPUTS[name])} for arm, span, name in PREDICTOR_ARMS],
            "constant_arms": [{"arm": arm, "span": span, "definition": "mean training oracle coefficient applied to every masked candidate, capped"} for arm, span in CONSTANT_ARMS],
            "predicted_write_norm_rule": "primary arms: delta = mask * (c_hat @ B^T), scaled DOWN to the row's cap when it exceeds it, never scaled up; secondary '_scaled_to_cap' twins: the same direction with magnitude set to the row's cap (label-free); the verdict uses the primary arms only",
            "fits": fits,
        },
        "summary": summary,
        "distributions": {"all": distribution_stats(records), "training": distribution_stats([r for r in records if r["partition"] == "training"]), "selection": distribution_stats([r for r in records if r["partition"] == "selection"])},
        "decision": decision,
        "integrity": integrity,
        "timing": {"capture": capture_timing, "pass1": pass1_timing, "pass2": pass2_timing, "predictors_seconds": predictors_seconds, "evaluation": evaluation_timing, "total_seconds": time.time() - started},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "hostname": platform.node(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "records_path": str(outputs["records"]),
        "labels_used_for_predictor_input": False,
        "goal_coordinates_used": False,
        "formal_hm3d_validation_touched": False,
        "deployed_model_changed": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with outputs["records"].open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    torch.save({
        "schema": B1_SCHEMA + "/predictors",
        "tag": args.tag,
        "bases": {name: (None if value is None else value.detach().cpu()) for name, value in bases.items()},
        "predictors": {f"{arm}@seed{seed}": {"state_dict": {k: v.detach().cpu() for k, v in p["model"].state_dict().items()}, "x_mean": p["x_mean"].cpu(), "x_std": p["x_std"].cpu(), "y_scale": p["y_scale"], "inputs": p["inputs"], "span": p["span"]} for (arm, _, _), seeds in predictors.items() for seed, p in seeds.items()},
        "constants": {name: value.detach().cpu() for name, value in constants.items()},
    }, outputs["predictors"])
    result["output_sha256"] = {"records": sha256_file(outputs["records"]), "predictors": sha256_file(outputs["predictors"])}
    with outputs["json"].open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with outputs["markdown"].open("x", encoding="utf-8") as stream:
        stream.write(markdown_report(result))
    print(json.dumps({
        "output": str(outputs["json"]),
        "role": role,
        "verdict": decision["verdict"],
        "span9_recovery": decision["span9_recovery"],
        "span32_recovery": decision["span32_recovery"],
        "span32_minus_span9_oracle_ground_pp": decision["span32_minus_span9_oracle_ground_pp"],
        "selection_all_ground": {arm: (summary["selection"]["all"]["arms"].get(arm) or {}).get("class_ground_correct_mean") for arm in ("baseline", "actual_public", "actual_public_capped", "oracle_span9", "oracle_random9", "oracle_span32", "oracle_full768", "mean_coef_span9")},
        "total_seconds": result["timing"]["total_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
