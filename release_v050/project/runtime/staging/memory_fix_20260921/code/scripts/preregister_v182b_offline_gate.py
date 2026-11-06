#!/usr/bin/env python3
"""Write the E4 preregistration for the bare-frame offline gate evaluation.

Run this BEFORE any confirmation-scene evaluation.  It freezes, in one JSON:

* the acceptance thresholds applied by ``evaluate_v182b_offline_gate.py``
  (net rescue-harm scene-cluster CI lower bound > 0 AND teacher-class Ground
  top1 delta >= +1.0 pp on decision_index >= minimum; semantic Top1 delta
  >= -1 pp is N/A offline; Decision logits unchanged on 100% of rows; PTv3-zero
  bitwise equal to the bare baseline on every row; step-0 zero-gate public
  branch bitwise equal to the baseline on every row; fresh adapter-free MTU3D
  forward reproduces every cached baseline bitwise; deploy the MEDIAN seed by
  net rescue);
* SHA256 of the evaluator, of every label file (and the trainer's
  digest-of-digests), of the scene list, of every reused code module
  (``CODE_FILES`` of the evaluator), the cache root and the row-selection rule
  (``--maximum-decisions-per-scene``);
* the SHA256 of each candidate seed's source/gate checkpoints and of the
  training report found beside each checkpoint, together with a scene-split
  precheck (the scene list must be a subset of every seed's declared
  confirmation scenes, disjoint from its training/selection scenes, and the
  seed must have been trained on the same label digest);
* optionally (``--extra-arbitration-variants`` + ``--variant-decision-rule``)
  the list of candidate arbitration-rule variants the evaluator may report
  ALONGSIDE the deployed readout and the lead's free-text decision rule for
  judging them.  Variants are exploratory candidate method changes: they
  never enter the thresholds, the verdict or the seed selection, and in the
  confirmatory role the evaluator refuses any variant not pinned here.

The evaluator verifies all of these and applies these thresholds when it is
given ``--preregistration``; the confirmatory role requires it and requires a
non-empty seed set.  No data row, cache tensor or model output is read here:
the script never touches GPU, MTU3D, or caches (training reports are read as
JSON only), so nothing about the outcome can leak into the thresholds.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence


PREREGISTRATION_SCHEMA = "nav3r-bare-frame-v182b-offline-gate-preregistration/v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project-root", type=Path, required=True, help="staging code root (S)")
    parser.add_argument(
        "--evaluator", type=Path, default=None,
        help="path of evaluate_v182b_offline_gate.py (default: <project-root>/scripts/evaluate_v182b_offline_gate.py)",
    )
    parser.add_argument("--label", type=Path, action="append", required=True, help="teacher_labels_complete*.jsonl (repeatable)")
    parser.add_argument("--cache-root", type=Path, required=True, help="decision cache root the evaluation will be restricted to (verified by the evaluator)")
    parser.add_argument("--scenes", type=str, required=True, help="JSON list file, JSON dict read at --scenes-key, or inline comma-separated ids")
    parser.add_argument("--scenes-key", type=str, default="confirmation_scenes")
    parser.add_argument("--minimum-decision-index", type=int, default=4)
    parser.add_argument(
        "--maximum-decisions-per-scene", type=int, default=0,
        help="row-selection rule pinned for the evaluator (0 = every row of the requested scenes; >0 = trainer's balanced per-scene cap)",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--ground-delta-minimum-pp", type=float, default=1.0)
    parser.add_argument(
        "--seed-checkpoint", action="append", default=[],
        help=(
            "NAME=SOURCE_PT[,GATE_PT] for each candidate seed (repeatable); SHA256 of each checkpoint and of the "
            "training_report.json beside it (matched by adapter_checkpoint_sha256) is recorded and the scene-split "
            "precheck is run against that report. Required for a confirmatory evaluation"
        ),
    )
    parser.add_argument(
        "--training-report", type=Path, action="append", default=[],
        help="additional training_report.json candidates for the seed checkpoints (matched by adapter_checkpoint_sha256)",
    )
    parser.add_argument(
        "--skip-scene-split-precheck", action="store_true",
        help="record instead of refuse scene-split precheck failures (pipeline smoke with historical checkpoints only)",
    )
    parser.add_argument(
        "--extra-arbitration-variants", type=str, default=None,
        help=(
            "comma-separated arbitration-rule variants (names known to the evaluator's ARBITRATION_VARIANTS, e.g. "
            "object_only) that the evaluator may report alongside the deployed readout; default none. Requires "
            "--variant-decision-rule"
        ),
    )
    parser.add_argument(
        "--variant-decision-rule", type=str, default=None,
        help=(
            "free text pinning, BEFORE evaluation, how the lead will judge the arbitration variants (e.g. which subset, "
            "statistic and CI rule decide whether the tweak is adopted for a later, separately preregistered confirmation); "
            "recorded verbatim as variant_decision_rule. Required with --extra-arbitration-variants"
        ),
    )
    parser.add_argument("--experiment-id", type=str, default="E4")
    parser.add_argument("--note", type=str, default=None)
    parser.add_argument("--output", type=Path, required=True, help="new preregistration JSON (must not exist)")
    args = parser.parse_args(argv)
    if args.evaluator is None:
        args.evaluator = args.project_root / "scripts" / "evaluate_v182b_offline_gate.py"
    if args.minimum_decision_index < 0 or args.bootstrap_replicates < 1 or args.maximum_decisions_per_scene < 0:
        parser.error("invalid minimum decision index, row cap or bootstrap replicate count")
    requested = [item.strip() for item in (args.extra_arbitration_variants or "").split(",") if item.strip()]
    args.extra_arbitration_variants = list(dict.fromkeys(requested))
    if args.extra_arbitration_variants and not (args.variant_decision_rule or "").strip():
        parser.error("--extra-arbitration-variants requires --variant-decision-rule (pin how the variants will be judged)")
    if args.variant_decision_rule is not None and not args.extra_arbitration_variants:
        parser.error("--variant-decision-rule requires --extra-arbitration-variants")
    return args


def checkpoint_entry(path: Path, *, explicit_reports: Sequence[Path], locate) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    sha = sha256_file(resolved)
    report = locate(resolved, sha, explicit_reports)
    return {"path": str(resolved), "sha256": sha, "training_report": report}


def scene_split_precheck(scenes: Sequence[str], seed_checkpoints: dict[str, Any], label_digest: str) -> dict[str, Any]:
    requested = set(scenes)
    per_seed: dict[str, Any] = {}
    violations: list[str] = []
    for name, entry in seed_checkpoints.items():
        for kind in ("source_checkpoint", "gate_checkpoint"):
            ckpt = entry.get(kind)
            if not ckpt:
                continue
            report = ckpt.get("training_report") or {}
            split = report.get("scene_split") or {}
            confirmation = split.get("confirmation_scenes")
            training = set(split.get("training_scenes") or [])
            selection = set(split.get("selection_scenes") or [])
            item = {
                "training_report_found": report.get("path") is not None,
                "requested_subset_of_confirmation": None if confirmation is None else requested <= set(confirmation),
                "requested_overlap_training": sorted(requested & training),
                "requested_overlap_selection": sorted(requested & selection),
                "teacher_label_sha256_matches": report.get("teacher_label_sha256") == label_digest,
                "reference_frame": report.get("reference_frame"),
            }
            key = f"{name}/{kind}"
            if not item["training_report_found"]:
                violations.append(f"{key}: no training report with adapter_checkpoint_sha256 == checkpoint SHA")
            else:
                if confirmation is None:
                    violations.append(f"{key}: training report declares no confirmation_scenes")
                elif not item["requested_subset_of_confirmation"]:
                    violations.append(f"{key}: scene list is not a subset of the declared confirmation_scenes")
                if item["requested_overlap_training"]:
                    violations.append(f"{key}: scene list overlaps training scenes {item['requested_overlap_training']}")
                if item["requested_overlap_selection"]:
                    violations.append(f"{key}: scene list overlaps selection scenes {item['requested_overlap_selection']}")
                if not item["teacher_label_sha256_matches"]:
                    violations.append(f"{key}: trained on a different label digest ({report.get('teacher_label_sha256')})")
            per_seed[key] = item
    return {"performed": True, "per_checkpoint": per_seed, "violations": violations, "passed": not violations}


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    sys.path[:0] = [str(args.project_root.resolve())]
    from scripts.evaluate_v182b_offline_gate import (  # noqa: E402
        ARBITRATION_VARIANTS,
        CODE_FILES,
        DEFAULT_THRESHOLDS,
        E4_SCHEMA,
        PREREGISTRATION_SCHEMA as EVALUATOR_PREREGISTRATION_SCHEMA,
        ROLE_CONFIRMATORY,
        code_sha256_map,
        combined_label_sha256,
        load_scene_list,
        locate_training_report,
    )

    if EVALUATOR_PREREGISTRATION_SCHEMA != PREREGISTRATION_SCHEMA:
        raise RuntimeError("evaluator/preregistration schema drift")
    unknown_variants = [name for name in args.extra_arbitration_variants if name not in ARBITRATION_VARIANTS]
    if unknown_variants:
        raise ValueError(f"unknown arbitration variant(s) {unknown_variants}; the evaluator supports {sorted(ARBITRATION_VARIANTS)}")
    labels = [path.resolve() for path in args.label]
    for path in labels:
        if not path.is_file():
            raise FileNotFoundError(path)
    label_files, label_digest = combined_label_sha256(labels)
    scenes, scene_source = load_scene_list(args.scenes, args.scenes_key)
    thresholds = json.loads(json.dumps(DEFAULT_THRESHOLDS))
    thresholds["class_ground_top1_delta_pp_at_least_1"]["minimum_pp"] = float(args.ground_delta_minimum_pp)
    thresholds["class_ground_top1_delta_pp_at_least_1"]["rule"] = f">= {float(args.ground_delta_minimum_pp)}"
    seed_checkpoints: dict[str, Any] = {}
    for spec in args.seed_checkpoint:
        if "=" not in spec:
            raise ValueError(f"--seed-checkpoint expects NAME=SOURCE[,GATE]: {spec}")
        name, paths = spec.split("=", 1)
        if not name or name in seed_checkpoints:
            raise ValueError(f"--seed-checkpoint names must be non-empty and distinct: {spec}")
        parts = [Path(item) for item in paths.split(",") if item]
        if not 1 <= len(parts) <= 2:
            raise ValueError(f"--seed-checkpoint expects one or two paths: {spec}")
        entry = {"source_checkpoint": checkpoint_entry(parts[0], explicit_reports=args.training_report, locate=locate_training_report)}
        if len(parts) == 2:
            entry["gate_checkpoint"] = checkpoint_entry(parts[1], explicit_reports=args.training_report, locate=locate_training_report)
        seed_checkpoints[name] = entry
    identities = [
        (entry.get("gate_checkpoint") or entry["source_checkpoint"])["sha256"] for entry in seed_checkpoints.values()
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("--seed-checkpoint entries must name distinct checkpoints")
    if seed_checkpoints:
        precheck = scene_split_precheck(scenes, seed_checkpoints, label_digest)
        if not precheck["passed"] and not args.skip_scene_split_precheck:
            raise RuntimeError("scene-split precheck failed: " + "; ".join(precheck["violations"]))
        precheck["enforced"] = not args.skip_scene_split_precheck
    else:
        precheck = {"performed": False, "reason": "no --seed-checkpoint given", "passed": None, "enforced": False}
    code_sha256 = code_sha256_map(args.project_root)
    evaluator_sha256 = sha256_file(args.evaluator)
    if code_sha256.get("scripts/evaluate_v182b_offline_gate.py") not in (None, evaluator_sha256):
        raise RuntimeError("--evaluator differs from <project-root>/scripts/evaluate_v182b_offline_gate.py")
    payload = {
        "schema": PREREGISTRATION_SCHEMA,
        "program": "bare_frame_program_20260918",
        "experiment_id": args.experiment_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "created_before_confirmation_evaluation": True,
        "purpose": (
            "one-shot offline evaluation of bare-frame v182 source/gate checkpoints on an explicit "
            "confirmation scene list of bare-policy on-policy decision caches; thresholds fixed before any "
            "confirmation-scene output exists"
        ),
        "baseline": {
            "definition": "bare frozen MTU3D cached raw logits, re-derived bitwise by an adapter-free frozen MTU3D forward",
            "rollout_policy": "frozen_mtu3d_baseline",
            "v132_anywhere": False,
        },
        "expected_evaluation_role": ROLE_CONFIRMATORY,
        "evaluator": {"path": str(args.evaluator.resolve()), "sha256": evaluator_sha256, "output_schema": E4_SCHEMA},
        "evaluator_sha256": evaluator_sha256,
        "label_paths": [str(path) for path in labels],
        "teacher_label_file_sha256": label_files,
        "teacher_label_sha256": label_digest,
        "cache_root": str(args.cache_root.resolve()),
        "scene_list": {**scene_source, "scenes": scenes},
        "minimum_decision_index": int(args.minimum_decision_index),
        "eligible_subset": f"decision_index >= {int(args.minimum_decision_index)}",
        "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene),
        "row_selection_rule": (
            "every row of the requested scenes" if args.maximum_decisions_per_scene == 0
            else f"cap_rows_per_scene_episode_balanced({int(args.maximum_decisions_per_scene)})"
        ),
        "bootstrap": {
            "replicates": int(args.bootstrap_replicates),
            "seed": int(args.seed),
            "method": "percentile scene-cluster paired bootstrap of deployed minus baseline",
        },
        "primary_comparison": "point_deployed_v183_minus_baseline",
        "thresholds": thresholds,
        "seed_selection_rule": (
            "deploy the MEDIAN seed by net rescue (rescue - harm) count on the eligible subset; "
            "ties broken by class Ground delta then seed id; lower median for an even seed count; "
            "implemented by evaluate_v182b_offline_gate.py --aggregate-seed-outputs --preregistration <this file>, "
            "which requires the aggregated outputs to be exactly this seed set"
        ),
        "seed_checkpoints": seed_checkpoints,
        "scene_split_precheck": precheck,
        "extra_arbitration_variants": list(args.extra_arbitration_variants),
        "arbitration_variants": {name: dict(ARBITRATION_VARIANTS[name]) for name in args.extra_arbitration_variants},
        "variant_decision_rule": args.variant_decision_rule,
        "variant_readout_role": (
            "exploratory candidate-method-change readout reported by evaluate_v182b_offline_gate.py "
            "--extra-arbitration-variants ALONGSIDE the preregistered deployed (point_deployed_v183) readout; variants "
            "never enter the thresholds, the verdict or the seed selection; in the confirmatory role the evaluator "
            "refuses any variant not listed in extra_arbitration_variants"
        ),
        "code_sha256": code_sha256,
        "formal_hm3d_validation_touched": False,
        "teacher_labels_used_for_branch_choice": False,
        "goal_coordinates_used": False,
        "note": args.note,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "preregistration_sha256": sha256_file(args.output),
        "evaluator_sha256": evaluator_sha256,
        "teacher_label_sha256": label_digest,
        "scene_count": len(scenes),
        "scene_list_sha256": scene_source["scene_list_sha256"],
        "maximum_decisions_per_scene": int(args.maximum_decisions_per_scene),
        "seed_checkpoints": sorted(seed_checkpoints),
        "scene_split_precheck_passed": precheck.get("passed"),
        "code_files_pinned": sum(1 for value in code_sha256.values() if value),
        "extra_arbitration_variants": list(args.extra_arbitration_variants),
        "variant_decision_rule_pinned": bool(args.variant_decision_rule),
    }, indent=2))


if __name__ == "__main__":
    main()
