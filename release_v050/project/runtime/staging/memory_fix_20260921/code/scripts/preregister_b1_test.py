#!/usr/bin/env python3
"""Write the preregistration of the B1 coefficient-distillation decisive test.

Run this BEFORE ``b1_coefficient_distillation_v182b.py``; that script refuses
to run without it and refuses any command line whose pinned parameters differ.
Frozen in one JSON, before any oracle or predictor number exists:

* the decision rule and thresholds (program doc section 8 as approved by the
  lead on 2026-09-19): keep rank 8 if the median-seed span9 recovery ratio
  R >= 0.30; otherwise a rank increase is PROPOSED to the lead as a METHOD
  change only if the span32 oracle beats the span9 oracle by >= 10 pp Ground
  AND the span32 recovery R >= 0.30 (point estimates; CIs reported; the
  program's general clause additionally asks for an offline CI lower bound
  > 0 before any method change enters);
* SHA256 of both B1 scripts and of every code module the E4 evaluator pins
  (``CODE_FILES``), of every label file (and the trainer's digest of digests),
  of the scene-split file (training / selection / confirmation scene-list
  digests and counts), the cache root;
* every design parameter of the test (row cap, write-norm fraction, oracle
  steps/step/optimizer, span sizes, random-span seed, predictor architecture
  and optimisation, inner holdout, predictor seeds, primary subset, bootstrap
  replicates, global seed, smoke row count);
* the SHA256 of each candidate seed's source/gate checkpoints and of the
  training report beside each checkpoint, with a precheck that the report's
  scene split equals the split file and that the seed was trained on the
  same label digest.

No data row, cache tensor or model output is read here (training reports are
read as JSON only); nothing about the outcome can leak into the rule.  A smoke
preregistration (``--smoke-rows > 0``) pins the same design with the role
``pipeline_smoke_only``; its numbers are never citable.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence


B1_PREREGISTRATION_SCHEMA = "nav3r-bare-frame-v182b-b1-coefficient-distillation-preregistration/v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, required=True, help="staging code root (S)")
    parser.add_argument("--label", type=Path, action="append", required=True, help="teacher_labels_complete*.jsonl (repeatable)")
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--scene-split-file", type=Path, required=True, help="explicit scene split JSON (training/selection/confirmation)")
    parser.add_argument("--seed-checkpoint", action="append", default=[], help="NAME=SOURCE_PT,GATE_PT for each candidate seed (repeatable, at least one)")
    parser.add_argument("--training-report", type=Path, action="append", default=[], help="training_report.json candidates (matched by adapter_checkpoint_sha256)")
    # design parameters (must equal the test script's command line; defaults mirror the test script)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--write-norm-fraction", type=float, default=0.03)
    parser.add_argument("--oracle-steps", type=int, default=30)
    parser.add_argument("--oracle-step-fraction", type=float, default=0.2)
    parser.add_argument("--oracle-optimizer", choices=("projected_normalized_gd", "adam"), default="projected_normalized_gd")
    parser.add_argument("--span32-extra-directions", type=int, default=23)
    parser.add_argument("--random-span-dim", type=int, default=9)
    parser.add_argument("--random-span-seed", type=int, default=20260917)
    parser.add_argument("--oracle-rows-per-batch", type=int, default=16)
    parser.add_argument("--predictor-hidden", type=int, default=256)
    parser.add_argument("--predictor-layers", type=int, default=2)
    parser.add_argument("--predictor-epochs", type=int, default=40)
    parser.add_argument("--predictor-lr", type=float, default=1e-3)
    parser.add_argument("--predictor-weight-decay", type=float, default=1e-4)
    parser.add_argument("--predictor-batch-candidates", type=int, default=1024)
    parser.add_argument("--predictor-inner-holdout-scenes", type=int, default=10)
    parser.add_argument("--predictor-seeds", type=str, default="42,123,777")
    parser.add_argument("--primary-subset", type=str, default="all")
    parser.add_argument("--recovery-threshold", type=float, default=0.30)
    parser.add_argument("--span32-oracle-gain-minimum-pp", type=float, default=10.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--smoke-rows", type=int, default=0, help=">0 pins a pipeline smoke (role pipeline_smoke_only; numbers never citable)")
    parser.add_argument("--experiment-id", type=str, default="B1")
    parser.add_argument("--note", type=str, default=None)
    parser.add_argument("--output", type=Path, required=True, help="new preregistration JSON inside the future --output-dir (must not exist)")
    args = parser.parse_args(argv)
    if not args.seed_checkpoint:
        parser.error("at least one --seed-checkpoint NAME=SOURCE,GATE is required")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    sys.path[:0] = [str(args.project_root.resolve())]
    from scripts.evaluate_v182b_offline_gate import CODE_FILES, combined_label_sha256, locate_training_report  # noqa: E402
    from scripts.b1_coefficient_distillation_v182b import (  # noqa: E402
        B1_PREREGISTRATION_SCHEMA as TEST_SCHEMA,
        B1_SCHEMA,
        SUBSETS,
        b1_code_sha256_map,
        parse_args as test_parse_args,
        pinned_parameters,
        read_split_file,
    )

    if TEST_SCHEMA != B1_PREREGISTRATION_SCHEMA:
        raise RuntimeError("test/preregistration schema drift")
    if args.primary_subset not in SUBSETS:
        raise ValueError(f"--primary-subset must be one of {SUBSETS}")
    labels = [path.resolve() for path in args.label]
    for path in labels:
        if not path.is_file():
            raise FileNotFoundError(path)
    label_files, label_digest = combined_label_sha256(labels)
    split = read_split_file(args.scene_split_file)
    # Pin the parameters through the TEST script's own parser so both sides
    # agree byte-for-byte on names, types and defaults.
    test_args = test_parse_args([
        "--project-root", str(args.project_root), "--stage2-checkpoint", "/dev/null", "--sonata-checkpoint", "/dev/null",
        "--source-checkpoint", "/dev/null", "--gate-checkpoint", "/dev/null", "--label", str(labels[0]), "--cache-root", str(args.cache_root),
        "--scene-split-file", str(args.scene_split_file), "--preregistration", str(args.output), "--output-dir", str(args.output.parent), "--tag", "x",
        "--maximum-decisions-per-scene", str(args.maximum_decisions_per_scene), "--write-norm-fraction", repr(args.write_norm_fraction),
        "--oracle-steps", str(args.oracle_steps), "--oracle-step-fraction", repr(args.oracle_step_fraction), "--oracle-optimizer", args.oracle_optimizer,
        "--span32-extra-directions", str(args.span32_extra_directions), "--random-span-dim", str(args.random_span_dim), "--random-span-seed", str(args.random_span_seed), "--oracle-rows-per-batch", str(args.oracle_rows_per_batch),
        "--predictor-hidden", str(args.predictor_hidden), "--predictor-layers", str(args.predictor_layers), "--predictor-epochs", str(args.predictor_epochs),
        "--predictor-lr", repr(args.predictor_lr), "--predictor-weight-decay", repr(args.predictor_weight_decay), "--predictor-batch-candidates", str(args.predictor_batch_candidates),
        "--predictor-inner-holdout-scenes", str(args.predictor_inner_holdout_scenes), "--predictor-seeds", args.predictor_seeds, "--primary-subset", args.primary_subset,
        "--recovery-threshold", repr(args.recovery_threshold), "--span32-oracle-gain-minimum-pp", repr(args.span32_oracle_gain_minimum_pp),
        "--bootstrap-replicates", str(args.bootstrap_replicates), "--seed", str(args.seed), "--smoke-rows", str(args.smoke_rows),
    ])
    parameters = pinned_parameters(test_args)

    seed_checkpoints: dict[str, Any] = {}
    violations: list[str] = []
    for spec in args.seed_checkpoint:
        if "=" not in spec:
            raise ValueError(f"--seed-checkpoint expects NAME=SOURCE,GATE: {spec}")
        name, paths = spec.split("=", 1)
        parts = [Path(item) for item in paths.split(",") if item]
        if not name or name in seed_checkpoints or len(parts) != 2:
            raise ValueError(f"--seed-checkpoint expects a distinct NAME and exactly two paths: {spec}")
        entry: dict[str, Any] = {}
        for kind, path in zip(("source_checkpoint", "gate_checkpoint"), parts):
            resolved = path.resolve()
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
            sha = sha256_file(resolved)
            report = locate_training_report(resolved, sha, args.training_report)
            rsplit = report.get("scene_split") or {}
            precheck = {
                "training_report_found": report.get("path") is not None,
                "training_scenes_equal_split_file": rsplit.get("training_scenes") == split["partitions"]["training_scenes"],
                "selection_scenes_equal_split_file": rsplit.get("selection_scenes") == split["partitions"]["selection_scenes"],
                "confirmation_scenes_equal_split_file": rsplit.get("confirmation_scenes") == split["partitions"]["confirmation_scenes"],
                "teacher_label_sha256_matches": report.get("teacher_label_sha256") == label_digest,
                "reference_frame": report.get("reference_frame"),
                "seed": report.get("seed"),
            }
            for key, ok in precheck.items():
                if ok is False:
                    violations.append(f"{name}/{kind}: {key}")
            entry[kind] = {"path": str(resolved), "sha256": sha, "training_report": report, "precheck": precheck}
        seed_checkpoints[name] = entry
    if violations:
        raise RuntimeError("seed checkpoint precheck failed: " + "; ".join(violations))
    identities = [entry["gate_checkpoint"]["sha256"] for entry in seed_checkpoints.values()]
    if len(set(identities)) != len(identities):
        raise ValueError("--seed-checkpoint entries must name distinct gate checkpoints")

    code_sha256 = b1_code_sha256_map(args.project_root, CODE_FILES)
    test_script = args.project_root / "scripts" / "b1_coefficient_distillation_v182b.py"
    thresholds = {
        "recovery_threshold": float(args.recovery_threshold),
        "span32_oracle_gain_minimum_pp": float(args.span32_oracle_gain_minimum_pp),
        "primary_subset": args.primary_subset,
        "recovery_statistic": "R = (Ground_pred - Ground_base) / (Ground_oracle - Ground_base), teacher-class top-1 Ground on the SELECTION scenes, median predictor seed by R, scene-cluster percentile bootstrap CI of the ratio of scene sums",
    }
    payload = {
        "schema": B1_PREREGISTRATION_SCHEMA,
        "program": "bare_frame_program_20260918",
        "experiment_id": args.experiment_id,
        "role": "pipeline_smoke_only" if args.smoke_rows > 0 else "decisive_offline_test",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "created_before_run": True,
        "purpose": (
            "B1 decisive offline test (method-change candidate rank 8 -> 32): can the v182b adapter's input (fused shell context + "
            "baseline candidate state) predict the label-oracle residual coefficients in the adapter's own 9-dim layer-3 write span? "
            "Diagnostic only; nothing deployed changes; confirmation scenes are never read"
        ),
        "decision_rule": (
            f"keep rank 8 if median-seed span9 recovery R >= {float(args.recovery_threshold)} on subset '{args.primary_subset}' of the selection rows; "
            f"otherwise PROPOSE a rank increase to the lead as a METHOD change only if (span32 oracle Ground - span9 oracle Ground) >= {float(args.span32_oracle_gain_minimum_pp)} pp "
            f"AND median-seed span32 recovery R >= {float(args.recovery_threshold)}; point estimates decide, CIs are reported alongside; "
            "program doc section 8 additionally requires the offline decisive CI lower bound > 0 before any method change enters; "
            "every method change is flagged explicitly to the lead (user instruction 2026-09-19)"
        ),
        "thresholds": thresholds,
        "test_script": {"path": str(test_script.resolve()), "sha256": code_sha256.get("scripts/b1_coefficient_distillation_v182b.py"), "output_schema": B1_SCHEMA},
        "test_script_sha256": code_sha256.get("scripts/b1_coefficient_distillation_v182b.py"),
        "preregistration_script_sha256": code_sha256.get("scripts/preregister_b1_test.py"),
        "code_sha256": code_sha256,
        "label_paths": [str(path) for path in labels],
        "teacher_label_file_sha256": label_files,
        "teacher_label_sha256": label_digest,
        "cache_root": str(args.cache_root.resolve()),
        "scene_split_file": {key: value for key, value in split.items() if key != "partitions"},
        "partitions_used": {"training": "training_scenes (oracle + predictor training; inner holdout by scene hash picks the epoch)", "selection": "selection_scenes (evaluation only)", "confirmation": "NEVER READ"},
        "parameters": parameters,
        "design": {
            "baseline": "cached raw bare frozen MTU3D logits, reproduced bitwise by an adapter-free forward on every row",
            "write_basis": "orth([fusion.output_up.weight (768x8) | fusion.rank_value_direction]) = span9 (diagnosis C definition); random9 = seeded QR of randn; full768 = unconstrained; span32 = span9 + top principal directions of the span9-complement of full768 oracle residuals on TRAINING candidates",
            "oracle": f"{args.oracle_optimizer}, {args.oracle_steps} steps of {args.oracle_step_fraction} x cap, cap {args.write_norm_fraction} x ||q3||_F, teacher-class multi-positive listwise NLL under the frozen tail (layer 4 + heads), write only on valid candidates with local PTv3 points, best-NLL iterate incl. zero (diagnosis C)",
            "predictor": f"per-candidate MLP {args.predictor_layers} x {args.predictor_hidden} GELU from standardised inputs to oracle coefficients / training RMS, MSE, AdamW lr {args.predictor_lr} wd {args.predictor_weight_decay}, batch {args.predictor_batch_candidates} candidates, {args.predictor_epochs} epochs, epoch picked on {args.predictor_inner_holdout_scenes} inner-holdout training scenes; seeds {args.predictor_seeds}; predicted write scaled down to the row cap, never up",
            "arms": "pred_span9 (context+q3), pred_span9_q3_only, pred_span9_context_only, pred_random9, pred_span32, mean_coef_span9, actual_public (as deployed), actual_public_capped, oracle_{span9,random9,span32,full768}; secondary '_scaled_to_cap' twins of every predicted/constant arm (same label-free direction, magnitude set to the row budget) are reported but never enter the verdict",
            "oracle_batching": f"{args.oracle_rows_per_batch} rows x all spans per padded frozen-tail forward; padding masked; step-0 logits checked against the unbatched baseline per row; every selected write re-scored unbatched",
            "cosines": "actual public write vs oracle span9/random9/full768/span32 writes and vs the first descent direction; span9 fraction of the first gradient",
        },
        "seed_checkpoints": seed_checkpoints,
        "formal_hm3d_validation_touched": False,
        "labels_used_for_predictor_input": False,
        "goal_coordinates_used": False,
        "deployed_model_changed": False,
        "note": args.note,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "preregistration_sha256": sha256_file(args.output),
        "role": payload["role"],
        "test_script_sha256": payload["test_script_sha256"],
        "teacher_label_sha256": label_digest,
        "scene_split_file_sha256": split["sha256"],
        "partition_counts": split["counts"],
        "seed_checkpoints": sorted(seed_checkpoints),
        "parameters": parameters,
        "code_files_pinned": sum(1 for value in code_sha256.values() if value),
    }, indent=2))


if __name__ == "__main__":
    main()
