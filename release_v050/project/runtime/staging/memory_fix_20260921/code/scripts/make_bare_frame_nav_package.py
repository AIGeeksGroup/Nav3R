#!/usr/bin/env python3
"""Generate a bare_frame navigation experiment package (E5 66-panel or E6 paired-sequential 983).

The package is a NEW directory R/publication/bare_e5_panel66_<date>_<rev>/ (or
bare_e6_paired983_<date>_<rev>/) holding the run66/run983-style scheduler
(``run_panel.py``: GPUs 5/6/7 only, >= 24 GiB free, <= 2 point jobs per GPU,
resource-only placement, STOP_REQUEST), the per-arm worker wrapper
(``worker_entry.py``: asserts task_adapter is None at every decision and logs
a per-decision audit), the matched write-off control, ``preflight.py``
(unittest + preregistration freeze), ``analyze_e5.py`` / ``analyze_e6.py``,
``package_config.json`` and ``preregistration_draft.json``.

Arms (E5, selectable with --arms):
  bare              reuse the E1 bare-MTU3D records (never re-run)
  nav3r_new         v182b bare adapter + v183 arbitration, no task adapter
  nav3r_new_no_v183 v182b bare adapter, no arbitration, no task adapter
  writeoff_new      nav3r_new with the layer3->4 write forced to zero (WriteControl)
  ptv3_zero_new     candidate-local control ptv3_backbone_zero (+v183)
  raw_rgbd_new      candidate-local control raw_rgbd_ptv3 (+v183)
E6 arms: bare (E1 records) vs nav3r_new.

``--dry-run`` prints exactly what would be written (and, with ``--run-tests``,
generates the package into a temporary directory and runs the package's
preflight unit tests there) without creating the publication directory.
Nothing is ever launched by this script.

E5 exact-bare control gates (round 2, reviewer finding on cross-process noise):
  * PRIMARY (hard, exact): every decision of writeoff_new / ptv3_zero_new is
    bitwise equal to the native bare MTU3D output inside the E5 process
    (wrapper audit rows: final_ground_exact_native and
    final_decision_exact_native; 100 % audit coverage).  This is what the
    write-off / PTv3-zero controls actually prove.
  * SECONDARY (hard, tolerance): StopSR025 of those arms vs the E1 bare records
    on the same identities within ``--exact-bare-tolerance-pp``.  E1 was produced
    by a different process/policy path and E1's own preregistration tolerates
    3.0 pp between bare runs, so the tolerance is NOT defaulted: it must be
    given explicitly together with ``--exact-bare-tolerance-basis`` (e.g. the
    E1-vs-prior-bare noise floor measured by
    ``bare_frame_package/measure_bare_noise_floor.py``) and is frozen into the
    preregistration.  ``--dry-run`` without it prints TO_BE_PREREGISTERED.

``--exploratory`` (2026-09-19, lead-approved, NOT confirmatory): E5X panel from
EXPLORATORY best-seed provenance (build_v182b_deployment_provenance.py
--exploratory-seed ...).  Directory bare_e5x_panel66_<date>_<rev>, role
``exploratory_best_seed_panel``, default arms bare / nav3r_new / writeoff_new /
ptv3_zero_new (nav3r_new_no_v183 and raw_rgbd_new optional), GPUs 4-7 (GPU 4 cap
1 point job, others 2), >= 24 GiB free.  The integrity gates stay HARD (bitwise
native audit of writeoff_new / ptv3_zero_new, exact-bare tolerance vs E1); the
E5 efficacy screening rule (§5: nav3r_new - bare StopSR@0.25 <= -3 pp -> stop)
is recorded but NON-binding; the preregistration says the panel cannot support
any claim and exists only to decide whether to continue; the launcher runs with
OBJECTNAV_V182B_EXPLORATORY=1 and every record / audit row carries
exploratory_best_seed=true.  Exploratory provenance is refused without the flag
and confirmatory provenance is refused with it.

Decision-change gate mode (E3_DECISIONS r5, 2026-09-19): the package mirrors the
provenance's ``decision_change_gate_mode``.  ``hard`` (default; every
confirmatory package): the E5 online Decision gate stays "point-branch Decision
argmax != native Decision argmax at decision index >= 4 in <= 2 % of decisions".
``descriptive`` (exploratory provenance only; refused without --exploratory):
the online Decision gate becomes ``final_decision_exact_native == 100 %`` of the
audited decisions of every v183 arm (the audit field the wrapper already
records), and the point-branch disagreement rate is recorded descriptively
(from the audit rows once they exist; the offline value from the mechanism
report is frozen into the preregistration as the reference), never enforced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

S = Path(__file__).resolve().parents[1]
R_DEFAULT = S.parents[2]  # .../runtime
TEMPLATES = S / "scripts" / "bare_frame_package"
TEMPLATE_FILES = ("run_panel.py", "worker_entry.py", "writeoff_control.py", "preflight.py", "analyze_e5.py", "analyze_e6.py", "record_checks.py", "measure_bare_noise_floor.py")
WRITE_RULE_DATE_TOKEN = "20260919"  # remote write rule: new dirs must be named bare_*<token>*
CODE_FILES = (
    "scripts/mtu3d_objectnav_worker.py",
    "scripts/run_mtu3d_objectnav_ab.py",
    "scripts/run_objectnav_v26_eval_h100.sh",
    "nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py",
    "nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py",
    "nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py",
)
ORIGIN_SELECTIONS = "staging/objectnav_v187_v189_v191_cpl_20260901/selections"
E1_ROOT = "publication/bare_e1_full983_20260918_r1"

ARM_SPECS = {
    "bare": dict(runs=False, policy="mtu3d_baseline", point_control="none", v183=False, shared_audit=False, write_disabled=False,
                 expect_exact_bare=True, description="bare frozen MTU3D, E1 records reused (no task adapter, no point branch, no arbitration)"),
    "nav3r_new": dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="none", v183=True, shared_audit=True, write_disabled=False,
                      expect_exact_bare=False, description="Nav3R-new: v182b bare adapter (layer3->4 candidate-local PTv3, quality gate) + v183 arbitration on the native bare baseline; no task adapter"),
    "nav3r_new_no_v183": dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="none", v183=False, shared_audit=True, write_disabled=False,
                              expect_exact_bare=False, description="Nav3R-new without v183 arbitration (point branch published directly); no task adapter"),
    "writeoff_new": dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="none", v183=True, shared_audit=True, write_disabled=True,
                         expect_exact_bare=True, description="matched control: full Nav3R-new chain but the layer3->4 write is forced to zero (WriteControl); must equal bare"),
    "ptv3_zero_new": dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="ptv3_backbone_zero", v183=True, shared_audit=False, write_disabled=False,
                          expect_exact_bare=True, description="candidate-local control ptv3_backbone_zero (+v183); must equal bare"),
    "raw_rgbd_new": dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="raw_rgbd_ptv3", v183=True, shared_audit=False, write_disabled=False,
                         expect_exact_bare=False, description="candidate-local control raw_rgbd_ptv3 (+v183): raw RGB-D point source instead of ZPlusM"),
}
E5_DEFAULT_ARMS = ["bare", "nav3r_new", "nav3r_new_no_v183", "writeoff_new", "ptv3_zero_new", "raw_rgbd_new"]
E5X_DEFAULT_ARMS = ["bare", "nav3r_new", "writeoff_new", "ptv3_zero_new"]
E6_ARMS = ["bare", "nav3r_new"]
E5X_ROLE = "exploratory_best_seed_panel"
E5X_ALLOWED_GPUS = [4, 5, 6, 7]
E5X_MAX_POINT_JOBS_PER_GPU = {"4": 1, "5": 2, "6": 2, "7": 2}
# PREREGISTRATION_ZH.md §5 screening rule (binding for the confirmatory E5; recorded NON-binding for E5X).
E5_SCREENING_RULE = "nav3r_new - bare StopSR@0.25 point estimate <= -3 pp -> stop, do not enter E6; otherwise enter E6; an E5 positive result is never a claim (66 episodes, MDE ~ 4.6 pp)"
DECISION_CHANGE_GATE_MODES = ("hard", "descriptive")  # mirrors nav3r.integration.mtu3d_ptv3_bare_frame_v182b.V182B_DECISION_CHANGE_GATE_MODES
DECISION_EXACT_NATIVE_RULE = "final_decision_exact_native == 100 % of audited decisions (every audit row of every v183 arm; audit rows per identity == decision_count)"
LOOKS = [330, 660, 983]
ALPHAS = [0.0005, 0.014, 0.045]
FUTILITY = {"1": -0.01, "2": 0.01}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_provenance(path: Path, allow_synthetic: bool, smoke_package: bool = False, exploratory: bool = False) -> dict:
    prov = json.loads(path.read_text(encoding="utf-8"))
    if prov.get("schema") not in ("nav3r-v182b-bare-deployment-provenance/v1", "nav3r-v182b-bare-deployment-provenance/v2"):
        raise SystemExit("provenance schema mismatch")
    if prov.get("reference_frame") != "bare_mtu3d" or prov.get("v132_anywhere") is not False:
        raise SystemExit("provenance is not bare-frame")
    if prov.get("exploratory") is True and not exploratory:
        raise SystemExit("provenance is EXPLORATORY (NOT_CONFIRMATORY, selected_by exploratory_best_seed); only allowed with --exploratory")
    if exploratory and not (prov.get("exploratory") is True and prov.get("confirmatory") is False and prov.get("selected_by") == "exploratory_best_seed"
                            and str(prov.get("not_confirmatory_banner", "")).startswith("NOT_CONFIRMATORY") and prov.get("preregistered_median_seed") is not None
                            and str(prov.get("exploratory_reason") or "").strip()):
        raise SystemExit("--exploratory requires exploratory provenance (build_v182b_deployment_provenance.py --exploratory-seed ... --exploratory-reason ...)")
    mode = prov.get("decision_change_gate_mode", "hard")
    if mode not in DECISION_CHANGE_GATE_MODES:
        raise SystemExit(f"provenance decision_change_gate_mode {mode!r} unknown (expected one of {DECISION_CHANGE_GATE_MODES})")
    if mode == "descriptive":
        if not exploratory:
            raise SystemExit("provenance uses the DESCRIPTIVE Decision-change gate mode (E3_DECISIONS r5, exploratory only); only allowed with --exploratory")
        if not str(prov.get("decision_change_gate_reason") or "").strip() or not isinstance(prov.get("decision_change_gate"), dict):
            raise SystemExit("descriptive-mode provenance must record decision_change_gate_reason and the decision_change_gate block")
    if prov.get("synthetic_fixture") and not (allow_synthetic or smoke_package):
        raise SystemExit("provenance is a synthetic fixture; only allowed with --dry-run --allow-synthetic-provenance or --pipeline-smoke-package")
    if prov.get("pipeline_smoke_only") and not (allow_synthetic or smoke_package):
        raise SystemExit("provenance is pipeline-smoke only; only allowed with --dry-run --allow-synthetic-provenance or --pipeline-smoke-package")
    if smoke_package and not prov.get("pipeline_smoke_only"):
        raise SystemExit("--pipeline-smoke-package requires pipeline-smoke provenance (build_v182b_deployment_provenance.py --pipeline-smoke)")
    for key in ("adapter_report", "adapter_checkpoint", "aggregate_report"):
        entry = prov.get(key) or {}
        if not Path(entry.get("path", "")).is_file() or sha256_file(entry["path"]) != entry["sha256"]:
            raise SystemExit(f"provenance {key} missing or sha mismatch")
    mech = prov.get("mechanism_report")
    if mech is not None and (not Path(mech["path"]).is_file() or sha256_file(mech["path"]) != mech["sha256"]):
        raise SystemExit("provenance mechanism_report missing or sha mismatch")
    if mech is not None:
        # The three artifacts must agree on the Decision-change gate mode and reason (the worker validator
        # pins the r5 text verbatim at every navigation start; here we only require consistency).
        report = json.loads(Path(mech["path"]).read_text(encoding="utf-8"))
        aggregate = json.loads(Path(prov["aggregate_report"]["path"]).read_text(encoding="utf-8"))
        for name, artifact in (("mechanism report", report), ("aggregate", aggregate)):
            if artifact.get("decision_change_gate_mode", "hard") != mode:
                raise SystemExit(f"provenance decision_change_gate_mode {mode!r} differs from the {name}")
            if mode == "descriptive" and artifact.get("decision_change_gate_reason") != prov.get("decision_change_gate_reason"):
                raise SystemExit(f"descriptive-mode {name} does not carry the provenance decision_change_gate_reason")
        if mode == "descriptive":
            block = report.get("decision_change_gate") or {}
            if not (block.get("mode") == "descriptive" and block.get("deployed_decision_exact_baseline_rate") == 1.0
                    and (report.get("mechanism_acceptance") or {}).get("deployed_decision_exact_baseline_every_record") is True):
                raise SystemExit("descriptive-mode mechanism report does not certify deployed_decision_exact_baseline_every_record (rate 1.0)")
    return prov


def build_config(args, prov: dict, runtime_root: Path) -> dict:
    exp = args.experiment
    exploratory = bool(args.exploratory)
    if exploratory and exp != "e5":
        raise SystemExit("--exploratory is defined for the 66-panel only (E5X); there is no exploratory E6")
    arms = list(args.arms) if args.arms else (E5X_DEFAULT_ARMS if exploratory else (E5_DEFAULT_ARMS if exp == "e5" else E6_ARMS))
    if exp == "e6" and arms != E6_ARMS:
        raise SystemExit("E6 arms are fixed: bare vs nav3r_new")
    unknown = [a for a in arms if a not in ARM_SPECS]
    if unknown or "bare" not in arms:
        raise SystemExit(f"unknown arms {unknown} or missing bare")
    needs_v183 = any(ARM_SPECS[a]["v183"] for a in arms if ARM_SPECS[a]["runs"])
    if needs_v183 and prov.get("mechanism_report") is None:
        raise SystemExit("v183 arms need the bare mechanism report in the provenance (build_v182b_deployment_provenance.py with --e4-evaluation or --mechanism-records)")
    exact_arms = [a for a in arms if a in ("writeoff_new", "ptv3_zero_new")]
    if exp == "e5" and exact_arms and args.exact_bare_tolerance_pp is None and not args.dry_run:
        raise SystemExit("E5 with exact-bare control arms requires --exact-bare-tolerance-pp and --exact-bare-tolerance-basis (preregistered; no default)")
    if args.exact_bare_tolerance_pp is not None and not args.exact_bare_tolerance_basis:
        raise SystemExit("--exact-bare-tolerance-pp requires --exact-bare-tolerance-basis")
    if args.exact_bare_tolerance_pp is not None and not (0.0 <= args.exact_bare_tolerance_pp <= 10.0):
        raise SystemExit("--exact-bare-tolerance-pp must be within [0, 10] pp")
    selection_source = runtime_root / ORIGIN_SELECTIONS / ("v187_cpl_val36_balanced66.json" if exp == "e5" else "full_val36_all_valid.json")
    if not selection_source.is_file():
        raise SystemExit(f"selection source missing: {selection_source}")
    selection = json.loads(selection_source.read_text())
    episodes = selection["episodes"]
    e1_root = runtime_root / E1_ROOT
    arm_specs = {}
    for a in arms:
        spec = dict(ARM_SPECS[a])
        if a == "bare":
            spec["source"] = dict(records_root=str(e1_root), records_glob="runs/*/rollout/records_*.jsonl", experiment="E1", preregistration=str(e1_root / "preregistration.json"))
        if exploratory:
            spec["exploratory"] = True  # every run arm must see exploratory_best_seed=true in both acceptances (worker_entry / record_checks)
        arm_specs[a] = spec
    gate_mode = prov.get("decision_change_gate_mode", "hard")
    descriptive = gate_mode == "descriptive"
    assert not descriptive or exploratory  # load_provenance refuses descriptive-mode provenance without --exploratory
    v183_arms = [a for a in arms if ARM_SPECS[a]["runs"] and ARM_SPECS[a]["v183"]]
    disagreement_arms = [a for a in arms if a in ("nav3r_new", "nav3r_new_no_v183")]
    offline_reference = None
    if descriptive:
        report = json.loads(Path(prov["mechanism_report"]["path"]).read_text(encoding="utf-8"))
        block = report["decision_change_gate"]
        offline_reference = dict(source="v182b_bare_mechanism_report.json decision_change_gate (E4 evidence, selected seed)",
                                 mechanism_report_sha256=prov["mechanism_report"]["sha256"], value=block["value"], rows_from_decision_4=block["rows_from_decision_4"],
                                 changed_rows_from_decision_4=block.get("changed_rows_from_decision_4"), by_candidate_class_from_decision_4=block.get("by_candidate_class_from_decision_4"),
                                 deployed_decision_exact_baseline_rate=block["deployed_decision_exact_baseline_rate"], preregistered_threshold=block["preregistered_threshold"],
                                 would_have_passed_threshold=block["would_have_passed_threshold"])
    decision_gates = dict(decision_change_gate_mode=gate_mode,
                          decision_disagreement_arms=disagreement_arms, max_decision_disagreement_rate_from_4=0.02)
    if descriptive:
        decision_gates.update(
            decision_disagreement_enforced=False,
            decision_exact_native_arms=v183_arms, decision_exact_native_rule=DECISION_EXACT_NATIVE_RULE,
            decision_disagreement_descriptive=dict(arms=disagreement_arms, statistic="point_decision_argmax_changed rate at decision index >= 4 with the point branch active (audit rows)",
                                                   preregistered_threshold_not_enforced=0.02, enforced=False, offline_reference=offline_reference,
                                                   policy_source="E3_DECISIONS_20260918.md r5 (2026-09-19 09:10 UTC): hard gate = deployed Decision bitwise equal to the baseline on every record; point-branch Decision-change rate descriptive"))
    cfg = dict(
        schema="nav3r-bare-frame-nav-package-config/v1",
        experiment=exp, program="bare_frame_program_20260918", generated=time.time(),
        **(dict(role=E5X_ROLE, exploratory=True, confirmatory=False, not_confirmatory_banner=prov["not_confirmatory_banner"],
                exploratory_reason=prov["exploratory_reason"], preregistered_median_seed=prov["preregistered_median_seed"],
                aggregate_efficacy_checks_failed=prov.get("aggregate_efficacy_checks_failed"),
                mechanism_efficacy_gates_waived=prov.get("mechanism_efficacy_gates_waived")) if exploratory else {}),
        decision_change_gate_mode=gate_mode, decision_change_gate_reason=prov.get("decision_change_gate_reason"),
        runtime_root=str(runtime_root), code_root=str(S),
        code_sha256={f: sha256_file(S / f) for f in CODE_FILES},
        allowed_gpus=list(E5X_ALLOWED_GPUS) if exploratory else [5, 6, 7],
        max_point_jobs_per_gpu=dict(E5X_MAX_POINT_JOBS_PER_GPU) if exploratory else 2, min_free_mib=24576,
        chunk_size=4 if exp == "e5" else 6,
        selection_source=str(selection_source), selection_file="selection66.json" if exp == "e5" else "selection983.json",
        selection_sha256=sha256_file(selection_source), episode_count=len(episodes), scene_count=len({e["scene_id"] for e in episodes}),
        arm_order=arms, arms=arm_specs,
        provenance=dict(
            file=str(args.provenance.resolve()), file_sha256=sha256_file(args.provenance), reference_frame="bare_mtu3d", shared_task_adapter_sha256=None,
            synthetic_fixture=bool(prov.get("synthetic_fixture")), pipeline_smoke_only=bool(prov.get("pipeline_smoke_only")), selected_seed=prov["selected_seed"],
            adapter_report=prov["adapter_report"]["path"], adapter_report_sha256=prov["adapter_report"]["sha256"],
            adapter_checkpoint=prov["adapter_checkpoint"]["path"], adapter_checkpoint_sha256=prov["adapter_checkpoint"]["sha256"],
            aggregate_report=prov["aggregate_report"]["path"], aggregate_report_sha256=prov["aggregate_report"]["sha256"],
            mechanism_report=(prov["mechanism_report"] or {}).get("path"), mechanism_report_sha256=(prov["mechanism_report"] or {}).get("sha256"),
            source_adapter_sha256=prov.get("source_adapter_sha256"), teacher_label_sha256=prov.get("teacher_label_sha256"),
            mechanism_evidence_source=(prov["mechanism_report"] or {}).get("evidence_source"),
            exploratory=bool(prov.get("exploratory")), confirmatory=prov.get("confirmatory", not bool(prov.get("exploratory"))),
            selected_by=prov.get("selected_by"), preregistered_median_seed=prov.get("preregistered_median_seed"),
            decision_change_gate_mode=gate_mode,
        ),
        allow_synthetic_provenance=bool(args.allow_synthetic_provenance),
        pipeline_smoke_only=bool(args.pipeline_smoke_package),
        e5=dict(bootstrap_replicates=100000, bootstrap_seed=20260918,
                hard_gates=dict(exact_bare_arms=exact_arms,
                                exact_bare_primary="per-decision bitwise equality with the native bare MTU3D output inside the E5 process (audit rows final_ground_exact_native and final_decision_exact_native all true; audit coverage 100 %)",
                                exact_bare_stopsr_tolerance_pp=args.exact_bare_tolerance_pp,
                                exact_bare_stopsr_tolerance_basis=(args.exact_bare_tolerance_basis if args.exact_bare_tolerance_pp is not None else "TO_BE_PREREGISTERED: run bare_frame_package/measure_bare_noise_floor.py and pass --exact-bare-tolerance-pp/--exact-bare-tolerance-basis before generating the package"),
                                **decision_gates),
                **(dict(screening_rule=dict(rule=E5_SCREENING_RULE, binding=False, arm="nav3r_new", comparator="bare", statistic="StopSR025_delta_pp", stop_at_or_below_pp=-3.0,
                                            note="E5X: recorded for the continue/stop discussion only; NON-binding; the panel supports no claim in either direction")) if exploratory else {})),
    )
    if exp == "e6":
        cfg.update(order_seed=20260918, looks=LOOKS,
                   e6=dict(alphas=ALPHAS, futility_delta=FUTILITY, bootstrap_replicates=100000, bootstrap_seed=20260918, primary="StopSR025", secondary=["StopSPL025", "DTG"]))
    return cfg


def build_prereg_draft(cfg: dict) -> dict:
    exp = cfg["experiment"]
    common = dict(
        program=cfg["program"], created_by="scripts/make_bare_frame_nav_package.py", baseline_definition="bare frozen MTU3D (E1 records); v132 appears nowhere (no arm, no training frame, no residual)",
        method_unchanged="v182 architecture (candidate-local PTv3 memory once after MTU3D layer 3, before frozen layer 4, quality gate) and v183 arbitration rule unchanged; training recipe/data/selection new (v182b, bare on-policy capture)",
        policy=dict(point_policy="nav3r_zplusm_mtu3d", task_adapter=None, point_adapter="frozen v182b bare adapter (selected seed %s)" % cfg["provenance"]["selected_seed"],
                    adapter_sha256=cfg["provenance"]["adapter_checkpoint_sha256"], adapter_report_sha256=cfg["provenance"]["adapter_report_sha256"],
                    aggregate_report_sha256=cfg["provenance"]["aggregate_report_sha256"], mechanism_report_sha256=cfg["provenance"]["mechanism_report_sha256"],
                    v183_frontier_margin=0.025, v183_first_forced_frontier_decisions=4, no_point_baseline_abstention=True, point_update_schedule="defer_commit_until_translation",
                    maximum_actions=500, scan_actions=12, coordinate_frame="official_world"),
        arms={a: cfg["arms"][a]["description"] for a in cfg["arm_order"]},
        selection=dict(source=cfg["selection_source"], sha256=cfg["selection_sha256"], episodes=cfg["episode_count"], scenes=cfg["scene_count"]),
        success_rule="stop_called AND final_dtg_m<=0.25", metrics=["StopSR025", "StopSPL025", "DTG", "StopSR010", "StopSPL010", "SoftSPL", "collisions"],
        primary_endpoints=["StopSR025", "StopSPL025", "DTG"], estimator="episode-weighted",
        bootstrap=dict(cluster="scene", replicates=100000, seed=20260918),
        execution=dict(allowed_gpus=cfg["allowed_gpus"], max_point_jobs_per_gpu=cfg["max_point_jobs_per_gpu"], min_free_mib=cfg["min_free_mib"], chunk_size=cfg["chunk_size"],
                       placement="resource-only (nvidia-smi), outcome-independent; one job per arm until its chain audit passes", stop_file="STOP_REQUEST (no new dispatch; in-flight chunks finish)",
                       retries="only technically incomplete identities, new attempt directories, never re-run a complete episode"),
        audit="every decision: task adapter absent; baseline Ground/Decision exact native bare; published logits equal the arm's expected branch; frozen versions unchanged; no gradient graph; per-decision audit row",
        outcomes_used_for_selection=False, old_directories_modified=False, v132_anywhere=False,
        fallback_text="deferred by lead decision (2026-09-18): written after phase-2 results; the decision rules below are fixed now",
    )
    if exp == "e5" and cfg.get("exploratory"):
        g = cfg["e5"]["hard_gates"]; descriptive = g.get("decision_change_gate_mode", "hard") == "descriptive"
        return dict(schema="nav3r-bare-frame-E5X-exploratory-panel66-prereg/v1", experiment_id="E5X", role=cfg["role"],
                    exploratory=True, confirmatory=False, not_confirmatory_banner=cfg["not_confirmatory_banner"],
                    purpose=("EXPLORATORY, NOT CONFIRMATORY 66-episode / 36-scene panel with the best (NOT the preregistered median) v182b seed %s + v183 against the bare MTU3D baseline (E1 records) on the balanced66 identities. "
                             "The preregistered median seed %s failed the one-shot offline gate (E4b); this panel CANNOT support any claim, positive or negative, and exists only to decide whether to continue investing in this direction."
                             % (cfg["provenance"]["selected_seed"], cfg["preregistered_median_seed"])),
                    claim_support="none", exploratory_reason=cfg["exploratory_reason"], preregistered_median_seed=cfg["preregistered_median_seed"],
                    seed_selection=dict(selected_by="exploratory_best_seed", selected_seed=cfg["provenance"]["selected_seed"], preregistered_median_seed=cfg["preregistered_median_seed"],
                                        offline_efficacy_gates_waived=cfg.get("mechanism_efficacy_gates_waived"), aggregate_efficacy_checks_failed=cfg.get("aggregate_efficacy_checks_failed"),
                                        integrity_binding_checks_kept=("record/scene floors, deployed Decision bitwise equal to the bare baseline on EVERY record (t>=4 point-branch Decision-change rate recorded descriptively, E3_DECISIONS r5), PTv3-zero exact, gate/source SHA binding, confirmation-scene subset, bare frame, no v132"
                                                                       if descriptive else "record/scene floors, t>=4 Decision-change limit, PTv3-zero exact, gate/source SHA binding, confirmation-scene subset, bare frame, no v132")),
                    decision_change_gate_mode=cfg["decision_change_gate_mode"], decision_change_gate_reason=cfg.get("decision_change_gate_reason"),
                    hard_gates=dict(
                        exact_bare_primary=dict(arms=g["exact_bare_arms"], binding=True, rule="PRIMARY (exact, within-process): every decision's published Ground and Decision logits are bitwise equal to the native bare MTU3D output (wrapper audit rows final_ground_exact_native and final_decision_exact_native all true; audit rows per identity == decision_count)"),
                        exact_bare_secondary=dict(arms=g["exact_bare_arms"], binding=True, rule=("SECONDARY (cross-process vs E1 bare records): |StopSR025(arm) - StopSR025(E1 bare)| on the same identities <= %s pp; per-identity agreement reported" % ("%.4f" % g["exact_bare_stopsr_tolerance_pp"] if g["exact_bare_stopsr_tolerance_pp"] is not None else "TO_BE_PREREGISTERED")),
                                                  tolerance_pp=g["exact_bare_stopsr_tolerance_pp"], tolerance_basis=g["exact_bare_stopsr_tolerance_basis"],
                                                  note="E1 was produced by a different process/policy path (mtu3d_baseline); E1's own preregistration tolerates 3.0 pp between bare runs on 511 overlapping identities, so 0.0 pp is not a valid default"),
                        **(dict(decision_exact_native=dict(arms=g["decision_exact_native_arms"], binding=True, rule="HARD (E3_DECISIONS r5): " + g["decision_exact_native_rule"] + "; the published Decision tensor of every v183 arm is bitwise the native bare Decision at every decision"))
                          if descriptive else
                          dict(decision_disagreement=dict(arms=g["decision_disagreement_arms"], binding=True, rule="at decision index >= 4 with the point branch active, point-branch Decision argmax != native Decision argmax in <= %.0f%% of decisions" % (100 * g["max_decision_disagreement_rate_from_4"])))),
                        audit=dict(binding=True, rule="all audit rows pass invariants; audit rows per identity == decision_count; every record and audit row carries exploratory_best_seed=true and confirmatory=false")),
                    **(dict(descriptive_statistics=dict(decision_disagreement=dict(g["decision_disagreement_descriptive"], binding=False,
                                                                                  rule="at decision index >= 4 with the point branch active, point-branch Decision argmax != native Decision argmax: rate RECORDED from the audit rows (online) next to the offline E4 reference; the preregistered 2 % offline threshold is kept for reference only and is NOT enforced (E3_DECISIONS r5: v183 rejects exactly those decisions, the deployed Decision is the bare baseline)")))
                      if descriptive else {}),
                    screening_rule_nonbinding=cfg["e5"]["screening_rule"],
                    decision_rules=dict(role="EXPLORATORY panel: descriptive readout only; supports no claim; the only decision it informs is whether to continue (lead's call, not a rule)",
                                        gate_failure="any hard-gate failure -> panel flagged needs_diagnosis; numbers not shown outside the diagnosis",
                                        continue_decision="the §5 screening rule is recorded NON-binding; the lead decides whether to continue; a confirmatory path requires a NEW preregistration on a fresh confirmation split with the preregistered median-seed rule"),
                    comparators=dict(primary="bare (E1) on the same 66 identities", secondary=["paper MTU3D+v132 and paper Nav3R records on the same identities, descriptive disclosure only"]),
                    **common)
    if exp == "e5":
        g = cfg["e5"]["hard_gates"]
        return dict(schema="nav3r-bare-frame-E5-panel66-prereg/v1", experiment_id="E5",
                    purpose="66-episode / 36-scene panel: Nav3R-new (v182b bare adapter + v183) and its controls against the bare MTU3D baseline (E1 records) on the balanced66 identities",
                    hard_gates=dict(
                        exact_bare_primary=dict(arms=g["exact_bare_arms"], rule="PRIMARY (exact, within-process): every decision's published Ground and Decision logits are bitwise equal to the native bare MTU3D output (wrapper audit rows final_ground_exact_native and final_decision_exact_native all true; audit rows per identity == decision_count)"),
                        exact_bare_secondary=dict(arms=g["exact_bare_arms"], rule=("SECONDARY (cross-process vs E1 bare records): |StopSR025(arm) - StopSR025(E1 bare)| on the same identities <= %s pp; per-identity agreement reported" % ("%.2f" % g["exact_bare_stopsr_tolerance_pp"] if g["exact_bare_stopsr_tolerance_pp"] is not None else "TO_BE_PREREGISTERED")),
                                                  tolerance_pp=g["exact_bare_stopsr_tolerance_pp"], tolerance_basis=g["exact_bare_stopsr_tolerance_basis"],
                                                  note="E1 was produced by a different process/policy path (mtu3d_baseline); E1's own preregistration tolerates 3.0 pp between bare runs on 511 overlapping identities, so 0.0 pp is not a valid default"),
                        decision_disagreement=dict(arms=g["decision_disagreement_arms"], rule="at decision index >= 4 with the point branch active, point-branch Decision argmax != native Decision argmax in <= %.0f%% of decisions" % (100 * g["max_decision_disagreement_rate_from_4"])),
                        audit=dict(rule="all audit rows pass invariants; audit rows per identity == decision_count")),
                    decision_rules=dict(role="descriptive panel with preregistered gates; no superiority claim; the confirmatory paired test is E6",
                                        gate_failure="any hard-gate failure -> panel flagged needs_diagnosis; Nav3R-new numbers not reported as evidence until explained"),
                    comparators=dict(primary="bare (E1) on the same 66 identities", secondary=["paper MTU3D+v132 and paper Nav3R records on the same identities, descriptive disclosure only"]),
                    **common)
    e6 = cfg["e6"]
    return dict(schema="nav3r-bare-frame-E6-paired983-prereg/v1", experiment_id="E6",
                purpose="paired-sequential confirmatory comparison of Nav3R-new (v182b bare adapter + v183) against the bare MTU3D baseline (E1 records) on all 983 val identities",
                identity_order=dict(rule="scene-balanced round-robin over seeded per-scene shuffles", seed=cfg["order_seed"], recorded_in="preregistration.json identity_order / identity_order_sha256"),
                looks=dict(boundaries=cfg["looks"], unit="identities in the preregistered order (both arms complete)", nominal_alphas=e6["alphas"], boundary_type="O'Brien-Fleming-type nominal two-sided alphas",
                           test="two-sided cluster-robust (scene) z on the paired episode-weighted StopSR025 delta (nav3r_new - bare)", binding="crossing at any look (either direction) stops the experiment: STOP_REQUEST written by analyze_e6.py",
                           futility=dict(look1="delta <= -1 pp", look2="delta <= +1 pp", binding=False, action="advisory file only; lead decides"),
                           overrun="the scheduler pauses new dispatch at each boundary until looks/look{k}_decision.json says continue; in-flight chunks finish"),
                primary_endpoint=e6["primary"], secondary_endpoints=e6["secondary"], secondary_inference="descriptive with scene-cluster bootstrap CIs; no multiplicity adjustment; no claim",
                hard_gates=dict(decision_disagreement="at decision index >= 4 with the point branch active, Decision-class disagreement <= 2 %", audit="all audit rows pass invariants"),
                decision_rules=dict(stop_efficacy="p < nominal alpha at the look and delta > 0", stop_harm="p < nominal alpha at the look and delta < 0", final_no_boundary="look 3 without crossing: report the estimate and CI, no superiority claim"),
                **common)


def readme(cfg: dict, prereg: dict, name: str) -> str:
    exp = cfg["experiment"]
    lines = [f"# {name}", ""]
    if cfg.get("exploratory"):
        lines += [f"**{cfg['not_confirmatory_banner']}**", "",
                  f"- 探索性最优种子面板（role `{cfg['role']}`）：seed {cfg['provenance']['selected_seed']}（非预注册中位数种子 {cfg['preregistered_median_seed']}）；理由：{cfg['exploratory_reason']}",
                  "- 本面板不能支持任何主张（正向或负向），只用于决定是否继续投入；§5 筛查规则仅记录、不具约束力；完整性硬门（逐位裸审计、E1 容差、审计覆盖）保持硬性。",
                  f"- 离线放宽的效力门（仅探索性）：{cfg.get('mechanism_efficacy_gates_waived')}；聚合效力检查未通过项：{cfg.get('aggregate_efficacy_checks_failed')}。",
                  "- 启动器环境 `OBJECTNAV_V182B_EXPLORATORY=1`；每条记录与审计行携带 `exploratory_best_seed=true, confirmatory=false`。",
                  (f"- Decision 门模式 `{cfg['decision_change_gate_mode']}`（E3_DECISIONS r5）：在线硬门 = 每个 v183 臂的每个决策 `final_decision_exact_native` 100%；点云分支 t≥4 Decision 改变率仅作描述性记录（离线参考 {cfg['e5']['hard_gates']['decision_disagreement_descriptive']['offline_reference']['value']:.4f}，预注册离线阈值 0.02 不再强制）。"
                   if cfg["decision_change_gate_mode"] == "descriptive" else "- Decision 门模式 `hard`：t≥4 点云分支 Decision 改变率 ≤ 2% 为硬门（未采用 r5 描述性澄清）。"), ""]
    lines += [f"bare_frame 计划 {prereg['experiment_id']}：{prereg['purpose']}", "",
             f"- 代码：`{cfg['code_root']}`（bare_frame_20260918 暂存副本，worker 已打 `--allow-v182b-bare-adapter` 补丁，SHA 见 package_config.json）。`worker_entry.py` 仅在内存插入只读断言与逐决策审计。",
             f"- 基线：裸 MTU3D，复用 E1 记录 `{cfg['arms']['bare']['source']['records_root']}`，不重跑。v132 在任何地方都不出现。",
             f"- 新适配器：v182b 裸参考系，selected seed {cfg['provenance']['selected_seed']}，adapter SHA {cfg['provenance']['adapter_checkpoint_sha256'][:12]}…；`--task-adapter` 为空。",
             f"- 臂：{', '.join(cfg['arm_order'])}。",
             f"- 身份：`{cfg['selection_file']}` = `{cfg['selection_source']}`（{cfg['episode_count']} 回合 / {cfg['scene_count']} 场景）。",
             f"- 调度：仅 GPU {cfg['allowed_gpus']}，每卡 ≤{cfg['max_point_jobs_per_gpu']} 个点云任务，每任务需 ≥{cfg['min_free_mib']} MiB 空闲；{cfg['chunk_size']} 回合一片；仅资源驱动；`STOP_REQUEST` 停止派发。"]
    if exp == "e6":
        lines.append(f"- 序贯：身份顺序为场景均衡、seed {cfg['order_seed']} 的固定置换；看点 {cfg['looks']}；两侧场景聚类稳健 z 检验，名义 alpha {cfg['e6']['alphas']}；无约束力的无效性建议（look1 ≤ −1 pp，look2 ≤ +1 pp）；越界即写 `STOP_REQUEST`。每个看点前调度器暂停派发，直到 `looks/look{{k}}_decision.json` 为 continue。")
    lines += ["", "## 命令", "", "```", "python3 preflight.py                      # CPU 单测 + 冻结 preregistration.json（启动前）",
              "nohup python3 run_panel.py schedule > scheduler.log 2>&1 &   # 由负责人启动；本脚本从不启动"]
    if exp == "e5":
        lines += ["python analyze_e5.py            # 中期描述性（habitat39 env）", "python analyze_e5.py --final    # 完成后：审计 + 硬门 + final_results/"]
    else:
        lines += ["python analyze_e6.py --interim  # 描述性监视，不做判定", "python analyze_e6.py --look 1   # 330 身份齐全后；写 looks/look1_decision.json（continue 才解锁下一段）", "python analyze_e6.py --look 2 / --look 3"]
    lines += ["```", "", "## 硬门 / 判定规则", "", "```json", json.dumps(prereg.get("hard_gates"), ensure_ascii=False, indent=2), "```", "",
              "回退文本按负责人决定推迟到阶段 2 结果之后；判定规则已在此预注册。"]
    return "\n".join(lines) + "\n"


def plan(args, runtime_root: Path):
    prov = load_provenance(args.provenance, args.allow_synthetic_provenance, args.pipeline_smoke_package, args.exploratory)
    cfg = build_config(args, prov, runtime_root)
    prereg = build_prereg_draft(cfg)
    name = f"bare_{'e5x_panel66' if args.exploratory else ('e5_panel66' if args.experiment == 'e5' else 'e6_paired983')}_{args.date}_{args.revision}"
    dest = (args.output_root or (runtime_root / "publication")) / name
    files = {
        "package_config.json": json.dumps(cfg, indent=2).encode(),
        "preregistration_draft.json": json.dumps(prereg, indent=2).encode(),
        "README_ZH.md": readme(cfg, prereg, name).encode(),
        cfg["selection_file"]: Path(cfg["selection_source"]).read_bytes(),
    }
    for f in TEMPLATE_FILES:
        files[f] = (TEMPLATES / f).read_bytes()
    return dest, files, cfg, prereg


def write_package(dest: Path, files: dict[str, bytes], token: str = WRITE_RULE_DATE_TOKEN) -> None:
    if not (dest.name.startswith("bare_") and token in dest.name):
        raise SystemExit(f"package directory must be named bare_*{token}* (remote write rule)")
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    (dest / "runs").mkdir()
    (dest / "controller_logs").mkdir()
    if "looks" in json.loads(files["package_config.json"]):
        (dest / "looks").mkdir()


def run_tests_in_temp(files: dict[str, bytes], token: str) -> int:
    with tempfile.TemporaryDirectory(prefix=f"bare_dryrun_{token}_") as tmp:
        dest = Path(tmp) / f"bare_dryrun_pkg_{token}"
        write_package(dest, files, token)
        proc = subprocess.run([sys.executable, str(dest / "preflight.py"), "--tests-only"], cwd=str(dest), text=True, capture_output=True)
        sys.stdout.write(proc.stdout); sys.stderr.write(proc.stderr)
        return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=("e5", "e6"), required=True)
    parser.add_argument("--provenance", type=Path, required=True, help="deployment_provenance.json from build_v182b_deployment_provenance.py")
    parser.add_argument("--arms", nargs="+", help="E5 arms subset (bare required); default all six")
    parser.add_argument("--date", default=WRITE_RULE_DATE_TOKEN); parser.add_argument("--revision", default="r1")
    parser.add_argument("--write-rule-date-token", default=WRITE_RULE_DATE_TOKEN, help="token the package directory name must contain (remote write rule bare_*<token>*); update together with the rule")
    parser.add_argument("--exact-bare-tolerance-pp", type=float, default=None, help="E5 SECONDARY exact-bare gate: preregistered |StopSR025 - E1 bare| tolerance in pp for writeoff_new/ptv3_zero_new (no default; required for a real E5 package with those arms)")
    parser.add_argument("--exact-bare-tolerance-basis", default=None, help="one-line justification of the tolerance (e.g. output of measure_bare_noise_floor.py); frozen into the preregistration")
    parser.add_argument("--pipeline-smoke-package", action="store_true", help="chain-smoke tooling only: write a package from pipeline-smoke provenance into a bare_*smoke* directory; package_config.pipeline_smoke_only=true, run_panel refuses to schedule it, worker_entry requires --v182b-pipeline-smoke-only")
    parser.add_argument("--exploratory", action="store_true", help="E5X (NOT confirmatory): package from EXPLORATORY best-seed provenance into bare_e5x_panel66_<date>_<rev>; role exploratory_best_seed_panel; default arms bare/nav3r_new/writeoff_new/ptv3_zero_new; GPUs 4-7 (GPU 4 cap 1); integrity gates hard, §5 screening rule recorded non-binding; launcher env OBJECTNAV_V182B_EXPLORATORY=1; refused for confirmatory provenance and required for exploratory provenance")
    parser.add_argument("--output-root", type=Path, help="default R/publication")
    parser.add_argument("--runtime-root", type=Path, default=R_DEFAULT)
    parser.add_argument("--dry-run", action="store_true", help="print what would be written; create nothing under R/publication")
    parser.add_argument("--run-tests", action="store_true", help="with --dry-run: generate into a temp dir and run the package preflight unit tests")
    parser.add_argument("--allow-synthetic-provenance", action="store_true", help="dry-run only: accept a synthetic provenance fixture")
    args = parser.parse_args()
    if args.allow_synthetic_provenance and not args.dry_run:
        raise SystemExit("--allow-synthetic-provenance is dry-run only")
    if args.pipeline_smoke_package and args.dry_run:
        raise SystemExit("--pipeline-smoke-package writes a smoke package; do not combine with --dry-run")
    dest, files, cfg, prereg = plan(args, args.runtime_root.resolve())
    if args.pipeline_smoke_package and "smoke" not in dest.name:
        raise SystemExit("--pipeline-smoke-package must write into a directory whose name contains 'smoke' (use --revision smoke_r1)")
    if args.dry_run:
        print(json.dumps(dict(dry_run=True, would_create=str(dest), files={k: len(v) for k, v in files.items()}, directories=["runs", "controller_logs"] + (["looks"] if "looks" in cfg else []),
                              experiment=cfg["experiment"], role=cfg.get("role"), exploratory=bool(cfg.get("exploratory")), not_confirmatory_banner=cfg.get("not_confirmatory_banner"),
                              allowed_gpus=cfg["allowed_gpus"], max_point_jobs_per_gpu=cfg["max_point_jobs_per_gpu"],
                              arms=cfg["arm_order"], run_arms=[a for a in cfg["arm_order"] if cfg["arms"][a]["runs"]],
                              episodes=cfg["episode_count"], scenes=cfg["scene_count"], chunk_size=cfg["chunk_size"], looks=cfg.get("looks"),
                              provenance=cfg["provenance"], code_sha256=cfg["code_sha256"], hard_gates=prereg["hard_gates"], not_launched=True), indent=2))
        print("---- preregistration_draft.json ----"); print(json.dumps(prereg, indent=2, ensure_ascii=False))
        print("---- README_ZH.md ----"); print(files["README_ZH.md"].decode())
        if args.run_tests:
            rc = run_tests_in_temp(files, args.write_rule_date_token); print(json.dumps(dict(package_unit_tests_exit_code=rc))); return rc
        return 0
    if dest.exists():
        raise SystemExit(f"{dest} exists; bump --revision")
    write_package(dest, files, args.write_rule_date_token)
    print(json.dumps(dict(created=str(dest), files=sorted(files), pipeline_smoke_only=bool(args.pipeline_smoke_package), exploratory=bool(args.exploratory), role=cfg.get("role"),
                          not_confirmatory_banner=cfg.get("not_confirmatory_banner"),
                          next=(["python3 preflight.py --tests-only (smoke package: never schedule)"] if args.pipeline_smoke_package else ["python3 preflight.py", "lead launches: nohup python3 run_panel.py schedule > scheduler.log 2>&1 &"])), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
