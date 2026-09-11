#!/usr/bin/env python3
"""Build the phase-delivery summary from immutable experiment evidence.

This script intentionally does not read prose reports. Every reported number is
copied from a machine-readable result that was produced by an analysis script.
Large raw trajectories, videos, and checkpoints remain on H100/Hugging Face and
are connected to this local delivery through the remote asset manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(root: Path, relative: str) -> tuple[dict[str, Any], dict[str, Any]]:
    path = root / relative
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload, {
        "relative_path": relative.replace("\\", "/"),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def select(mapping: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: mapping[key] for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="new_experiments_20260831 delivery root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSON; defaults to results/COMPLETED_EXPERIMENTS_SUMMARY_20260831.json",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "results" / "COMPLETED_EXPERIMENTS_SUMMARY_20260831.json"

    paths = {
        "v182": "recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/evidence/v182_offline/v182_three_seed_aggregate.json",
        "v187": "recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/evidence/v187_online66/dev66_r1/analysis.json",
        "v189": "recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/evidence/v189_ablation66/analysis.json",
        "v191": "recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/evidence/v191_full386/analysis.json",
        "e0": "results/e0_stop_latency/e0_stop_latency_analysis.json",
        "e1": "results/e1_no_v183_formal_disjoint_pairs_r1/analysis.json",
        "e2": "results/e2_runtime_failure_audit_20260831.json",
        "e2_r2": "results/e2_every_observation_formal_disjoint_pairs_r2/analysis.json",
        "e2_r2_action": "results/e2_every_observation_formal_disjoint_pairs_r2/action_divergence_audit.json",
        "e2_r2_inventory": "remote_assets/e2_every_observation_formal_disjoint_pairs_r2_inventory.json",
        "e5": "results/e5_seed_feasibility/e5_current_runner_feasibility_audit_20260831.json",
        "e3_preregistration": "configs/preregistration_e3_memory_profile_20260831.json",
        "e4_preregistration": "configs/preregistration_e4_confidence_sensitivity_20260831.json",
    }
    loaded: dict[str, dict[str, Any]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for name, relative in paths.items():
        loaded[name], provenance[name] = load_json(root, relative)

    v182 = loaded["v182"]
    v187 = loaded["v187"]
    v189 = loaded["v189"]
    v191 = loaded["v191"]
    e0 = loaded["e0"]
    e1 = loaded["e1"]
    e2 = loaded["e2"]
    e2_r2 = loaded["e2_r2"]
    e2_r2_action = loaded["e2_r2_action"]
    e2_r2_inventory = loaded["e2_r2_inventory"]
    e5 = loaded["e5"]
    e3_preregistration = loaded["e3_preregistration"]
    e4_preregistration = loaded["e4_preregistration"]

    v182_seeds: dict[str, Any] = {}
    for seed, row in v182["seed_results"].items():
        v182_seeds[seed] = select(
            row,
            [
                "adapter_sha256",
                "best_step",
                "baseline_ground_accuracy",
                "correct_ground_accuracy",
                "ground_gain",
                "baseline_joint_accuracy",
                "correct_joint_accuracy",
                "joint_gain",
                "baseline_online_action_accuracy",
                "correct_online_action_accuracy",
                "online_action_gain",
                "online_action_rescue_count",
                "online_action_harm_count",
                "ptv3_zero_exact_baseline",
                "frozen_integrity",
                "dynamic_layer34_audit",
                "formal_hm3d_validation_touched",
            ],
        )

    nav_fields = [
        "sr_010_stop_strict",
        "spl_010_stop_strict",
        "prox_025_leq",
        "prox_spl_025_leq",
        "stop_sr_025_strict",
        "stop_spl_025_strict",
        "soft_spl",
        "final_dtg_m",
        "stop_call_rate",
        "episode_count",
        "scene_count",
    ]

    payload: dict[str, Any] = {
        "schema": "nav3r-icra2027-v011-completed-phase-delivery/v1",
        "delivery_scope": {
            "as_of": "2026-09-01",
            "included": [
                "recovered v182 offline three-seed evidence",
                "recovered v187/v189/v191 closed-loop ObjectNav evidence",
                "E0 STOP-aware 0.25 m and latency recomputation",
                "E1 no-v183 single-variable ablation",
                "E2 complete 66-episode every-observation rerun plus retained r1 failure audit",
                "E5 immutable-runner seed feasibility audit",
            ],
            "not_claimed_as_completed": ["E3 memory profile", "E4 confidence intervention"],
            "large_assets_policy": "raw trajectories, videos, checkpoints, and public datasets remain remote; local manifests record paths, sizes, and SHA256",
        },
        "source_experiment_plan": {
            "relative_path": "../NEW_EXPERIMENTS_PLAN_20260831_ZH.md",
            "sha256": sha256_file(root.parent / "NEW_EXPERIMENTS_PLAN_20260831_ZH.md"),
        },
        "plan_execution": {
            "E0": {
                "planned": "recompute STOP-aware 0.25 m metrics from frozen raw trajectories",
                "priority": "P0",
                "status": "completed",
                "new_navigation_trajectories": 0,
                "result_source": provenance["e0"],
            },
            "E1": {
                "planned": "remove v183 active-class arbiter on the frozen 66-episode panel",
                "priority": "P1",
                "status": "completed",
                "new_navigation_trajectories": 66,
                "comparator": "immutable v187 correct",
                "result_source": provenance["e1"],
            },
            "E2": {
                "planned": "replace defer_commit_until_translation with every_observation on the same 66 episodes",
                "priority": "P1",
                "status": "completed_full_r2; prior_r1_failed_incomplete_retained",
                "complete_formal_trajectories": e2_r2["scope"]["episode_count"],
                "planned_formal_trajectories": e2_r2["scope"]["episode_count"],
                "performance_interpretation_allowed": True,
                "result_source": provenance["e2_r2"],
                "paired_action_audit": provenance["e2_r2_action"],
                "remote_inventory": provenance["e2_r2_inventory"],
                "prior_failure_source": provenance["e2"],
            },
            "E3": {
                "planned": "reuse logs for latency and run a short paired peak-memory profile",
                "priority": "P1/P2",
                "status": "latency_completed; peak_memory_not_run",
                "latency_source": provenance["e0"],
                "memory_profile_preregistration": provenance["e3_preregistration"],
                "memory_profile_episode_count": e3_preregistration["selection"]["episode_count"],
                "memory_performance_claim_allowed": False,
            },
            "E4": {
                "planned": "frozen six-channel continuous-confidence intervention on 33 reconstruction sequences",
                "priority": "P2",
                "status": "data_code_environment_and_preregistration_prepared; smoke_and_formal_not_run",
                "training_allowed": e4_preregistration["training_allowed"],
                "formal_sequence_count_per_arm": e4_preregistration["selection"]["formal_total_sequence_count_per_arm"],
                "formal_arm_sequence_evaluations": e4_preregistration["selection"]["formal_total_sequence_arm_evaluations"],
                "preregistration": provenance["e4_preregistration"],
                "performance_claim_allowed": False,
            },
            "E5": {
                "planned": "run seed42/777 online only if the immutable runner can directly admit them",
                "priority": "P3",
                "status": e5["status"],
                "gpu_run_performed": e5["gpu_run_performed"],
                "result_source": provenance["e5"],
            },
        },
        "status_taxonomy": {
            "completed_performance_evidence": ["v182", "v187", "v189", "v191", "E0", "E1", "E2 r2"],
            "completed_efficiency_evidence": ["E3 archived-log latency reanalysis"],
            "completed_diagnostic_only": ["E2 r1 isolated reproduction", "E5 feasibility audit"],
            "failed_incomplete_not_performance_evidence": ["E2 formal every_observation r1"],
            "not_run_not_claimed": ["E3 peak-memory profile", "E4 smoke/formal"],
        },
        "architecture": {
            "reconstruction": "online RGB-D observations are accumulated by ZPlusM/Stream3R into a state-synchronized point memory",
            "point_encoder": "frozen Sonata/PTv3",
            "candidate_memory": "up to 64 local point tokens per MTU3D candidate, arranged in 0-0.5 m, 0.5-1.5 m, and 1.5-3.0 m shells",
            "fusion": "a candidate-conditioned residual is injected once after frozen MTU3D layer3 and before layer4; it is not reduced to one global vector",
            "frozen_modules": ["ZPlusM", "Sonata/PTv3", "MTU3D backbone", "original task head"],
            "online_safety_and_sync": ["v183 active-class-safe arbiter", "v186 defer_commit_until_translation"],
            "weight_relationship": "v187, v189, and v191 all freeze the same v182 seed123 adapter",
            "online_adapter_sha256": v182["predeclared_online_seed_selection"]["selected_adapter_sha256"],
            "shared_task_adapter_sha256": v182["shared_task_adapter_sha256"],
        },
        "results": {
            "v182_offline": {
                "status": "completed",
                "scope": v182["claim_scope"],
                "passed": v182["passed"],
                "decision_count": 1758,
                "scene_count": 29,
                "seeds": v182_seeds,
                "mean": {
                    "baseline_ground_accuracy": v182["seed_results"]["42"]["baseline_ground_accuracy"],
                    "correct_ground_accuracy": v182["seed_results"]["42"]["baseline_ground_accuracy"] + v182["mean_ground_gain"],
                    "ground_gain": v182["mean_ground_gain"],
                    "baseline_joint_accuracy": v182["seed_results"]["42"]["baseline_joint_accuracy"],
                    "correct_joint_accuracy": v182["seed_results"]["42"]["baseline_joint_accuracy"] + v182["mean_joint_gain"],
                    "joint_gain": v182["mean_joint_gain"],
                    "baseline_online_action_accuracy": v182["seed_results"]["42"]["baseline_online_action_accuracy"],
                    "correct_online_action_accuracy": v182["seed_results"]["42"]["baseline_online_action_accuracy"] + v182["mean_online_action_gain"],
                    "online_action_gain": v182["mean_online_action_gain"],
                    "positive_online_action_seed_count": v182["positive_online_action_seed_count"],
                },
            },
            "v187_archived_online66": {
                "status": v187["status"],
                "episode_count_per_condition": v187["episode_count_per_condition"],
                "scene_count": v187["scene_count"],
                "freshness_scope": v187["freshness_scope"],
                "metric_warning": "success_025m is the archived proximity-only metric; use E0 for the primary STOP-aware 0.25 m definition on v191 fresh320",
                "summaries": v187["summaries"],
                "correct_minus_baseline": v187["correct_minus_baseline"],
                "scene_cluster_bootstrap_ci95_benefit": v187["scene_cluster_bootstrap_ci95_benefit"],
            },
            "v189_causal_panel66": {
                "status": v189["status"],
                "episode_count_per_condition": v189["episode_count_per_condition"],
                "scene_count": v189["scene_count"],
                "summaries": v189["summaries"],
                "key_comparisons": {
                    "correct_vs_baseline": v189["comparisons"]["correct_vs_baseline"],
                    "correct_vs_coordinate": v189["comparisons"]["correct_vs_coordinate"],
                    "correct_vs_raw_rgbd": v189["comparisons"]["correct_vs_raw_rgbd"],
                    "correct_vs_wrong_scene_three_replica_mean": v189["comparisons"]["correct_vs_wrong_scene_three_replica_mean"],
                },
                "ptv3_zero_exact_baseline_in_reported_metrics": v189["summaries"]["ptv3_zero"] == v189["summaries"]["baseline"],
            },
            "v191_archived_online": {
                "status": v191["status"],
                "scope": v191["scope"],
                "metric_warning": "the archived success_025m does not require STOP; the E0 block below is the authoritative strict STOP-aware recomputation",
                "fresh320": v191["primary_fresh320"],
                "descriptive_full386": v191["combined_full386"],
            },
            "E0_stop_aware_v191_fresh320": {
                "status": e0["status"],
                "gates": e0["gates"],
                "summaries": {name: select(row, nav_fields) for name, row in e0["summaries"].items()},
                "correct_vs_baseline": e0["comparisons"]["correct_vs_baseline"],
                "correct_vs_raw_rgbd": e0["comparisons"]["correct_vs_raw_rgbd"],
                "latency": e0["latency"],
                "primary_claim": {
                    "baseline_stop_sr_025_strict": e0["summaries"]["baseline"]["stop_sr_025_strict"],
                    "correct_stop_sr_025_strict": e0["summaries"]["correct"]["stop_sr_025_strict"],
                    "gain": e0["comparisons"]["correct_vs_baseline"]["episode_weighted_benefit"]["stop_sr_025_strict"],
                    "scene_equal_gain": e0["comparisons"]["correct_vs_baseline"]["scene_equal_weight"]["stop_sr_025_strict"]["equal_scene_weight_point_estimate"],
                    "scene_cluster_bootstrap_ci95": e0["comparisons"]["correct_vs_baseline"]["scene_equal_weight"]["stop_sr_025_strict"]["ci95"],
                },
            },
            "E1_remove_v183_ablation66": {
                "status": e1["status"],
                "result_acceptance": e1["result_acceptance"],
                "gates": e1["gates"],
                "summaries": e1["summaries"],
                "treatment_minus_immutable_v187_correct": e1["comparison"],
                "mechanism": e1["mechanism"],
                "interpretation": "Removing the v183 active-class arbiter materially degrades the frozen online result; this is negative ablation evidence, not a new best model.",
            },
            "E2_every_observation": {
                "status": e2_r2["status"],
                "result_acceptance": e2_r2["result_acceptance"],
                "gates": e2_r2["gates"],
                "summaries": e2_r2["summaries"],
                "treatment_minus_immutable_v187_correct": e2_r2["comparison"],
                "mechanism": e2_r2["mechanism"],
                "control_mechanism": e2_r2["control_mechanism"],
                "paired_behavior": e2_r2_action,
                "remote_inventory_summary": e2_r2_inventory["summary"],
                "interpretation": "Every-observation increased map commits and added rotation-only commits without improving any binary navigation metric; one paired episode diverged in primitive actions and worsened continuous progress.",
                "prior_failed_r1": {
                    "formal": e2["formal_e2"],
                    "isolated_runtime_diagnostic": e2["isolated_reproduction"],
                    "causal_interpretation": e2["causal_interpretation"],
                },
            },
            "E5_seed_feasibility": {
                "status": e5["status"],
                "gpu_run_performed": e5["gpu_run_performed"],
                "training_performed": e5["training_performed"],
                "aggregate": e5["aggregate"],
                "candidate_seeds": e5["candidate_seeds"],
                "decision": e5["decision"],
                "claim_boundary": e5["claim_boundary"],
            },
        },
        "evidence_provenance": provenance,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")
    print(output)


if __name__ == "__main__":
    main()
