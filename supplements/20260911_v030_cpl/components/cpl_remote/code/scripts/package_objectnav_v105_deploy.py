#!/usr/bin/env python3
"""Build a hash-locked realtime ObjectNav v105 deployment checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_ptv3_candidate_token_ranker_v43 import (
    sha256_file,
    state_dict_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--point-ranker-checkpoint", type=Path, required=True)
    parser.add_argument("--point-ranker-report", type=Path, required=True)
    parser.add_argument("--gate-checkpoint", type=Path, required=True)
    parser.add_argument("--gate-report", type=Path, required=True)
    parser.add_argument("--shared-task-adapter", type=Path)
    parser.add_argument("--shared-task-report", type=Path)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--allow-user-approved-discrete-fusion-loss-shortfall",
        action="store_true",
        help=(
            "Allow an exploratory navigation package only when the fusion's "
            "sole failed preregistered check is mean probability loss below "
            "baseline, while all discrete and causal checks pass."
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def fusion_selection_acceptance(
    gate_report: dict[str, Any],
    *,
    allow_user_approved_loss_shortfall: bool,
) -> dict[str, Any]:
    best = gate_report.get("best_selection") or {}
    gate = best.get("strict_fusion_gate") or {}
    failures = sorted(
        key for key, value in gate.items() if key != "passed" and value is not True
    )
    if gate_report.get("status") == "phase1_ready" and gate.get("passed") is True:
        return {
            "mode": "predeclared_fusion_gate_pass",
            "original_status": "phase1_ready",
            "original_gate_passed": True,
            "original_gate_failures": [],
            "user_approved_override": False,
            "probability_calibration_claim_eligible": True,
        }
    allowed_failure = [
        "correct_loss_advantage_ci_low_above_zero_primary_controls",
        "correct_loss_below_frozen_mtu3d_baseline",
    ]
    conditions = best.get("conditions") or {}
    correct = conditions.get("correct") or {}
    baseline = conditions.get("baseline") or {}
    joint_gain = float(correct.get("joint_accuracy", -1.0)) - float(
        baseline.get("joint_accuracy", 1.0)
    )
    ground_gain = float(correct.get("ground_accuracy", -1.0)) - float(
        baseline.get("ground_accuracy", 1.0)
    )
    if (
        allow_user_approved_loss_shortfall
        and gate_report.get("status") == "fail"
        and gate.get("passed") is False
        and failures == allowed_failure
        and joint_gain >= 0.01
        and ground_gain >= -0.005
        and gate_report.get("formal_navigation_evaluation_eligible") is True
    ):
        return {
            "mode": "explicit_user_approved_probability_loss_family_shortfall",
            "original_status": "fail",
            "original_gate_passed": False,
            "original_gate_failures": failures,
            "user_approved_override": True,
            "observed_joint_accuracy_gain": joint_gain,
            "observed_ground_accuracy_gain": ground_gain,
            "probability_calibration_claim_eligible": False,
            "formal_navigation_evaluation_eligible": True,
        }
    raise RuntimeError(
        "deployment refuses fusion gate; "
        f"status={gate_report.get('status')}, failures={failures}, "
        f"joint_gain={joint_gain:.6f}, ground_gain={ground_gain:.6f}, "
        f"loss_shortfall_approved={allow_user_approved_loss_shortfall}"
    )


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.project_root.resolve()))
    from nav3r.integration.mtu3d_ptv3_confidence_logit_fusion_v105 import (
        FrozenV102ConfidenceLogitFusionV105,
        V105_ADAPTER_SCHEMA,
        embed_frozen_v102_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_calibrated_confidence_logit_fusion_v108 import (
        FrozenV102CalibratedConfidenceLogitFusionV108,
        V108_ADAPTER_SCHEMA,
    )
    from nav3r.integration.ptv3_candidate_dual_type_ranker_v106 import (
        CandidateLocalPTV3DualTypeRankerV106,
    )
    from nav3r.integration.ptv3_candidate_goal_type_ranker_v104 import (
        CandidateLocalPTV3GoalTypeRankerV104,
    )
    from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
        CandidateLocalPTV3MaxTypeRankerV107,
    )
    from nav3r.integration.ptv3_candidate_type_ranker_v66 import (
        CandidateLocalPTV3TypeRankerV66,
    )

    for path in (
        args.point_ranker_checkpoint,
        args.point_ranker_report,
        args.gate_checkpoint,
        args.gate_report,
        args.stage2_checkpoint,
        args.sonata_checkpoint,
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    shared_pair = (args.shared_task_adapter, args.shared_task_report)
    if any(value is not None for value in shared_pair) and not all(
        value is not None for value in shared_pair
    ):
        raise ValueError("deployment shared task adapter/report are a matched pair")
    for path in shared_pair:
        if path is not None and (not path.is_file() or path.stat().st_size == 0):
            raise FileNotFoundError(path)

    ranker_report = read_json(args.point_ranker_report)
    gate_report = read_json(args.gate_report)
    ranker_payload = torch.load(
        args.point_ranker_checkpoint, map_location="cpu", weights_only=False
    )
    gate_payload = torch.load(
        args.gate_checkpoint, map_location="cpu", weights_only=False
    )
    if ranker_report.get("schema") != (
        "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
    ):
        raise RuntimeError("deployment requires a v102 hierarchical ranker report")
    ranker_gate = ranker_report.get("best_selection", {}).get(
        "strict_information_gate", {}
    )
    if ranker_gate.get("passed") is not True:
        raise RuntimeError("deployment refuses a ranker that failed its causal gate")
    if ranker_report.get("formal_hm3d_validation_touched") is not False:
        raise RuntimeError("deployment ranker touched formal HM3D validation")
    if ranker_payload.get("schema") != (
        "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
    ):
        raise RuntimeError("deployment ranker checkpoint schema mismatch")
    variant = str(ranker_payload.get("ranker_variant"))
    ranker_class = {
        "v66_type_hierarchical": CandidateLocalPTV3TypeRankerV66,
        "v104_goal_type_hierarchical": CandidateLocalPTV3GoalTypeRankerV104,
        "v106_dual_type_hierarchical": CandidateLocalPTV3DualTypeRankerV106,
        "v107_max_type_hierarchical": CandidateLocalPTV3MaxTypeRankerV107,
    }.get(variant)
    if ranker_class is None:
        raise RuntimeError(f"unsupported deployment ranker variant: {variant}")
    ranker = ranker_class(
        categories=ranker_payload["categories"],
        point_feature_dim=int(ranker_payload.get("point_feature_dim", 1088)),
        semantic_feature_dim=int(ranker_payload.get("semantic_feature_dim", 768)),
        rank=int(ranker_payload["rank"]),
        num_heads=int(ranker_payload["heads"]),
    )
    ranker.load_state_dict(ranker_payload["state_dict"], strict=True)
    if state_dict_sha256(ranker.state_dict()) != ranker_report.get(
        "selected_ranker_state_sha256_after_training"
    ):
        raise RuntimeError("deployment ranker tensor/report identity mismatch")

    fusion_variant = str(gate_payload.get("fusion_variant"))
    expected_gate_report_schema = {
        "v105_confidence": (
            "nav3r-frozen-v102-mtu3d-confidence-logit-training/v105"
        ),
        "v108_calibrated_confidence": (
            "nav3r-frozen-v102-mtu3d-calibrated-confidence-logit-training/v108"
        ),
    }.get(fusion_variant)
    if gate_report.get("schema") != expected_gate_report_schema:
        raise RuntimeError("deployment confidence-gate report schema mismatch")
    if gate_report.get("formal_evidence_eligible") is not True:
        raise RuntimeError("deployment refuses a diagnostic-only gate")
    if gate_report.get("formal_navigation_evaluation_eligible", True) is not True:
        raise RuntimeError("deployment gate is not eligible for navigation evaluation")
    source_acceptance = gate_report.get("ranker_source_acceptance") or {}
    coordinate_override = bool(
        source_acceptance.get("coordinate_specificity_user_approved_override")
    )
    if coordinate_override:
        gaps = source_acceptance.get("observed_top1_gaps") or {}
        audit = gate_report.get("point_control_binding_audit") or {}
        if not (
            source_acceptance.get("mode")
            == "explicit_user_approved_coordinate_specificity_shortfall"
            and source_acceptance.get("full_predeclared_causal_claim_eligible")
            is False
            and 0.0 <= float(gaps.get("coordinate_shuffle", -1.0)) < 0.01
            and float(gaps.get("semantic_shuffle", -1.0)) >= 0.01
            and float(gaps.get("ptv3_backbone_zero", -1.0)) >= 0.03
            and audit.get("schema") == "nav3r-candidate-control-binding-audit/v74"
            and audit.get("status") == "pass"
            and audit.get("gates", {}).get("passed") is True
        ):
            raise RuntimeError("deployment coordinate override metadata is invalid")
    fusion_gate = gate_report.get("best_selection", {}).get(
        "strict_fusion_gate", {}
    )
    fusion_acceptance = fusion_selection_acceptance(
        gate_report,
        allow_user_approved_loss_shortfall=(
            args.allow_user_approved_discrete_fusion_loss_shortfall
        ),
    )
    expected_gate_checkpoint_schema = {
        "v105_confidence": (
            "nav3r-frozen-v102-mtu3d-confidence-logit-checkpoint/v105"
        ),
        "v108_calibrated_confidence": (
            "nav3r-frozen-v102-mtu3d-calibrated-confidence-logit-checkpoint/v108"
        ),
    }.get(fusion_variant)
    if gate_payload.get("schema") != expected_gate_checkpoint_schema:
        raise RuntimeError("deployment gate checkpoint schema mismatch")
    ranker_sha = sha256_file(args.point_ranker_checkpoint)
    if gate_payload.get("ranker_checkpoint_sha256") != ranker_sha:
        raise RuntimeError("deployment gate and ranker checkpoint identities differ")
    if gate_report.get("point_ranker", {}).get("checkpoint_sha256") != ranker_sha:
        raise RuntimeError("deployment gate report and ranker identity differ")
    if bool(gate_payload.get("ground_only_fusion")) != bool(
        gate_report.get("ground_only_fusion")
    ):
        raise RuntimeError("deployment ground-only setting drifted")
    stage2_sha = sha256_file(args.stage2_checkpoint)
    declared_gate_stage2_sha = gate_payload.get("mtu3d_stage2_checkpoint_sha256")
    if declared_gate_stage2_sha is not None and (
        declared_gate_stage2_sha != stage2_sha
    ):
        raise RuntimeError("deployment gate and MTU3D stage-2 identities differ")
    shared_task_sha = gate_payload.get("shared_task_adapter_sha256")
    if shared_task_sha is not None:
        if args.shared_task_adapter is None or args.shared_task_report is None:
            raise RuntimeError("deployment gate requires its shared task adapter")
        shared_report = read_json(args.shared_task_report)
        if shared_report.get("schema") != (
            "nav3r-frozen-mtu3d-objectnav-task-training/v119"
        ):
            raise RuntimeError("deployment shared task report schema mismatch")
        shared_acceptance = gate_report.get(
            "shared_point_free_task_baseline", {}
        ).get("selection_acceptance", {})
        shared_predeclared_pass = (
            shared_report.get("status") == "phase1_ready"
            and shared_report.get("selection", {}).get("gate", {}).get("passed")
            is True
        )
        shared_approved_shortfall = (
            shared_acceptance.get("mode")
            == "explicit_user_approved_ground_shortfall"
            and shared_acceptance.get("user_approved_override") is True
            and shared_acceptance.get("original_gate_failures")
            == ["absolute_ground_at_least_35pct"]
            and float(shared_acceptance.get("observed_ground_accuracy", 0.0))
            >= 0.33
            and shared_report.get("status") == "fail"
            and shared_report.get("selection", {}).get("gate", {}).get("passed")
            is False
        )
        if not (shared_predeclared_pass or shared_approved_shortfall):
            raise RuntimeError("deployment shared task adapter failed its gate")
        if sha256_file(args.shared_task_adapter) != shared_task_sha or (
            shared_report.get("checkpoint_sha256") != shared_task_sha
        ):
            raise RuntimeError("deployment shared task identity drift")
        shared_payload = torch.load(
            args.shared_task_adapter, map_location="cpu", weights_only=False
        )
        if (
            shared_payload.get("mtu3d_stage2_checkpoint_sha256")
            != stage2_sha
        ):
            raise RuntimeError("deployment shared task/MTU3D identity drift")
        if (
            gate_report.get("shared_point_free_task_baseline", {}).get(
                "adapter_sha256"
            )
            != shared_task_sha
        ):
            raise RuntimeError("deployment gate report shared task identity drift")
        if shared_report.get("task_adapter_uses_points") is not False or (
            shared_report.get("task_adapter_uses_goal_coordinates") is not False
        ):
            raise RuntimeError("deployment shared task adapter is not point-free")
    elif any(value is not None for value in shared_pair):
        raise RuntimeError("deployment was given an unreferenced shared task adapter")

    fusion_class = {
        "v105_confidence": FrozenV102ConfidenceLogitFusionV105,
        "v108_calibrated_confidence": (
            FrozenV102CalibratedConfidenceLogitFusionV108
        ),
    }.get(fusion_variant)
    if fusion_class is None:
        raise RuntimeError(f"unsupported confidence fusion variant: {fusion_variant}")
    fusion = fusion_class(
        ranker, ranker_checkpoint_sha256=ranker_sha
    )
    for parameter in fusion.parameters():
        parameter.requires_grad = False
    expected_gate_names = {
        name
        for name, _ in fusion.named_parameters()
        if not name.startswith("ranker.")
        and not (
            bool(gate_payload.get("ground_only_fusion"))
            and name.startswith("decision_gate.")
        )
    }
    gate_state = gate_payload.get("gate_state") or {}
    if set(gate_state) != expected_gate_names:
        raise RuntimeError(
            "deployment gate state mismatch: "
            f"missing={sorted(expected_gate_names - set(gate_state))}, "
            f"unexpected={sorted(set(gate_state) - expected_gate_names)}"
        )
    named = dict(fusion.named_parameters())
    with torch.no_grad():
        for name, value in gate_state.items():
            named[name].copy_(value.to(named[name].dtype))

    embedded = embed_frozen_v102_ranker(
        ranker,
        ranker_variant=variant,
        source_checkpoint_sha256=ranker_sha,
    )
    adapter_state = {
        f"point_memory_adapter.{name}": value.detach().cpu().clone()
        for name, value in gate_state.items()
    }
    payload = {
        "schema": {
            "v105_confidence": V105_ADAPTER_SCHEMA,
            "v108_calibrated_confidence": V108_ADAPTER_SCHEMA,
        }[fusion_variant],
        "state_dict": adapter_state,
        "architecture": fusion.audit(),
        "frozen_point_ranker": embedded,
        "ranker_variant": variant,
        "fusion_variant": fusion_variant,
        "ground_only_fusion": bool(gate_payload.get("ground_only_fusion")),
        "source_point_ranker_report_sha256": sha256_file(args.point_ranker_report),
        "source_gate_checkpoint_sha256": sha256_file(args.gate_checkpoint),
        "source_gate_report_sha256": sha256_file(args.gate_report),
        "mtu3d_stage2_checkpoint_sha256": stage2_sha,
        "sonata_checkpoint_sha256": sha256_file(args.sonata_checkpoint),
        "shared_task_adapter_sha256": shared_task_sha,
        "selection_gate": fusion_gate,
        "fusion_selection_acceptance": fusion_acceptance,
        "formal_evidence_eligible": True,
        "formal_navigation_evaluation_eligible": True,
        "full_predeclared_causal_claim_eligible": bool(
            gate_report.get("full_predeclared_causal_claim_eligible", True)
        ),
        "ranker_source_acceptance": source_acceptance,
        "point_control_binding_audit": gate_report.get(
            "point_control_binding_audit"
        ),
        "goal_coordinates_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    manifest = {
        "schema": "nav3r-objectnav-confidence-fusion-deploy-manifest/v1",
        "adapter": str(args.output.resolve()),
        "adapter_sha256": sha256_file(args.output),
        "ranker_checkpoint": str(args.point_ranker_checkpoint.resolve()),
        "ranker_checkpoint_sha256": ranker_sha,
        "gate_checkpoint": str(args.gate_checkpoint.resolve()),
        "gate_checkpoint_sha256": sha256_file(args.gate_checkpoint),
        "ranker_variant": variant,
        "fusion_variant": fusion_variant,
        "ground_only_fusion": bool(gate_payload.get("ground_only_fusion")),
        "selection_gate": fusion_gate,
        "fusion_selection_acceptance": fusion_acceptance,
        "formal_navigation_evaluation_eligible": True,
        "full_predeclared_causal_claim_eligible": bool(
            gate_report.get("full_predeclared_causal_claim_eligible", True)
        ),
        "ranker_source_acceptance": source_acceptance,
        "point_control_binding_audit": gate_report.get(
            "point_control_binding_audit"
        ),
        "shared_task_adapter": (
            str(args.shared_task_adapter.resolve())
            if args.shared_task_adapter is not None
            else None
        ),
        "shared_task_adapter_sha256": shared_task_sha,
        "shared_task_report": (
            str(args.shared_task_report.resolve())
            if args.shared_task_report is not None
            else None
        ),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
