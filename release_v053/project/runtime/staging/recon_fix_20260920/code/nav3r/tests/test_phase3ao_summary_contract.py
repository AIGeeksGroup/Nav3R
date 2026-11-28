from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import summarize_phase3ao_pose_uncertainty_multiseed as summary


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path, *, duplicate_candidate_hash: bool = False):
    parents = {}
    reports = {}
    for seed in (42, 123, 777):
        parent = tmp_path / f"parent_seed{seed}.safetensors"
        parent.write_bytes(f"parent-{seed}".encode())
        candidate = tmp_path / f"candidate_seed{seed}.safetensors"
        candidate.write_bytes(
            b"duplicate"
            if duplicate_candidate_hash
            else f"candidate-{seed}".encode()
        )
        provenance_artifacts = {}
        for name in (
            "parent_training_config",
            "candidate_training_config",
            "parent_clean_metrics",
            "candidate_clean_metrics",
        ):
            artifact_dir = tmp_path / f"{name}_seed{seed}"
            artifact_dir.mkdir()
            artifact = artifact_dir / "artifact.json"
            artifact.write_text(f"{name}-{seed}", encoding="utf-8")
            provenance_artifacts[name] = {
                "path": str(artifact),
                "sha256": _sha256(artifact),
            }
            if name.endswith("clean_metrics"):
                run_config = artifact_dir / "run_config.json"
                run_config.write_text(
                    f"run-config-{name}-{seed}", encoding="utf-8"
                )
                provenance_artifacts[name]["run_config_sha256"] = _sha256(
                    run_config
                )
        acceptance_records = []
        for noise_seed in (20260721, 20260722, 20260723):
            metrics = {}
            for role in ("parent", "candidate"):
                metrics_dir = (
                    tmp_path / f"{role}_seed{seed}_noise{noise_seed}"
                )
                metrics_dir.mkdir()
                metrics_path = metrics_dir / "metrics.json"
                metrics_path.write_text(
                    f"{role}-{seed}-{noise_seed}", encoding="utf-8"
                )
                run_config = metrics_dir / "run_config.json"
                run_config.write_text(
                    f"run-config-{role}-{seed}-{noise_seed}",
                    encoding="utf-8",
                )
                metrics[role] = {
                    "path": str(metrics_path),
                    "sha256": _sha256(metrics_path),
                    "run_config_sha256": _sha256(run_config),
                }
            acceptance_records.append(
                {
                    "noise_seed": noise_seed,
                    "passed_pair_gate": True,
                    "correlation_improvement": 0.03,
                    "gap_improvement": 0.006,
                    "candidate_metrics": {
                        "local_gate_confidence_error_correlation": -0.1,
                        "local_gate_high_minus_low_error": -0.2,
                    },
                    "candidate_over_parent_ratios": {
                        "raw_acc": 0.99,
                        "raw_comp": 0.98,
                    },
                    "parent_path": metrics["parent"]["path"],
                    "parent_sha256": metrics["parent"]["sha256"],
                    "parent_run_config_sha256": metrics["parent"][
                        "run_config_sha256"
                    ],
                    "candidate_path": metrics["candidate"]["path"],
                    "candidate_sha256": metrics["candidate"]["sha256"],
                    "candidate_run_config_sha256": metrics["candidate"][
                        "run_config_sha256"
                    ],
                }
            )
        parents[str(seed)] = {
            "weights": str(parent),
            "weights_sha256": _sha256(parent),
        }
        report = {
            "accepted": True,
            "training_seed": seed,
            "official_test_set_used": False,
            "clean": {"passed_gate": True},
            "phase3an_pose_uncertainty_contract": {"passed": True},
            "acceptance_records": acceptance_records,
            "artifacts": {
                "parent_weights": {
                    "path": str(parent),
                    "sha256": _sha256(parent),
                },
                "candidate_weights": {
                    "path": str(candidate),
                    "sha256": _sha256(candidate),
                },
                **provenance_artifacts,
            },
        }
        report_path = tmp_path / f"report_seed{seed}.json"
        _write_json(report_path, report)
        reports[seed] = report_path
    policy = {
        "status": "predeclared_while_phase3an_stage_b_is_running",
        "required_training_seeds": [42, 123, 777],
        "parents": parents,
        "training": {
            "training_batches": 100,
            "evaluated_checkpoint": 100,
            "checkpoint_search": False,
        },
        "validation": {
            "complete_pair_count": 9,
            "all_pairs_must_pass": True,
            "both_material_reliability_improvements_required": True,
            "minimum_correlation_improvement": 0.02,
            "minimum_gap_improvement": 0.005,
        },
        "provenance": {
            "every_seed_must_use_its_own_parent": True,
            "three_candidate_weights_must_be_distinct": True,
            "weights_configs_metrics_and_training_configs_must_be_sha256_recorded": True,
        },
        "no_hyperparameter_sweep": True,
        "official_test_set_used": False,
        "navigation_allowed": False,
    }
    policy_path = tmp_path / "policy.json"
    _write_json(policy_path, policy)
    return policy_path, reports


def _run(
    monkeypatch,
    tmp_path: Path,
    policy: Path,
    reports: dict[int, Path],
) -> tuple[int, dict]:
    output = tmp_path / "output.json"
    argv = [
        "summary",
        "--policy",
        str(policy),
        *[
            item
            for seed in (42, 123, 777)
            for item in ("--seed", f"{seed}={reports[seed]}")
        ],
        "--output",
        str(output),
    ]
    monkeypatch.setattr("sys.argv", argv)
    status = summary.main()
    return status, json.loads(output.read_text(encoding="utf-8"))


def test_phase3ao_summary_accepts_exact_nine_pair_contract(
    monkeypatch, tmp_path: Path
) -> None:
    policy, reports = _fixture(tmp_path)
    status, output = _run(monkeypatch, tmp_path, policy, reports)
    assert status == 0
    assert output["accepted"] is True
    assert output["evaluated_pair_count"] == 9
    assert output["distinct_candidate_weights"] is True


def test_phase3ao_summary_rejects_duplicate_candidate_hashes(
    monkeypatch, tmp_path: Path
) -> None:
    policy, reports = _fixture(
        tmp_path, duplicate_candidate_hash=True
    )
    status, output = _run(monkeypatch, tmp_path, policy, reports)
    assert status == 2
    assert output["accepted"] is False
    assert output["distinct_candidate_weights"] is False


def test_phase3ao_summary_requires_both_reliability_improvements(
    monkeypatch, tmp_path: Path
) -> None:
    policy, reports = _fixture(tmp_path)
    report = json.loads(reports[777].read_text(encoding="utf-8"))
    report["acceptance_records"][1]["gap_improvement"] = 0.0049
    _write_json(reports[777], report)
    status, output = _run(monkeypatch, tmp_path, policy, reports)
    assert status == 2
    assert output["accepted"] is False
    failed = [
        pair
        for pair in output["pairs"]
        if pair["training_seed"] == 777
        and pair["noise_seed"] == 20260722
    ]
    assert len(failed) == 1
    assert failed[0]["passed"] is False


def test_phase3ao_summary_rejects_metrics_changed_after_reporting(
    monkeypatch, tmp_path: Path
) -> None:
    policy, reports = _fixture(tmp_path)
    report = json.loads(reports[123].read_text(encoding="utf-8"))
    changed = Path(report["acceptance_records"][0]["candidate_path"])
    changed.write_text("changed-after-report", encoding="utf-8")
    status, output = _run(monkeypatch, tmp_path, policy, reports)
    assert status == 2
    failed = [
        pair
        for pair in output["pairs"]
        if pair["training_seed"] == 123
        and pair["noise_seed"] == 20260721
    ]
    assert len(failed) == 1
    assert failed[0]["metrics_provenance_valid"] is False
