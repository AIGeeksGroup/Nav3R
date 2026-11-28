from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import summarize_phase3aq_external_blind_reconstruction as summary


ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(tmp_path: Path):
    manifest = {
        "status": "frozen_before_first_nav3r_evaluation",
        "prior_nav3r_result_files_found": 0,
        "total_sequence_count": 26,
        "datasets": {
            "7scenes": {
                "sequences": {f"seven-{i}": {} for i in range(17)}
            },
            "NRGBD": {
                "sequences": {f"nrgbd-{i}": {} for i in range(9)}
            },
        },
    }
    manifest_path = tmp_path / "manifest.json"
    _write(manifest_path, manifest)
    model_policies = {}
    roots = {}
    for model, scale in (("baseline", 1.0), ("candidate", 0.9)):
        weights = tmp_path / f"{model}_model.safetensors"
        weights.write_bytes(model.encode())
        root = tmp_path / model
        roots[model] = root
        model_policies[model] = {
            "weights": str(weights),
            "weights_sha256": _sha256(weights),
            "in_chans": 5 if model == "baseline" else 6,
            "hint_confidence_mode": (
                "binary" if model == "baseline" else "mask_confidence"
            ),
            "local_hint_fusion": model == "candidate",
        }
        _write(
            root / "run_config.json",
            {
                "weights": str(weights),
                "in_chans": model_policies[model]["in_chans"],
                "hint_confidence_mode": model_policies[model][
                    "hint_confidence_mode"
                ],
                "local_hint_fusion": model == "candidate",
                "geometry_camera_policy": "input_both",
                "external_manifest_sha256": _sha256(manifest_path),
            },
        )
        _write(
            root / "completed.json",
            {
                "completed": True,
                "sequence_count": 26,
                "official_hm3d_test_set_used": False,
                "navigation_used": False,
            },
        )
        for dataset in ("7scenes", "NRGBD"):
            records = []
            for scene_id in manifest["datasets"][dataset]["sequences"]:
                records.append(
                    {
                        "scene_id": scene_id,
                        "raw_acc": 1.0 * scale,
                        "raw_comp": 1.0 * scale,
                        "metric_acc": 1.0 * scale,
                        "metric_comp": 1.0 * scale,
                        "raw_nc": 0.7 / scale,
                        "metric_nc": 0.7 / scale,
                    }
                )
            _write(
                root / dataset / "metrics.json",
                {
                    "sequence_count": len(records),
                    "per_scene": records,
                    "weights_sha256": _sha256(weights),
                    "external_manifest_sha256": _sha256(manifest_path),
                    "official_hm3d_test_set_used": False,
                    "navigation_used": False,
                },
            )
    policy = {
        "status": (
            "predeclared_before_external_evaluator_changes_or_first_"
            "model_evaluation"
        ),
        "external_manifest_sha256": _sha256(manifest_path),
        "models": {
            "same_policy_phase1_baseline": model_policies["baseline"],
            "phase3am_candidate": model_policies["candidate"],
        },
        "fixed_evaluation": {"sequence_count": 26},
        "acceptance": {
            "raw_accuracy_candidate_over_baseline_max": 1.0,
            "raw_completeness_candidate_over_baseline_max": 1.0,
            "metric_accuracy_candidate_over_baseline_max": 1.01,
            "metric_completeness_candidate_over_baseline_max": 1.01,
            "raw_normal_min_retention": 0.99,
            "metric_normal_min_retention": 0.99,
        },
        "official_hm3d_test_set_used": False,
        "navigation_allowed": False,
    }
    policy_path = tmp_path / "policy.json"
    _write(policy_path, policy)
    return policy_path, manifest_path, roots


def _run(monkeypatch, tmp_path: Path, policy, manifest, roots):
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "summary",
            "--policy",
            str(policy),
            "--manifest",
            str(manifest),
            "--baseline-root",
            str(roots["baseline"]),
            "--candidate-root",
            str(roots["candidate"]),
            "--output",
            str(output),
        ],
    )
    status = summary.main()
    return status, json.loads(output.read_text(encoding="utf-8"))


def test_external_blind_summary_accepts_both_datasets(
    monkeypatch, tmp_path: Path
) -> None:
    policy, manifest, roots = _fixture(tmp_path)
    status, output = _run(
        monkeypatch, tmp_path, policy, manifest, roots
    )
    assert status == 0
    assert output["accepted"] is True
    assert abs(
        output["aggregate_raw_accuracy_improvement_fraction"] - 0.1
    ) < 1e-12
    assert abs(
        output["aggregate_raw_completeness_improvement_fraction"] - 0.1
    ) < 1e-12


def test_external_blind_summary_requires_each_dataset(
    monkeypatch, tmp_path: Path
) -> None:
    policy, manifest, roots = _fixture(tmp_path)
    path = roots["candidate"] / "NRGBD" / "metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for record in payload["per_scene"]:
        record["raw_comp"] = 1.01
    _write(path, payload)
    status, output = _run(
        monkeypatch, tmp_path, policy, manifest, roots
    )
    assert status == 2
    assert output["accepted"] is False
    assert output["dataset_results"]["NRGBD"]["gates"]["raw_comp"] is False


def test_external_evaluator_and_runner_freeze_raw_contract() -> None:
    evaluator = (
        ROOT / "nav3r" / "eval" / "out_of_domain_mv_recon.py"
    ).read_text(encoding="utf-8")
    runner = (
        ROOT / "scripts" / "run_phase3aq_external_blind_reconstruction.sh"
    ).read_text(encoding="utf-8")
    for token in (
        "select_reconstruction_cameras",
        "metric_pred_points",
        '"raw_acc"',
        '"raw_comp"',
        '"metric_acc"',
        '"metric_comp"',
        '"metrics.json"',
        '"run_config.json"',
        "external_manifest_sha256",
        "key: float(value)",
    ):
        assert token in evaluator
    for token in (
        "--geometry_camera_policy input_both",
        "--datasets 7scenes NRGBD",
        "--no_save_artifacts",
        "--no-mvsplat_adaptive_depth",
        "same_policy_phase1",
        "phase3am",
    ):
        assert token in runner
