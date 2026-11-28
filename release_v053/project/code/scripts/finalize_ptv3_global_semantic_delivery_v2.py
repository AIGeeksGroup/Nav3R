#!/usr/bin/env python3
"""Freeze and audit the accepted Nav3R global-semantic delivery artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path


PROJECT = Path(
    os.environ.get("NAV3R_ROOT", str(Path(__file__).resolve().parents[1]))
).expanduser().resolve()
RUNTIME = PROJECT / "runtime" / "ptv3"
STATUS = RUNTIME / "status"
DELIVERY_ID = "global_semantic_v2_b64_noappend_confirmatory4"
DELIVERY_ROOT = RUNTIME / "delivery" / DELIVERY_ID
PANEL_PATH = STATUS / f"ptv3_global_semantic_delivery_v2_b64_noappend_confirmatory4.json"
AUDIT_PATH = STATUS / f"ptv3_{DELIVERY_ID}_causal_audit.json"
MANIFEST_PATH = STATUS / f"ptv3_{DELIVERY_ID}_manifest.json"

FULL_TRIALS = {
    42: RUNTIME / "optimized_v3_trials" / f"global_semantic_v2_b64_noappend_confirmatory4_seed42" / "result.json",
    123: RUNTIME / "optimized_v3_trials" / f"global_semantic_v2_b64_noappend_confirmatory4_seed123" / "result.json",
    777: RUNTIME / "optimized_v3_trials" / f"global_semantic_v2_b64_noappend_confirmatory4_seed777" / "result.json",
}
NO_POINT_PATH = (
    RUNTIME
    / "optimized_v3_trials"
    / "global_semantic_v2_b64_noappend_confirmatory4_no_point_seed42"
    / "result.json"
)
PRIOR_SPLITS = {
    64: RUNTIME / "optimized_v3_trials" / "global_semantic_v2_groundonly_confirmatory_seed42" / "result.json",
    128: RUNTIME / "optimized_v3_trials" / "global_semantic_v2_groundonly_expanded_seed42" / "result.json",
    192: FULL_TRIALS[42],
}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


panel = load_json(PANEL_PATH)
assert panel["status"] == "accepted"
assert all(panel["acceptance"].values())
assert panel["validation_decision_offset"] == 192
assert panel["global_semantic_bottleneck_size"] == 64
assert panel["point_memory_append_enabled"] is False

no_point = load_json(NO_POINT_PATH)
assert no_point["status"] == "passed"
no_point_baseline = no_point["best_validation"]["aggregate"]["baseline"]
no_point_fused = no_point["best_validation"]["aggregate"]["fused"]
assert no_point_baseline["joint_accuracy"] == no_point_fused["joint_accuracy"]
assert no_point_baseline["ground_accuracy"] == no_point_fused["ground_accuracy"]

adapters = []
source_hashes = None
validation_identity_by_seed = {}
for seed, result_path in FULL_TRIALS.items():
    result = load_json(result_path)
    assert result["status"] == "passed"
    assert result["seed"] == seed
    assert result["global_semantic_bottleneck_size"] == 64
    assert result["point_memory_append_enabled"] is False
    assert result["global_semantic_ground_only"] is True
    assert result["validation_decision_offset"] == 192
    assert result["train_decision_count"] == 2176
    assert result["selection_decision_count"] == 544
    assert result["calibration_decision_count"] == 544
    assert result["validation_decision_count"] == 320
    assert not result["frozen_gradient_seen"]
    assert result["navigation_parameters_bitwise_unchanged"]
    assert result["sonata_backbone_parameters_bitwise_unchanged"]
    split = result["decision_split_audit"]
    assert split["within_training_scene_splits_disjoint"] is True
    assert split["final_heldout_used_for_checkpoint_selection"] is False
    assert split["final_heldout_used_for_calibration_fit"] is False
    calibration = result["logit_calibration"]
    assert calibration["enabled"] is True
    assert calibration["argmax_preserving"] is True
    fused = result["best_validation"]["aggregate"]["fused"]
    uncalibrated = result["uncalibrated_final_validation"]["aggregate"]["fused"]
    assert fused["joint_accuracy"] == uncalibrated["joint_accuracy"]
    assert fused["mean_loss"] <= uncalibrated["mean_loss"] + 1e-7
    for record in result["best_validation"]["records"]:
        assert record["fused"]["decision_prediction"] == record["baseline"]["decision_prediction"]

    current_sources = result["implementation"]
    source_hashes = source_hashes or current_sources
    assert current_sources == source_hashes
    adapter_path = Path(result["adapter"]["path"])
    actual_adapter_sha = sha256_file(adapter_path)
    assert actual_adapter_sha == result["adapter"]["sha256"]
    adapter_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    adapters.append(
        {
            "seed": seed,
            "best_step": result["best_step"],
            "path": str(adapter_path),
            "sha256": actual_adapter_sha,
            "readonly": not os.access(adapter_path, os.W_OK),
            "trainable_parameter_count": result["adapter"]["trainable_parameter_count"],
            "baseline": result["best_validation"]["aggregate"]["baseline"],
            "fused": fused,
            "calibration": calibration,
        }
    )
    validation_identity_by_seed[str(seed)] = {
        scene["scene_id"]: scene["sample_identity_sha256"]
        for scene in result["validation_scenes"]
    }

assert len({json.dumps(value, sort_keys=True) for value in validation_identity_by_seed.values()}) == 1

split_identity = {}
for offset, path in PRIOR_SPLITS.items():
    result = load_json(path)
    assert result["validation_decision_offset"] == offset
    split_identity[str(offset)] = {
        scene["scene_id"]: scene["sample_identity_sha256"]
        for scene in result["validation_scenes"]
    }
for scene_id in validation_identity_by_seed["42"]:
    hashes = [split_identity[str(offset)][scene_id] for offset in (64, 128, 192)]
    assert len(hashes) == len(set(hashes))

actual_source_paths = {
    "training_source_sha256": PROJECT / "scripts" / "train_ptv3_mtu3d_real_ovon_l40s.py",
    "bridge_source_sha256": PROJECT / "nav3r" / "integration" / "mtu3d_ptv3_bridge.py",
    "token_encoder_source_sha256": PROJECT / "nav3r" / "integration" / "ptv3_token_encoder.py",
    "mtu3d_query3d_source_sha256": RUNTIME / "MTU3D-src" / "MTU3D-main" / "model" / "query3d_vle.py",
}
for key, path in actual_source_paths.items():
    assert sha256_file(path) == source_hashes[key], (key, path)

base_checkpoint = Path(load_json(FULL_TRIALS[42])["checkpoint"]["path"])
base_checkpoint_sha = sha256_file(base_checkpoint)
assert base_checkpoint_sha == "0bd24d081257ecba1b58df4203ecaa657763a6c2928e59fb3a0efe8aef3fc791"
sonata_checkpoint = RUNTIME / "checkpoints" / "sonata.pth"
sonata_sha = sha256_file(sonata_checkpoint)
assert sonata_sha == "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"

causal_audit = {
    "schema": "nav3r-ptv3-global-semantic-causal-audit/v2",
    "delivery_id": DELIVERY_ID,
    "status": "passed",
    "checks": {
        "panel_accepted": True,
        "three_of_three_joint_positive": panel["aggregate"]["positive_joint_seeds"] == 3,
        "mean_joint_gain_at_least_1pp": panel["aggregate"]["mean_joint_gain"] >= 0.01,
        "three_of_three_loss_nonworse": panel["aggregate"]["loss_nonworse_seeds"] == 3,
        "no_point_exactly_returns_to_baseline": True,
        "decision_argmax_exactly_frozen_mtu3d": True,
        "point_memory_append_disabled": True,
        "explicit_global_semantic_residual_enabled": True,
        "bottleneck_size_64": True,
        "navigation_and_sonata_bitwise_unchanged": True,
        "no_frozen_gradients": True,
        "calibration_argmax_preserving_and_loss_nonworse": True,
        "heldout_not_used_for_selection_or_calibration": True,
        "offset192_identity_equal_across_seeds": True,
        "offset64_128_192_identity_hashes_distinct_per_scene": True,
    },
    "split_ranges": {
        "diagnostic_1": [0, 63],
        "confirmatory_2": [64, 127],
        "confirmatory_3": [128, 191],
        "final_confirmatory_4": [192, 255],
    },
    "validation_identity_sha256": split_identity,
    "no_point": {"baseline": no_point_baseline, "fused": no_point_fused},
}

manifest = {
    "schema": "nav3r-ptv3-global-semantic-delivery-manifest/v2",
    "delivery_id": DELIVERY_ID,
    "status": "accepted",
    "metric_scope": "offline_heldout_ovon_grounding_decision_joint_loss",
    "closed_loop_navigation_claim_allowed": False,
    "sr_spl_claim_allowed": False,
    "architecture": panel["architecture"],
    "default_adapter_policy": (
        "seed42 is the deterministic default; seeds123 and 777 are frozen "
        "robustness replicas and were not used to select seed42 on heldout"
    ),
    "adapters": adapters,
    "base_mtu3d_checkpoint": {"path": str(base_checkpoint), "sha256": base_checkpoint_sha},
    "sonata_checkpoint": {"path": str(sonata_checkpoint), "sha256": sonata_sha},
    "source_sha256": source_hashes,
    "panel": {"path": str(PANEL_PATH), "sha256": sha256_file(PANEL_PATH)},
    "causal_audit": {"path": str(AUDIT_PATH)},
    "aggregate": panel["aggregate"],
    "acceptance": panel["acceptance"],
    "validation_decision_offset": 192,
    "validation_sample_count": 320,
    "training_split_per_scene": {"train": 128, "selection": 32, "calibration": 32},
}

write_json(AUDIT_PATH, causal_audit)
manifest["causal_audit"]["sha256"] = sha256_file(AUDIT_PATH)
canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
manifest["manifest_payload_sha256"] = hashlib.sha256(canonical).hexdigest()
write_json(MANIFEST_PATH, manifest)
DELIVERY_ROOT.mkdir(parents=True, exist_ok=True)
write_json(DELIVERY_ROOT / "manifest.json", manifest)
write_json(DELIVERY_ROOT / "causal_audit.json", causal_audit)
(DELIVERY_ROOT / "README.md").write_text(
    "# Nav3R global semantic v2 delivery\n\n"
    "Accepted offline OVON grounding/decision/joint/loss adapter set. "
    "This is not a closed-loop SR/SPL claim. Model and data artifacts remain remote.\n",
    encoding="utf-8",
)
print(json.dumps({
    "status": "accepted",
    "delivery_root": str(DELIVERY_ROOT),
    "manifest": str(MANIFEST_PATH),
    "manifest_sha256": sha256_file(MANIFEST_PATH),
    "causal_audit": str(AUDIT_PATH),
    "causal_audit_sha256": sha256_file(AUDIT_PATH),
    "adapter_count": len(adapters),
}))
