#!/usr/bin/env python3
"""Build a SYNTHETIC v182b fixture for dry-runs / pipeline smokes (structure only).

Purpose: exercise build_v182b_deployment_provenance.py, the worker's v182b
validators (under --v182b-pipeline-smoke-only) and the E5/E6 package generator
BEFORE the formal bare-frame trainer runs exist.  Every fixture report carries
``synthetic_fixture: true``; every validator rejects it unless the caller is
explicitly in pipeline-smoke mode, and the package generator refuses it outside
``--dry-run --allow-synthetic-provenance``.  Nothing here may be deployed or
cited.

Two modes:

* ``--from-original-v182`` (default; CPU only): the original v182 Phase-B
  reports with the bare-frame contract applied (reference_frame, null task
  adapter, bare rollout policy) and a THREE-WAY scene partition in which the
  confirmation scenes are carved out of the original training scenes so they
  are disjoint from both training and selection scenes.  Adapter files are
  random blobs.  No probe records are linked (the original seed-123 probe is
  v132-frame evidence and must never feed a bare mechanism report).
* ``--from-v182b-smoke DIR``: DIR is the trainer agent's REAL bare-frame smoke
  Phase-B directory (training_report.json + best_adapter_v182b.pt, reference
  frame bare_mtu3d, null task adapter, bare labels).  Seed 123 keeps the REAL
  checkpoint (so the worker's payload checks run against real bytes); the two
  other seeds are structural copies with random blobs.  The scene partition is
  overridden so the smoke capture's scenes become the confirmation scenes
  (``--confirmation-scenes``), with placeholder training/selection scene ids;
  status/gate flags are forced to the passing values (all recorded in
  ``fixture_overrides``).  Used only for the GPU pipeline smoke together with
  ``build_v182b_deployment_provenance.py --pipeline-smoke --e4-evaluation``.

usage:
  make_v182b_dryrun_fixture.py --runtime-root R --output R/ptv3/bare_v182b_dryrun_fixture_<date>
  make_v182b_dryrun_fixture.py --runtime-root R --from-v182b-smoke R/ptv3/bare_v182b_smoke_r1_<date>/gate \
      --confirmation-scenes 741Fdj7NLF9,fRZhp6vWGw7 --output R/ptv3/bare_v182b_smoke_fixture_<date>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[2]))
from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (  # noqa: E402
    SEEDS,
    V182B_REFERENCE_FRAME,
    V182B_ROLLOUT_POLICY,
    v132_markers_present,
)

GATE_DIRS = {
    42: "ptv3/objectnav_v182_layer34_gate_formal_r3_seed42_20260823",
    123: "ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823",
    777: "ptv3/objectnav_v182_layer34_gate_formal_r2_seed777_20260823",
}
CONFIRMATION_CARVE_COUNT = 12
WRITE_RULE_DATE_TOKEN = "20260918"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def apply_bare_contract(report: dict, adapter_path: Path, adapter_sha: str, source_sha: str) -> dict:
    out = dict(report)
    out["synthetic_fixture"] = True
    out["reference_frame"] = V182B_REFERENCE_FRAME
    out["fusion_mode"] = "objectnav_v182b_gate"
    out["shared_point_free_task_adapter_used"] = False
    out["shared_task_adapter_checkpoint_sha256"] = None
    out["shared_task_adapter_sha256"] = None
    out["shared_task_report_sha256"] = None
    out["shared_task_selection_acceptance"] = None
    out["same_shared_task_delta_for_baseline_correct_and_controls"] = None
    out["adapter_checkpoint"] = str(adapter_path)
    out["adapter_checkpoint_sha256"] = adapter_sha
    out["v182_frozen_source_adapter_sha256"] = source_sha
    labels = dict(report["v182_onpolicy_label_acceptance"])
    checks = dict(labels["checks"])
    checks.pop("frozen_v175_rollout_policy_only", None)
    checks.pop("collector_uses_exact_shared_task_baseline", None)
    checks["frozen_mtu3d_baseline_rollout_policy_only"] = True
    checks["collector_is_bare_frozen_mtu3d"] = True
    labels.update(
        rollout_policy=V182B_ROLLOUT_POLICY,
        observed_rollout_policies=[V182B_ROLLOUT_POLICY],
        collector_point_adapter_sha256=None,
        collector_shared_task_adapter_sha256=None,
        checks=checks,
        passed=all(checks.values()),
    )
    out["v182_onpolicy_label_acceptance"] = labels
    frozen = dict(report["frozen_integrity"])
    frozen.pop("shared_point_free_task_adapter_state_unchanged", None)
    out["frozen_integrity"] = frozen
    return out


def from_original(report: dict, adapter_path: Path, adapter_sha: str, source_sha: str) -> dict:
    out = apply_bare_contract(report, adapter_path, adapter_sha, source_sha)
    out["fixture_note"] = (
        "structure copied from the original v182 report; NOT a bare-frame training run; "
        f"confirmation scenes = last {CONFIRMATION_CARVE_COUNT} original training scenes (removed from training)"
    )
    training = list(map(str, report["training_scenes"]))
    selection = list(map(str, report["selection_scenes"]))
    confirmation = training[-CONFIRMATION_CARVE_COUNT:]
    out["training_scenes"] = training[:-CONFIRMATION_CARVE_COUNT]
    out["selection_scenes"] = selection
    out["confirmation_scenes"] = confirmation
    assert not (set(confirmation) & set(selection)) and not (set(confirmation) & set(out["training_scenes"]))
    out["fixture_overrides"] = ["scene partition carved from the original training scenes"]
    return out


def from_v182b_smoke(report: dict, adapter_path: Path, adapter_sha: str, source_sha: str, *, seed: int, confirmation: list[str], gain: float) -> dict:
    out = apply_bare_contract(report, adapter_path, adapter_sha, source_sha)
    overrides = []
    out["seed"] = seed
    if out.get("status") != "phase1_ready":
        out["status"] = "phase1_ready"; overrides.append("status -> phase1_ready")
    frozen = dict(out["frozen_integrity"])
    for key, value in frozen.items():
        if value is not True:
            frozen[key] = True; overrides.append(f"frozen_integrity.{key} -> true")
    out["frozen_integrity"] = frozen
    dynamic = dict(out.get("v182_dynamic_layer34_source_audit") or {})
    for key in ("passed", "trained_public_gate_nonzero", "coordinate_changes_public_query_or_logits"):
        if dynamic.get(key) is not True:
            dynamic[key] = True; overrides.append(f"v182_dynamic_layer34_source_audit.{key} -> true")
    out["v182_dynamic_layer34_source_audit"] = dynamic
    gates = dict(out.get("overall_gates") or {})
    for key in ("frozen_integrity_passed", "v182_dynamic_layer34_source_audit_passed_or_not_applicable"):
        if gates.get(key) is not True:
            gates[key] = True; overrides.append(f"overall_gates.{key} -> true")
    out["overall_gates"] = gates
    for key in ("training_scenes", "selection_scenes"):
        current = set(map(str, out.get(key) or []))
        if current & set(confirmation) or not current:
            out[key] = [f"fixture_{key[:-7]}_placeholder_{seed}"]
            overrides.append(f"{key} -> placeholder (smoke capture scenes are the confirmation scenes)")
    out["confirmation_scenes"] = list(confirmation)
    overrides.append("confirmation_scenes -> smoke capture scenes")
    # Make the selected seed deterministic: the real checkpoint (seed 123) must win the
    # predeclared selection, so its selected-step online-action gain is set highest.
    history = [dict(row) for row in out["history"]]
    best = int(out["best_step"])
    def promote(row):
        for key in ("selection_online_action_accuracy", "selection_ground_accuracy", "selection_joint_accuracy"):
            row[key] = float(history[0].get(key, 0.0)) + gain
        for key in ("selection_online_action_rescue_count", "selection_online_action_net_rescue_count"):
            row[key] = int(row.get(key, 0)) + 1
    if best == 0:
        # step-0 selected in the smoke: promote the last history row to be the selected checkpoint
        best = int(history[-1]["step"]); out["best_step"] = best
        overrides.append(f"best_step 0 -> {best}")
    for row in history:
        if int(row["step"]) == best:
            promote(row)
    overrides.append(f"selected-step selection metrics = step-0 metrics + {gain} (rescue counts +1)")
    out["history"] = history
    out["fixture_note"] = "REAL bare-frame smoke report/checkpoint of the trainer agent with fixture overrides; NOT a formal run"
    out["fixture_overrides"] = overrides
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-v182b-smoke", type=Path, help="REAL bare smoke Phase-B dir (training_report.json + best_adapter_v182b.pt)")
    parser.add_argument("--confirmation-scenes", help="comma-separated scene ids that become the confirmation scenes (smoke mode)")
    parser.add_argument("--write-rule-date-token", default=WRITE_RULE_DATE_TOKEN)
    args = parser.parse_args()
    out = args.output
    token = args.write_rule_date_token
    if not (out.name.startswith("bare_") and token in out.name):
        raise SystemExit(f"output must be a NEW bare_*{token}* directory")
    out.mkdir(parents=True, exist_ok=False)
    seed_sha = {}
    if args.from_v182b_smoke is None:
        for seed, rel in GATE_DIRS.items():
            report = json.loads((args.runtime_root / rel / "training_report.json").read_text())
            assert int(report["seed"]) == seed
            d = out / f"seed{seed}"
            d.mkdir()
            blob = hashlib.sha256(f"synthetic-v182b-adapter-{seed}".encode()).digest() * 4
            adapter_path = d / "best_adapter_v182b.pt"
            adapter_path.write_bytes(blob)
            adapter_sha = sha256_bytes(blob)
            source_sha = sha256_bytes(f"synthetic-v182b-source-{seed}".encode())
            fixed = from_original(report, adapter_path.resolve(), adapter_sha, source_sha)
            markers = v132_markers_present(fixed)
            if markers:
                raise RuntimeError(f"fixture still carries v132 markers: {markers}")
            (d / "training_report.json").write_text(json.dumps(fixed, indent=2) + "\n")
            seed_sha[seed] = adapter_sha
        note = "original v182 reports, bare contract applied, confirmation carved from training"
    else:
        if not args.confirmation_scenes:
            raise SystemExit("--from-v182b-smoke requires --confirmation-scenes")
        confirmation = [s for s in args.confirmation_scenes.split(",") if s]
        smoke_report = json.loads((args.from_v182b_smoke / "training_report.json").read_text())
        real_adapter = args.from_v182b_smoke / "best_adapter_v182b.pt"
        if smoke_report.get("reference_frame") != V182B_REFERENCE_FRAME or smoke_report.get("shared_task_adapter_checkpoint_sha256") is not None:
            raise SystemExit("smoke report is not a bare-frame v182b report")
        if smoke_report.get("adapter_checkpoint_sha256") != sha256_file(real_adapter):
            raise SystemExit("smoke report adapter sha does not match best_adapter_v182b.pt")
        real_source_sha = str(smoke_report["v182_frozen_source_adapter_sha256"])
        for seed in SEEDS:
            d = out / f"seed{seed}"
            d.mkdir()
            adapter_path = d / "best_adapter_v182b.pt"
            if seed == 123:
                shutil.copyfile(real_adapter, adapter_path)
                gain = 0.30
            else:
                adapter_path.write_bytes(hashlib.sha256(f"synthetic-v182b-adapter-{seed}".encode()).digest() * 4)
                gain = 0.10 if seed == 42 else 0.15
            adapter_sha = sha256_file(adapter_path)
            fixed = from_v182b_smoke(smoke_report, adapter_path.resolve(), adapter_sha, real_source_sha, seed=seed, confirmation=confirmation, gain=gain)
            markers = v132_markers_present(fixed)
            if markers:
                raise RuntimeError(f"fixture still carries v132 markers: {markers}")
            (d / "training_report.json").write_text(json.dumps(fixed, indent=2) + "\n")
            seed_sha[seed] = adapter_sha
        note = f"REAL bare smoke checkpoint {real_adapter} for seed 123 (others random), shared Phase-A source {real_source_sha[:12]}, confirmation scenes {confirmation}"
    (out / "README.md").write_text(
        "SYNTHETIC fixture for the bare_frame v182b deployment tooling (dry-runs / pipeline smokes only).\n"
        f"Mode: {note}.\nEvery report carries synthetic_fixture=true; nothing here may be deployed or cited.\n"
        "Built by scripts/bare_frame_package/make_v182b_dryrun_fixture.py.\n"
    )
    print(json.dumps({"fixture": str(out), "seeds": {str(k): v for k, v in seed_sha.items()}, "note": note}, indent=2))


if __name__ == "__main__":
    main()
