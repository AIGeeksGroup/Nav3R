"""E7 bare-route protocol utilities (package-local).

Everything protocol-level (decision slots, stage split, first-natural-decision-per-slot
sampling, the per-decision evaluation row, the policy-side observation/support export)
is REUSED from the long-history v2 pipeline by SHA-pinned import:

  v2/source/long_history_support.py     SLOTS, slot_for, stage_for, select_rows, write_row, point_summary
  v2/overlay/paired_support.py          write_evaluation_row (called by write_row), plain_tensor, pack_scores
  v2/overlay/semantic_support_export.py record_views, export_support (policy-side, GT-free)
  v2/source/evaluate_long_history.py    target_ids, render_pose, point_labels, input_frames, score_candidates
  v2/source/prepare_and_probe_semantics.py  make (semantic simulator), S (linked scene root)

The v2 directory is pre-existing and read-only for this program: the interpreter is told never to
write bytecode there (sys.dont_write_bytecode) before the first import.

This module only adds what the bare route needs on top: the same-state row ("pair") that points
at the worker's v26 decision cache (batch + shadow local memory + raw bare logits + reconstruction
quality), a light state payload for decisions without a quality-gated point cache, and the
per-decision execution audit row.  No label, no goal coordinate, no policy change.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text(encoding="utf-8"))
R = Path(CFG["runtime_root"])
S = Path(CFG["code_root"])
V2 = Path(CFG["v2_root"])
BARE_POLICY = "frozen_mtu3d_baseline"
PAIR_SCHEMA = "nav3r-e7-bare-route-same-state/v2"
NOPOINT_SCHEMA = "nav3r-e7-bare-route-nopoint-state/v1"
AUDIT_SCHEMA = "nav3r-e7-bare-route-audit/v2"
V26_CACHE_SCHEMA = "nav3r-online-candidate-local-decision-cache/v26"
EXECUTED_ARM = "bare"
LAUNCH_CRITICAL = tuple(rel for rel in CFG["code_sha256"] if rel.startswith("nav3r/"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned_v2():
    """Fail closed if any reused v2 module drifted from the SHA recorded at package creation."""
    for rel, expected in CFG["v2_module_sha256"].items():
        observed = sha(V2 / rel)
        if observed != expected:
            raise RuntimeError(f"v2 module drifted: {rel} {observed} != {expected}")


def verify_launch_critical():
    """Fail closed if a staging module the job imports LIVE (nav3r/integration/*) drifted from its pin."""
    drifted = []
    for rel in LAUNCH_CRITICAL:
        p = S / rel
        observed = sha(p) if p.is_file() else None
        if observed != CFG["code_sha256"][rel]:
            drifted.append(dict(file=rel, pinned=CFG["code_sha256"][rel], live=observed))
    if drifted:
        raise RuntimeError("launch-critical staging code drifted from the package pins: " + json.dumps(drifted))


def import_v2():
    """Put the pinned v2 source/overlay directories on sys.path (read-only reuse, no bytecode written)."""
    sys.dont_write_bytecode = True
    verify_pinned_v2()
    for sub in ("source", "overlay"):
        path = str(V2 / sub)
        if path not in sys.path:
            sys.path.insert(0, path)


def selection():
    return json.loads((P / CFG["selection_file"]).read_text(encoding="utf-8"))


def canonical_selection_sha256(payload):
    body = {k: v for k, v in payload.items() if k != "selection_sha256"}
    return hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# ----------------------------------------------------------------------------- #
# Worker-side helpers (called from the injected code in worker_entry.py).
# They receive already-computed objects and never touch the policy or the GPU state.
# ----------------------------------------------------------------------------- #


def pack_scores(output):
    import_v2()
    from paired_support import pack_scores as v2_pack_scores

    return v2_pack_scores(output)


def save_nopoint_state(*, root, identity, decision_index, batch, baseline, capture_reason, split,
                       frozen_checkpoint_sha256, capture_tensor_container):
    """State without a quality-gated point cache: keep the exact bare inputs/outputs so every
    reader that reduces to the bare forward (any reader without point evidence) can be replayed."""
    import torch

    dest = Path(root) / "decision_caches_nopoint" / f"{identity}_{decision_index:04d}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    payload = {
        "schema": NOPOINT_SCHEMA,
        "episode_identity_sha256": str(identity),
        "decision_index": int(decision_index),
        "split": str(split),
        "rollout_policy": BARE_POLICY,
        "collector_point_adapter_sha256": None,
        "collector_shared_task_adapter_sha256": None,
        "baseline_logits_source": "raw_frozen_mtu3d_or_declared_collection_policy",
        "captured_before_policy_decision": True,
        "goal_coordinates_in_artifact": False,
        "point_cache_available": False,
        "no_point_cache_reason": str(capture_reason),
        "batch": capture_tensor_container(batch),
        "local_memory": None,
        "baseline_ground_logits": baseline["ground_logits"].detach().cpu(),
        "baseline_decision_logits": baseline["decision_logits"].detach().cpu(),
        "frozen_checkpoint_sha256": dict(frozen_checkpoint_sha256),
    }
    temporary = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, dest)
    return dest


def build_pair(*, batch, output, raw_ground, raw_decision, local_memory, identity, scene, decision_index,
               capture_result, nopoint_path):
    """Same-state row for the bare route.  `output` is the EXECUTED output the worker returns;
    `raw_ground` / `raw_decision` are the clones taken right after the frozen stage-2 forward (before
    any adapter could apply), so `executed_equals_raw_bare_logits` is a real comparison, not a
    comparison of a dict with itself.  The point readouts are computed later by replay."""
    import torch
    from nav3r.integration.objectnav_shared_counterfactual_v152 import candidate_snapshot_sha256

    import_v2()
    from long_history_support import point_summary

    saved = bool(capture_result and capture_result.get("saved"))
    if saved:
        cache_path = Path(capture_result["path"])
        cache_kind = "v26_point"
    else:
        cache_path = Path(nopoint_path)
        cache_kind = "nopoint"
    pair = dict(
        schema=PAIR_SCHEMA,
        episode_identity_sha256=str(identity), scene_id=str(scene), decision_index=int(decision_index),
        same_state=True, rollout_policy=BARE_POLICY, rollout_controller=EXECUTED_ARM, executed_arm=EXECUTED_ARM,
        task_adapter_used=False, point_adapter_used=False, v183_used=False, teacher_used_by_model=False,
        fusion_active=False, point_runtime_shadow_only=True,
        candidate_snapshot_sha256=candidate_snapshot_sha256(batch),
        bare=pack_scores(output),
        raw_bare=pack_scores({"ground_logits": raw_ground, "decision_logits": raw_decision}),
        executed_equals_raw_bare_logits=bool(
            torch.equal(output["ground_logits"], raw_ground)
            and torch.equal(output["og3d_logits"], raw_ground)
            and torch.equal(output["decision_logits"], raw_decision)
        ),
        comparison_source="executed output vs clones taken right after the frozen stage-2 forward",
        candidate_valid=batch["query_pad_masks"].detach().cpu().bool().reshape(-1).tolist(),
        candidate_is_object=batch["real_obj_pad_masks"].detach().cpu().bool().reshape(-1).tolist(),
        point_cache_available=saved,
        cache_kind=cache_kind,
        capture_reason=None if saved else str((capture_result or {}).get("reason", "capture_not_attempted")),
        candidate_with_point_evidence_count=int(capture_result.get("candidate_with_point_evidence_count", 0)) if saved else 0,
        local_token_count=int(capture_result.get("local_token_count", 0)) if saved else 0,
        cache_path=str(cache_path),
        cache_sha256=sha(cache_path),
        point_evidence_summary=point_summary(local_memory if saved else None, batch),
    )
    return pair


def write_audit(path, row):
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
