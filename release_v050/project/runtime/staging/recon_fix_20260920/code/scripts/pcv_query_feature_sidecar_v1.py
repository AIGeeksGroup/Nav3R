#!/usr/bin/env python3
"""Sidecar precompute of `mtu3d_query_features` for v26 decision caches.

WHY.  The per-candidate 768-D frozen stage-2 query state (data_dict['mtu3d_query_features'],
third_party/MTU3D/model/query3d_vle.py:211) is what Task A's probe and its exported
`pcv_semantic_scorer*.pt` read, and it is NOT stored in a v26 cache -- only the logits it produced
are.  ONLINE this costs nothing (the worker already has the stage-2 output dict in hand), but the
OFFLINE Exp 2 harness has to recompute it with an adapter-free frozen forward.  This script does
that once per population and writes a sidecar keyed by cache sha256, so
`pcv_eval_understanding_v1.py --scorer-adapter taska_loader` can score Task A's checkpoint on the
official-GT val states without a GPU.

IT ALSO SETTLES A PROVENANCE QUESTION.  For every cache it asserts that the fresh, adapter-free
forward reproduces the cached `baseline_ground_logits` AND `baseline_decision_logits` BITWISE
(torch.equal, not allclose).  That is the assumption evaluate_v182b_offline_gate.py:1314-1320 makes
and that Task A checked on the 6599 E2 rows; this run checks it independently on the E7 val caches.
Any mismatch aborts the run and is reported, never silently tolerated.

    python pcv_query_feature_sidecar_v1.py --population e7 --device cuda:5 --out <dir>
    python pcv_query_feature_sidecar_v1.py --population e2_selection --device cuda:6 --out <dir>

Reads nothing but caches and the frozen checkpoint; writes only into a new --out directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

RUNTIME = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
               "physbench_nav3r_objectnav_20260814/runtime")
CODE = RUNTIME / "staging/bare_frame_20260918/code"
SCHEMA = "nav3r-pcv-mtu3d-query-feature-sidecar/v1"
E7_STATE_METRICS = (RUNTIME / "publication/bare_e7_understanding36_20260918_r3/"
                              "replay_bare_r1/state_metrics.json")
E2_LABELS = (RUNTIME / "objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918/"
                       "teacher_labels_complete600.jsonl")
S2_SPLIT = RUNTIME / "ptv3/bare_v182b_scene_split_S2_20260919.json"
CHECKPOINT = RUNTIME / "mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
CONFIG = CODE / "third_party/MTU3D/configs/embodied-pq3d-final/embodied_vle.yaml"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cache_list(population: str, split_key: str, limit: int) -> list[dict]:
    if population == "e7":
        rows = json.loads(E7_STATE_METRICS.read_text())
        out = [dict(cache=Path(r["cache_path"]), sha256=r["cache_sha256"],
                    identity=r["identity"], decision=int(r["decision"]), scene=r["scene"])
               for r in rows]
    elif population.startswith("e2"):
        scenes = set(json.loads(S2_SPLIT.read_text())[split_key])
        out = []
        with E2_LABELS.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["scene_id"] not in scenes:
                    continue
                out.append(dict(cache=Path(r["training_cache_path"]), sha256=None,
                                identity=r["episode_identity_sha256"],
                                decision=int(r["decision_index"]), scene=r["scene_id"]))
    else:
        raise SystemExit(f"unknown population {population!r}")
    return out[: limit or len(out)]


def build_frozen_model(device):
    """Exactly the adapter-free frozen stage-2 that produced the cached baseline logits."""
    os.environ["MTU3D_QUERY_ONLY"] = "1"
    os.environ["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(CODE))
    sys.path.insert(0, str(CODE / "third_party/MTU3D"))
    import torch
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS, load_original_mtu3d_checkpoint)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    net = build_model(OmegaConf.load(CONFIG))
    load_original_mtu3d_checkpoint(net, CHECKPOINT,
                                   allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--population", choices=("e7", "e2_selection", "e2_training",
                                             "e2_confirmation"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    split_key = {"e2_selection": "selection_scenes", "e2_training": "training_scenes",
                 "e2_confirmation": "confirmation_scenes"}.get(a.population, "")
    import torch
    net = build_frozen_model(a.device)
    sys.path.insert(0, str(CODE / "scripts"))
    from train_online_candidate_local_ptv3_mtu3d_v26 import clone_tensors     # noqa: E402

    started = time.time()
    entries = cache_list(a.population, split_key, a.limit)
    table, meta, mismatches = {}, [], []
    for i, e in enumerate(entries):
        payload = torch.load(e["cache"], map_location="cpu", weights_only=False)
        sha = e["sha256"] or sha256_file(e["cache"])
        batch = {k: (v.to(a.device) if torch.is_tensor(v) else v)
                 for k, v in payload["batch"].items()}
        with torch.no_grad():
            fresh = net(clone_tensors(batch))
        ground_ok = bool(torch.equal(fresh["ground_logits"].detach().cpu(),
                                     payload["baseline_ground_logits"].detach().cpu()))
        decision_ok = bool(torch.equal(fresh["decision_logits"].detach().cpu(),
                                       payload["baseline_decision_logits"].detach().cpu()))
        if not (ground_ok and decision_ok):
            mismatches.append(dict(
                cache=str(e["cache"]), sha256=sha, ground_bitwise=ground_ok,
                decision_bitwise=decision_ok,
                ground_max_abs_delta=float((fresh["ground_logits"].detach().cpu()
                                            - payload["baseline_ground_logits"].detach().cpu())
                                           .abs().max().item())))
        table[sha] = fresh["mtu3d_query_features"].detach().to(torch.float16).cpu()
        meta.append(dict(sha256=sha, identity=e["identity"], decision=e["decision"],
                         scene=e["scene"], candidates=int(table[sha].shape[1]),
                         ground_bitwise=ground_ok, decision_bitwise=decision_ok))
        del payload, batch, fresh
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(entries)}] {time.time() - started:.0f}s", flush=True)
    assert not mismatches, (
        f"{len(mismatches)} of {len(entries)} caches: the fresh adapter-free frozen forward did NOT "
        f"reproduce the cached baseline logits bitwise. The sidecar is not trustworthy; first "
        f"mismatch: {mismatches[0]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or f"query_features_{a.population}.pt"
    blob = dict(schema=SCHEMA, population=a.population, generated=time.time(),
                runtime_seconds=time.time() - started, states=len(meta),
                dtype="float16",
                note="mtu3d_query_features [1,N,768] per cache sha256, from an adapter-free frozen "
                     "stage-2 forward. Task A's block builder casts every block to float16 before "
                     "use (pcv_scorer_loader_v1.candidate_features), so float16 storage is exact "
                     "with respect to that pipeline.",
                checkpoint=str(CHECKPOINT), checkpoint_sha256=sha256_file(CHECKPOINT),
                config=str(CONFIG), config_sha256=sha256_file(CONFIG),
                fresh_forward_bitwise_exact_states=len(meta),
                fresh_forward_bitwise_mismatches=0,
                by_cache_sha256=table, meta=meta)
    torch.save(blob, out / name)
    summary = {k: v for k, v in blob.items() if k not in ("by_cache_sha256", "meta")}
    summary["path"] = str(out / name)
    summary["sha256"] = sha256_file(out / name)
    (out / (name.replace(".pt", "") + "_summary.json")).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
