"""UND route support (2026-10-07, scope build-und; reports/redo_20261007/recipes/recipe_und.md R1, PLAN_REDO_ZH.md s.4).

Package-local helpers for the single-run understanding route capture (bare-driven, write-disabled nav3r_zplusm_mtu3d path).
Used by three processes:

  runner  (und_runner_entry_v1.py)          load_v2(): the pinned v2 long-history modules (long_history_support /
                                             paired_support) are loaded BY PATH after a sha256 check and registered in
                                             sys.modules, so the injected `from long_history_support import write_row`
                                             resolves to the pinned file (no sys.path change, no bytecode written).
  worker  (und_capture_worker_entry_v1.py)  record_views / export_support / build_pair / audit rows (E7 exports
                                             re-implemented for the write-disabled path) and the transaction log of the
                                             worker's snapshot / rollback point-map update (inflow_snapshot /
                                             inflow_rollback / inflow_tx_dump).
  labeler / GT cloud (label_v3.py, gt_cloud_v2.py): manifest readers.

Differences to the E7 v2 overlay (semantic_support_export.py) - all deliberate:
  * no `_rgbd.npz` copy of the decision request (the frames are already in observed_frames/);
  * the row does not carry the list of every observed frame path (that list grew to ~500 paths per row); instead
    every NEW frame appends one line to observed_frames_manifest/<identity>.jsonl (seq, key, file sha256, pose,
    agent position, request type / index) and the support row stores `observed_frame_count` (= manifest prefix seen
    so far).  The manifest survives the per-chunk deletion of observed_frames/ (storage rule);
  * the frame key is the v2 key sha256(pose.tobytes() + depth.tobytes()) (float32), so v2 / v3 keys are comparable;
  * the support row also stores the keys of the decision request's frames (= MTU3D input frames of this decision),
    the decision agent position and the last input view pose (used by gt_cloud_v2's per-decision position check).
No goal coordinate, label or GT asset is touched here.
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
PAIR_SCHEMA = "nav3r-und-route-same-state/v1"
SUPPORT_SCHEMA = "nav3r-und-route-semantic-support/v1"
FRAME_SCHEMA = "nav3r-und-observed-frame/v1"
TX_SCHEMA = "nav3r-und-inflow-transactions/v1"
AUDIT_SCHEMA = "nav3r-und-route-audit/v1"
EXECUTED_ARM = "bare"
ROLLOUT_POLICY = "frozen_mtu3d_baseline_via_write_disabled_nav3r_zplusm_mtu3d"
V2_RUNNER_MODULES = ("overlay/paired_support.py", "source/long_history_support.py")
V2_LABELER_MODULES = ("source/prepare_and_probe_semantics.py", "source/long_history_support.py", "overlay/paired_support.py",
                      "source/evaluate_long_history.py")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cfg():
    return json.loads((P / "package_config.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------------------
# pinned v2 reuse (runner + labeler)
# --------------------------------------------------------------------------------------------------------------------
def load_v2(names, *, v2_root=None, pins=None):
    """Load pinned v2 modules by explicit path (sha256-checked) and register them under their module names.
    Order matters: a module imported at import time by a later one must come first."""
    sys.dont_write_bytecode = True  # the v2 directory is pre-existing: never write __pycache__ there
    if v2_root is None or pins is None:
        c = cfg()
        v2_root, pins = Path(c["v2_root"]), c["v2_module_sha256"]
    out = {}
    for rel in names:
        path = Path(v2_root) / rel
        observed = sha(path)
        if observed != pins[rel]:
            raise RuntimeError(f"pinned v2 module drifted: {rel} {observed} != {pins[rel]}")
        name = path.stem
        mod = sys.modules.get(name)
        if mod is not None:
            if Path(getattr(mod, "__file__", "")).resolve() != path.resolve():
                raise RuntimeError(f"module name clash for {name}: {getattr(mod, '__file__', None)} vs {path}")
            out[name] = mod
            continue
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        out[name] = mod
    return out


# --------------------------------------------------------------------------------------------------------------------
# worker side: observed frames (every frame of every request) + manifest
# --------------------------------------------------------------------------------------------------------------------
_FRAMES = {}  # identity -> dict(keys={key: seq}, n, current, last_request_keys, manifest)


def frame_key(pose, depth):
    """v2 key (semantic_support_export.record_views): sha256(pose.tobytes() + depth.tobytes()) of the float32 arrays."""
    return hashlib.sha256(np.asarray(pose).tobytes() + np.asarray(depth).tobytes()).hexdigest()


def _out_root():
    return Path(os.environ["NAV3R_UNDERSTANDING_OUTPUT"])


def manifest_path(root, identity):
    return Path(root) / "observed_frames_manifest" / f"{identity}.jsonl"


def record_views(identity, images, depths, poses, positions, *, request_type, request_index, decision_index):
    """Retain every frame of every worker request (initial scan, scan updates, decision inputs), as v2 record_views,
    plus one manifest line per NEW frame.  Frames are de-duplicated by the v2 key."""
    root = _out_root()
    st = _FRAMES.get(identity)
    if st is None:
        mpath = manifest_path(root, identity)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        if mpath.exists():
            raise FileExistsError(f"observed-frame manifest already exists (identity re-run in the same run dir?): {mpath}")
        st = _FRAMES[identity] = dict(keys={}, n=0, current=None, last_request_keys=[], manifest=mpath)
        (root / "observed_frames" / identity).mkdir(parents=True, exist_ok=True)
    fdir = root / "observed_frames" / identity
    request_keys = []
    images = np.asarray(images)
    depths = np.asarray(depths)
    poses = np.asarray(poses)
    positions = np.asarray(positions)
    assert len(images) == len(depths) == len(poses) == len(positions), (len(images), len(depths), len(poses), len(positions))
    with st["manifest"].open("a", encoding="utf-8") as manifest:
        for rgb, depth, pose, pos in zip(images, depths, poses, positions):
            key = frame_key(pose, depth)
            request_keys.append(key)
            if key in st["keys"]:
                continue
            path = fdir / (key + ".npz")
            if path.exists():
                raise FileExistsError(path)
            np.savez_compressed(path, rgb=rgb, depth=depth, sensor_pose_c2w=pose, agent_position=pos)
            row = dict(schema=FRAME_SCHEMA, seq=st["n"], key=key, file=path.name, file_sha256=sha(path),
                       request_type=str(request_type), request_index=int(request_index),
                       decision_index_context=int(decision_index),
                       sensor_pose_c2w=[float(v) for v in np.asarray(pose, dtype=np.float64).reshape(-1)],
                       agent_position=[float(v) for v in np.asarray(pos, dtype=np.float64).reshape(-1)],
                       depth_shape=list(np.asarray(depth).shape), rgb_shape=list(np.asarray(rgb).shape))
            manifest.write(json.dumps(row, allow_nan=False) + "\n")
            st["keys"][key] = st["n"]
            st["n"] += 1
    st["current"] = request_keys[-1] if request_keys else st["current"]
    st["last_request_keys"] = request_keys
    return dict(new=len(request_keys), total=st["n"])


def read_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for k, row in enumerate(rows):
        assert row["schema"] == FRAME_SCHEMA and row["seq"] == k, (path, k)
    assert len({r["key"] for r in rows}) == len(rows), "duplicate frame key in manifest"
    return rows


# --------------------------------------------------------------------------------------------------------------------
# worker side: same-state row + per-decision support export
# --------------------------------------------------------------------------------------------------------------------
def _logits(value):
    import torch
    flat = value.detach().cpu().float().reshape(-1)
    return [float(v) if torch.isfinite(v) else None for v in flat]


def pack_scores(output):
    """= v2 paired_support.pack_scores (non-finite -> None)."""
    return {k: _logits(output[k]) for k in ("ground_logits", "decision_logits")}


def build_pair(*, batch, output, raw_ground, raw_decision, identity, scene, decision_index, fusion_active, head_path,
               inflow_path, tx_path, highres_point_count):
    """Same-state row (E7 build_pair semantics for the write-disabled nav3r path).  `output` is the EXECUTED output;
    raw_* are the clones taken right after the frozen stage-2 forward.  The cache is the slim identity-head cache
    (always written); the inflow file exists only when the point branch was active at this decision."""
    import torch
    from nav3r.integration.objectnav_shared_counterfactual_v152 import candidate_snapshot_sha256

    return dict(
        schema=PAIR_SCHEMA,
        episode_identity_sha256=str(identity), scene_id=str(scene), decision_index=int(decision_index),
        same_state=True, rollout_policy=ROLLOUT_POLICY, rollout_controller=EXECUTED_ARM, executed_arm=EXECUTED_ARM,
        task_adapter_used=False, point_adapter_used=False, point_adapter_write_disabled=True, v183_used=False,
        teacher_used_by_model=False, fusion_active=bool(fusion_active), point_runtime_shadow_only=True,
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
        point_cache_available=bool(fusion_active),
        cache_kind="head_npz",
        cache_path=str(head_path), cache_sha256=sha(head_path),
        inflow_path=None if inflow_path is None else str(inflow_path),
        inflow_sha256=None if inflow_path is None else sha(inflow_path),
        inflow_tx_path=None if tx_path is None else str(tx_path),
        inflow_tx_sha256=None if tx_path is None else sha(tx_path),
        highres_point_count=int(highres_point_count),
    )


def export_support(manager, pair, *, identity, decision_index, category, poses, agent_positions):
    """Per-decision MTU3D merged point cloud + candidate masks + boxes (v2 export_support content, no rgbd copy)."""
    if pair is None:
        raise RuntimeError("missing same-state pair for this decision")
    if pair["episode_identity_sha256"] != str(identity) or int(pair["decision_index"]) != int(decision_index):
        raise RuntimeError(f"stale same-state pair: {pair['episode_identity_sha256'][:12]}/{pair['decision_index']} "
                           f"!= {str(identity)[:12]}/{decision_index}")
    root = _out_root() / "semantic_support"
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{identity}_{int(decision_index):04d}"
    support = root / (stem + ".npz")
    if support.exists():
        raise FileExistsError(support)
    mask = np.asarray(manager.object_mask, dtype=bool)
    real = np.asarray(pair["candidate_is_object"], dtype=bool)
    assert mask.ndim == 2, mask.shape
    assert np.array_equal(np.flatnonzero(real), np.arange(mask.shape[1])), "object candidate order mismatch"
    points = np.asarray(manager.point_cloud[:, :3], dtype=np.float32)
    assert len(points) == len(mask), (len(points), mask.shape)
    boxes = np.asarray(manager.object_box, dtype=np.float32).reshape(-1, 6)
    assert len(boxes) == mask.shape[1], (boxes.shape, mask.shape)
    np.savez_compressed(support, points_mtu_xzy=points, mask_packed=np.packbits(mask, axis=0), mask_shape=np.array(mask.shape),
                        boxes_mtu_xzy=boxes)
    st = _FRAMES.get(str(identity))
    if st is None or st["n"] == 0:
        raise RuntimeError("no observed frames recorded before the decision")
    poses = np.asarray(poses)
    agent_positions = np.asarray(agent_positions)
    return dict(
        schema=SUPPORT_SCHEMA,
        support_path=str(support), support_sha256=sha(support),
        point_count=int(len(points)), object_candidate_count=int(mask.shape[1]),
        poses_count=int(len(poses)), category=str(category),
        original_merged_mask_support=True, gt_not_loaded=True, rgbd_copy=False,
        observed_frame_manifest=str(st["manifest"]), observed_frame_count=int(st["n"]),
        current_observation_key=st["current"], decision_input_frame_keys=list(st["last_request_keys"]),
        decision_agent_position=[float(v) for v in agent_positions[-1].reshape(-1)],
        decision_last_view_pose_c2w=[float(v) for v in np.asarray(poses[-1], dtype=np.float64).reshape(-1)],
    )


def write_audit(path, row):
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


# --------------------------------------------------------------------------------------------------------------------
# worker side: transaction log of the transactional point-map update (update_point_branch)
# --------------------------------------------------------------------------------------------------------------------
# The inflow recorder (redo worker, inside CumulativeZPlusM._merge) appends every merge input to NAV3R_INFLOW["buf"].
# update_point_branch keeps references to the previous map arrays (snapshot) and restores them when the candidate
# update fails the 128-voxel gate or any other check AFTER the merge (rollback).  The old recorder kept the merge of a
# rolled-back update in the buffer, so an offline replay applied a merge the deployed map never kept (2/180 val
# episodes failed the map-sha check).  Here: at the snapshot the buffer length is noted; on rollback the merges after
# it are MOVED to a rolled-back list (inflow stays = committed merges only, exactly what M0 replay needs) and the
# transaction is logged; each inflow_<id>_<dec>.npz gets an inflowtx_<id>_<dec>.npz sidecar with the log + the
# rolled-back merge inputs (so a replay of another memory policy can re-evaluate the gate itself).
def inflow_snapshot(inflow, cumulative):
    tx = inflow.setdefault("tx", [])
    snap = dict(step_before=int(cumulative.step), count_before=int(len(cumulative.points)), buf_start=int(len(inflow["buf"])),
                rolled_back=False, n_dropped=0, error="")
    tx.append(snap)
    return snap


def inflow_rollback(inflow, snap, cumulative, error):
    tx = inflow.setdefault("tx", [])
    rb = inflow.setdefault("rb", [])
    index = next(i for i, t in enumerate(tx) if t is snap)
    assert index == len(tx) - 1, "rollback of a non-current transaction"
    buf = inflow["buf"]
    start = snap["buf_start"]
    assert len(buf) >= start, (len(buf), start)
    dropped = list(buf[start:])
    del buf[start:]
    # one cumulative.update() merges at most once, at the snapshot's map step
    assert len(dropped) <= 1, len(dropped)
    for b in dropped:
        assert int(b[0]) == snap["step_before"], (b[0], snap["step_before"])
        rb.append((index,) + tuple(b))
    snap.update(rolled_back=True, n_dropped=len(dropped), error=(f"{type(error).__name__}: {error}")[:300])
    return snap


def inflow_tx_dump(inflow, path, *, committed_count):
    """Write the transaction log since the previous dump (call BEFORE the inflow buffer is cleared)."""
    tx = inflow.setdefault("tx", [])
    rb = inflow.setdefault("rb", [])
    assert committed_count == len(inflow["buf"]), (committed_count, len(inflow["buf"]))
    ends = [t["buf_start"] for t in tx[1:]] + [int(committed_count)]
    for t, e in zip(tx, ends):
        assert e >= t["buf_start"], (t, e)
        if t["rolled_back"]:
            assert e == t["buf_start"], ("rolled-back transaction kept a merge", t, e)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(
        path,
        schema=np.array(TX_SCHEMA),
        committed_update_count=np.array(int(committed_count)),
        tx_step_before=np.asarray([t["step_before"] for t in tx], dtype=np.int64),
        tx_count_before=np.asarray([t["count_before"] for t in tx], dtype=np.int64),
        tx_buf_start=np.asarray([t["buf_start"] for t in tx], dtype=np.int64),
        tx_buf_end=np.asarray(ends, dtype=np.int64),
        tx_rolled_back=np.asarray([t["rolled_back"] for t in tx], dtype=bool),
        tx_n_dropped=np.asarray([t["n_dropped"] for t in tx], dtype=np.int64),
        tx_error=np.asarray([t["error"] for t in tx], dtype=str) if tx else np.zeros((0,), dtype="<U1"),
        rb_tx_index=np.asarray([b[0] for b in rb], dtype=np.int64),
        rb_steps=np.asarray([b[1] for b in rb], dtype=np.int64),
        rb_counts=np.asarray([len(b[2]) for b in rb], dtype=np.int64),
        rb_points=(np.concatenate([b[2] for b in rb]).astype(np.float32) if rb else np.zeros((0, 3), np.float32)),
        rb_colors=(np.concatenate([b[3] for b in rb]).astype(np.uint8) if rb else np.zeros((0, 3), np.uint8)),
        rb_confidence=(np.concatenate([b[4] for b in rb]).astype(np.float32) if rb else np.zeros((0,), np.float32)),
        rb_poses=(np.stack([b[5] if b[5] is not None else np.full((4, 4), np.nan, np.float32) for b in rb]).astype(np.float32)
                  if rb else np.zeros((0, 4, 4), np.float32)),
    )
    n_tx, n_rb = len(tx), len(rb)
    tx.clear()
    rb.clear()
    return dict(path=str(path), transactions=n_tx, rolled_back_merges=n_rb)


def check_tx_against_inflow(inflow_npz, tx_npz):
    """CPU validation used by the scheduler: the sidecar's committed count equals the inflow file's merges."""
    with np.load(inflow_npz) as a, np.load(tx_npz) as b:
        n = int(len(a["update_steps"]))
        assert int(b["committed_update_count"]) == n, (int(b["committed_update_count"]), n)
        starts, ends, rolled = b["tx_buf_start"], b["tx_buf_end"], b["tx_rolled_back"]
        assert int(np.sum(ends - starts)) == n, (int(np.sum(ends - starts)), n)
        assert not np.any((ends - starts)[rolled]), "rolled-back transaction with a committed merge"
        assert int(b["tx_n_dropped"].sum()) == len(b["rb_steps"]) == int(len(b["rb_counts"]))
        assert int(b["rb_counts"].sum()) == len(b["rb_points"])
        return dict(committed=n, transactions=int(len(starts)), rolled_back=int(rolled.sum()), rolled_back_merges=int(len(b["rb_steps"])))
