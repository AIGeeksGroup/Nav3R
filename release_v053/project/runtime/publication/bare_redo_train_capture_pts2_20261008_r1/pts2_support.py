"""PTS2 support (2026-10-08, scope build-pts2; user-approved "改采集端").  Package-local helpers of the worker entry
pts2_capture_worker_entry_v1.py (imported INSIDE the exec'd worker text as _nav3r_pts2) and of the validator.

  * inflow_snapshot / inflow_rollback / inflow_tx_dump / check_tx_against_inflow: VERBATIM copy of
    bare_redo_und_route_20261007_r1/und_support.py lines 258-345 (U-TX; TX_SCHEMA unchanged so the readout / replay
    readers of that format apply as is): the inflow buffer holds COMMITTED merges only, merges of a rolled-back update are
    moved into the inflowtx_<id>_<dec>.npz sidecar together with the transaction log.
  * band_stats: per accepted ZPlusM update, statistics of the pixels that enter the map, split into the deployed
    calibration window (sensor depth 0.05..5 m, `finite` in CumulativeZPlusM.update) and the PTS2 far band
    (5 m..merge_max_depth_m; also split 5..7 m / 7 m..max), incl. the fractions of pixels whose calibrated depth is within
    0.10 / 0.25 m and 5 / 10 % of the sensor depth (diagnostics only; nothing is filtered by them).  Never raises (an internal error is returned as {"error": ...} and fails the validator),
    never returns NaN / inf (the worker's emit() uses allow_nan=False).
  * camera_depth: OpenCV-forward depth of world points for a recorded c2w OpenGL pose (validator histograms).
No goal coordinate, label or GT asset is touched here.
"""
import json
from pathlib import Path

import numpy as np

TX_SCHEMA = "nav3r-und-inflow-transactions/v1"   # = und_support.TX_SCHEMA (same sidecar format)
BAND_SCHEMA = "nav3r-pts2-merge-band/v1"
HIST_EDGES_M = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0)


def _q(a, q):
    return None if a.size == 0 else float(np.percentile(a, q))


def band_stats(predicted_depth, sensor_depth, confidence, merge_mask, calib_mask, depth_scale, depth_offset, max_depth_m):
    """predicted_depth / sensor_depth / confidence: [H, W] at the model resolution; merge_mask: pixels merged (PTS2 window);
    calib_mask: the deployed (0.05, 5.0) mask.  Calibrated depth = predicted * depth_scale + depth_offset (as merged)."""
    try:
        pd = np.asarray(predicted_depth, dtype=np.float64)
        sd = np.asarray(sensor_depth, dtype=np.float64)
        cf = np.asarray(confidence, dtype=np.float64)
        mm = np.asarray(merge_mask, dtype=bool)
        cm = np.asarray(calib_mask, dtype=bool)
        out = dict(schema=BAND_SCHEMA, merge_max_depth_m=float(max_depth_m), mask_superset=bool(np.all(mm[cm])),
                   mask_equal_deployed=bool(np.array_equal(mm, cm)), n_merge=int(mm.sum()), n_calib=int(cm.sum()))
        cal = pd * float(depth_scale) + float(depth_offset)
        far = mm & ~cm
        for name, m in (("near", mm & cm), ("far", far), ("far_5_7", far & (sd < 7.0)), ("far_7_max", far & (sd >= 7.0))):
            e_all = np.abs(cal[m] - sd[m])
            ok = np.isfinite(e_all) & (sd[m] > 0)
            e = e_all[ok]
            rel = e / sd[m][ok]
            c = cf[m]
            n_ok = max(int(ok.sum()), 1)
            out[name] = dict(n=int(m.sum()), err_p50=_q(e, 50), err_p90=_q(e, 90), rel_p50=_q(rel, 50), rel_p90=_q(rel, 90),
                             conf_p50=_q(c[np.isfinite(c)], 50),
                             frac_abs_le_0p10=float((e <= 0.10).sum() / n_ok), frac_abs_le_0p25=float((e <= 0.25).sum() / n_ok),
                             frac_rel_le_0p05=float((rel <= 0.05).sum() / n_ok), frac_rel_le_0p10=float((rel <= 0.10).sum() / n_ok))
        h, _ = np.histogram(sd[mm], bins=np.asarray(HIST_EDGES_M))
        out["sensor_depth_hist"] = [int(x) for x in h]
        return json.loads(json.dumps(out, allow_nan=False))
    except Exception as error:  # pragma: no cover - surfaced by the validator, never changes the update outcome
        return {"schema": BAND_SCHEMA, "error": (type(error).__name__ + ": " + str(error))[:300]}


def camera_depth(points_world, pose_c2w_gl):
    """depth along the camera forward axis (OpenCV +z == OpenGL -z) of world points for a c2w OpenGL pose"""
    pose = np.asarray(pose_c2w_gl, dtype=np.float64)
    local = (np.asarray(points_world, dtype=np.float64) - pose[:3, 3]) @ pose[:3, :3]
    return -local[:, 2]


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
