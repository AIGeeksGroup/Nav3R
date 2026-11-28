"""PTS2 build (2026-10-08): generates the PTS2 worker / runner entries from the VERBATIM redo entries of
bare_redo_train_capture_20261007_r1 (sha-checked) + the PTS2 blocks.  Run once by the builder; kept for provenance.
Usage: build_pts2_entries_v1.py OLD_PACKAGE_DIR OUT_DIR"""
import hashlib
import sys
from pathlib import Path

OLD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PINS = {"redo_capture_worker_entry_v1.py": "8f8be23292094a445cc901a54e064fa931d895c9ca0c7debde8496ed541c60df",
        "redo_runner_entry_v1.py": "5ab0be69f676a184f9ca9910af5a0f63eeac14db7388f98f732a1e8ce884a27c"}
for k, v in PINS.items():
    assert hashlib.sha256((OLD / k).read_bytes()).hexdigest() == v, k


def split_doc(t):
    assert t.startswith('"""')
    end = t.index('"""', 3)
    return t[3:end], t[end + 3:]


def write(name, text):
    assert "\r" not in text
    compile(text, name, "exec")
    (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    print(name, hashlib.sha256(text.encode()).hexdigest())


# ------------------------------------------------------------------------------------------------------------- worker
w = (OLD / "redo_capture_worker_entry_v1.py").read_text(encoding="utf-8")
EXEC = 'exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))\n'
assert w.count(EXEC) == 1 and w.endswith(EXEC)
doc, body = split_doc(w)
body = body[: -len(EXEC)]
WDOC = '''"""PTS2 train capture worker (2026-10-08, scope build-pts2; user-approved method change "改采集端": make the point map
keep more of what the agent sees).  = VERBATIM code of bare_redo_train_capture_20261007_r1/redo_capture_worker_entry_v1.py
(sha 8f8be232...; inflow capture + slim identity-head cache, trajectory == bare MTU3D asserted per decision; its docstring
follows) + the PTS2 block before the final exec (applied to the text AFTER the redo patches; every anchor asserted unique):
  (P-DEPTH) ZPlusM point-map MERGE window: sensor depth (0.05, NAV3R_PTS2_MERGE_MAX_DEPTH_M) instead of (0.05, 5.0).  The
            metric scale / robust-affine calibration, the residual gate (median 0.10 / p90 0.20 m), the scale-match count
            and update_point_branch's valid-sensor-depth precheck keep the deployed (0.05, 5.0) window, so every accept /
            reject decision is the deployed one; only the far pixels (5 m .. max) of an ACCEPTED window are added to the
            merge.  NAV3R_PTS2_MERGE_MAX_DEPTH_M unset / 5.0 = deployed mask (recorded per update: mask_equal_deployed).
            Per accepted update zplusm_runtime.pts2_merge_band = near / far band statistics of the merged pixels
            (count, calibrated-depth error vs the Habitat sensor, relative error, confidence, 1 m sensor-depth histogram).
            The occupancy mapper (runner, > 5 m -> 5.0) and the PTv3 preprocessing (max_range_m 12.0) are unchanged.
  (P-TX)    transaction log of update_point_branch's snapshot / rollback (= UND route U-TX; functions copied verbatim
            into pts2_support.py): inflow = COMMITTED merges only (exact M0 replay without a rollback heuristic; with
            committed rotation views the map is at the LRU cap almost always, where the old heuristic refuses), merges
            of a rolled-back update + the log -> inflowtx_<id>_<dec>.npz sidecar written with every inflow file.
  (P-REQ)   every merge carries the runner scan_index of the scan_update request that produced it (inflow key
            update_scan_index; joins merges to action_trace steps / phases in the validator).
  (P-AUD)   the per-decision bare audit row gets pts2 = {merge_max_depth_m, tx_sidecar, inflow_scan_index}.
The commit-schedule change (decision-spin and in-place-turn frames committed) is NOT a worker patch: the runner is started
with the existing --zplusm-navigation-update-schedule every_observation (deployed capture: defer_commit_until_translation).
Both schedules request a ZPlusM update for every new navigation frame (same Stream3R state sequence, same proactive
stream reset before rotation-only windows, same gates); they differ only in commit_point_map for frames not produced by a
translation >= 0.05 m.  A committed rotation-only window is the code path the initial 12x30 scan already uses.
Dry run: NAV3R_PTS2_WORKER_DRYRUN=<path> writes the patched worker text, compiles it and exits (no model load).
--- redo_capture_worker_entry_v1.py docstring ---
'''
PTS2_W = r'''

# ---------------------------------------------------------------------------------------------------------------------
# PTS2 block (2026-10-08, scope build-pts2).  Applied to the text AFTER the redo patches above.
# ---------------------------------------------------------------------------------------------------------------------
assert CFG.get("pts2") and SPEC.get("pts2") == CFG["pts2"], (SPEC.get("pts2"), CFG.get("pts2"))
assert SPEC["pts2"]["schedule"] == "every_observation", SPEC["pts2"]
assert float(os.environ["NAV3R_PTS2_MERGE_MAX_DEPTH_M"]) == float(SPEC["pts2"]["merge_max_depth_m"]), os.environ.get("NAV3R_PTS2_MERGE_MAX_DEPTH_M")
assert (P / "pts2_support.py").is_file()
sys.dont_write_bytecode = True


def replace_once(anchor, new):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, new)


# (P-DEPTH) module-level switch + support module, read INSIDE the exec'd worker (this entry's names are not visible there)
patch("class CumulativeZPlusM:\n", """NAV3R_PTS2_MERGE_MAX_DEPTH_M = float(os.environ.get("NAV3R_PTS2_MERGE_MAX_DEPTH_M", "5.0"))
assert 5.0 <= NAV3R_PTS2_MERGE_MAX_DEPTH_M <= 12.0, NAV3R_PTS2_MERGE_MAX_DEPTH_M
import pts2_support as _nav3r_pts2


""", "before")
patch("        flat_camera = points_camera.reshape(-1, 3)\n", """        # PTS2 (P-DEPTH): merge window; `finite` (0.05..5 m) stays the calibration / gate window above
        _nav3r_merge_valid = (
            np.isfinite(predicted_depth)
            & np.isfinite(depth)
            & np.isfinite(confidence)
            & (predicted_depth > 1.0e-4)
            & (depth > 0.05)
            & (depth < NAV3R_PTS2_MERGE_MAX_DEPTH_M)
            & (confidence > 1.0e-5)
        )
        _nav3r_band = _nav3r_pts2.band_stats(predicted_depth, depth, confidence, _nav3r_merge_valid, finite,
                                             depth_scale, depth_offset, NAV3R_PTS2_MERGE_MAX_DEPTH_M)
""", "before")
replace_once("        valid = finite.reshape(-1)\n", "        valid = _nav3r_merge_valid.reshape(-1)\n")
patch('            "window_points": int(finite_world.sum()),\n', """            "pts2_merge_band": _nav3r_band,
""", "after")

# (P-TX) transaction log (U-TX semantics): reset with the inflow buffer, snapshot before the candidate update, rollback in
# the except path, sidecar written right BEFORE the redo inflow dump (same condition; the buffer holds committed merges)
patch("""        NAV3R_INFLOW["buf"].clear()
        NAV3R_INFLOW["pose"] = None
""", """        NAV3R_INFLOW.setdefault("tx", []).clear()
        NAV3R_INFLOW.setdefault("rb", []).clear()
""", "after")
patch("        previous_points = cumulative.points\n", """        _nav3r_tx = _nav3r_pts2.inflow_snapshot(NAV3R_INFLOW, cumulative)
""", "before")
replace_once("""        except Exception as error:
            cumulative.points = previous_points
""", """        except Exception as error:
            _nav3r_pts2.inflow_rollback(NAV3R_INFLOW, _nav3r_tx, cumulative, error)
            cumulative.points = previous_points
""")
patch("""            if fusion_active and cumulative is not None and len(cumulative.points) > 0:
                _buf = NAV3R_INFLOW["buf"]
""", """            if fusion_active and cumulative is not None and len(cumulative.points) > 0:
                _nav3r_pts2.inflow_tx_dump(NAV3R_INFLOW, capture_root / f"inflowtx_{current_episode_identity}_{int(current_decision_index):04d}.npz",
                                           committed_count=len(NAV3R_INFLOW["buf"]))
""", "before")

# (P-REQ) scan_index of the producing request on every merge (6th buffer element; U-TX / redo readers use elements 0-4)
replace_once("""None if NAV3R_INFLOW["pose"] is None else NAV3R_INFLOW["pose"].copy()))
""", """None if NAV3R_INFLOW["pose"] is None else NAV3R_INFLOW["pose"].copy(), int(NAV3R_INFLOW.get("req", -999))))
""")
patch('            geometry_update_requested = bool(request.get("update_geometry", True))\n', """            NAV3R_INFLOW["req"] = int(request["scan_index"]) if request_type == "scan_update" else -1
""", "before")
replace_once("""                    update_counts=np.asarray([len(b[1]) for b in _buf], dtype=np.int64),
""", """                    update_counts=np.asarray([len(b[1]) for b in _buf], dtype=np.int64),
                    update_scan_index=np.asarray([b[5] for b in _buf], dtype=np.int64),
""")

# (P-AUD) provenance in the per-decision bare audit row
replace_once("""            v132_anywhere=False, arbitration_enabled=False, frozen_versions_unchanged=True, no_gradient_graph=True)
""", """            v132_anywhere=False, arbitration_enabled=False, frozen_versions_unchanged=True, no_gradient_graph=True,
            pts2=dict(merge_max_depth_m=NAV3R_PTS2_MERGE_MAX_DEPTH_M, tx_sidecar=True, inflow_scan_index=True))
""")
for _needle in ("_nav3r_merge_valid.reshape(-1)", "update_scan_index=", "inflow_rollback(", "inflow_tx_dump(", "pts2_merge_band"):
    assert text.count(_needle) == 1, _needle

if os.environ.get("NAV3R_PTS2_WORKER_DRYRUN"):
    _out = Path(os.environ["NAV3R_PTS2_WORKER_DRYRUN"])
    _out.write_text(text)
    compile(text, str(source), "exec")
    print("patched worker compiled:", _out, hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
'''
write("pts2_capture_worker_entry_v1.py", WDOC + doc + '"""' + body + PTS2_W + EXEC)

# ------------------------------------------------------------------------------------------------------------- runner
r = (OLD / "redo_runner_entry_v1.py").read_text(encoding="utf-8")
DRY = 'if os.environ.get("NAV3R_DEPTHSPIN_DRYRUN"):\n'
assert r.count(DRY) == 1
doc, body = split_doc(r)
RDOC = '''"""PTS2 runner entry (2026-10-08, scope build-pts2; user-approved "改采集端").  = VERBATIM code of
bare_redo_train_capture_20261007_r1/redo_runner_entry_v1.py (sha 5ab0be69...; depthspin + BFIX a+b + CONF + TEACH + REC;
its docstring follows) + the PTS2 block before the dry-run section.  The runner's behaviour is unchanged: the commit
schedule switch is the existing CLI flag --zplusm-navigation-update-schedule every_observation (set by the scheduler via
OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE); with it every navigation frame -- including the 12 per-decision spin views and the
frames produced by in-place turns -- is a COMMITTED ZPlusM update (the depthspin docstring below says the spin steps run
`defer_commit_until_translation`; in this package they run `every_observation`).  MTU3D's own inputs (decision frames,
occupancy-mapper depth > 5 m -> 5.0, frontiers) are untouched.  The PTS2 block only (i) asserts the schedule per episode
and (ii) records the PTS2 switches in nav3r_protocol.pts2.  Env: NAV3R_PTS2_SCHEDULE (must be every_observation),
NAV3R_PTS2_MERGE_MAX_DEPTH_M (recorded; consumed by the worker).
--- redo_runner_entry_v1.py docstring ---
'''
PTS2_R = r'''# ---------------------------------------------------------------------------------------------------------------------
# PTS2 block (2026-10-08, scope build-pts2): assert + record only (no behavioural change in the runner).
# ---------------------------------------------------------------------------------------------------------------------
PTS2_SCHEDULE = os.environ.get("NAV3R_PTS2_SCHEDULE", "")
assert PTS2_SCHEDULE == "every_observation", PTS2_SCHEDULE
PTS2_MERGE_MAX_DEPTH_M = float(os.environ["NAV3R_PTS2_MERGE_MAX_DEPTH_M"])
assert 5.0 <= PTS2_MERGE_MAX_DEPTH_M <= 12.0, PTS2_MERGE_MAX_DEPTH_M
patch("""        if int(args.initial_scan_turns) != NAV3R_SPIN_TURNS or abs(""", """        if args.zplusm_navigation_update_schedule != %r:
            raise RuntimeError("PTS2 capture requires --zplusm-navigation-update-schedule %s")
        if int(args.initial_scan_turns) != NAV3R_SPIN_TURNS or abs(""" % (PTS2_SCHEDULE, PTS2_SCHEDULE))
patch("""                "bfix_b": "object targets exempt from maximum_waypoint_actions",
""", """                "bfix_b": "object targets exempt from maximum_waypoint_actions",
                "pts2": {"schedule": args.zplusm_navigation_update_schedule, "zplusm_merge_max_depth_m": %r,
                         "occupancy_mapper_max_depth_m": NAV3R_MAPPER_MAX_DEPTH_M,
                         "commit": "every navigation / spin / in-place-turn frame with a new pose is a committed ZPlusM update; quality gates unchanged"},
""" % PTS2_MERGE_MAX_DEPTH_M)

'''
i = body.index(DRY)
write("pts2_runner_entry_v1.py", RDOC + doc + '"""' + body[:i] + PTS2_R + body[i:])
