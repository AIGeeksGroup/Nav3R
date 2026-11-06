"""UND route runner entry (2026-10-07, build-und; reports/redo_20261007/recipes/recipe_und.md R1, PLAN_REDO_ZH.md s.4)
= VERBATIM copy of bare_redo_train_capture_20261007_r1/redo_runner_entry_v1.py (sha 5ab0be69...; its docstring follows)
+ the UND block before the dry-run section: (U-ROW) the pinned v2 long-history row after every natural decision
(long_history_support.write_row, E7 driver change 3, verbatim call), (U-SMOKE) the 64-action engineering-smoke budget
(E7 driver change 5, verbatim), and fail-closed guards (split=val, policy nav3r_zplusm_mtu3d, TEACH off, confirmation C0).
E7 driver changes 1/2/4 are not needed: this path does not use --capture-training-root.
--- redo_runner_entry_v1.py docstring ---
REDO runner entry (2026-10-07; user: "训练侧和理解侧都要重做 ... 训练侧重跑完之后要重跑导航侧闭环"; decisions recorded in
reports/redo_20261007/PLAN_REDO_ZH.md: generic confirmation rule (train-only selection), BFIX a+b, metric SR@0.10, CI gate).
= depthspin_runner_entry_v1.py (sha 44edba8e..., navfix v2 + depth clip-plane fix + per-decision 12x30 spin; its docstring
follows verbatim) + the REDO patches listed in the block before the dry-run section (BFIX-a, BFIX-b, CONF, TEACH, REC).
Unchanged deployed runner; every anchor asserted unique.  Env: NAV3R_CONFIRM_RULE (json, default C0), NAV3R_BFIX (must be
"a+b"), NAV3R_TEACHER_PATH (train capture only), NAV3R_COMPONENT_SHAS (json).
--- depthspin_runner_entry_v1.py docstring ---
Depth + per-decision-spin protocol fix (user 2026-10-06: "先修深度、恢复每次决策前的扫描，然后所有 arm 重跑"; bug audit
reports/bug_audit_20261006 A2/A3).  Runtime patch of the UNCHANGED deployed episode runner
(staging/memory_fix_20260921/code/scripts/run_mtu3d_objectnav_ab.py, sha pinned in package_config.json); every patch anchor
is asserted to occur exactly once.  Contains, verbatim, the navfix v2 patches (bare_navfix_rerun_20261005_r1/
navfix_runner_entry_v2.py: navmesh re-bake r0.17/h1.41/climb0.10/cell0.05 + audit row, null video writer, /dev/shm request
files) plus:
  (D) depth: the runner set CameraSensorSpec depth.near=0.5 / far=5.0, which in habitat-sim are RENDER CLIPPING PLANES
      (geometry < 0.5 m vanishes / walls become see-through, > 5 m reads 0; measured in audit_20261006_depthclip and
      audit_20261006_diffreplay).  Now the habitat-sim defaults are kept (near 0.01 / far 1000) = official MTU3D
      hm3d-online/sim_utils.py, i.e. MTU3D receives raw full-range depth (0 only where there is no geometry), exactly as
      official.  The runner's own occupancy mapper (SensorOccupancyMap, OccupancyConfig.maximum_depth_m = 5.0) was written
      for a max-range-clipped sensor (a 5.0 m reading = free ray, no obstacle); it now receives depth with finite values
      > 5 m set to 5.0 (habitat-lab clip semantics for the mapper only; holes stay 0 and are ignored as before).  ZPlusM
      depth hints and scale matching keep their own (0.05, 5.0) validity windows in the worker (unchanged code).
      Per simulator one audit row (NAV3R_DEPTHSPIN_AUDIT_PATH) records the depth sensor's actual near/far (read back from
      the instantiated sensor) and observed depth statistics.
  (S) per-decision spin: official ovon-nav.py executes 12 x turn_left (30 deg) before EVERY decision and feeds MTU3D at
      most 6 frames uniformly subsampled from the path walked since the previous decision (range(0, n, n // 6)[:6]) plus
      the 12 spin frames; each frame is fed once.  The deployed runner spun only once (initial scan) and fed the last <= 8
      frames.  Now: the first decision keeps the initial 12x30 scan exactly as before; every later decision (whatever its
      re-decision trigger) is preceded by 12 TURN_LEFT(30 deg) actions (phase "decision_spin", counted in the 500-step
      budget; frame recorded BEFORE each turn, as the initial scan does, so the 12 views are the 12 headings and the
      agent ends at its original heading) and MTU3D.decide receives subsample(path frames since the previous decision,
      <= 6) + the 12 spin frames.  Spin steps run the normal per-step observation path (occupancy update, ZPlusM schedule
      `defer_commit_until_translation`, rolling ZPlusM history) but no re-decision / STOP / follower logic.  If the step
      budget ends inside a spin the episode times out as any other.  All other logic (re-decision triggers, STOP rules,
      confirmations, thresholds, heads, P1, memory policy) is untouched.
Everything else (policy, weights, sensors other than the depth clip planes, actions, stop rules, step budget, success
definition, evaluation navmesh) is unchanged from the navfix re-run."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text())
C = Path(CFG["code_root"])
source = C / "scripts/run_mtu3d_objectnav_ab.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == CFG["code_sha256"]["scripts/run_mtu3d_objectnav_ab.py"]
SETTINGS = CFG["navfix_navmesh_settings"]
assert SETTINGS == {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}, SETTINGS
assert os.environ.get("NAV3R_NAVFIX_AUDIT_PATH")
assert os.environ.get("NAV3R_DEPTHSPIN_AUDIT_PATH")
assert os.environ.get("NAV3R_NAVFIX_REQUEST_ROOT", "").startswith("/dev/shm/")
text = source.read_text()


def patch(anchor, new):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:120])
    text = text.replace(anchor, new)


# (0) helpers right after the imports
patch("import numpy as np\n", '''import numpy as np


NAVFIX_SETTINGS = %s
NAV3R_SPIN_TURNS = 12
NAV3R_MAPPER_MAX_DEPTH_M = 5.0


def _navfix_fingerprint(pf):
    _v = np.round(np.array(pf.build_navmesh_vertices(), np.float64), 4)
    _v = _v[np.lexsort((_v[:, 2], _v[:, 1], _v[:, 0]))]
    return hashlib.sha256(_v.tobytes()).hexdigest()[:16], int(len(_v))


def _navfix_rebake(sim, scene):
    _ns = habitat_sim.NavMeshSettings()
    _ns.set_defaults()
    for _k, _val in NAVFIX_SETTINGS.items():
        setattr(_ns, _k, _val)
    _loaded = sim.pathfinder.nav_mesh_settings
    _before = None if _loaded is None else dict(radius=float(_loaded.agent_radius), height=float(_loaded.agent_height), climb=float(_loaded.agent_max_climb),
                                                cell_height=float(_loaded.cell_height))
    if not sim.recompute_navmesh(sim.pathfinder, _ns):
        raise RuntimeError("navfix: recompute_navmesh failed for %%s" %% scene)
    _s = sim.pathfinder.nav_mesh_settings
    for _k, _val in NAVFIX_SETTINGS.items():
        assert abs(float(getattr(_s, _k)) - float(_val)) < 1e-6, (_k, getattr(_s, _k), _val)
    _sha, _nv = _navfix_fingerprint(sim.pathfinder)
    with open(os.environ["NAV3R_NAVFIX_AUDIT_PATH"], "a") as _f:
        _f.write(json.dumps(dict(schema="nav3r-navfix-navmesh-audit/v1", scene=Path(str(scene)).name.split(".")[0], settings=NAVFIX_SETTINGS,
                                 loaded_before=_before, area=round(float(sim.pathfinder.navigable_area), 3), n_vert=_nv, sha=_sha, pid=os.getpid(),
                                 t=time.time())) + "\\n")


def _nav3r_sensor_planes(sim, uuid):
    """near/far of the INSTANTIATED sensor (not the spec object we filled in)."""
    try:
        _sens = sim.get_agent(0)._sensors[uuid]
        _spec = _sens.specification()
        return float(_spec.near), float(_spec.far)
    except Exception as _e:  # pragma: no cover - recorded, checked by the scheduler
        return None, repr(_e)[:200]


def _nav3r_depth_audit_install(sim, scene):
    """Wrap sim.step / get_sensor_observations / close to accumulate depth statistics; one audit row per simulator."""
    _near, _far = _nav3r_sensor_planes(sim, "depth")
    _rgb_near, _rgb_far = _nav3r_sensor_planes(sim, "rgb")
    _st = dict(frames=0, frames_gt5=0, frames_lt05=0, frames_hole_gt50=0, max_depth=0.0, min_pos_depth=float("inf"))

    def _acc(obs):
        try:
            _d = np.asarray(obs["depth"], dtype=np.float32)
        except Exception:
            return obs
        _st["frames"] += 1
        _mx = float(np.max(_d)) if _d.size else 0.0
        _pos = _d[_d > 0]
        _mn = float(np.min(_pos)) if _pos.size else float("inf")
        _st["max_depth"] = max(_st["max_depth"], _mx)
        _st["min_pos_depth"] = min(_st["min_pos_depth"], _mn)
        _st["frames_gt5"] += int(_mx > 5.0)
        _st["frames_lt05"] += int(_mn < 0.5)
        _st["frames_hole_gt50"] += int(float(np.mean(_d <= 0)) > 0.5)
        return obs

    _orig_step, _orig_obs, _orig_close = sim.step, sim.get_sensor_observations, sim.close

    def _step(*a, **k):
        return _acc(_orig_step(*a, **k))

    def _obs(*a, **k):
        return _acc(_orig_obs(*a, **k))

    def _close(*a, **k):
        with open(os.environ["NAV3R_DEPTHSPIN_AUDIT_PATH"], "a") as _f:
            _f.write(json.dumps(dict(schema="nav3r-depthspin-depth-audit/v1", scene=Path(str(scene)).name.split(".")[0], pid=os.getpid(), t=time.time(),
                                     depth_near=_near, depth_far=_far, rgb_near=_rgb_near, rgb_far=_rgb_far,
                                     **{k_: (None if (isinstance(v_, float) and not math.isfinite(v_)) else v_) for k_, v_ in _st.items()})) + "\\n")
        return _orig_close(*a, **k)

    sim.step = _step
    sim.get_sensor_observations = _obs
    sim.close = _close


def _nav3r_mapper_depth(depth):
    """Occupancy-mapper input: finite depth beyond the mapper's 5 m range becomes a 5 m free ray (no obstacle)."""
    _d = np.asarray(depth, dtype=np.float32)
    return np.where(np.isfinite(_d) & (_d > NAV3R_MAPPER_MAX_DEPTH_M), np.float32(NAV3R_MAPPER_MAX_DEPTH_M), _d)


def _nav3r_subsample_path(n):
    """official ovon-nav.py: if len > 6: range(0, n, n // 6)[:6]"""
    return list(range(0, n, n // 6))[:6] if n > 6 else list(range(n))


class _NavfixNullWriter:
    """records-only run: frames are produced exactly as before but no video file is written"""
    def append_data(self, *a, **k):
        return None

    def close(self):
        return None
''' % json.dumps(SETTINGS))

# (D) depth sensor: keep habitat-sim default clipping planes (official MTU3D sim_utils.py sets none)
patch('''    depth.near = 0.5
    depth.far = 5.0
''', '''    # NAV3R_DEPTHSPIN (D): habitat-sim default clip planes (near 0.01 / far 1000) as official MTU3D; 0.5/5.0 were clip planes
''')

# (1) navmesh re-bake + depth audit right after the shipped navmesh is loaded
patch('''        raise RuntimeError(f"could not load navmesh {navmesh}")
    return sim
''', '''        raise RuntimeError(f"could not load navmesh {navmesh}")
    _navfix_rebake(sim, scene)
    _nav3r_depth_audit_install(sim, scene)
    return sim
''')

# (2) no video file
patch('''    writer = imageio.get_writer(
        video_path,
        fps=args.video_fps,
        codec="libx264",
        quality=7,
        macro_block_size=8,
    )
''', '''    writer = _NavfixNullWriter()
''')

# (3) transient request files in /dev/shm, worker stderr in the run dir
patch('''        args, args.policy, args.output_root / "requests" / f"{args.policy}_{os.getpid()}"
''', '''        args, args.policy, Path(os.environ["NAV3R_NAVFIX_REQUEST_ROOT"]) / f"{args.policy}_{os.getpid()}"
''')
patch('''        self.stderr_path = request_root / f"{policy}.worker.stderr.log"
''', '''        self.stderr_path = args.output_root / f"{policy}_{os.getpid()}.worker.stderr.log"
''')

# (D) occupancy mapper input (initial scan and navigation)
patch('''            mapper.update(
                depth,
''', '''            mapper.update(
                _nav3r_mapper_depth(depth),
''')
patch('''            map_update = mapper.update(
                depth,
''', '''            map_update = mapper.update(
                _nav3r_mapper_depth(depth),
''')

# (S) spin state, initialised once per episode before the navigation loop
patch('''        first_navigation_iteration = True
        for step in range(args.initial_scan_turns, args.max_steps):
''', '''        first_navigation_iteration = True
        if int(args.initial_scan_turns) != NAV3R_SPIN_TURNS or abs(float(args.navigation_turn_degrees) * NAV3R_SPIN_TURNS - 360.0) > 1e-6:
            raise RuntimeError("per-decision spin requires 12 x 30 deg navigation turns")
        _nav3r_spin_active = False
        _nav3r_spin_reason = None
        _nav3r_spin = None
        _nav3r_spin_count = 0
        _nav3r_spin_actions = 0
        _nav3r_path = {"rgb": [], "depth": [], "pose": [], "pos": []}
        for step in range(args.initial_scan_turns, args.max_steps):
''')

SPIN_STEP = '''                _nav3r_sp_dtg = geodesic_distance(sim.pathfinder, agent_position, goals)
                oracle_min_dtg = min(oracle_min_dtg, _nav3r_sp_dtg)
                writer.append_data(
                    annotate(
                        rgb,
                        [
                            f"{policy} | step={step} | decision spin view {len(_nav3r_spin['rgb'])}/{NAV3R_SPIN_TURNS}",
                            "action=TURN_LEFT | per-decision 12x30 deg spin (official MTU3D ovon-nav.py)",
                            "goal category/coordinates not used by the spin",
                        ],
                    )
                )
                _nav3r_sp_prev = agent_position.copy()
                observations = sim.step("turn_left")
                _nav3r_sp_cur = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
                trajectory_positions.append(_nav3r_sp_cur.copy())
                _nav3r_sp_disp = float(np.linalg.norm(_nav3r_sp_cur - _nav3r_sp_prev))
                path_length += _nav3r_sp_disp
                _nav3r_spin_actions += 1
                action_trace.append(
                    {
                        "step": step,
                        "phase": "decision_spin",
                        "action": "TURN_LEFT",
                        "collision": False,
                        "simulator_collision_observation": bool(observations.get("collided", False)),
                        "displacement_m": _nav3r_sp_disp,
                        "spin_view_index": len(_nav3r_spin["rgb"]) - 1,
                        "spin_index": _nav3r_spin_count,
                        "spin_pending_decision_reason": _nav3r_spin_reason,
                        "goal_category_used": False,
                        "goal_coordinates_used": False,
                        "evaluation_only_dtg_m": _nav3r_sp_dtg,
                        "navigation_point_update": navigation_point_update,
                        "navigation_point_update_schedule": navigation_update_schedule,
                        "map_update": map_update,
                    }
                )
                last_control_action = "TURN_LEFT"
                last_action_collision = False
                first_navigation_iteration = False
                continue
'''
SPIN_STEP_NESTED = "".join(("    " + _l) if _l.strip() else _l for _l in SPIN_STEP.splitlines(True))

# (S-A) spin in progress: record the view, turn, skip re-decision / STOP / follower logic
patch('''            if forced_redecision_reason is not None:
                redecision_reason = forced_redecision_reason
''', '''            _nav3r_spin_completed = False
            _nav3r_dec = None
            _nav3r_dec_meta = None
            if _nav3r_spin_active:
                if len(_nav3r_spin["rgb"]) < NAV3R_SPIN_TURNS:
                    _nav3r_spin["rgb"].append(rgb.copy())
                    _nav3r_spin["depth"].append(depth.copy())
                    _nav3r_spin["pose"].append(pose.copy())
                    _nav3r_spin["pos"].append(agent_position.copy())
''' + SPIN_STEP_NESTED + '''                # back at the pre-spin heading: the current view duplicates spin view 0 and is not fed again
                _nav3r_spin_completed = True
            if forced_redecision_reason is not None:
                redecision_reason = forced_redecision_reason
''')

# (S-C) after the re-decision trigger is known: complete a spin / start a spin / record a path view
patch('''            if redecision_reason is not None:
                recover_from_failed_object = should_recover_failed_object_waypoint(
''', '''            if _nav3r_spin_completed:
                redecision_reason = _nav3r_spin_reason
                _nav3r_n = len(_nav3r_path["rgb"])
                _nav3r_idx = _nav3r_subsample_path(_nav3r_n)
                _nav3r_dec = {_k: [_nav3r_path[_k][_i] for _i in _nav3r_idx] + list(_nav3r_spin[_k]) for _k in ("rgb", "depth", "pose", "pos")}
                _nav3r_dec_meta = {
                    "schema": "nav3r-depthspin-decision-input/v1",
                    "spin_index": _nav3r_spin_count,
                    "spin_views": len(_nav3r_spin["rgb"]),
                    "path_views_available": _nav3r_n,
                    "path_views_fed": len(_nav3r_idx),
                    "path_view_indices": _nav3r_idx,
                    "decision_input_views": len(_nav3r_dec["rgb"]),
                    "official_reference": "MTU3D hm3d-online/ovon-nav.py: <=6 subsampled path frames + 12-turn spin before every decision",
                }
                _nav3r_spin_active = False
                _nav3r_spin_count += 1
            elif redecision_reason is not None and not first_navigation_iteration:
                _nav3r_spin_active = True
                _nav3r_spin_reason = redecision_reason
                _nav3r_spin = {"rgb": [rgb.copy()], "depth": [depth.copy()], "pose": [pose.copy()], "pos": [agent_position.copy()]}
''' + SPIN_STEP + '''            elif redecision_reason is None:
                _nav3r_path["rgb"].append(rgb.copy())
                _nav3r_path["depth"].append(depth.copy())
                _nav3r_path["pose"].append(pose.copy())
                _nav3r_path["pos"].append(agent_position.copy())
            if redecision_reason is not None:
                recover_from_failed_object = should_recover_failed_object_waypoint(
''')

# (S) MTU3D decision input = subsampled path views + spin views (first decision: unchanged initial-scan history)
patch('''                target_decision = worker.decide(
                    rgb=np.stack(history_rgb),
                    depth=np.stack(history_depth),
                    poses=np.stack(history_pose),
                    agent_positions=np.stack(history_agent_position),
''', '''                target_decision = worker.decide(
                    rgb=np.stack(_nav3r_dec["rgb"] if _nav3r_dec is not None else history_rgb),
                    depth=np.stack(_nav3r_dec["depth"] if _nav3r_dec is not None else history_depth),
                    poses=np.stack(_nav3r_dec["pose"] if _nav3r_dec is not None else history_pose),
                    agent_positions=np.stack(_nav3r_dec["pos"] if _nav3r_dec is not None else history_agent_position),
''')
patch('''                        "observation_window_views": len(history_rgb),
''', '''                        "observation_window_views": int(len(_nav3r_dec["rgb"]) if _nav3r_dec is not None else len(history_rgb)),
                        "nav3r_decision_input": _nav3r_dec_meta,
''')
# path buffer restarts after every decision (frames since the previous decision only; each frame fed once)
patch('''                actions_since_decision = 0
                waypoint_collisions = 0
                nonprogress_actions = 0
''', '''                actions_since_decision = 0
                _nav3r_path = {"rgb": [], "depth": [], "pose": [], "pos": []}
                waypoint_collisions = 0
                nonprogress_actions = 0
''')
# record-level protocol fields
patch('''            "steps": len(action_trace),
''', '''            "steps": len(action_trace),
            "nav3r_protocol": {
                "schema": "nav3r-depthspin-protocol/v1",
                "depth_sensor_clip_planes": "habitat_sim_default",
                "occupancy_mapper_depth": "finite depth > 5 m set to 5.0 (free ray, no obstacle)",
                "per_decision_spin": True,
                "spin_turns": NAV3R_SPIN_TURNS,
                "spins_completed": _nav3r_spin_count,
                "spin_actions": _nav3r_spin_actions,
                "decision_input": "<=6 subsampled path views + 12 spin views (first decision: initial 12x30 scan)",
            },
''')

# ---------------------------------------------------------------------------------------------------------------------
# REDO patches (2026-10-07, user-approved; reports/redo_20261007/PLAN_REDO_ZH.md).  Appended to the depthspin patch set.
#   (BFIX-a) failed-object recovery diverts only raw object picks within rejected_object_radius_m (1.0 m) of the FAILED /
#            VETOED previous target (was: ANY object pick; audit B1 / BED_DIAG mechanism B).  Rejected re-picks unchanged.
#   (BFIX-b) object targets are exempt from the waypoint action budget (maximum_waypoint_actions) -- they are followed to
#            the end of the follower path as in official MTU3D; collision / no-progress / alternating-turn / follower-error
#            re-decisions are unchanged.  Frontier targets keep the budget.
#   (CONF)   generic, category-independent STOP-confirmation rule (NAV3R_CONFIRM_RULE json): C0 = unchanged (distance of
#            consecutive object targets <= object_confirmation_radius); variants radius / box / overlap / halfdiag / memid,
#            definitions identical to redo_recipe_20261007_select/cf_confirm_eval_v1.py (each ORed with C0 except radius /
#            halfdiag which contain it), parameters selected on TRAIN only.
#   (TEACH)  optional per-decision teacher label (train capture only; NAV3R_TEACHER_PATH): same rule as the original
#            capture (--teacher-object-distance 1.0 --teacher-candidate-snap 1.0) on the (re-baked) navmesh.
#   (REC)    records: depth_range_m reports the configured clip planes [0.01, 1000.0] (was a hard-coded [0.5, 5.0] that
#            downstream GT scripts read); non-finite floats are written as null (strict JSON; audit B2); component sha256
#            map (NAV3R_COMPONENT_SHAS) and the protocol switches are written into every record (audit B5).
# ---------------------------------------------------------------------------------------------------------------------
CONFIRM = json.loads(os.environ.get("NAV3R_CONFIRM_RULE", '{"name": "C0"}'))
assert CONFIRM.get("name") in ("C0", "radius", "box", "overlap", "halfdiag", "memid"), CONFIRM
if CONFIRM["name"] in ("box", "overlap", "halfdiag"):
    assert isinstance(CONFIRM.get("prm"), (int, float)) and math.isfinite(float(CONFIRM["prm"])) and float(CONFIRM["prm"]) >= 0, CONFIRM
if CONFIRM["name"] == "radius":
    assert CONFIRM.get("prm") is None or (isinstance(CONFIRM["prm"], (int, float)) and float(CONFIRM["prm"]) > 0), CONFIRM  # None / inf = unlimited
BFIX = os.environ.get("NAV3R_BFIX", "")
assert BFIX == "a+b", BFIX
COMPONENT_SHAS = json.loads(os.environ.get("NAV3R_COMPONENT_SHAS", "{}"))

patch('''class _NavfixNullWriter:
''', '''NAV3R_CONFIRM = %s
NAV3R_COMPONENT_SHAS = %s


def _nav3r_confirm_geom(details, target_world):
    """selected candidate geometry (identical to cf_confirm_eval_v1.geom): horizontal half extents (x, z), MTU3D memory index."""
    det = details or {}
    t = np.asarray(target_world, dtype=np.float64)
    ql = np.asarray(det.get("candidate_locs_mtu3d_xzy") or [], dtype=np.float64)
    m = np.asarray(det.get("candidate_real_object_mask") or [], dtype=bool)
    if ql.ndim == 2 and ql.shape[1] == 6 and m.any() and len(m) == len(ql):
        c = ql[m][:, [0, 2, 1]]
        j = int(np.linalg.norm(c - t, axis=1).argmin())
        if float(np.linalg.norm(c[j] - t)) < 1e-3:
            return {"src": "mtu3d", "h": 0.5 * ql[m][j, [3, 4]], "idx": j, "nmem": int(det.get("cumulative_object_count_after_merge", 10 ** 9))}
    pa = det.get("p1_audit") or {}
    for pr in pa.get("proposals") or []:
        ch = np.asarray(pr.get("center_habitat"), dtype=np.float64)
        if ch.shape == (3,) and float(np.linalg.norm(ch[[0, 2]] - t[[0, 2]])) < 1e-3:
            sh = np.asarray(pr["size_habitat"], dtype=np.float64)
            return {"src": "p1", "h": 0.5 * sh[[0, 2]], "idx": None, "nmem": None}
    return None


def _nav3r_confirm_match(prev, new, radius):
    """True iff the new object target confirms the previous one (identical to cf_confirm_eval_v1.rule)."""
    name = NAV3R_CONFIRM["name"]
    prm = NAV3R_CONFIRM.get("prm")
    d = float(np.linalg.norm(prev["c"][[0, 2]] - new["c"][[0, 2]]))
    base = d <= float(radius)
    if name == "C0":
        return base, "C0" if base else None
    if name == "radius":
        ok = d <= (float("inf") if prm is None else float(prm))
        return ok, ("radius" if ok else None)
    a, b = prev["g"], new["g"]
    if a is None or b is None:
        return base, ("C0_nogeom" if base else None)
    if name == "box":
        inb = bool(np.all(np.abs(new["c"][[0, 2]] - prev["c"][[0, 2]]) <= a["h"] + float(prm))) or bool(np.all(np.abs(prev["c"][[0, 2]] - new["c"][[0, 2]]) <= b["h"] + float(prm)))
        return (base or inb), ("C0" if base else ("box" if inb else None))
    if name == "overlap":
        ov = bool(np.all(np.abs(prev["c"][[0, 2]] - new["c"][[0, 2]]) <= a["h"] + b["h"] + 2.0 * float(prm)))
        return (base or ov), ("C0" if base else ("overlap" if ov else None))
    if name == "halfdiag":
        ok = d <= max(float(radius), float(prm) * max(float(np.linalg.norm(a["h"])), float(np.linalg.norm(b["h"]))))
        return ok, ("halfdiag" if ok else None)
    if name == "memid":
        mm = a["idx"] is not None and a["idx"] == b["idx"] and b["nmem"] is not None and b["nmem"] < 400
        return (base or mm), ("C0" if base else ("memid" if mm else None))
    raise ValueError(name)


def _nav3r_json_sanitize(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _nav3r_json_sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nav3r_json_sanitize(v) for v in x]
    if isinstance(x, np.generic):
        return _nav3r_json_sanitize(x.item())
    return x


class _NavfixNullWriter:
''' % (repr(CONFIRM), repr(COMPONENT_SHAS)))

# (REC) strict-JSON records: the effective (second) append_jsonl definition
patch('''def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\\n")
''', '''def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_nav3r_json_sanitize(dict(payload)), ensure_ascii=False, allow_nan=False) + "\\n")
''')

# (REC) depth_range_m: configured clip planes (two record builders)
assert text.count('            "depth_range_m": [0.5, 5.0],\n') == 2
text = text.replace('            "depth_range_m": [0.5, 5.0],\n', '            "depth_range_m": [0.01, 1000.0],\n            "depth_range_semantics": "habitat-sim render clip planes (defaults); per-simulator read-back in nav3r depth audit",\n')

# (CONF) per-episode state
patch('''        _nav3r_path = {"rgb": [], "depth": [], "pose": [], "pos": []}
        for step in range(args.initial_scan_turns, args.max_steps):
''', '''        _nav3r_path = {"rgb": [], "depth": [], "pose": [], "pos": []}
        _nav3r_prev_conf = None
        _nav3r_prev_target = None
        _nav3r_conf_clause = None
        for step in range(args.initial_scan_turns, args.max_steps):
''')

# (BFIX-b) object targets: no action budget
patch('''                        frontier_reached_distance_m=args.frontier_reached_distance,
                        maximum_waypoint_actions=args.maximum_waypoint_actions,
''', '''                        frontier_reached_distance_m=args.frontier_reached_distance,
                        maximum_waypoint_actions=(10 ** 9 if target_is_object else args.maximum_waypoint_actions),
''')

# (BFIX-a) remember the previous (possibly failed / vetoed) target before the decision overwrites target_world
patch('''            if redecision_reason is not None:
                recover_from_failed_object = should_recover_failed_object_waypoint(
                    was_object_target=target_is_object,
                    redecision_reason=redecision_reason,
                )
''', '''            if redecision_reason is not None:
                _nav3r_prev_target = None if target_world is None else np.asarray(target_world, dtype=np.float32).copy()
                recover_from_failed_object = should_recover_failed_object_waypoint(
                    was_object_target=target_is_object,
                    redecision_reason=redecision_reason,
                )
''')
patch('''                failed_object_recovery = bool(
                    raw_target_is_object
                    and (recover_from_failed_object or rejected_repick)
                )
''', '''                _nav3r_near_failed = bool(
                    _nav3r_prev_target is not None
                    and float(np.linalg.norm(raw_target_world[[0, 2]] - _nav3r_prev_target[[0, 2]])) <= args.rejected_object_radius_m
                )
                failed_object_recovery = bool(
                    raw_target_is_object
                    and ((recover_from_failed_object and _nav3r_near_failed) or rejected_repick)
                )
''')

# (CONF) confirmation count with the configured generic rule
patch('''                if target_is_object:
                    if (
                        last_object_confirmation_target is not None
                        and float(
                            np.linalg.norm(
                                target_world[[0, 2]]
                                - last_object_confirmation_target[[0, 2]]
                            )
                        )
                        <= args.object_confirmation_radius
                    ):
                        object_confirmation_count += 1
                    else:
                        object_confirmation_count = 1
                    last_object_confirmation_target = target_world.copy()
                else:
                    object_confirmation_count = 0
                    last_object_confirmation_target = None
''', '''                if target_is_object:
                    _nav3r_new_conf = {"c": np.asarray(target_world, dtype=np.float64).copy(), "g": _nav3r_confirm_geom(target_decision["details"], target_world)}
                    _nav3r_conf_ok, _nav3r_conf_clause = (False, None)
                    if last_object_confirmation_target is not None and _nav3r_prev_conf is not None:
                        _nav3r_conf_ok, _nav3r_conf_clause = _nav3r_confirm_match(_nav3r_prev_conf, _nav3r_new_conf, args.object_confirmation_radius)
                    if _nav3r_conf_ok:
                        object_confirmation_count += 1
                    else:
                        object_confirmation_count = 1
                    last_object_confirmation_target = target_world.copy()
                    _nav3r_prev_conf = _nav3r_new_conf
                else:
                    object_confirmation_count = 0
                    last_object_confirmation_target = None
                    _nav3r_prev_conf = None
                    _nav3r_conf_clause = None
''')
patch('''                        "nav3r_decision_input": _nav3r_dec_meta,
''', '''                        "nav3r_decision_input": _nav3r_dec_meta,
                        "nav3r_confirm": {"rule": NAV3R_CONFIRM, "clause": _nav3r_conf_clause, "count": object_confirmation_count,
                                          "recovery_prev_target_near": (bool(_nav3r_near_failed) if raw_target_is_object else None)},
''')

# (TEACH) optional per-decision teacher label on the train split (geodesics on the re-baked navmesh)
patch('''                causal_training_teacher = None
''', '''                causal_training_teacher = None
                if os.environ.get("NAV3R_TEACHER_PATH"):
                    assert args.split == "train" and not is_vlnce, "teacher labels are written only on the official train split"
                    _td = target_decision["details"]
                    _cw = _td.get("candidate_locs_habitat_world_xyz")
                    if _cw is None:
                        _cw = np.asarray(_td["candidate_locs_mtu3d_xzy"], dtype=np.float32)[:, [0, 2, 1]]
                    _cw = np.asarray(_cw, dtype=np.float32)
                    _cr = [bool(_v) for _v in _td["candidate_real_object_mask"]]
                    _cd = candidate_goal_geodesics(sim.pathfinder, _cw, official_goals, candidate_real_object_mask=_cr,
                                                   object_positive_distance_m=1.0, maximum_candidate_snap_m=1.0)
                    _tt = select_objectnav_teacher_candidate(candidate_real_object_mask=_cr, candidate_goal_geodesic_m=_cd, object_positive_distance_m=1.0)
                    append_jsonl(Path(os.environ["NAV3R_TEACHER_PATH"]), {
                        "schema": "nav3r-redo-teacher/v1", "scene_id": str(selected["scene_id"]), "episode_identity_sha256": str(selected["identity_sha256"]),
                        "decision_index": int(len(decision_trace)), "step": int(step), "object_category": goal_category,
                        "candidate_count": len(_cr), "real_object_count": int(sum(_cr)), "teacher": _tt,
                        "teacher_rule": "all object candidates with geodesic to any official goal viewpoint <= 1.0 m (snap <= 1.0 m); otherwise reachable frontier with minimum geodesic",
                        "navmesh": "re-baked r0.17/h1.41/climb0.10/cell0.05", "used_to_control_rollout": False})
''')

# (REC) protocol summary: extend with the redo switches and component shas
patch('''                "decision_input": "<=6 subsampled path views + 12 spin views (first decision: initial 12x30 scan)",
            },
''', '''                "decision_input": "<=6 subsampled path views + 12 spin views (first decision: initial 12x30 scan)",
                "confirm_rule": NAV3R_CONFIRM,
                "bfix": "a+b",
                "bfix_a": "failed-object recovery diverts only raw object picks within rejected_object_radius_m of the failed/vetoed target",
                "bfix_b": "object targets exempt from maximum_waypoint_actions",
            },
            "nav3r_component_sha256": NAV3R_COMPONENT_SHAS,
''')

# ---------------------------------------------------------------------------------------------------------------------
# UND patches (2026-10-07, build-und).  Appended to the REDO patch set.
#   (U-ROW)   after every natural decision the v2 long-history row (action count, slot, stage, observation pose hash, the
#             worker's same-state pair and support export) is appended to <output_root>/paired_evaluation.jsonl by the
#             PINNED v2 long_history_support.write_row / paired_support.write_evaluation_row (loaded by path, sha256-checked,
#             registered in sys.modules; no sys.path change, no bytecode written into the v2 directory).
#   (U-SMOKE) 64-action budget admitted only for NAV3R_LONG_HISTORY_RUN_KIND=smoke; formal runs keep 500.
#   Guards (fail closed): split=val, policy nav3r_zplusm_mtu3d, TEACH off (NAV3R_TEACHER_PATH unset), confirmation C0.
# ---------------------------------------------------------------------------------------------------------------------
import importlib.util  # noqa: E402

UND_RUN_KIND = os.environ["NAV3R_LONG_HISTORY_RUN_KIND"]
assert UND_RUN_KIND in ("smoke", "formal"), UND_RUN_KIND
assert not os.environ.get("NAV3R_TEACHER_PATH"), "TEACH must stay OFF on the val understanding route"
assert CONFIRM == {"name": "C0"}, CONFIRM
assert os.environ.get("NAV3R_UNDERSTANDING_OUTPUT")
if not os.environ.get("NAV3R_DEPTHSPIN_DRYRUN"):
    _argv = list(sys.argv)
    assert _argv.count("--split") == 1 and _argv[_argv.index("--split") + 1] == "val", "UND route runs on split=val only"
    assert _argv.count("--policy") == 1 and _argv[_argv.index("--policy") + 1] == "nav3r_zplusm_mtu3d"
    assert _argv.count("--max-steps") == 1
    assert _argv[_argv.index("--max-steps") + 1] == ("500" if UND_RUN_KIND == "formal" else "64"), UND_RUN_KIND
    assert "--capture-training-root" not in _argv
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("und_support", str(P / "und_support.py"))
und_support = importlib.util.module_from_spec(_spec)
sys.modules["und_support"] = und_support
_spec.loader.exec_module(und_support)
assert hashlib.sha256((P / "und_support.py").read_bytes()).hexdigest() == CFG["code_sha256"]["und_support.py"]
und_support.load_v2(und_support.V2_RUNNER_MODULES)

# (U-ROW) the v2 long-history row right after the decision returns (before the (disabled) teacher block)
patch('''                causal_training_teacher = None
                if os.environ.get("NAV3R_TEACHER_PATH"):
''', '''                from long_history_support import write_row
                write_row(out=args.output_root, selected=selected, decision_index=decision_index,
                    details=target_decision["details"], action_count=len(action_trace),
                    actions=action_trace, pose=history_pose[-1])
                causal_training_teacher = None
                if os.environ.get("NAV3R_TEACHER_PATH"):
''')

# (U-SMOKE) engineering smoke budget (E7 driver change 5)
patch('        if args.max_steps != 500 and not args.allow_objectnav_chain_smoke:\n',
      '        if args.max_steps != 500 and not args.allow_objectnav_chain_smoke and not (\n'
      '            os.environ.get("NAV3R_LONG_HISTORY_RUN_KIND") == "smoke"\n'
      '            and args.max_steps == 64\n'
      '        ):\n')

if os.environ.get("NAV3R_DEPTHSPIN_DRYRUN"):
    # audit mode: write the patched runner next to this entry and only compile it
    _out = Path(os.environ["NAV3R_DEPTHSPIN_DRYRUN"])
    _out.write_text(text)
    compile(text, str(source), "exec")
    print("patched runner compiled:", _out, hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
sys.argv[0] = str(source)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
