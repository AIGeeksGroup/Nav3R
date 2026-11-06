"""GT semantic clouds v2.1 (2026-10-07, build-und) = gt_cloud_v2.py (sha 640a840a...) + the semantic-texture fix and hard
semantic checks; replay / range / format unchanged:
  (a) BUG FIX: every simulator that renders semantics also carries the RGB sensor (identical to the runner's rgb spec).
      habitat-sim sets sim_cfg.requires_textures only when a COLOR sensor exists (habitat_sim/simulator.py
      _sanitize_config) and the HM3D semantic ids come from textures: v2 --sim-mode single (depth + semantic only)
      wrote instance id 0 for every point (lead smoke smoke64_g6_lead1: 1 distinct id, targets absent).  The replay
      pose is again taken from the rgb sensor state exactly as the runner's sensor_pose(); requires_textures is asserted;
  (b) hard checks (the job fails, nothing is dropped silently): the semantic scene has objects and every official
      target id exists; per episode >= 5 % of the rendered semantic pixels are non-zero; every cloud has >= 2 distinct
      instance ids; on every slot state that label v3.1 marks observed_target=True the cloud holds >= 1 target point -
      unless every target pixel seen up to that state lies outside the depth window (then a recorded exemption; zero
      target pixels in the GT frames while the labeler saw the target is a failure);
  (c) reads package_config_v1_1.json and label_v3_1.py.
--- gt_cloud_v2.py docstring ---
GT semantic clouds v2 (val) for one UND route run directory (2026-10-07, build-und; recipe_und.md R3).

Replaces bare_train_semantic_labels_20260920_r1/gt_cloud_export_v1.py, whose defects were: it replayed the actions of
ANOTHER package (E1) paired only by decision index, on the shipped navmesh (no re-bake), and took depth near/far from the
record's hard-coded depth_range_m [0.5, 5.0].  v2:
  * replays THIS run's records (action_trace incl. the 12 initial_scan turns and every decision_spin turn) with the
    agent / action space / sensor geometry of the route's runner (make_simulator: 640x360, hfov 42, sensor 1.31 m,
    agent 1.41 / 0.17 m, move 0.25 m, turns 30 deg, no sliding, habitat-sim default depth planes read back) and the
    navmesh RE-BAKED (r0.17 / h1.41 / climb 0.10 / cell 0.05), fingerprint checked against expected_fp_val36.json
    (--sim-mode single, default: one simulator on the annotated semantic scene (same glb, linked) replays the actions
    and its own depth + semantic observations are the GT frames; --sim-mode dual: a plain simulator on the runner's own
    val scene directory replays, a second semantic simulator renders at the replayed sensor poses, depth cross-checked
    every --xcheck-every steps (1 mm, >= 99.9 %); dual is UNVERIFIED: two habitat-sim instances in one process);
  * per-step assertions: action_trace[i].step == i; geodesic DTG (all official view points, re-baked navmesh) equals
    the recorded evaluation_only_dtg_m (spin + navigation steps); per-action displacement equals displacement_m and the
    collision flag matches; the agent position at every decision equals the worker-recorded decision position; every
    observed-frame manifest pose (all frames the policy saw) matches a replayed state; initial / final DTG and path
    length equal the record;
  * accumulates stride-4 unprojected points of every observation up to and including the decision step, keeps depth
    z in (range_min, range_max) = (0.03, 12) m by default (DECISION FLAG for the lead: the v1 window was (0.52, 4.98)),
    exact 3 cm voxel de-duplication (np.unique on the integer grid; v1 used an xor hash) once > 600k points;
  * writes a file ONLY for the slot states (v2 select_rows over this run's paired rows, complete episodes only):
    gt_clouds_v2/<identity>_<decision:04d>.npz (xyz_rel_fp16 relative to the episode start, origin, instance int32,
    targets, step, decision_index, range_m, stride) + index.jsonl (per episode: checks) + categories_<scene>.json.
Usage: python gt_cloud_v2_1.py RUN_DIR [--label-dir semantic_evaluation_v3_1 --range-min 0.03 --range-max 12 --stride 4]
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:  # habitat-sim exists only in the habitat39 env; CPU tests import this module without it
    import habitat_sim
except ImportError:  # pragma: no cover
    habitat_sim = None

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
for _name in ("und_support", "label_v3_1"):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, str(P / f"{_name}.py"))
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = _mod
        _spec.loader.exec_module(_mod)
und_support = sys.modules["und_support"]
label_v3 = sys.modules["label_v3_1"]  # v2.1: the labeler v3.1 module (name kept for a minimal diff)

SCHEMA = "nav3r-und-gt-cloud/v2.1"
SEMANTIC_NONZERO_MIN = 0.05
MIN_DISTINCT_IDS = 2
ACTION_TO_SIM = {"MOVE_FORWARD": "move_forward", "TURN_LEFT": "turn_left", "TURN_RIGHT": "turn_right"}
MAX_POINTS = 600_000
VOXEL_M = 0.03


# ---------------------------------------------------------------- runner-identical helpers (copied, not imported)
def quaternion_matrix(rotation):
    """= runner quaternion_matrix (scripts/run_mtu3d_objectnav_ab.py)."""
    real = float(rotation.real)
    x, y, z = [float(value) for value in rotation.imag]
    norm = math.sqrt(real * real + x * x + y * y + z * z)
    real, x, y, z = real / norm, x / norm, y / norm, z / norm
    return np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - z * real), 2 * (x * z + y * real)],
                       [2 * (x * y + z * real), 1 - 2 * (x * x + z * z), 2 * (y * z - x * real)],
                       [2 * (x * z - y * real), 2 * (y * z + x * real), 1 - 2 * (x * x + y * y)]], dtype=np.float32)


def sensor_pose(agent_state, uuid="rgb"):
    """= runner sensor_pose (rgb sensor state; the depth sensor has the identical position / orientation spec)."""
    sensor = agent_state.sensor_states[uuid]
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = quaternion_matrix(sensor.rotation)
    pose[:3, 3] = np.asarray(sensor.position, dtype=np.float32)
    return pose


def episode_goal_positions(content, episode):
    """= runner episode_goal_positions (all official view points); body verbatim."""
    raw_goals = episode.get("goals")
    if not raw_goals:
        by_category = content.get("goals_by_category", {})
        key = episode.get("goals_key")
        if key in by_category:
            raw_goals = by_category[key]
        else:
            category = str(episode["object_category"])
            matches = [
                value
                for goal_key, value in by_category.items()
                if goal_key == category or goal_key.endswith("_" + category)
            ]
            if len(matches) != 1:
                raise RuntimeError(f"cannot resolve official goals for {category}")
            raw_goals = matches[0]
    positions: list[list[float]] = []
    for goal in raw_goals or []:
        viewpoints = goal.get("view_points", [])
        for viewpoint in viewpoints:
            state = viewpoint.get("agent_state", viewpoint)
            if "position" in state:
                positions.append([float(value) for value in state["position"]])
        if not viewpoints and "position" in goal:
            positions.append([float(value) for value in goal["position"]])
    if not positions:
        raise RuntimeError("official episode has no evaluation viewpoints")
    return positions


def geodesic_distance(pathfinder, start, goals):
    """= runner geodesic_distance; body verbatim (module-level habitat_sim import)."""
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_ends = np.asarray(goals, dtype=np.float32)
    return float(path.geodesic_distance) if pathfinder.find_path(path) else float("inf")


def navmesh_fingerprint(pf):
    """= runner _navfix_fingerprint."""
    v = np.round(np.array(pf.build_navmesh_vertices(), np.float64), 4)
    v = v[np.lexsort((v[:, 2], v[:, 1], v[:, 0]))]
    return hashlib.sha256(v.tobytes()).hexdigest()[:16], int(len(v))


def make_nav_sim(scene, navmesh, rec, settings, *, semantic_config=None):
    """= runner make_simulator (navfix re-bake + depth default planes), returns (sim, fingerprint, read-back planes).
    semantic_config=None: the runner's exact sensor set (rgb + depth), plain scene (dual mode / audit);
    semantic_config=<annotated dataset config>: depth + semantic sensors, same agent / actions / navmesh re-bake (single
    mode: one simulator both replays the actions and renders the GT observations; the navmesh fingerprint must still
    equal the route's)."""
    import habitat_sim
    from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
    label_v3.check_record_sensor(rec)
    height, width = [int(v) for v in rec["sensor_resolution"]]
    sc = habitat_sim.SimulatorConfiguration()
    sc.scene_id = str(scene)
    sc.gpu_device_id = 0
    sc.enable_physics = False
    sc.allow_sliding = bool(rec["allow_sliding"])
    if semantic_config is not None:
        sc.scene_dataset_config_file = str(semantic_config)
        # v2.1: rgb is mandatory next to semantic (requires_textures), spec identical to the runner's rgb sensor
        sensors = (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH), ("semantic", habitat_sim.SensorType.SEMANTIC))
    else:
        sensors = (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH))
    specs = []
    for uuid, typ in sensors:
        s = habitat_sim.CameraSensorSpec()
        s.uuid = uuid
        s.sensor_type = typ
        s.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        s.resolution = [height, width]
        s.position = [0.0, float(rec["sensor_height_m"]), 0.0]
        s.hfov = float(rec["sensor_hfov_degrees"])
        if uuid == "depth":
            s.normalize_depth = False
        specs.append(s)
    agent = AgentConfiguration()
    agent.height = float(rec["agent_height_m"])
    agent.radius = float(rec["agent_radius_m"])
    agent.sensor_specifications = specs
    agent.action_space = {
        "move_forward": ActionSpec("move_forward", ActuationSpec(amount=float(rec["move_forward_step_m"]))),
        "turn_left": ActionSpec("turn_left", ActuationSpec(amount=float(rec["navigation_turn_degrees"]))),
        "turn_right": ActionSpec("turn_right", ActuationSpec(amount=float(rec["navigation_turn_degrees"]))),
        "scan_turn_left": ActionSpec("turn_left", ActuationSpec(amount=float(rec["initial_scan_turn_degrees"]))),
    }
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [agent]))
    if semantic_config is not None and not bool(sim.config.sim_cfg.requires_textures):
        sim.close()
        raise RuntimeError("semantic replay simulator built without textures (requires_textures=False)")
    if not sim.pathfinder.is_loaded and not sim.pathfinder.load_nav_mesh(str(navmesh)):
        sim.close()
        raise RuntimeError(f"could not load navmesh {navmesh}")
    ns = habitat_sim.NavMeshSettings()
    ns.set_defaults()
    for k, v in settings.items():
        setattr(ns, k, v)
    if not sim.recompute_navmesh(sim.pathfinder, ns):
        sim.close()
        raise RuntimeError("recompute_navmesh failed")
    got = sim.pathfinder.nav_mesh_settings
    for k, v in settings.items():
        assert abs(float(getattr(got, k)) - float(v)) < 1e-6, (k, getattr(got, k), v)
    planes = {}
    for uuid, _ in sensors:
        near, far = label_v3.sensor_planes(sim, uuid)
        planes[uuid] = (near, far)
        if not (near <= 0.0101 and far >= 999.0):
            sim.close()
            raise RuntimeError(f"nav sim {uuid} planes not default: {near}/{far}")
    return sim, navmesh_fingerprint(sim.pathfinder), planes


class Unprojector:
    """Pinhole unprojection at pixel centres (habitat camera: square pixels, -z forward), stride STRIDE."""

    def __init__(self, height, width, hfov_deg, stride):
        self.H, self.W = height, width
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        v, u = np.mgrid[0:height:stride, 0:width:stride]
        self.v, self.u = v.reshape(-1), u.reshape(-1)
        self.x = (self.u + 0.5 - width / 2.0) / fx
        self.y = -(self.v + 0.5 - height / 2.0) / fx

    def __call__(self, depth, sem, pose, zmin, zmax):
        z = np.asarray(depth, dtype=np.float32).reshape(self.H, self.W)[self.v, self.u]
        ok = np.isfinite(z) & (z > zmin) & (z < zmax)
        pc = np.stack([self.x[ok] * z[ok], self.y[ok] * z[ok], -z[ok]], 1).astype(np.float32)
        pose = np.asarray(pose, dtype=np.float32)
        return pc @ pose[:3, :3].T + pose[:3, 3], np.asarray(sem).reshape(self.H, self.W)[self.v, self.u][ok].astype(np.int32)


def voxel_dedupe(points, labels, voxel=VOXEL_M):
    """Exact grid de-duplication (first occurrence per 3 cm voxel kept)."""
    if not len(points):
        return points, labels
    g = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(g, axis=0, return_index=True)
    idx = np.sort(idx)
    return points[idx], labels[idx]


def sim_action(entry):
    phase, action = entry["phase"], entry["action"]
    if phase == "initial_scan":
        assert action == "TURN_LEFT", entry
        return "scan_turn_left"
    if phase == "decision_spin":
        assert action == "TURN_LEFT", entry
        return "turn_left"
    assert phase == "navigation", entry
    if action == "STOP":
        return None
    return ACTION_TO_SIM[action]


def replay_plan(rec, slot_decisions):
    """Pure (CPU) plan: decision index by step, slot decision steps, per-step sim actions; asserts the record layout."""
    at = rec["action_trace"]
    assert all(int(a["step"]) == i for i, a in enumerate(at)), "action_trace steps are not contiguous"
    assert sum(a["phase"] == "initial_scan" for a in at) == int(rec["initial_scan_steps"]) == 12
    dsteps = [int(d["step"]) for d in rec["decision_trace"]]
    assert dsteps == sorted(dsteps) and len(set(dsteps)) == len(dsteps)
    by_step = {s: k for k, s in enumerate(dsteps)}
    for k in slot_decisions:
        assert 0 <= k < len(dsteps), (k, len(dsteps))
    actions = [sim_action(a) for a in at]
    assert all(x is not None for x in actions[:-1]), "STOP before the end of the trace"
    if rec["stop_called"]:
        assert at[-1]["action"] == "STOP"
    return dict(decision_by_step=by_step, slot_steps={dsteps[k]: k for k in slot_decisions}, actions=actions,
                n_steps=len(at), last_decision_step=max(dsteps) if dsteps else -1)


def _dtg_err(a, b):
    """|a - b| with inf == inf; a record value of null is a sanitised non-finite DTG (strict-JSON records)."""
    a = float("inf") if a is None else float(a)
    b = float("inf") if b is None else float(b)
    if math.isinf(a) and math.isinf(b):
        return 0.0
    return abs(a - b)


def export_run(run, *, range_min=0.03, range_max=12.0, stride=4, dtg_tol=1e-3, pos_tol=1e-4, disp_tol=1e-3,
               xcheck_every=25, out_name="gt_clouds_v2_1", max_episodes=None, sim_mode="single", label_dir="semantic_evaluation_v3_1"):
    """sim_mode 'single' (default): ONE simulator on the annotated semantic scene (depth + semantic sensors, the
    runner's agent / actions / navmesh re-bake; navmesh fingerprint must equal the route's) replays the actions and its
    own observations are the GT frames.  'dual': the runner-identical plain simulator replays the actions and a second
    (semantic) simulator renders at the replayed sensor poses, depth cross-checked every xcheck_every steps
    (UNVERIFIED: two habitat-sim instances in one process)."""
    import habitat_sim
    from habitat_sim.utils.common import quat_from_coeffs
    assert sim_mode in ("single", "dual"), sim_mode
    c = label_v3.cfg()
    v2, lhs, _ = label_v3.v2_modules()
    label_root = run / label_dir
    assert (label_root / "evaluation_complete.json").is_file(), ("label v3.1 must run before the GT clouds", label_root)
    config = label_v3.semantic_config()
    scene_root = Path(c["und"]["semantic_scene_root"])
    nav_root = Path(c["und"]["nav_scene_root"])
    settings = c["navfix_navmesh_settings"]
    expected = c["navfix_expected_fp"]
    selection = {e["identity_sha256"]: e for e in json.loads(Path(c["selection_file"]).read_text())["episodes"]}
    rows_path, rows = label_v3.load_rows(run)
    records = label_v3.complete_records(run)
    sel, kept, excluded = label_v3.slot_rows(rows, records, lhs.select_rows)
    slot_by_id = {}
    for r in sel:
        slot_by_id.setdefault(r["pair"]["episode_identity_sha256"], []).append(int(r["pair"]["decision_index"]))
    support_by_id = {}
    for r in kept:
        support_by_id.setdefault(r["pair"]["episode_identity_sha256"], {})[int(r["pair"]["decision_index"])] = r["support"]
    out = run / out_name
    out.mkdir(exist_ok=False)
    index = (out / "index.jsonl").open("x")
    ids = sorted(records, key=lambda i: (records[i]["scene_id"], i))
    if max_episodes:
        ids = ids[:max_episodes]
    t0 = time.time()
    nav = sem = None
    cur_scene = None
    content_cache = {}
    for ident in ids:
        rec = records[ident]
        e = selection[ident]
        scene = rec["scene_id"]
        assert e["scene_id"] == scene and e["object_category"] == rec["object_category"]
        assert [float(x) for x in rec["depth_range_m"]] == [0.01, 1000.0], rec["depth_range_m"]
        if scene != cur_scene:
            for s_ in {id(x): x for x in (nav, sem) if x is not None}.values():
                s_.close()
            nav = sem = None
            assets = list(scene_root.glob(f"*-{scene}/{scene}.basis.glb"))
            assert len(assets) == 1, (scene, assets)
            # the route runner's own val scene files (glb + shipped navmesh only, no semantic assets)
            nav_assets = list(nav_root.glob(f"*-{scene}/{scene}.basis.glb"))
            assert len(nav_assets) == 1, (scene, nav_assets)
            assert nav_assets[0].resolve() == assets[0].resolve(), ("semantic scene root does not link the runner's glb", scene)
            if sim_mode == "single":
                nav, fp, planes = make_nav_sim(assets[0], assets[0].with_name(f"{scene}.basis.navmesh"), rec, settings, semantic_config=config)
                sem = nav
            else:
                nav, fp, _nav_planes = make_nav_sim(nav_assets[0], nav_assets[0].with_name(f"{scene}.basis.navmesh"), rec, settings)
                sem, planes = label_v3.make_v3(assets[0], config, rec)
            assert fp[0] == expected[scene]["sha"] and fp[1] == expected[scene]["n_vert"], ("navmesh fingerprint", scene, fp, expected[scene])
            cats = {int(o.semantic_id): o.category.name() for o in sem.semantic_scene.objects if o is not None}
            if len(cats) == 0:
                raise RuntimeError(f"semantic scene of {scene} has no objects")
            objnames = {int(o.semantic_id): o.id for o in sem.semantic_scene.objects if o is not None}
            cpath = out / f"categories_{scene}.json"
            if not cpath.exists():
                cpath.write_text(json.dumps(cats))
            cur_scene = scene
            H, W = [int(v) for v in rec["sensor_resolution"]]
            unproj = Unprojector(H, W, float(rec["sensor_hfov_degrees"]), stride)
        if e["content_path"] not in content_cache:
            content_cache[e["content_path"]] = json.loads(gzip.open(e["content_path"], "rt").read())
        content = content_cache[e["content_path"]]
        ep = content["episodes"][int(e["episode_index"])]
        assert str(ep["episode_id"]) == str(e["episode_id"])
        goals = episode_goal_positions(content, ep)
        targets, _names = v2.target_ids(scene, rec["object_category"])
        assert all(t_ in objnames and objnames[t_] == _names[t_] for t_ in targets), ("official object-ID mismatch", scene)
        tarr = np.asarray(sorted(targets), dtype=np.int64)
        sem_px = sem_nonzero = tgt_px_any = tgt_px_in_range = 0
        slots = sorted(slot_by_id.get(ident, []))
        plan = replay_plan(rec, slots)
        last_slot_step = max(plan["slot_steps"]) if plan["slot_steps"] else -1
        supports = support_by_id.get(ident, {})
        assert sorted(supports) == list(range(len(rec["decision_trace"]))), "paired rows do not cover every decision"
        manifest = und_support.read_manifest(run / "observed_frames_manifest" / f"{ident}.jsonl")
        state = habitat_sim.AgentState()
        state.position = np.asarray(ep["start_position"], dtype=np.float32)
        state.rotation = quat_from_coeffs(np.asarray(ep["start_rotation"], dtype=np.float32))
        nav.get_agent(0).set_state(state, reset_sensors=True)
        origin = np.asarray(nav.get_agent(0).get_state().position, dtype=np.float32)
        checks = dict(initial_dtg_abs_err=_dtg_err(geodesic_distance(nav.pathfinder, origin, goals), rec["initial_dtg_m"]),
                      dtg_max_abs_err=0.0, dtg_checked=0, disp_max_abs_err=0.0, decision_pos_max_err=0.0, decisions_checked=0,
                      xcheck_min_depth_fraction=None, xcheck_frames=0, sim_mode=sim_mode)
        assert checks["initial_dtg_abs_err"] <= dtg_tol, checks
        obs = nav.get_sensor_observations() if sim_mode == "single" else None
        pts = np.zeros((0, 3), np.float32)
        lab = np.zeros((0,), np.int32)
        states = []
        written = []
        path_length = 0.0
        pose_uuid = "rgb"  # v2.1: the runner's sensor_pose() uuid in both modes
        for s in range(plan["n_steps"]):
            entry = rec["action_trace"][s]
            ast = nav.get_agent(0).get_state()
            pos = np.asarray(ast.position, dtype=np.float32)
            pose = sensor_pose(ast, pose_uuid)
            states.append((pose, pos))
            if entry.get("evaluation_only_dtg_m") is not None:
                err = _dtg_err(geodesic_distance(nav.pathfinder, pos, goals), entry["evaluation_only_dtg_m"])
                checks["dtg_max_abs_err"] = max(checks["dtg_max_abs_err"], err)
                checks["dtg_checked"] += 1
                assert err <= dtg_tol, ("DTG mismatch", ident[:12], s, err)
            if s in plan["decision_by_step"]:
                k = plan["decision_by_step"][s]
                dp = np.asarray(supports[k]["decision_agent_position"], dtype=np.float32)
                perr = float(np.max(np.abs(dp - pos)))
                checks["decision_pos_max_err"] = max(checks["decision_pos_max_err"], perr)
                checks["decisions_checked"] += 1
                assert perr <= pos_tol, ("decision position mismatch", ident[:12], k, dp.tolist(), pos.tolist())
            if s <= last_slot_step:  # GT observation of this state (= the frame the agent saw before action s)
                if sim_mode == "dual":
                    obs = label_v3_render(sem, pose, pos)
                    if xcheck_every and s % xcheck_every == 0:
                        nd = np.asarray(nav.get_sensor_observations()["depth"], dtype=np.float32)
                        frac = float((np.abs(nd - obs["depth"]) <= .001).mean())
                        prev_x = checks["xcheck_min_depth_fraction"]
                        checks["xcheck_min_depth_fraction"] = frac if prev_x is None else min(prev_x, frac)
                        checks["xcheck_frames"] += 1
                        assert frac >= label_v3.DEPTH_MATCH_FRACTION, ("nav/semantic depth cross-check", ident[:12], s, frac)
                sem_img = np.asarray(obs["semantic"])
                dep_img = np.asarray(obs["depth"], dtype=np.float32)
                sem_px += int(sem_img.size)
                sem_nonzero += int(np.count_nonzero(sem_img))
                tmask = np.isin(sem_img, tarr)
                tgt_px_any += int(tmask.sum())
                tgt_px_in_range += int((tmask & np.isfinite(dep_img) & (dep_img > range_min) & (dep_img < range_max)).sum())
                p_, l_ = unproj(obs["depth"], obs["semantic"], pose, range_min, range_max)
                pts = np.concatenate([pts, p_])
                lab = np.concatenate([lab, l_])
                if len(pts) > MAX_POINTS:
                    pts, lab = voxel_dedupe(pts, lab)
            if s in plan["slot_steps"]:
                k = plan["slot_steps"][s]
                pd, ld = voxel_dedupe(pts, lab)
                sem_frac = float(sem_nonzero) / float(max(sem_px, 1))
                if sem_frac < SEMANTIC_NONZERO_MIN:
                    raise RuntimeError(f"semantic render nearly empty ({sem_frac:.4f} non-zero) for {ident[:12]} at step {s}")
                distinct = int(len(np.unique(ld)))
                if distinct < MIN_DISTINCT_IDS:
                    raise RuntimeError(f"GT cloud {ident[:12]}_{k:04d} has {distinct} distinct instance id(s)")
                n_target = int(np.isin(ld, tarr).sum())
                lres = label_root / f"{ident}_{k:04d}.json"
                if not lres.is_file():
                    raise RuntimeError(f"label v3.1 result missing for slot state {lres.name}")
                lobs = bool(json.loads(lres.read_text())["observed_target"])
                exemption = None
                if lobs and n_target == 0:
                    if tgt_px_any == 0:
                        raise RuntimeError(f"labeler saw the target but the GT frames show no target pixel ({ident[:12]}_{k:04d})")
                    if tgt_px_in_range > 0:
                        raise RuntimeError(f"observed target has in-range pixels but no GT cloud point ({ident[:12]}_{k:04d})")
                    exemption = "target pixels only outside the depth window"
                dest = out / f"{ident}_{k:04d}.npz"
                np.savez_compressed(dest, schema=np.array(SCHEMA), xyz_rel_fp16=(pd - origin).astype(np.float16), origin=origin,
                                    instance=ld.astype(np.int32), targets=np.asarray(sorted(targets), np.int32), step=np.array(s),
                                    decision_index=np.array(k), range_m=np.array([range_min, range_max], np.float32),
                                    stride=np.array(stride), frames_ingested=np.array(s + 1))
                written.append(dict(decision_index=k, step=s, points=int(len(pd)), sha256=und_support.sha(dest), distinct_ids=distinct,
                                    target_points=n_target, label_observed_target=lobs, target_pixels_so_far=tgt_px_any,
                                    target_pixels_in_range_so_far=tgt_px_in_range, semantic_nonzero_fraction_so_far=sem_frac,
                                    observed_without_target_points_exemption=exemption))
            act = plan["actions"][s]
            if act is None:
                break
            prev = pos.copy()
            o = nav.step(act)
            if sim_mode == "single":
                obs = o
            cur = np.asarray(nav.get_agent(0).get_state().position, dtype=np.float32)
            disp = float(np.linalg.norm(cur - prev))
            path_length += disp
            derr = abs(disp - float(entry["displacement_m"]))
            checks["disp_max_abs_err"] = max(checks["disp_max_abs_err"], derr)
            assert derr <= disp_tol, ("displacement mismatch", ident[:12], s, disp, entry["displacement_m"])
            if "simulator_collision_observation" in entry:
                assert bool(o.get("collided", False)) == bool(entry["simulator_collision_observation"]), ("collision flag", ident[:12], s)
        fin = np.asarray(nav.get_agent(0).get_state().position, dtype=np.float32)
        checks["final_dtg_abs_err"] = _dtg_err(geodesic_distance(nav.pathfinder, fin, goals), rec["final_dtg_m"])
        checks["path_length_abs_err"] = abs(path_length - float(rec["path_length_m"]))
        assert checks["final_dtg_abs_err"] <= dtg_tol and checks["path_length_abs_err"] <= 1e-2, checks
        # every frame the policy saw must be one of the replayed states (pose + position)
        sp = np.stack([s_[0].reshape(-1) for s_ in states]).astype(np.float64)
        sq = np.stack([s_[1] for s_ in states]).astype(np.float64)
        worst = 0.0
        for m in manifest:
            mp = np.asarray(m["sensor_pose_c2w"], dtype=np.float64)
            mq = np.asarray(m["agent_position"], dtype=np.float64)
            err = np.maximum(np.max(np.abs(sp - mp), axis=1), np.max(np.abs(sq - mq), axis=1))
            j = int(np.argmin(err))
            worst = max(worst, float(err[j]))
            assert err[j] <= pos_tol, ("observed frame not on the replayed trajectory", ident[:12], m["seq"], float(err[j]))
        checks["manifest_frames_matched"] = len(manifest)
        checks["semantic_nonzero_fraction"] = float(sem_nonzero) / float(max(sem_px, 1))
        checks["semantic_scene_objects"] = len(cats)
        if sem_px:
            assert checks["semantic_nonzero_fraction"] >= SEMANTIC_NONZERO_MIN, checks
        checks["manifest_max_err"] = worst
        assert sorted(w["decision_index"] for w in written) == slots, (written, slots)
        row = dict(schema=SCHEMA, identity=ident, scene=scene, category=rec["object_category"], targets=sorted(targets),
                   slot_decisions=slots, written=written, steps_replayed=len(states), navmesh_fingerprint=list(fp),
                   checks=checks, range_m=[range_min, range_max], stride=stride,
                   depth_planes={k_: list(v_) for k_, v_ in planes.items()}, t=round(time.time() - t0, 1))
        index.write(json.dumps(row, allow_nan=False) + "\n")
        index.flush()
        print(json.dumps(dict(ident=ident[:10], scene=scene, slots=len(slots), steps=len(states), t=row["t"])), flush=True)
    for s_ in {id(x): x for x in (nav, sem) if x is not None}.values():
        s_.close()
    index.close()
    (out / "done.json").write_text(json.dumps(dict(schema=SCHEMA + "-done", episodes=len(ids), excluded_incomplete_identities=excluded,
                                                   source_rows_sha256=und_support.sha(rows_path), seconds=time.time() - t0, sim_mode=sim_mode,
                                                   exporter_sha256=und_support.sha(Path(__file__)), max_episodes=max_episodes,
                                                   range_m=[range_min, range_max], stride=stride, label_dir=label_dir,
                                                   semantic_checks=dict(nonzero_min=SEMANTIC_NONZERO_MIN, min_distinct_ids=MIN_DISTINCT_IDS))))
    return len(ids)


def label_v3_render(sim, pose, pos):
    """v2 render_pose (agent at position, rgb/depth/semantic sensors at the sensor pose) for the semantic sim."""
    import habitat_sim as h
    import quaternion
    state = h.AgentState()
    state.position = np.asarray(pos, dtype=np.float32)
    state.rotation = quaternion.from_rotation_matrix(np.asarray(pose[:3, :3], dtype=np.float64))
    for key in ("rgb", "depth", "semantic"):
        sensor = h.SixDOFPose()
        sensor.position = np.asarray(pose[:3, 3], dtype=np.float32)
        sensor.rotation = state.rotation
        state.sensor_states[key] = sensor
    sim.get_agent(0).set_state(state, reset_sensors=False, infer_sensor_states=False)
    return sim.get_sensor_observations()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--range-min", type=float, default=0.03)
    ap.add_argument("--range-max", type=float, default=12.0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--dtg-tol", type=float, default=1e-3)
    ap.add_argument("--pos-tol", type=float, default=1e-4)
    ap.add_argument("--xcheck-every", type=int, default=25)
    ap.add_argument("--out-name", default="gt_clouds_v2_1")
    ap.add_argument("--label-dir", default="semantic_evaluation_v3_1")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--sim-mode", choices=("single", "dual"), default="single")
    a = ap.parse_args()
    export_run(a.run.resolve(), range_min=a.range_min, range_max=a.range_max, stride=a.stride, dtg_tol=a.dtg_tol,
               pos_tol=a.pos_tol, xcheck_every=a.xcheck_every, out_name=a.out_name, max_episodes=a.max_episodes,
               sim_mode=a.sim_mode, label_dir=a.label_dir)
