"""Post-hoc, fixed-action replay; never runs or replaces navigation decisions.

Run capture in the original Habitat environment, reconstruct in the original
MTU3D/ZPlusM environment, and render in either environment with imageio/OpenCV.
All observations and point snapshots remain on the remote host.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def capture(a):
    import cv2
    import habitat_sim
    from habitat_sim.utils.common import quat_from_coeffs

    start = time.perf_counter()
    runner = load_module(a.code / "scripts/run_mtu3d_objectnav_ab.py", "original_runner")
    # Fixed, outcome-independent choice: first complete row in sorted producer files.
    chosen = None
    ordinal = -1
    for file in sorted((a.source / "correct").rglob("records_nav3r_zplusm_mtu3d_*.jsonl")):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if row.get("status") == "complete":
                ordinal += 1
                if ordinal != a.record_offset:
                    continue
                chosen = (file, row)
                break
        if chosen:
            break
    if not chosen:
        raise RuntimeError("no complete correct-arm record")
    file, row = chosen
    a.output.mkdir(parents=True, exist_ok=False)
    frames = a.output / "observations"
    frames.mkdir()
    write(a.output / "source_record.json", row)
    selection = json.loads((a.source / "selection.json").read_text())
    selected = next(x for x in selection["episodes"] if x["identity_sha256"] == row["identity_sha256"])
    content = runner.load_gzip_json(Path(selected["content_path"]))
    ep = content["episodes"][int(selected["episode_index"])]
    assert str(ep["episode_id"]) == str(row["episode_id"])
    scene, navmesh = runner.resolve_scene_assets(a.root / "runtime/habitat/data/scene_datasets/hm3d", row["scene_id"])
    h, w = row["sensor_resolution"]
    dh, dw = row["depth_sensor_resolution"]
    sim = runner.make_simulator(scene=scene, navmesh=navmesh, gpu_index=0,
        width=w, height=h, depth_width=dw, depth_height=dh,
        hfov_deg=row["sensor_hfov_degrees"], scan_turn_degrees=row["initial_scan_turn_degrees"],
        navigation_turn_degrees=row["navigation_turn_degrees"],
        move_forward_step_m=row["move_forward_step_m"], allow_sliding=row["allow_sliding"])
    state = habitat_sim.AgentState()
    state.position = np.asarray(ep["start_position"], dtype=np.float32)
    state.rotation = quat_from_coeffs(np.asarray(ep["start_rotation"], dtype=np.float32))
    sim.get_agent(0).set_state(state, reset_sensors=True)
    obs = sim.get_sensor_observations()
    original_video = cv2.VideoCapture(row["video"])
    trace = []
    positions = []
    goals = runner.episode_goal_positions(content, ep)
    current_target = None
    decisions = {d["step"]: d for d in row["decision_trace"]}
    for i, action in enumerate(row["action_trace"]):
        state = sim.get_agent(0).get_state()
        pos = np.asarray(state.position, dtype=np.float32).copy()
        positions.append(pos)
        rgb = np.asarray(obs["rgb"], dtype=np.uint8)[..., :3]
        pose = runner.sensor_pose(state)
        np.savez_compressed(frames / f"{i:04d}.npz", rgb=rgb,
            depth=np.asarray(obs["depth"], dtype=np.float32).squeeze(), pose=pose, position=pos)
        ok, old = original_video.read()
        mae = None
        if ok:
            old = cv2.cvtColor(old, cv2.COLOR_BGR2RGB)
            # Exclude the text strip and compare the untouched image region.
            mae = float(np.abs(old[120:].astype(float) - rgb[120:].astype(float)).mean())
        if action["phase"] == "navigation" and i == row["initial_scan_steps"]:
            sim.get_agent(0).agent_config.action_space.pop("scan_turn_left")
        dtg_before = runner.geodesic_distance(sim.pathfinder, pos, goals)
        follower_count = None
        follower_error = None
        if i in decisions:
            current_target = np.asarray(decisions[i]["target_world"], dtype=np.float32)
        if a.replay_follower and action["phase"] == "navigation":
            snapped = sim.pathfinder.snap_point(point=current_target,
                island_index=sim.pathfinder.get_island(pos))
            if np.isfinite(snapped).all():
                follower = habitat_sim.GreedyGeodesicFollower(sim.pathfinder, sim.get_agent(0),
                    forward_key="move_forward", left_key="turn_left", right_key="turn_right")
                try:
                    follower_count = len([x for x in follower.find_path(snapped) if x is not None])
                except Exception as error:
                    follower_error = f"{type(error).__name__}: {error}"
        collision = False
        if action["action"] != "STOP":
            sim_action = "scan_turn_left" if action["phase"] == "initial_scan" else runner.ACTION_TO_SIM[action["action"]]
            obs = sim.step(sim_action)
            collision = bool(action["action"] == "MOVE_FORWARD" and obs.get("collided", False))
        after = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
        displacement = float(np.linalg.norm(after - pos))
        trace.append({"step": i, "action": action["action"], "rgb_unannotated_mae": mae,
            "position": pos.astype(float).tolist(), "sensor_pose": pose.astype(float).tolist(),
            "dtg_abs_error_m": abs(dtg_before-action["evaluation_only_dtg_m"]) if "evaluation_only_dtg_m" in action else None,
            "follower_count": follower_count, "follower_error": follower_error,
            "source_follower_count": action.get("planner_follower_actions_planned"),
            "displacement_m": displacement,
            "displacement_abs_error_m": abs(displacement - float(action.get("displacement_m", 0))),
            "collision_matches": collision == bool(action.get("collision", False))})
    final_pos = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
    goals = runner.episode_goal_positions(content, ep)
    dtg = runner.geodesic_distance(sim.pathfinder, final_pos, goals)
    sim.close()
    original_video.release()
    errors = [t["displacement_abs_error_m"] for t in trace]
    rgb_errors = [t["rgb_unannotated_mae"] for t in trace if t["rgb_unannotated_mae"] is not None]
    report = {"schema": "nav3r-posthoc-fixed-action-replay/v1", "source_record_file": str(file),
        "source_record_file_sha256": sha(file), "identity_sha256": row["identity_sha256"],
        "selection_rule": "complete row at predeclared ordinal in lexicographically sorted producer files; no outcome filter",
        "record_offset": a.record_offset,
        "source_runner_sha256": sha(a.code / "scripts/run_mtu3d_objectnav_ab.py"),
        "source_worker_sha256": sha(a.code / "scripts/mtu3d_objectnav_worker.py"),
        "scene": str(scene), "navmesh": str(navmesh), "navmesh_sha256": sha(navmesh),
        "frames": len(trace), "displacement_max_abs_error_m": max(errors),
        "collision_mismatches": sum(not t["collision_matches"] for t in trace),
        "replayed_final_dtg_m": dtg, "source_final_dtg_m": row["final_dtg_m"],
        "rgb_unannotated_mae_median": float(np.median(rgb_errors)),
        "rgb_unannotated_mae_max": max(rgb_errors), "rgb_frame_count": len(rgb_errors),
        "posthoc_replay_not_original_runtime_capture": True,
        "replay_original_follower_calls": a.replay_follower,
        "capture_seconds": time.perf_counter() - start, "per_step": trace}
    report["trajectory_audit_passed"] = (max(errors) < 1e-4 and report["collision_mismatches"] == 0
        and abs(dtg-row["final_dtg_m"]) < 1e-3 and len(rgb_errors) == len(trace)
        and max(rgb_errors) < 5.0)
    write(a.output / "capture_audit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_step"}), flush=True)
    if not report["trajectory_audit_passed"]:
        raise RuntimeError("trajectory replay failed its predetermined consistency checks; retained diagnostics")


def reconstruct(a):
    import torch
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package
    from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider
    from nav3r.navigation.objectnav_online import zplusm_navigation_update_schedule

    start = time.perf_counter()
    row = json.loads((a.output / "source_record.json").read_text())
    capture_report = json.loads((a.output / "capture_audit.json").read_text())
    kinematic_pass = (capture_report["displacement_max_abs_error_m"] < 1e-4
        and capture_report["collision_mismatches"] == 0
        and abs(capture_report["replayed_final_dtg_m"]-capture_report["source_final_dtg_m"]) < 1e-3)
    assert kinematic_pass, "cannot replay a different physical trajectory"
    if not capture_report["trajectory_audit_passed"] and not a.preview_only:
        raise RuntimeError("original image mismatch; preview-only must be explicitly declared")
    worker_path = a.code / "scripts/mtu3d_objectnav_worker.py"
    worker = load_module(worker_path, "original_worker")
    runtime = a.root / "runtime"
    paths = {"weights_path": runtime / "zplusm/checkpoints/model.safetensors",
        "mvsplat_checkpoint": runtime / "mvsplat/checkpoints/re10k.ckpt",
        "mvsplat_encoder_config": runtime / "mvsplat/configs/costvolume_re10k.yaml"}
    for key, record_key in [("weights_path", "zplusm_checkpoint_sha256"),
                            ("mvsplat_checkpoint", "mvsplat_checkpoint_sha256"),
                            ("mvsplat_encoder_config", "mvsplat_config_sha256")]:
        assert sha(paths[key]) == row[record_key], record_key
    provider = ZPlusMGeometryProvider(**paths, device="cuda:0", image_width=518, image_height=392,
        max_pairs=6, min_opacity=.2, max_points=120000, outlier_quantile=.99,
        sensor_hfov_deg=row["sensor_hfov_degrees"])
    cumulative = worker.CumulativeZPlusM(provider=provider, maximum_points=131072, voxel_m=.03,
        minimum_scale_matches=128, maximum_median_depth_error_m=.10, maximum_p90_depth_error_m=.20)
    cumulative.reset()
    # Reuse the actual nested production function, changing closure bindings
    # into a private namespace only. No numerical or control-flow code changes.
    tree = ast.parse(worker_path.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_point_branch")
    function_ast_sha = hashlib.sha256(ast.dump(fn).encode()).hexdigest()
    fn = copy.deepcopy(fn)
    class BindGlobals(ast.NodeTransformer):
        def visit_Nonlocal(self, node):
            return ast.copy_location(ast.Global(names=node.names), node)
    fn = BindGlobals().visit(fn)
    env = vars(worker).copy()
    env.update(cumulative=cumulative, args=SimpleNamespace(candidate_local_control_mode="none",
        minimum_scale_matches=128, reconstruction_window_views=row["zplusm_reconstruction_window_views"],
        zplusm_rejection_state_policy=row["zplusm_rejection_state_policy"]),
        preprocess=PTV3PreprocessConfig(grid_size_m=.02, max_points=131072, min_points=128,
            min_confidence=1e-5, confidence_percentile=25., max_range_m=12.),
        prepare_sonata_from_sim3_aligned_navr1_package=prepare_sonata_from_sim3_aligned_navr1_package,
        point_cache=None, point_cache_dirty=False, seen_geometry_pose_keys=set(),
        last_accepted_point_runtime=None, last_accepted_reconstruction_rgb=None,
        last_accepted_reconstruction_depth=None, last_accepted_reconstruction_pose=None,
        pending_last_accepted_anchor_rebootstrap=False, reconstruction_error=None)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(worker_path), "exec"), env)
    frames = sorted((a.output / "observations").glob("*.npz"))
    snapshots = a.output / "clouds"
    snapshots.mkdir(exist_ok=False)
    history = []
    events = []
    last_snapshot = None
    for i, frame in enumerate(frames):
        with np.load(frame) as data:
            observation = {k: data[k].copy() for k in data.files}
        action = row["action_trace"][i]
        scan = action["phase"] == "initial_scan"
        first_nav = i == row["initial_scan_steps"]
        if scan or not first_nav:
            history.append(observation)
            if not scan:
                history = history[-8:]
        if scan:
            request = len(history) >= row["zplusm_reconstruction_window_views"]
            commit = True
            source_update = action.get("scan_update")
        else:
            prev = row["action_trace"][i-1]
            schedule = zplusm_navigation_update_schedule(enabled=True,
                mode=row["zplusm_navigation_update_schedule"], first_navigation_iteration=first_nav,
                history_views=len(history), reconstruction_window_views=row["zplusm_reconstruction_window_views"],
                preceding_action=prev["action"], preceding_displacement_m=prev.get("displacement_m", 0),
                minimum_translation_m=row["minimum_forward_displacement_m"])
            request, commit = schedule["request_update"], schedule["commit_point_map"]
            assert request == action["navigation_point_update_schedule"]["request_update"], i
            source_update = action.get("navigation_point_update")
        before = cumulative.step
        result = None
        tick = time.perf_counter()
        if request:
            with torch.inference_mode():
                result = env["update_point_branch"](np.stack([x["rgb"] for x in history]),
                    np.stack([x["depth"] for x in history]), np.stack([x["pose"] for x in history]),
                    commit_point_map=commit)
        if cumulative.step != before:
            last_snapshot = f"clouds/{i:04d}.npz"
            np.savez_compressed(a.output / last_snapshot, points=cumulative.points,
                colors=cumulative.colors, confidence=cumulative.confidence)
        source_runtime = (source_update or {}).get("zplusm_runtime", {})
        event = {"step": i, "request_update": request, "commit": commit,
            "snapshot": last_snapshot, "points": len(cumulative.points),
            "update_seconds": time.perf_counter()-tick, "runtime": result,
            "source_acceptance": source_runtime.get("zplusm_update_accepted"),
            "source_points": source_runtime.get("cumulative_points")}
        event["acceptance_matches"] = ((result or {}).get("zplusm_update_accepted") == event["source_acceptance"])
        events.append(event)
        if first_nav:
            history = [observation]
        print(json.dumps({k: v for k, v in event.items() if k != "runtime"}), flush=True)
    report = {"identity_sha256": row["identity_sha256"], "production_update_function_ast_sha256": function_ast_sha,
        "weights_sha256_verified": True, "navigation_model_executed": False,
        "geometry_source": "original CumulativeZPlusM accepted map, with original metric calibration and quality gates",
        "posthoc_replay_not_bitwise_original_cloud_claim": True,
        "preview_only": a.preview_only, "original_observations_verified": capture_report["trajectory_audit_passed"],
        "reconstruction_seconds": time.perf_counter()-start, "frames": len(events),
        "acceptance_matches": sum(e["acceptance_matches"] for e in events),
        "final_points": len(cumulative.points), "events": events}
    write(a.output / "reconstruction_audit.json", report)


def render(a):
    import cv2
    import imageio.v2 as imageio
    start = time.perf_counter()
    row = json.loads((a.output / "source_record.json").read_text())
    audit = json.loads((a.output / "reconstruction_audit.json").read_text())
    verification = json.loads((a.output / "three_video_consistency_audit.json").read_text())
    assert verification["available_evidence_consistency_passed"], "reconstruction must match recorded telemetry"
    clouds = sorted((a.output / "clouds").glob("*.npz"))
    if not clouds:
        raise RuntimeError("No accepted cloud: cannot present a fabricated reconstruction")
    pts = np.concatenate([np.load(p)["points"][::10] for p in clouds])
    lo, hi = pts.min(0), pts.max(0)
    center = (lo+hi)/2
    # Fixed oblique display camera. Bounds are display-only; all points are kept.
    yaw, pitch = np.deg2rad(40), np.deg2rad(25)
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    up = np.array([np.sin(yaw)*np.sin(pitch), np.cos(pitch), np.cos(yaw)*np.sin(pitch)])
    forward = np.cross(right, up)
    basis = np.stack([right, up, forward], axis=1)
    view = (pts-center) @ basis
    span = np.maximum(view[:, :2].max(0)-view[:, :2].min(0), .1)
    scale = min(1040/span[0], 640/span[1])
    viewmid = (view[:, :2].max(0)+view[:, :2].min(0))/2
    def project(p):
        q = (p-center) @ basis
        xy = (q[:, :2]-viewmid)*[scale, -scale]+[580, 440]
        return xy.astype(int), q[:, 2]
    def text(img, s, xy, size=.65, color=(215,225,236)):
        cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    video = a.output / "reconstruction_replay.mp4"
    writer = imageio.get_writer(video, fps=30, codec="libx264", quality=8, macro_block_size=4,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-threads", "2"])
    cached = None
    points = np.empty((0,3))
    colors = np.empty((0,3), dtype=np.uint8)
    trail = []
    previews = set([len(audit["events"])//2, len(audit["events"])-1])
    for event in audit["events"]:
        i = event["step"]
        with np.load(a.output / "observations" / f"{i:04d}.npz") as d:
            rgb, pose = d["rgb"], d["pose"]
        if event["snapshot"] != cached:
            cached = event["snapshot"]
            if cached:
                with np.load(a.output/cached) as d:
                    points, colors = d["points"], d["colors"]
        img = np.full((900,1600,3), (19,25,34), dtype=np.uint8)
        cv2.line(img, (1160,95), (1160,824), (65,75,90), 1)
        text(img, "Nav3R  |  ObjectNav reconstruction replay", (32,45), .95)
        text(img, "Accepted cumulative ZPlusM / Stream3R point cloud", (32,82), .65)
        if len(points):
            xy, depth = project(points)
            order = np.argsort(depth)
            x, y = xy[order].T
            valid = (x>=22)&(x<1140)&(y>=110)&(y<790)
            x, y = x[valid], y[valid]
            c = colors[order][valid]
            # Two-pixel square splats with deterministic painter ordering.
            img[y,x] = c
            img[y+1,x] = c
            img[y,x+1] = c
        trail.append(pose[:3,3].copy())
        xy, _ = project(np.array(trail))
        for j in range(1,len(xy)):
            cv2.line(img, tuple(xy[j-1]), tuple(xy[j]), (60,205,235), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(xy[-1]), 5, (255,220,65), -1)
        direction = pose[:3,3]-pose[:3,2]*.4
        tip, _ = project(direction[None])
        cv2.arrowedLine(img, tuple(xy[-1]), tuple(tip[0]), (255,220,65), 2, tipLength=.3)
        text(img, "Current RGB observation", (1200,120), .65)
        resized = cv2.resize(rgb, (300,533))
        img[150:683,1220:1520] = resized
        action = row["action_trace"][i]
        text(img, f"Step {i+1} / {len(audit['events'])}", (1200,720), .7)
        text(img, action["action"], (1200,755), .7)
        text(img, f"Map: {len(points):,} points", (1200,790), .65)
        status = "Map retained / no update"
        if event["request_update"]:
            status = "Accepted map update" if (event["runtime"] or {}).get("zplusm_update_accepted") is True else "State advance / rejected update"
        text(img, status, (32,815), .68)
        text(img, f"Scene {row['scene_id']} | episode {row['episode_id']} | ID {row['identity_sha256'][:12]}", (32,852), .58)
        text(img, "POST-HOC REPLAY | original step boundaries / configuration | recorded telemetry verified", (32,883), .53)
        for _ in range(5):
            writer.append_data(img)
        if i in previews:
            cv2.imwrite(str(a.output/f"preview_{i:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    for _ in range(60):
        writer.append_data(img)
    writer.close()
    result = {"video": str(video), "sha256": sha(video), "bytes": video.stat().st_size,
        "render_seconds": time.perf_counter()-start, "fps":30, "resolution":[1600,900],
        "frame_count":len(audit["events"])*5+60, "codec":"H.264/libx264", "identity_sha256":row["identity_sha256"],
        "geometry_updated_at_original_discrete_steps_only":True,
        "historical_cloud_bitwise_identity_claimed":False}
    write(a.output / "video_manifest.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode", choices=["capture", "reconstruct", "render"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preview-only", action="store_true", help="retain image mismatch failure; allow illustrative output only")
    p.add_argument("--replay-follower", action="store_true", help="audit original low-level planner calls, but execute only recorded actions")
    p.add_argument("--record-offset", type=int, default=0)
    args=p.parse_args()
    sys.path.insert(0, str(args.code))
    globals()[args.mode](args)
