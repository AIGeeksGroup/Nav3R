#!/usr/bin/env python3
"""Official HM3D ObjectNav-v2 A/B: frozen MTU3D vs Nav3R zplusm fusion."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

import cv2
import habitat_sim
import imageio.v2 as imageio
import numpy as np


NAVFIX_SETTINGS = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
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
        raise RuntimeError("navfix: recompute_navmesh failed for %s" % scene)
    _s = sim.pathfinder.nav_mesh_settings
    for _k, _val in NAVFIX_SETTINGS.items():
        assert abs(float(getattr(_s, _k)) - float(_val)) < 1e-6, (_k, getattr(_s, _k), _val)
    _sha, _nv = _navfix_fingerprint(sim.pathfinder)
    with open(os.environ["NAV3R_NAVFIX_AUDIT_PATH"], "a") as _f:
        _f.write(json.dumps(dict(schema="nav3r-navfix-navmesh-audit/v1", scene=Path(str(scene)).name.split(".")[0], settings=NAVFIX_SETTINGS,
                                 loaded_before=_before, area=round(float(sim.pathfinder.navigable_area), 3), n_vert=_nv, sha=_sha, pid=os.getpid(),
                                 t=time.time())) + "\n")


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
                                     **{k_: (None if (isinstance(v_, float) and not math.isfinite(v_)) else v_) for k_, v_ in _st.items()})) + "\n")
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


NAV3R_CONFIRM = {'name': 'C0'}
NAV3R_COMPONENT_SHAS = {'arm': 'p3mh', 'arm_spec_sha256': '3c4f45c733886d88b3d4b04899eda71a2317b7f23e8ef4fde370721d1100b7b7', 'code:components_v1_1.py': '533892f75005269a265f303a50e9f3ee8df4a5fec4fd228ddd0a05a68e488ef7', 'code:e1_worker_entry_redo_v1.py': 'a0250ca0c41700a1ca9ef46e673d14b5c83f12f7c1e6a090babd1ca64f627836', 'code:f3_head_infer.py': '352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411', 'code:f3_worker_entry_redo_v1.py': '70e1df934d5e0fa508ec62731f675fc04927c618e1520245e5d0995f8cde4721', 'code:f4_head_patch.py': '7fa3e85ff235cf53d137802f9cee1a458cf8fcf0819c224a0ffdf18dd03ab735', 'code:mh_policy_patch.py': '61a0593dd54d7ad310b6af94f7aed94d61a1b4622e553543155a6c0fadd6a15c', 'code:nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py': 'a6cb98cb3876ef89b8ad6bcd889d3c460bad8f97e3430fb104b5892c9b3c3f55', 'code:nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py': '19b5a9231b7f956a51842246756d951f9d8a23eb2826f9ebbf86897dbbaf55af', 'code:nav3r/navigation/mtu3d_objectnav.py': 'ec19ad1e1c77927118293f668d690342860695577a69d69f88b32a775b463454', 'code:navfix_expected_fp.json': 'bacfdeec6b1ea34d042681a25d0d6e7081c2356edcde7dc8aca753cf0362c619', 'code:p1_proposals.py': '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146', 'code:p1_worker_entry_redo_v1.py': '272045f7424434e0d0b4f17fbfa41d5411ac3a55fff19f1d8877d488ca600f33', 'code:redo_runner_entry_v1.py': '5ab0be69f676a184f9ca9910af5a0f63eeac14db7388f98f732a1e8ce884a27c', 'code:run_redo_closedloop_v1_1.py': '3f56203e2f91d3f1c81843d8176ac491139d06827991ff6efe5e37651d7eddc3', 'code:scripts/mtu3d_objectnav_worker.py': 'a7c52c11921fef7d84c4afdb5c10861447ddf20e324a04456700881372f46a06', 'code:scripts/run_mtu3d_objectnav_ab.py': '6fdfde07483bd2ab698c0b3e8168fa630e92140785bc188e27fae1d138982065', 'code:scripts/run_objectnav_v26_eval_h100.sh': 'c3d28a6f6d93d56eb967e772af1d6fca792c7f7b2e535384fedc9a378728d403', 'code:selection1000.json': '307ec8e44c2392870d8f9098b4d3de34afc7657184e781331a86b0dad63004a6', 'code:third_party/MTU3D/hm3d-online/data_utils.py': 'd8fdb788d5aed26f7db4b91b66d6f41c554dae25d2dd5275bcc2cdbe7da145d8', 'code:writeoff_control.py': 'acd893145c52ff09416a0347e86362dcea742185657af8d06537e73361573564', 'component:head_checkpoint': 'd61896e65d93616640cfde98e3049f16902878c575de2cdf3ed2f793443fd8dc', 'component:p1:backbone_state': 'b3a40f6c3e21ac20d81cd83938a8d67c0f92111773829f605d63796af135c544', 'component:p1:calibration_json': 'bc3bfb39dd1a90875af67a3ebf6f91e8c37e98be66cd52f677b2976c8a2e3870', 'component:p1:pointsem_checkpoint': '7fd17f6e9432c7f56b08e34c0285be6d61081ed09b5a122fc65267f83cafe859', 'component:p1:verifier_checkpoint': '0fd7856a5f60cba8bd489ba2297c06b93337828f8705751a1899d0c0fe111f85', 'components_file': 'components.json', 'components_placeholder': 'false', 'components_sha256': 'e1e59dfcf63e59b6a21592ec33cf9bcba93b4f71316ea84df9df5edccc6d2653', 'components_status': 'PRODUCTION', 'value:bfix': 'a+b', 'value:confirm_rule': '{"name": "C0"}', 'value:head': '{"hidden": 256, "inputs": "qfeat+logit"}', 'value:head_qfeat_rounding': 'fp16', 'value:memory_policy': '{"budget": 16384, "cap": 131072, "kind": "protect", "name": "M5t09", "tau_keep": 0.9}', 'value:p1_constants': '{"max_proposals": 16, "minpts": 30, "tau": 0.5}', 'value:platt': '{"a": 0.3573775190704389, "b": -1.1643000513971726}', 'value:stop_flags': '["--object-stop-rule", "geometric", "--object-stop-radius-m", "1.0", "--object-stop-min-logit", "-2.837299108505249", "--object-confirmation-min-logit", "-2.837299108505249"]', 'value:theta_D': '-2.452245521545417', 'value:theta_q': '0.3'}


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
    """records-only run: frames are produced exactly as before but no video file is written"""
    def append_data(self, *a, **k):
        return None

    def close(self):
        return None
from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
from habitat_sim.utils.common import quat_from_coeffs

from nav3r.navigation.mtu3d_objectnav import (
    OccupancyConfig,
    SensorOccupancyMap,
    depth_clearance,
    fixed_initial_scan_actions,
    frontier_terminal_escape_action,
    model_ranked_frontier_fallback,
    mtu3d_objectnav_metrics,
    official_objectnav_metrics,
    objectnav_category_prompt,
    recyclable_unvisited_frontiers,
    select_objectnav_teacher_candidate,
    should_recover_failed_object_waypoint,
    waypoint_action,
    waypoint_redecision_reason,
)
from nav3r.navigation.mtu3d_vlnce import (
    official_vlnce_metrics,
    select_vlnce_teacher_candidate,
    trajectory_dtw_distance,
    vlnce_instruction_text,
    vlnce_ndtw_ground_truth,
    vlnce_reference_path,
)
from nav3r.navigation.objectnav_online import (
    ZPLUSM_NAVIGATION_UPDATE_SCHEDULES,
    zplusm_navigation_update_schedule,
)

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None


POLICIES = ("mtu3d_baseline", "nav3r_zplusm_mtu3d")
ACTION_TO_SIM = {
    "MOVE_FORWARD": "move_forward",
    "TURN_LEFT": "turn_left",
    "TURN_RIGHT": "turn_right",
}
SIM_TO_ACTION = {value: key for key, value in ACTION_TO_SIM.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def horizontal_distance(a: Any, b: Any) -> float:
    """Return X-Z displacement, matching Habitat PathFinder navigability."""
    first = np.asarray(a, dtype=np.float32)
    second = np.asarray(b, dtype=np.float32)
    return float(np.linalg.norm(first[[0, 2]] - second[[0, 2]]))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)


def episode_identity(
    *, split: str, scene_id: str, episode_index: int, episode: Mapping[str, Any]
) -> str:
    return canonical_sha(
        {
            "dataset": "HM3D ObjectNav-v2",
            "split": split,
            "scene_id": scene_id,
            "episode_index": int(episode_index),
            "episode_id": str(episode.get("episode_id", episode_index)),
            "object_category": str(episode["object_category"]),
        }
    )


def collect_official_episodes(dataset_root: Path, split: str) -> list[dict[str, Any]]:
    content_root = dataset_root / split / "content"
    if not content_root.is_dir():
        raise FileNotFoundError(content_root)
    candidates: list[dict[str, Any]] = []
    for content_path in sorted(content_root.glob("*.json.gz")):
        scene_id = content_path.name.removesuffix(".json.gz")
        content = load_gzip_json(content_path)
        for index, episode in enumerate(content.get("episodes", [])):
            category = str(episode.get("object_category", ""))
            if not category:
                continue
            candidates.append(
                {
                    "identity_sha256": episode_identity(
                        split=split,
                        scene_id=scene_id,
                        episode_index=index,
                        episode=episode,
                    ),
                    "scene_id": scene_id,
                    "episode_index": index,
                    "episode_id": str(episode.get("episode_id", index)),
                    "object_category": category,
                    "content_path": str(content_path.resolve()),
                }
            )
    if not candidates:
        raise RuntimeError(f"no episodes found under {content_root}")
    return candidates


def balanced_candidates(
    candidates: list[dict[str, Any]], *, seed: int
) -> list[dict[str, Any]]:
    by_category: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_category.setdefault(candidate["object_category"], []).append(candidate)
    expected = {"chair", "bed", "plant", "toilet", "tv_monitor", "sofa"}
    if set(by_category) != expected:
        raise RuntimeError(f"unexpected ObjectNav categories: {sorted(by_category)}")
    for category, values in by_category.items():
        values.sort(
            key=lambda item: hashlib.sha256(
                f"{seed}|{category}|{item['identity_sha256']}".encode()
            ).hexdigest()
        )
    ordered: list[dict[str, Any]] = []
    for offset in range(max(map(len, by_category.values()))):
        for category in sorted(by_category):
            if offset < len(by_category[category]):
                ordered.append(dict(by_category[category][offset]))
    return ordered


def resolve_scene_assets(scene_root: Path, scene_id: str) -> tuple[Path, Path]:
    # HM3D keeps train/val scenes below separate split directories.  Resolve
    # by the official scene id instead of silently forcing validation assets;
    # this is required for causal adapter training on the train split while
    # preserving the exact same runner for held-out validation.
    normalized_scene_id = str(scene_id).replace("\\", "/")
    bare_scene_id = Path(normalized_scene_id).stem
    # Official VLN-CE/R2R episodes use Matterport3D scene paths such as
    # ``mp3d/<scan>/<scan>.glb``.  Accept either that path or the bare scan id.
    mp3d_candidates = [
        scene_root / bare_scene_id / f"{bare_scene_id}.glb",
        scene_root / normalized_scene_id,
        scene_root / "mp3d" / bare_scene_id / f"{bare_scene_id}.glb",
    ]
    for scene in mp3d_candidates:
        navmesh = scene.with_suffix(".navmesh")
        if scene.is_file() and navmesh.is_file():
            return scene.resolve(), navmesh.resolve()

    directories = sorted(
        directory
        for split_root in scene_root.iterdir()
        if split_root.is_dir()
        for directory in split_root.glob(f"*-{bare_scene_id}")
        if directory.is_dir()
    )
    if len(directories) != 1:
        raise RuntimeError(
            f"expected one HM3D/MP3D scene for {scene_id}, found {len(directories)}"
        )
    scene = directories[0] / f"{bare_scene_id}.basis.glb"
    navmesh = directories[0] / f"{bare_scene_id}.basis.navmesh"
    if not scene.is_file() or not navmesh.is_file():
        raise FileNotFoundError(directories[0])
    return scene.resolve(), navmesh.resolve()


def episode_goal_positions(
    content: Mapping[str, Any], episode: Mapping[str, Any]
) -> list[list[float]]:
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


def selected_object_logit(details: dict[str, Any]) -> float | None:
    """Absolute grounding logit of the model-selected object candidate.

    MTU3D scores object candidates first and sensor frontiers second in one
    grounding vector, so ``ground_logits[selected_object_index]`` is the
    selected object's logit.  Uses no goal coordinate, label or semantics.
    """
    try:
        if not bool(details.get("is_object_decision")):
            return None
        # F3 head fusion publishes fused ground logits; the geometric-STOP / veto gates keep reading the
        # frozen baseline logit of the selected candidate via ``gate_ground_logits`` when present.
        logits = np.asarray(details.get("gate_ground_logits") or details.get("ground_logits") or [], dtype=np.float64)
        objects = int(details.get("object_candidate_count", 0))
        index = details.get("selected_object_index")
        if index is None or objects <= 0:
            return None
        index = int(index)
        if index < 0 or index >= min(objects, len(logits)):
            return None
        value = float(logits[index])
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def parse_radius_by_category(text: str | None) -> dict[str, float]:
    mapping: dict[str, float] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        key, value = item.split(":")
        mapping[key.strip().lower()] = float(value)
    return mapping


def geodesic_distance(pathfinder: Any, start: np.ndarray, goals: list[list[float]]) -> float:
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_ends = np.asarray(goals, dtype=np.float32)
    return float(path.geodesic_distance) if pathfinder.find_path(path) else float("inf")


def candidate_goal_geodesics(
    pathfinder: Any,
    candidate_world_xyz: np.ndarray,
    official_goals: list[list[float]],
    *,
    candidate_real_object_mask: Iterable[bool],
    object_positive_distance_m: float,
    maximum_candidate_snap_m: float,
) -> list[float]:
    candidates = np.asarray(candidate_world_xyz, dtype=np.float32).reshape(-1, 3)
    real = np.asarray(list(candidate_real_object_mask), dtype=bool)
    goals = np.asarray(official_goals, dtype=np.float32).reshape(-1, 3)
    if len(real) != len(candidates):
        raise ValueError("candidate mask does not align with world locations")
    # Geodesic distance is never smaller than Euclidean distance.  Therefore a
    # real-object candidate farther than the fixed positive radius in Euclidean
    # space cannot possibly be a positive teacher target and need not launch an
    # expensive navmesh search.  Every frontier is still evaluated exactly.
    real_near_goal = np.zeros(len(candidates), dtype=bool)
    real_indices = np.flatnonzero(real)
    if len(real_indices):
        for start in range(0, len(goals), 2048):
            goal_chunk = goals[start : start + 2048]
            distances = np.linalg.norm(
                candidates[real_indices, None, :] - goal_chunk[None, :, :],
                axis=-1,
            )
            real_near_goal[real_indices] |= (
                distances.min(axis=1) <= object_positive_distance_m
            )
    needs_geodesic = (~real) | real_near_goal
    values = [float("inf")] * len(candidates)
    for index, candidate in enumerate(candidates):
        if not needs_geodesic[index]:
            continue
        snapped = np.asarray(pathfinder.snap_point(candidate), dtype=np.float32)
        snap_distance = float(np.linalg.norm(snapped - candidate))
        if (
            not np.isfinite(snapped).all()
            or not math.isfinite(snap_distance)
            or snap_distance > maximum_candidate_snap_m
        ):
            continue
        values[index] = geodesic_distance(pathfinder, snapped, official_goals)
    return values


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def quaternion_matrix(rotation: Any) -> np.ndarray:
    real = float(rotation.real)
    x, y, z = [float(value) for value in rotation.imag]
    norm = math.sqrt(real * real + x * x + y * y + z * z)
    real, x, y, z = real / norm, x / norm, y / norm, z / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * real), 2 * (x * z + y * real)],
            [2 * (x * y + z * real), 1 - 2 * (x * x + z * z), 2 * (y * z - x * real)],
            [2 * (x * z - y * real), 2 * (y * z + x * real), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def sensor_pose(agent_state: Any) -> np.ndarray:
    sensor = agent_state.sensor_states["rgb"]
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = quaternion_matrix(sensor.rotation)
    pose[:3, 3] = np.asarray(sensor.position, dtype=np.float32)
    return pose


def make_simulator(
    *,
    scene: Path,
    navmesh: Path,
    gpu_index: int,
    width: int,
    height: int,
    depth_width: int | None = None,
    depth_height: int | None = None,
    hfov_deg: float,
    scan_turn_degrees: float = 15.0,
    navigation_turn_degrees: float = 30.0,
    move_forward_step_m: float = 0.25,
    allow_sliding: bool = False,
) -> habitat_sim.Simulator:
    simulator = habitat_sim.SimulatorConfiguration()
    simulator.scene_id = str(scene)
    simulator.gpu_device_id = int(gpu_index)
    simulator.enable_physics = False
    simulator.allow_sliding = bool(allow_sliding)
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb.resolution = [int(height), int(width)]
    rgb.position = [0.0, 1.31, 0.0]
    rgb.hfov = float(hfov_deg)
    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    depth.resolution = [
        int(depth_height if depth_height is not None else height),
        int(depth_width if depth_width is not None else width),
    ]
    depth.position = [0.0, 1.31, 0.0]
    depth.hfov = float(hfov_deg)
    # NAV3R_DEPTHSPIN (D): habitat-sim default clip planes (near 0.01 / far 1000) as official MTU3D; 0.5/5.0 were clip planes
    depth.normalize_depth = False
    agent = AgentConfiguration()
    agent.height = 1.41
    agent.radius = 0.17
    agent.sensor_specifications = [rgb, depth]
    agent.action_space = {
        "move_forward": ActionSpec(
            "move_forward", ActuationSpec(amount=float(move_forward_step_m))
        ),
        "turn_left": ActionSpec(
            "turn_left", ActuationSpec(amount=float(navigation_turn_degrees))
        ),
        "turn_right": ActionSpec(
            "turn_right", ActuationSpec(amount=float(navigation_turn_degrees))
        ),
        "scan_turn_left": ActionSpec(
            "turn_left", ActuationSpec(amount=float(scan_turn_degrees))
        ),
    }
    sim = habitat_sim.Simulator(habitat_sim.Configuration(simulator, [agent]))
    if not sim.pathfinder.is_loaded and not sim.pathfinder.load_nav_mesh(str(navmesh)):
        sim.close()
        raise RuntimeError(f"could not load navmesh {navmesh}")
    _navfix_rebake(sim, scene)
    _nav3r_depth_audit_install(sim, scene)
    return sim


def annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    rgb = np.asarray(frame, dtype=np.uint8)[..., :3]
    if Image is None:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, min(image.height, 8 + 14 * len(lines))), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((5, 3 + 14 * index), str(line), fill=(255, 255, 255))
    return np.asarray(image)


class MTU3DWorker:
    def __init__(self, args: argparse.Namespace, policy: str, request_root: Path) -> None:
        request_root.mkdir(parents=True, exist_ok=True)
        self.request_root = request_root
        self.counter = 0
        self.stderr_path = args.output_root / f"{policy}_{os.getpid()}.worker.stderr.log"
        self.stderr = self.stderr_path.open("a", encoding="utf-8")
        environment = dict(os.environ)
        python_paths = [
            str(args.root.resolve()),
            str(args.sonata_source.resolve()),
            str(args.fastsam_source_parent.resolve()),
        ]
        if environment.get("PYTHONPATH"):
            python_paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(python_paths)
        environment["HF_ENDPOINT"] = args.hf_endpoint
        environment["HF_HOME"] = str(args.hf_home.resolve())
        environment["TORCH_HOME"] = str(args.torch_home.resolve())
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["TOKENIZERS_PARALLELISM"] = "false"
        self.process = subprocess.Popen(
            [
                str(args.mtu3d_python.resolve()),
                str(args.worker_script.resolve()),
                "--root", str(args.root.resolve()),
                "--mtu3d-root", str(args.mtu3d_root.resolve()),
                "--stage1-checkpoint", str(args.stage1_checkpoint.resolve()),
                "--stage2-checkpoint", str(args.stage2_checkpoint.resolve()),
                "--stage2-checkpoint-profile", args.stage2_checkpoint_profile,
                "--sonata-checkpoint", str(args.sonata_checkpoint.resolve()),
                "--adapter", str(args.adapter.resolve()),
                *(
                    ["--adapter-report", str(args.adapter_report.resolve())]
                    if args.adapter_report is not None
                    else []
                ),
                *(
                    [
                        "--v170-fast-aggregate-report",
                        str(args.v170_fast_aggregate_report.resolve()),
                    ]
                    if args.v170_fast_aggregate_report is not None
                    else []
                ),
                *(
                    [
                        "--v171-fast-aggregate-report",
                        str(args.v171_fast_aggregate_report.resolve()),
                    ]
                    if args.v171_fast_aggregate_report is not None
                    else []
                ),
                *(
                    [
                        "--v172-aggregate-report",
                        str(args.v172_aggregate_report.resolve()),
                    ]
                    if args.v172_aggregate_report is not None
                    else []
                ),
                *(
                    [
                        "--v178-aggregate-report",
                        str(args.v178_aggregate_report.resolve()),
                    ]
                    if args.v178_aggregate_report is not None
                    else []
                ),
                *(
                    [
                        "--v182-aggregate-report",
                        str(args.v182_aggregate_report.resolve()),
                    ]
                    if args.v182_aggregate_report is not None
                    else []
                ),
                *(
                    ["--enable-v183-active-class-safe"]
                    if args.enable_v183_active_class_safe
                    else []
                ),
                *(
                    [
                        "--v183-mechanism-report",
                        str(args.v183_mechanism_report.resolve()),
                    ]
                    if args.v183_mechanism_report is not None
                    else []
                ),
                *(
                    ["--allow-v182b-bare-adapter"]
                    if args.allow_v182b_bare_adapter
                    else []
                ),
                *(
                    ["--v182b-pipeline-smoke-only"]
                    if args.v182b_pipeline_smoke_only
                    else []
                ),
                *(
                    ["--allow-v182b-exploratory-provenance"]
                    if args.allow_v182b_exploratory_provenance
                    else []
                ),
                *(
                    ["--allow-v175-bounded-source-pilot"]
                    if args.allow_v175_bounded_source_pilot
                    else []
                ),
                *(
                    ["--allow-v177-bounded-source-training-capture"]
                    if args.allow_v177_bounded_source_training_capture
                    else []
                ),
                *(
                    ["--task-adapter", str(args.task_adapter.resolve())]
                    if args.task_adapter is not None
                    else []
                ),
                "--fastsam-checkpoint", str(args.fastsam_checkpoint.resolve()),
                "--sonata-source", str(args.sonata_source.resolve()),
                "--fastsam-source-parent", str(args.fastsam_source_parent.resolve()),
                "--zplusm-weights", str(args.zplusm_weights.resolve()),
                "--mvsplat-checkpoint", str(args.mvsplat_checkpoint.resolve()),
                "--mvsplat-config", str(args.mvsplat_config.resolve()),
                "--policy", policy,
                "--reconstruction-window-views",
                str(args.zplusm_reconstruction_window),
                "--zplusm-rejection-state-policy",
                args.zplusm_rejection_state_policy,
                "--sensor-hfov-degrees",
                str(args.hfov_deg),
                "--candidate-local-control-mode",
                args.candidate_local_control_mode,
                *(
                    ["--wrong-scene-bank", str(args.wrong_scene_bank.resolve())]
                    if args.wrong_scene_bank is not None
                    else []
                ),
                *(
                    ["--capture-training-cache"]
                    if args.capture_training_root is not None
                    else []
                ),
                *(
                    ["--allow-v171-on-policy-training-capture"]
                    if args.allow_v171_on_policy_training_capture
                    else []
                ),
                *(
                    ["--shared-counterfactual-audit-v152"]
                    if args.shared_counterfactual_audit_v152
                    else []
                ),
                *(
                    ["--allow-v166-exploratory-oof"]
                    if args.allow_v166_exploratory_oof
                    else []
                ),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
            cwd=str(args.root.resolve()),
            env=environment,
        )
        self.ready = self._read("ready")

    def _read(self, expected: str) -> dict[str, Any]:
        if self.process.stdout is None:
            raise RuntimeError("worker stdout missing")
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"worker exited before {expected}; rc={self.process.poll()}")
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == "error":
                raise RuntimeError(f"worker error: {payload}")
            if payload.get("type") == expected:
                return payload

    def reset(self, identity: str, scene_id: str) -> None:
        self._send(
            {
                "type": "reset",
                "episode_identity": identity,
                "scene_id": scene_id,
            }
        )
        self._read("reset")

    def _send(self, payload: Mapping[str, Any]) -> None:
        if self.process.stdin is None:
            raise RuntimeError("worker stdin missing")
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def decide(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        poses: np.ndarray,
        agent_positions: np.ndarray,
        frontiers: np.ndarray,
        category: str,
        category_prompt: str,
        decision_index: int,
        update_geometry: bool = True,
        training_cache_path: Path | None = None,
        split: str | None = None,
    ) -> dict[str, Any]:
        request_id = f"{os.getpid()}-{self.counter:06d}"
        self.counter += 1
        path = self.request_root / f"{request_id}.npz"
        np.savez_compressed(
            path,
            rgb=rgb,
            depth=depth,
            sensor_pose_c2w=poses,
            agent_position=agent_positions,
        )
        try:
            request = {
                    "type": "decide",
                    "observation_npz": str(path.resolve()),
                    "frontiers_world": frontiers.astype(float).tolist(),
                    "goal_category": category,
                    "goal_prompt": category_prompt,
                    "decision_index": int(decision_index),
                    "update_geometry": bool(update_geometry),
                }
            if training_cache_path is not None:
                request["training_cache_path"] = str(training_cache_path.resolve())
                request["split"] = str(split or "")
            self._send(request)
            return self._read("decision")
        finally:
            path.unlink(missing_ok=True)

    def scan_update(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        poses: np.ndarray,
        agent_positions: np.ndarray,
        scan_index: int,
        commit_point_map: bool = True,
    ) -> dict[str, Any]:
        """Accumulate target-free RGB-D geometry without invoking navigation."""
        request_id = f"{os.getpid()}-{self.counter:06d}"
        self.counter += 1
        path = self.request_root / f"{request_id}.npz"
        np.savez_compressed(
            path,
            rgb=rgb,
            depth=depth,
            sensor_pose_c2w=poses,
            agent_position=agent_positions,
        )
        try:
            self._send(
                {
                    "type": "scan_update",
                    "observation_npz": str(path.resolve()),
                    "scan_index": int(scan_index),
                    "commit_point_map": bool(commit_point_map),
                }
            )
            return self._read("scan_update")
        finally:
            path.unlink(missing_ok=True)

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self._send({"type": "close"})
                self._read("closed")
        finally:
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=20)
            self.stderr.close()


def run_episode(
    *,
    args: argparse.Namespace,
    selected: Mapping[str, Any],
    policy: str,
    worker: MTU3DWorker,
    video_root: Path,
    vlnce_gt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    content = load_gzip_json(Path(selected["content_path"]))
    episode = content["episodes"][int(selected["episode_index"])]
    is_vlnce = args.task == "vlnce"
    scene, navmesh = resolve_scene_assets(args.scene_root, str(selected["scene_id"]))
    sim = make_simulator(
        scene=scene,
        navmesh=navmesh,
        gpu_index=args.gpu_index,
        width=args.sensor_width,
        height=args.sensor_height,
        depth_width=(
            args.depth_sensor_width if args.depth_sensor_width > 0 else None
        ),
        depth_height=(
            args.depth_sensor_height if args.depth_sensor_height > 0 else None
        ),
        hfov_deg=args.hfov_deg,
        scan_turn_degrees=args.initial_scan_turn_degrees,
        navigation_turn_degrees=args.navigation_turn_degrees,
        move_forward_step_m=args.move_forward_step,
        allow_sliding=is_vlnce,
    )
    # A failed or interrupted replay must never overwrite the video referenced
    # by an already-complete JSONL record.  Include the producer PID so each
    # attempt writes an immutable evidence file; only successful attempts are
    # referenced by a completed record.  Stale unreferenced videos may remain
    # after a crash, but they cannot invalidate a previous rollout.
    video_path = video_root / (
        f"{policy}_{safe_name(str(selected['episode_id']))}_"
        f"{str(selected['identity_sha256'])[:10]}_{os.getpid()}.mp4"
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    # MTU3D's official 360x640 camera is divisible by 8 but not by 16.
    # imageio's default macro block size silently resizes frames to 368x640,
    # which distorts saved evidence videos even though policy observations are
    # untouched.  Eight preserves exact pixels and remains H.264 compatible.
    writer = _NavfixNullWriter()
    try:
        state = habitat_sim.AgentState()
        state.position = np.asarray(episode["start_position"], dtype=np.float32)
        state.rotation = quat_from_coeffs(np.asarray(episode["start_rotation"], dtype=np.float32))
        sim.get_agent(0).set_state(state, reset_sensors=True)
        official_goals = episode_goal_positions(content, episode)
        reference_path = vlnce_reference_path(episode) if is_vlnce else None
        ndtw_ground_truth = (
            vlnce_ndtw_ground_truth(vlnce_gt or {}, episode["episode_id"])
            if is_vlnce
            else None
        )
        start_position = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
        snapped_start = np.asarray(sim.pathfinder.snap_point(start_position), dtype=np.float32)
        start_snap_distance = float(np.linalg.norm(snapped_start - start_position))
        start_horizontal_snap_distance = horizontal_distance(
            snapped_start, start_position
        )
        goal_snap_distances = [
            float(
                np.linalg.norm(
                    np.asarray(sim.pathfinder.snap_point(np.asarray(goal, dtype=np.float32)))
                    - np.asarray(goal, dtype=np.float32)
                )
            )
            for goal in official_goals
        ]
        goal_horizontal_snap_distances = [
            horizontal_distance(
                sim.pathfinder.snap_point(np.asarray(goal, dtype=np.float32)),
                goal,
            )
            for goal in official_goals
        ]
        if (
            not math.isfinite(start_snap_distance)
            or start_snap_distance > args.maximum_navmesh_snap_m
            or not math.isfinite(start_horizontal_snap_distance)
            or start_horizontal_snap_distance
            > args.maximum_navmesh_horizontal_snap_m
            or not sim.pathfinder.is_navigable(start_position)
        ):
            raise RuntimeError(
                "official start/navmesh mismatch: "
                f"3d={start_snap_distance:.6f} m, "
                f"horizontal={start_horizontal_snap_distance:.6f} m"
            )
        # Habitat challenge-2023 evaluates DistanceToGoal against every
        # official ObjectNav view point.  Snap distances are provenance only;
        # filtering them changes the benchmark goal set and is not permitted.
        goals = official_goals
        finite_goal_snap_distances = [
            distance for distance in goal_snap_distances if math.isfinite(distance)
        ]
        navmesh_aligned_goal_count = sum(
            int(
                math.isfinite(horizontal)
                and horizontal <= args.navmesh_alignment_audit_m
                and sim.pathfinder.is_navigable(np.asarray(goal, dtype=np.float32))
            )
            for goal, horizontal in zip(
                official_goals, goal_horizontal_snap_distances
            )
        )
        initial_dtg = geodesic_distance(sim.pathfinder, start_position, goals)
        if not math.isfinite(initial_dtg):
            raise RuntimeError("official episode is unreachable from its start")
        trajectory_positions = [start_position.copy()]
        oracle_min_dtg = float(initial_dtg)
        worker.reset(
            str(selected["identity_sha256"]), str(selected["scene_id"])
        )
        mapper = SensorOccupancyMap(
            OccupancyConfig(
                resolution_m=0.20,
                ray_stride_px=12,
                maximum_frontiers=12,
            )
        )
        observations = sim.get_sensor_observations()
        history_rgb: list[np.ndarray] = []
        history_depth: list[np.ndarray] = []
        history_pose: list[np.ndarray] = []
        history_agent_position: list[np.ndarray] = []
        visited_frontiers: list[np.ndarray] = []
        target_world = None
        target_is_object = False
        committed_control_target: np.ndarray | None = None
        target_decision = None
        decision_trace: list[dict[str, Any]] = []
        action_trace: list[dict[str, Any]] = []
        path_length = 0.0
        collision_count = 0
        forward_count = 0
        stop_called = False
        goal_category = (
            "instruction" if is_vlnce else str(episode["object_category"])
        )
        category_prompt = (
            vlnce_instruction_text(episode)
            if is_vlnce
            else objectnav_category_prompt(goal_category)
        )
        actions_since_decision = 0
        waypoint_collisions = 0
        nonprogress_actions = 0
        alternating_turn_actions = 0
        frontier_terminal_turns = 0
        last_control_action: str | None = None
        last_action_collision = False
        pending_object_validation = False
        forced_redecision_reason: str | None = None
        current_target_logit: float | None = None
        rejected_object_targets: list[dict[str, Any]] = []
        object_confirmation_count = 0
        last_object_confirmation_target: np.ndarray | None = None
        started = time.perf_counter()
        scan_actions = fixed_initial_scan_actions(args.initial_scan_turns)
        for scan_step, action in enumerate(scan_actions):
            rgb = np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth"], dtype=np.float32).squeeze()
            agent_state = sim.get_agent(0).get_state()
            pose = sensor_pose(agent_state)
            agent_position = np.asarray(agent_state.position, dtype=np.float32)
            mapper.update(
                _nav3r_mapper_depth(depth),
                pose,
                hfov_deg=args.hfov_deg,
                agent_floor_y=float(agent_position[1]),
            )
            history_rgb.append(rgb.copy())
            history_depth.append(depth.copy())
            history_pose.append(pose.copy())
            history_agent_position.append(agent_position.copy())
            scan_update = None
            if (
                (
                    policy == "nav3r_zplusm_mtu3d"
                    or args.capture_training_root is not None
                )
                and len(history_rgb) >= args.zplusm_reconstruction_window
            ):
                scan_update = worker.scan_update(
                    rgb=np.stack(history_rgb),
                    depth=np.stack(history_depth),
                    poses=np.stack(history_pose),
                    agent_positions=np.stack(history_agent_position),
                    scan_index=scan_step,
                )
            writer.append_data(
                annotate(
                    rgb,
                    [
                        f"{policy} | step={scan_step} | initial RGB-D scan",
                        "action=TURN_LEFT | fixed protocol action",
                        "goal category/coordinates not used",
                        f"scan={scan_step + 1}/{args.initial_scan_turns} | turn={args.initial_scan_turn_degrees:g} deg",
                        f"target-free zplusm update={'yes' if scan_update else 'not applicable/warm-up'}",
                        f"action counted in max_steps={args.max_steps}",
                    ],
                )
            )
            previous = agent_position.copy()
            observations = sim.step("scan_turn_left")
            current = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            trajectory_positions.append(current.copy())
            displacement = float(np.linalg.norm(current - previous))
            horizontal_displacement = horizontal_distance(current, previous)
            if (
                not math.isfinite(horizontal_displacement)
                or horizontal_displacement
                > args.maximum_initial_scan_displacement_m
            ):
                raise RuntimeError(
                    "initial scan changed agent horizontal position: "
                    f"step={scan_step}, horizontal={horizontal_displacement:.6f} m, "
                    f"3d={displacement:.6f} m"
                )
            path_length += displacement
            action_trace.append(
                {
                    "step": scan_step,
                    "phase": "initial_scan",
                    "action": action,
                    "collision": False,
                    "displacement_m": displacement,
                    "horizontal_displacement_m": horizontal_displacement,
                    "vertical_displacement_m": float(current[1] - previous[1]),
                    "goal_category_used": False,
                    "goal_coordinates_used": False,
                    "fixed_protocol_action": True,
                    "rgbd_observation_recorded": True,
                    "point_cloud_update_requested": scan_update is not None,
                    "scan_update": scan_update,
                }
            )
        if len(history_rgb) != args.initial_scan_turns:
            raise RuntimeError("initial RGB-D scan history was truncated")
        # GreedyGeodesicFollower resolves actions by ActuationSpec name and
        # requires exactly one match.  The temporary scan action deliberately
        # shares Habitat's ``turn_left`` implementation (possibly with a
        # different quantum), so remove it after the fixed target-free scan.
        # No later navigation step uses this action key.
        removed_scan_action = sim.get_agent(0).agent_config.action_space.pop(
            "scan_turn_left", None
        )
        if removed_scan_action is None:
            raise RuntimeError("temporary initial-scan action was not registered")
        first_navigation_iteration = True
        if int(args.initial_scan_turns) != NAV3R_SPIN_TURNS or abs(float(args.navigation_turn_degrees) * NAV3R_SPIN_TURNS - 360.0) > 1e-6:
            raise RuntimeError("per-decision spin requires 12 x 30 deg navigation turns")
        _nav3r_spin_active = False
        _nav3r_spin_reason = None
        _nav3r_spin = None
        _nav3r_spin_count = 0
        _nav3r_spin_actions = 0
        _nav3r_path = {"rgb": [], "depth": [], "pose": [], "pos": []}
        _nav3r_prev_conf = None
        _nav3r_prev_target = None
        _nav3r_conf_clause = None
        for step in range(args.initial_scan_turns, args.max_steps):
            rgb = np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth"], dtype=np.float32).squeeze()
            agent_state = sim.get_agent(0).get_state()
            pose = sensor_pose(agent_state)
            agent_position = np.asarray(agent_state.position, dtype=np.float32)
            map_update = mapper.update(
                _nav3r_mapper_depth(depth),
                pose,
                hfov_deg=args.hfov_deg,
                agent_floor_y=float(agent_position[1]),
            )
            # The 24th scan action returns to the initial heading.  Do not add
            # that duplicate pose before the first target-aware decision: both
            # arms must consume exactly the same 24 target-free scan views.
            if not (first_navigation_iteration and args.initial_scan_turns):
                history_rgb.append(rgb.copy())
                history_depth.append(depth.copy())
                history_pose.append(pose.copy())
                history_agent_position.append(agent_position.copy())
                history_rgb = history_rgb[-args.observation_window :]
                history_depth = history_depth[-args.observation_window :]
                history_pose = history_pose[-args.observation_window :]
                history_agent_position = history_agent_position[-args.observation_window :]

            # Keep every navigation RGB-D observation in the rolling history.
            # The optional translation-aware schedule only defers ZPlusM
            # inference after zero-baseline turns; deferred views remain in the
            # buffer and enter the next reconstruction after real translation.
            navigation_point_update = None
            point_updates_enabled = bool(
                policy == "nav3r_zplusm_mtu3d"
                or args.capture_training_root is not None
            )
            preceding_trace = action_trace[-1] if action_trace else {}
            navigation_update_schedule = zplusm_navigation_update_schedule(
                enabled=point_updates_enabled,
                mode=args.zplusm_navigation_update_schedule,
                first_navigation_iteration=first_navigation_iteration,
                history_views=len(history_rgb),
                reconstruction_window_views=args.zplusm_reconstruction_window,
                preceding_action=(
                    str(preceding_trace.get("action"))
                    if preceding_trace.get("action") is not None
                    else None
                ),
                preceding_displacement_m=float(
                    preceding_trace.get("displacement_m", 0.0)
                ),
                minimum_translation_m=args.minimum_forward_displacement,
            )
            if navigation_update_schedule["request_update"]:
                navigation_point_update = worker.scan_update(
                    rgb=np.stack(history_rgb),
                    depth=np.stack(history_depth),
                    poses=np.stack(history_pose),
                    agent_positions=np.stack(history_agent_position),
                    scan_index=step,
                    commit_point_map=bool(
                        navigation_update_schedule["commit_point_map"]
                    ),
                )

            _nav3r_spin_completed = False
            _nav3r_dec = None
            _nav3r_dec_meta = None
            if _nav3r_spin_active:
                if len(_nav3r_spin["rgb"]) < NAV3R_SPIN_TURNS:
                    _nav3r_spin["rgb"].append(rgb.copy())
                    _nav3r_spin["depth"].append(depth.copy())
                    _nav3r_spin["pose"].append(pose.copy())
                    _nav3r_spin["pos"].append(agent_position.copy())
                    _nav3r_sp_dtg = geodesic_distance(sim.pathfinder, agent_position, goals)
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
                # back at the pre-spin heading: the current view duplicates spin view 0 and is not fed again
                _nav3r_spin_completed = True
            if forced_redecision_reason is not None:
                redecision_reason = forced_redecision_reason
                forced_redecision_reason = None
                target_distance_before = float("inf")
            elif last_action_collision:
                # Give the sensor-only recovery controller one turn before
                # abandoning the semantic waypoint.  Otherwise a single
                # contact immediately selects the same blocked frontier.
                redecision_reason = None
                target_distance_before = float(
                    np.linalg.norm(
                        np.asarray(target_world, dtype=np.float32)[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
            elif pending_object_validation:
                redecision_reason = "object_waypoint_validation"
                target_distance_before = float(
                    np.linalg.norm(
                        np.asarray(target_world, dtype=np.float32)[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
            elif target_world is None:
                redecision_reason = "initial_navigation_decision"
                target_distance_before = float("inf")
            else:
                target_distance_before = float(
                    np.linalg.norm(
                        np.asarray(target_world, dtype=np.float32)[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
                # Reaching a committed object is handled by STOP below and
                # takes precedence over an action/stall budget expiry.
                if target_is_object and target_distance_before <= args.object_stop_distance:
                    redecision_reason = None
                else:
                    redecision_reason = waypoint_redecision_reason(
                        has_target=True,
                        is_object_target=target_is_object,
                        target_distance_m=target_distance_before,
                        actions_since_decision=actions_since_decision,
                        consecutive_collisions=waypoint_collisions,
                        nonprogress_actions=nonprogress_actions,
                        alternating_turn_actions=alternating_turn_actions,
                        frontier_reached_distance_m=args.frontier_reached_distance,
                        maximum_waypoint_actions=(10 ** 9 if target_is_object else args.maximum_waypoint_actions),
                        maximum_consecutive_collisions=args.maximum_waypoint_collisions,
                        maximum_nonprogress_actions=args.maximum_nonprogress_actions,
                        maximum_alternating_turn_actions=args.maximum_alternating_turn_actions,
                    )
            if _nav3r_spin_completed:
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
                _nav3r_sp_dtg = geodesic_distance(sim.pathfinder, agent_position, goals)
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
            elif redecision_reason is None:
                _nav3r_path["rgb"].append(rgb.copy())
                _nav3r_path["depth"].append(depth.copy())
                _nav3r_path["pose"].append(pose.copy())
                _nav3r_path["pos"].append(agent_position.copy())
            if redecision_reason is not None:
                _nav3r_prev_target = None if target_world is None else np.asarray(target_world, dtype=np.float32).copy()
                recover_from_failed_object = should_recover_failed_object_waypoint(
                    was_object_target=target_is_object,
                    redecision_reason=redecision_reason,
                )
                if redecision_reason == "object_confirmation_vetoed_low_logit":
                    recover_from_failed_object = True
                raw_frontiers = mapper.frontiers(agent_position, pose)
                frontier_filter = recyclable_unvisited_frontiers(
                    raw_frontiers,
                    visited_frontiers,
                    visited_radius_m=args.visited_frontier_radius,
                )
                frontiers = np.asarray(
                    frontier_filter["frontiers_world"], dtype=np.float32
                ).reshape(-1, 3)
                frontier_memory_reset = bool(frontier_filter["memory_reset"])
                if frontier_memory_reset:
                    visited_frontiers.clear()
                decision_started = time.perf_counter()
                decision_index = len(decision_trace)
                training_cache_path = (
                    args.capture_training_root
                    / "decision_caches"
                    / (
                        f"{selected['identity_sha256']}_"
                        f"{decision_index:04d}.pt"
                    )
                    if args.capture_training_root is not None
                    else None
                )
                target_decision = worker.decide(
                    rgb=np.stack(_nav3r_dec["rgb"] if _nav3r_dec is not None else history_rgb),
                    depth=np.stack(_nav3r_dec["depth"] if _nav3r_dec is not None else history_depth),
                    poses=np.stack(_nav3r_dec["pose"] if _nav3r_dec is not None else history_pose),
                    agent_positions=np.stack(_nav3r_dec["pos"] if _nav3r_dec is not None else history_agent_position),
                    frontiers=frontiers,
                    category=goal_category,
                    category_prompt=category_prompt,
                    decision_index=decision_index,
                    update_geometry=False,
                    training_cache_path=training_cache_path,
                    split=args.split,
                )
                causal_training_teacher = None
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
                capture = target_decision["details"].get(
                    "training_cache_capture"
                )
                if (
                    args.capture_training_root is not None
                    and capture is not None
                    and bool(capture.get("saved"))
                ):
                    if training_cache_path is None:
                        raise RuntimeError("training capture path was not allocated")
                    observed_cache_path = Path(capture["path"]).resolve()
                    if observed_cache_path != training_cache_path.resolve():
                        raise RuntimeError(
                            "worker saved a different causal cache path: "
                            f"{observed_cache_path} != {training_cache_path.resolve()}"
                        )
                    candidate_world = target_decision["details"].get(
                        "candidate_locs_habitat_world_xyz"
                    )
                    if candidate_world is None:
                        candidate_mtu3d = np.asarray(
                            target_decision["details"]["candidate_locs_mtu3d_xzy"],
                            dtype=np.float32,
                        )
                        candidate_world = candidate_mtu3d[:, [0, 2, 1]]
                    candidate_world = np.asarray(candidate_world, dtype=np.float32)
                    candidate_real = [
                        bool(value)
                        for value in target_decision["details"][
                            "candidate_real_object_mask"
                        ]
                    ]
                    candidate_distances = candidate_goal_geodesics(
                        sim.pathfinder,
                        candidate_world,
                        official_goals,
                        candidate_real_object_mask=(
                            [False] * len(candidate_real)
                            if is_vlnce
                            else candidate_real
                        ),
                        object_positive_distance_m=args.teacher_object_distance,
                        maximum_candidate_snap_m=args.teacher_candidate_snap,
                    )
                    causal_training_teacher = (
                        select_vlnce_teacher_candidate(
                            candidate_real_object_mask=candidate_real,
                            candidate_goal_geodesic_m=candidate_distances,
                        )
                        if is_vlnce
                        else select_objectnav_teacher_candidate(
                            candidate_real_object_mask=candidate_real,
                            candidate_goal_geodesic_m=candidate_distances,
                            object_positive_distance_m=args.teacher_object_distance,
                        )
                    )
                    if causal_training_teacher is not None:
                        teacher_row = {
                            "schema": (
                                "nav3r-vlnce-training-teacher/v30"
                                if is_vlnce
                                else "nav3r-objectnav-training-teacher/v86"
                            ),
                            "dataset": (
                                "official VLN-CE R2R"
                                if is_vlnce
                                else "official HM3D ObjectNav-v2"
                            ),
                            "split": args.split,
                            "training_collection_role": "official_train",
                            "scene_id": str(selected["scene_id"]),
                            "episode_identity_sha256": str(
                                selected["identity_sha256"]
                            ),
                            "decision_index": int(decision_index),
                            "decision_identity_sha256": canonical_sha(
                                {
                                    "episode_identity_sha256": str(
                                        selected["identity_sha256"]
                                    ),
                                    "decision_index": int(decision_index),
                                }
                            ),
                            "object_category": (
                                None if is_vlnce else goal_category
                            ),
                            "instruction_text": (
                                category_prompt if is_vlnce else None
                            ),
                            "training_cache_path": str(observed_cache_path),
                            "training_cache_sha256": sha256_file(
                                observed_cache_path
                            ),
                            "candidate_count": len(candidate_real),
                            "candidate_with_point_evidence_count": int(
                                capture["candidate_with_point_evidence_count"]
                            ),
                            "local_token_count": int(capture["local_token_count"]),
                            **causal_training_teacher,
                            "teacher_rule": (
                                "reachable synchronized candidate with minimum "
                                "geodesic distance to the official R2R endpoint"
                                if is_vlnce
                                else "all object candidates with geodesic to any official goal "
                                f"viewpoint <= {args.teacher_object_distance:.6f} m; "
                                "otherwise reachable frontier with minimum geodesic"
                            ),
                            "teacher_candidate_navmesh_snap_m": float(
                                args.teacher_candidate_snap
                            ),
                            "computed_after_policy_decision": True,
                            "used_to_control_rollout": False,
                            "teacher_coordinates_used_for_control": False,
                            "teacher_coordinates_in_label_artifact": False,
                            "goal_coordinates_in_training_cache": False,
                            "rollout_policy": (
                                "frozen_v175_bounded_source_policy"
                                if args.allow_v177_bounded_source_training_capture
                                else "frozen_v171_point_policy"
                                if args.allow_v171_on_policy_training_capture
                                else "frozen_mtu3d_baseline"
                            ),
                            "collector_point_adapter_sha256": (
                                sha256_file(args.adapter.resolve())
                                if (
                                    args.allow_v171_on_policy_training_capture
                                    or args.allow_v177_bounded_source_training_capture
                                )
                                else None
                            ),
                            "collector_shared_task_adapter_sha256": (
                                sha256_file(args.task_adapter.resolve())
                                if (
                                    args.allow_v171_on_policy_training_capture
                                    or args.allow_v177_bounded_source_training_capture
                                )
                                and args.task_adapter is not None
                                else None
                            ),
                        }
                        append_jsonl(
                            args.output_root / "teacher_labels.jsonl",
                            teacher_row,
                        )
                raw_target_world = np.asarray(
                    target_decision["target_world"], dtype=np.float32
                )
                raw_target_is_object = bool(target_decision["is_object_target"])
                target_world = raw_target_world.copy()
                target_is_object = raw_target_is_object
                rejected_repick = bool(
                    raw_target_is_object
                    and rejected_object_targets
                    and min(
                        float(
                            np.linalg.norm(
                                raw_target_world[[0, 2]] - rejected["xz"]
                            )
                        )
                        for rejected in rejected_object_targets
                    )
                    <= args.rejected_object_radius_m
                )
                _nav3r_near_failed = bool(
                    _nav3r_prev_target is not None
                    and float(np.linalg.norm(raw_target_world[[0, 2]] - _nav3r_prev_target[[0, 2]])) <= args.rejected_object_radius_m
                )
                failed_object_recovery = bool(
                    raw_target_is_object
                    and ((recover_from_failed_object and _nav3r_near_failed) or rejected_repick)
                )
                current_target_logit = (
                    selected_object_logit(target_decision["details"])
                    if raw_target_is_object
                    else None
                )
                recovery_frontier = None
                if failed_object_recovery:
                    recovery_frontier = model_ranked_frontier_fallback(
                        frontiers, target_decision["details"]
                    )
                    if recovery_frontier is not None:
                        target_world = np.asarray(
                            recovery_frontier["target_world"], dtype=np.float32
                        )
                        target_is_object = False
                if target_is_object:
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
                    if not visited_frontiers or min(
                        float(
                            np.linalg.norm(
                                target_world[[0, 2]] - visited[[0, 2]]
                            )
                        )
                        for visited in visited_frontiers
                    ) > args.visited_frontier_radius:
                        visited_frontiers.append(target_world.copy())
                pending_object_validation = False
                decision_trace.append(
                    {
                        "step": step,
                        "phase": "navigation",
                        "decision_reason": redecision_reason,
                        "observation_window_views": int(len(_nav3r_dec["rgb"]) if _nav3r_dec is not None else len(history_rgb)),
                        "nav3r_decision_input": _nav3r_dec_meta,
                        "nav3r_confirm": {"rule": NAV3R_CONFIRM, "clause": _nav3r_conf_clause, "count": object_confirmation_count,
                                          "recovery_prev_target_near": (bool(_nav3r_near_failed) if raw_target_is_object else None)},
                        "initial_scan_views_used": (
                            len(history_rgb) if not decision_trace else 0
                        ),
                        "raw_frontier_count": int(len(raw_frontiers)),
                        "unvisited_frontier_count": int(len(frontiers)),
                        "frontier_memory_reset": frontier_memory_reset,
                        "visited_frontier_count": int(len(visited_frontiers)),
                        "official_goal_category": goal_category,
                        "goal_prompt": category_prompt,
                        "causal_training_teacher": causal_training_teacher,
                        "target_world": target_world.astype(float).tolist(),
                        "is_object_target": target_is_object,
                        "raw_model_target_world": raw_target_world.astype(float).tolist(),
                        "raw_model_is_object_target": raw_target_is_object,
                        "failed_object_recovery_requested": failed_object_recovery,
                        "model_ranked_frontier_fallback": (
                            None
                            if recovery_frontier is None
                            else {
                                "frontier_index": int(
                                    recovery_frontier["frontier_index"]
                                ),
                                "ground_logit": float(
                                    recovery_frontier["ground_logit"]
                                ),
                                "uses_goal_coordinates": False,
                                "uses_navmesh": False,
                            }
                        ),
                        "object_confirmation_count": object_confirmation_count,
                        "current_target_logit": current_target_logit,
                        "rejected_object_repick": rejected_repick,
                        "details": target_decision["details"],
                        "zplusm_runtime": target_decision.get("zplusm_runtime"),
                        "zplusm_error": target_decision.get("zplusm_error"),
                        "worker_seconds": target_decision.get("worker_seconds"),
                        "roundtrip_seconds": float(time.perf_counter() - decision_started),
                    }
                )
                actions_since_decision = 0
                _nav3r_path = {"rgb": [], "depth": [], "pose": [], "pos": []}
                waypoint_collisions = 0
                nonprogress_actions = 0
                alternating_turn_actions = 0
                last_control_action = None
                last_action_collision = False
                committed_control_target = None
                if first_navigation_iteration:
                    # MTU3D has now merged all scan views into its persistent
                    # native 3D representation.  Keep only the post-scan live
                    # view for later incremental decisions.
                    history_rgb = [rgb.copy()]
                    history_depth = [depth.copy()]
                    history_pose = [pose.copy()]
                    history_agent_position = [agent_position.copy()]

            # MTU3D owns high-level target selection.  Habitat's official
            # navmesh follower is only a low-level executor for that selected
            # waypoint; official ObjectNav goal view-point coordinates are
            # never passed here.  Snap on the current navigable island so an
            # object-surface prediction can be executed by the embodied agent.
            model_target = np.asarray(target_world, dtype=np.float32)
            island_index = sim.pathfinder.get_island(agent_position)
            snapped_target = np.asarray(
                sim.pathfinder.snap_point(
                    point=model_target,
                    island_index=island_index,
                ),
                dtype=np.float32,
            )
            target_snap_distance = (
                float(np.linalg.norm(snapped_target - model_target))
                if np.isfinite(snapped_target).all()
                else float("inf")
            )
            follower_error = None
            follower_actions: list[str] = []
            if not np.isfinite(snapped_target).all():
                follower_error = (
                    "model waypoint could not be snapped on the agent island"
                )
            else:
                follower = habitat_sim.GreedyGeodesicFollower(
                    sim.pathfinder,
                    sim.get_agent(0),
                    forward_key="move_forward",
                    left_key="turn_left",
                    right_key="turn_right",
                )
                try:
                    follower_actions = [
                        str(value)
                        for value in follower.find_path(snapped_target)
                        if value is not None
                    ]
                except Exception as error:
                    follower_error = f"{type(error).__name__}: {error}"
            unexpected_follower_actions = [
                value for value in follower_actions if value not in SIM_TO_ACTION
            ]
            if unexpected_follower_actions:
                follower_error = (
                    "unexpected GreedyGeodesicFollower actions: "
                    f"{unexpected_follower_actions}"
                )
                follower_actions = []
            candidate_control_target = (
                snapped_target.copy()
                if np.isfinite(snapped_target).all()
                else model_target.copy()
            )
            committed_control_target = candidate_control_target.copy()
            control_target = candidate_control_target.copy()
            terminal_target = candidate_control_target.copy()
            planner_subgoal_replanned = True
            follower_path_length = (
                geodesic_distance(
                    sim.pathfinder,
                    agent_position,
                    [snapped_target.astype(float).tolist()],
                )
                if np.isfinite(snapped_target).all()
                else float("inf")
            )
            planner = {
                "status": (
                    "habitat_greedy_geodesic_follower"
                    if follower_error is None
                    else "habitat_greedy_geodesic_follower_error"
                ),
                "uses_navmesh": True,
                "path_cell_count": int(len(follower_actions)),
                "path_length_m": float(follower_path_length),
                "target_snap_m": float(target_snap_distance),
                "subgoal_world": candidate_control_target,
                "terminal_world": terminal_target,
            }
            target_distance = float(
                np.linalg.norm(target_world[[0, 2]] - agent_position[[0, 2]])
            )
            terminal_distance = float(
                np.linalg.norm(terminal_target[[0, 2]] - agent_position[[0, 2]])
            )
            object_reached_reason = None
            if (
                target_is_object
                and follower_error is None
                and not follower_actions
                and terminal_distance <= args.object_terminal_stop_distance
            ):
                object_reached_reason = (
                    "habitat_greedy_follower_reached_model_object_waypoint"
                )
            geometric_stop = False
            if (
                args.object_stop_rule == "geometric"
                and target_is_object
                and current_target_logit is not None
                and current_target_logit >= args.object_stop_min_logit
                and target_distance
                <= args.object_stop_radius_map.get(
                    str(goal_category).lower(), args.object_stop_radius_m
                )
            ):
                object_reached_reason = "geometric_object_stop_within_radius"
                geometric_stop = True
            local = waypoint_action(
                agent_position=agent_position,
                agent_rotation_matrix=quaternion_matrix(agent_state.rotation),
                target_world=control_target,
                depth_m=depth,
                # STOP is handled explicitly against the committed raw/terminal
                # object waypoint above; intermediate A* subgoals never stop.
                is_object_target=False,
                object_stop_distance_m=args.object_stop_distance,
                turn_threshold_deg=args.turn_threshold_deg,
                forward_clearance_m=args.forward_clearance,
            )
            action = (
                "STOP"
                if object_reached_reason
                else (
                    SIM_TO_ACTION[follower_actions[0]]
                    if follower_actions
                    else "TURN_LEFT"
                )
            )
            object_validation_turn = False
            collision_recovery_turn = False
            frontier_terminal_escape_forward = False
            frontier_terminal_turns_before = int(frontier_terminal_turns)
            frontier_terminal_reached = bool(
                not target_is_object
                and follower_error is None
                and not follower_actions
            )
            confirmation_vetoed = False
            if (
                object_reached_reason
                and not geometric_stop
                and object_confirmation_count >= args.object_confirmations_required
                and args.object_confirmation_min_logit is not None
                and (
                    current_target_logit is None
                    or current_target_logit < args.object_confirmation_min_logit
                )
            ):
                rejected_entry = None
                for rejected in rejected_object_targets:
                    if (
                        float(np.linalg.norm(target_world[[0, 2]] - rejected["xz"]))
                        <= args.rejected_object_radius_m
                    ):
                        rejected_entry = rejected
                        break
                if rejected_entry is None:
                    rejected_entry = {
                        "xz": np.asarray(target_world, dtype=np.float32)[[0, 2]].copy(),
                        "vetoes": 0,
                        "logit": current_target_logit,
                    }
                    rejected_object_targets.append(rejected_entry)
                if rejected_entry["vetoes"] < args.object_confirmation_max_vetoes:
                    rejected_entry["vetoes"] += 1
                    confirmation_vetoed = True
                    action = "TURN_LEFT"
                    forced_redecision_reason = "object_confirmation_vetoed_low_logit"
                    object_reached_reason = None
            if confirmation_vetoed:
                pass
            elif (
                object_reached_reason
                and not geometric_stop
                and object_confirmation_count < args.object_confirmations_required
            ):
                # One new target-aware observation is required before STOP.
                # This uses no simulator semantic label or goal coordinate.
                action = "TURN_LEFT"
                object_validation_turn = True
                pending_object_validation = True
                object_reached_reason = None
            elif follower_error is not None:
                clearance = depth_clearance(depth)
                action = (
                    "TURN_LEFT"
                    if clearance["left"] >= clearance["right"]
                    else "TURN_RIGHT"
                )
                forced_redecision_reason = "greedy_geodesic_follower_failure"
            elif action != "STOP" and last_action_collision:
                clearance = depth_clearance(depth)
                action = (
                    "TURN_LEFT"
                    if clearance["left"] >= clearance["right"]
                    else "TURN_RIGHT"
                )
                collision_recovery_turn = True
            elif frontier_terminal_reached:
                # Scan a bounded number of headings at a zero-length partial
                # endpoint, then advance only when the live depth image says
                # the center corridor is clear.  This expands the RGB-D map
                # without navmesh access and prevents decision/turn storms.
                frontier_escape = frontier_terminal_escape_action(
                    depth,
                    terminal_turns=frontier_terminal_turns_before,
                    maximum_terminal_turns=args.maximum_frontier_terminal_turns,
                    forward_clearance_m=args.forward_clearance,
                )
                action = str(frontier_escape["action"])
                frontier_terminal_escape_forward = bool(
                    frontier_escape["escape_forward"]
                )
            # A turn may simultaneously finish a frontier, validate an object,
            # and recover from the preceding failed forward action.  Preserve
            # every applicable reason instead of letting branch order erase
            # collision-recovery provenance from the audit trace.
            if last_action_collision and action in ("TURN_LEFT", "TURN_RIGHT"):
                collision_recovery_turn = True
            dtg_before = geodesic_distance(sim.pathfinder, agent_position, goals)
            oracle_min_dtg = min(oracle_min_dtg, dtg_before)
            planner_record = {
                "planner_status": str(planner["status"]),
                "planner_uses_navmesh": bool(planner["uses_navmesh"]),
                "planner_path_cell_count": int(planner["path_cell_count"]),
                "planner_path_length_m": float(planner["path_length_m"]),
                "planner_target_snap_m": float(planner["target_snap_m"]),
                "planner_follower_error": follower_error,
                "planner_follower_actions_planned": int(len(follower_actions)),
                "planner_follower_input_source": (
                    "snap(model_selected_waypoint, current_agent_island)"
                ),
                "planner_follower_uses_official_goal_coordinates": False,
                "planner_candidate_subgoal_world": (
                    candidate_control_target.astype(float).tolist()
                ),
                "planner_subgoal_world": control_target.astype(float).tolist(),
                "planner_terminal_world": terminal_target.astype(float).tolist(),
                "planner_subgoal_replanned": planner_subgoal_replanned,
            }
            writer.append_data(
                annotate(
                    rgb,
                    [
                        f"{policy} | step={step} decision={len(decision_trace)}",
                        f"goal={goal_category} ({category_prompt[:72]}) | action={action}",
                        f"candidate={'object' if target_is_object else 'frontier'} | raw={target_distance:.2f}m terminal={terminal_distance:.2f}m",
                        f"commit_age={actions_since_decision} | planner={planner['status']}",
                        f"DTG(evaluator only)={dtg_before:.2f}m | collisions={collision_count}",
                        "MTU3D inputs: RGB-D + category + egomotion; no goal coordinates/navmesh",
                        "GGF input: model-selected waypoint only; no official goal coordinates",
                    ],
                )
            )
            if action == "STOP":
                stop_called = True
                trajectory_positions.append(agent_position.copy())
                action_trace.append(
                    {
                        "step": step,
                        "phase": "navigation",
                        "action": action,
                        "collision": False,
                        "object_reached_reason": object_reached_reason,
                        "object_confirmation_count": object_confirmation_count,
                        "collision_recovery_turn": collision_recovery_turn,
                        "frontier_terminal_reached": frontier_terminal_reached,
                        "frontier_terminal_turns_before": (
                            frontier_terminal_turns_before
                        ),
                        "frontier_terminal_escape_forward": (
                            frontier_terminal_escape_forward
                        ),
                        "target_distance_m": target_distance,
                        "terminal_distance_m": terminal_distance,
                        "evaluation_only_dtg_m": dtg_before,
                        "navigation_point_update": navigation_point_update,
                        "navigation_point_update_schedule": navigation_update_schedule,
                        "map_update": map_update,
                        **planner_record,
                    }
                )
                break
            previous = agent_position.copy()
            observations = sim.step(ACTION_TO_SIM[action])
            current = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            trajectory_positions.append(current.copy())
            displacement = float(np.linalg.norm(current - previous))
            path_length += displacement
            displacement_collision = bool(
                action == "MOVE_FORWARD"
                and displacement < args.minimum_forward_displacement
            )
            simulator_collision = bool(observations.get("collided", False))
            collision = bool(action == "MOVE_FORWARD" and simulator_collision)
            collision_map_update = None
            if collision:
                collision_map_update = mapper.mark_collision(
                    previous,
                    quaternion_matrix(agent_state.rotation),
                    attempted_forward_distance_m=args.move_forward_step,
                )
            if action == "MOVE_FORWARD":
                forward_count += 1
                collision_count += int(collision)
            actions_since_decision += 1
            if action == "MOVE_FORWARD":
                waypoint_collisions = (
                    waypoint_collisions + 1 if collision else 0
                )
            if displacement > 0.05:
                nonprogress_actions = 0
            else:
                nonprogress_actions += 1
            if frontier_terminal_reached and action in ("TURN_LEFT", "TURN_RIGHT"):
                frontier_terminal_turns += 1
            else:
                frontier_terminal_turns = 0
            if (
                last_control_action in ("TURN_LEFT", "TURN_RIGHT")
                and action in ("TURN_LEFT", "TURN_RIGHT")
                and last_control_action != action
            ):
                alternating_turn_actions += 1
            elif action not in ("TURN_LEFT", "TURN_RIGHT"):
                alternating_turn_actions = 0
            else:
                alternating_turn_actions = max(0, alternating_turn_actions - 1)
            last_control_action = action
            last_action_collision = collision
            action_trace.append(
                {
                    "step": step,
                    "phase": "navigation",
                    "action": action,
                    "collision": collision,
                    "simulator_collision_observation": simulator_collision,
                    "displacement_collision_diagnostic": displacement_collision,
                    "object_validation_turn": object_validation_turn,
                    "object_confirmation_vetoed": confirmation_vetoed,
                    "current_target_logit": current_target_logit,
                    "collision_recovery_turn": collision_recovery_turn,
                    "frontier_terminal_reached": frontier_terminal_reached,
                    "frontier_terminal_turns_before": (
                        frontier_terminal_turns_before
                    ),
                    "frontier_terminal_escape_forward": (
                        frontier_terminal_escape_forward
                    ),
                    "collision_map_update": collision_map_update,
                    "object_confirmation_count": object_confirmation_count,
                    "displacement_m": displacement,
                    "target_distance_m": target_distance,
                    "terminal_distance_m": terminal_distance,
                    "bearing_deg": float(local["bearing_deg"]),
                    "clearance_m": local.get("clearance_m"),
                    "actions_since_decision": actions_since_decision,
                    "waypoint_collisions": waypoint_collisions,
                    "nonprogress_actions": nonprogress_actions,
                    "alternating_turn_actions": alternating_turn_actions,
                    "evaluation_only_dtg_m": dtg_before,
                    "navigation_point_update": navigation_point_update,
                    "navigation_point_update_schedule": navigation_update_schedule,
                    "map_update": map_update,
                    **planner_record,
                }
            )
            if frontier_terminal_reached:
                target_world = None
                committed_control_target = None
                forced_redecision_reason = "frontier_terminal_reached"
            if (step + 1) % 50 == 0:
                print(
                    json.dumps(
                        {
                            "type": "episode_progress",
                            "episode_index": int(selected["episode_index"]),
                            "policy": policy,
                            "steps": step + 1,
                            "decisions": len(decision_trace),
                            "collisions": collision_count,
                            "last_action": action,
                            "planner_status": str(planner["status"]),
                            "free_cells": int(map_update["free_cells"]),
                            "occupied_cells": int(map_update["occupied_cells"]),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            first_navigation_iteration = False
        final_position = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
        final_dtg = geodesic_distance(sim.pathfinder, final_position, goals)
        oracle_min_dtg = min(oracle_min_dtg, final_dtg)
        if is_vlnce:
            assert reference_path is not None
            assert ndtw_ground_truth is not None
            metrics = official_vlnce_metrics(
                initial_dtg_m=initial_dtg,
                final_dtg_m=final_dtg,
                path_length_m=path_length,
                stop_called=stop_called,
                success_distance_m=args.success_distance,
                trajectory=trajectory_positions,
                reference_path=ndtw_ground_truth,
                oracle_min_dtg_m=oracle_min_dtg,
                require_fastdtw=True,
            )
        else:
            metrics = official_objectnav_metrics(
                initial_dtg_m=initial_dtg,
                final_dtg_m=final_dtg,
                path_length_m=path_length,
                stop_called=stop_called,
                success_distance_m=args.success_distance,
            )
        if is_vlnce:
            metrics_010 = {"success": None, "spl": None}
            metrics_025 = {"success": None, "spl": None}
        else:
            metrics_010 = official_objectnav_metrics(
                initial_dtg_m=initial_dtg,
                final_dtg_m=final_dtg,
                path_length_m=path_length,
                stop_called=stop_called,
                success_distance_m=0.10,
            )
            metrics_025 = mtu3d_objectnav_metrics(
                initial_dtg_m=initial_dtg,
                final_dtg_m=final_dtg,
                path_length_m=path_length,
                success_distance_m=0.25,
            )
        return {
            "schema": (
                "nav3r-vlnce-r2r-mtu3d-ab/v30-ggf-candidate-local"
                if is_vlnce
                else "nav3r-hm3d-objectnav-mtu3d-ab/v26-ggf-candidate-local"
            ),
            "task": args.task,
            "status": "complete",
            "policy": policy,
            "identity_sha256": selected["identity_sha256"],
            "scene_id": selected["scene_id"],
            "episode_id": selected["episode_id"],
            "episode_index": selected["episode_index"],
            "object_category": selected.get("object_category"),
            "instruction_text": category_prompt if is_vlnce else None,
            "reference_path_point_count": (
                len(reference_path) if reference_path is not None else None
            ),
            "reference_path_sha256": (
                canonical_sha(reference_path) if reference_path is not None else None
            ),
            "reference_path_role": (
                "sparse Matterport nav-graph route; not used for nDTW"
                if is_vlnce
                else None
            ),
            "ndtw_ground_truth_point_count": (
                len(ndtw_ground_truth) if ndtw_ground_truth is not None else None
            ),
            "ndtw_ground_truth_sha256": (
                canonical_sha(ndtw_ground_truth)
                if ndtw_ground_truth is not None
                else None
            ),
            "mtu3d_goal_prompt_source": (
                "official_episode_instruction_text_verbatim"
                if is_vlnce
                else "official_episode_object_category_verbatim"
            ),
            "mtu3d_intrinsic_aspect_convention": "height_over_width",
            "occupancy_depth_unprojection": (
                "habitat_pinhole_z_depth_no_ray_normalization"
            ),
            "failed_object_waypoint_recovery": (
                "model_ranked_sensor_frontier_after_stall"
            ),
            "failed_object_recovery_uses_goal_coordinates": False,
            "failed_object_recovery_uses_navmesh": False,
            "frontier_memory_exhaustion_recovery": (
                "recycle_sensor_frontier_pool"
            ),
            "frontier_terminal_escape": "bounded_depth_scan_then_clear_forward",
            "empty_stage1_rgbd_handling": (
                "reuse_accumulated_object_memory_and_current_sensor_frontiers"
            ),
            "maximum_frontier_terminal_turns": int(
                args.maximum_frontier_terminal_turns
            ),
            "success": metrics["success"],
            "spl": metrics["spl"],
            "soft_spl": metrics["soft_spl"],
            "oracle_success": metrics.get("oracle_success"),
            "dtw": metrics.get("dtw"),
            "ndtw": metrics.get("ndtw"),
            "sdtw": metrics.get("sdtw"),
            "success_010m": metrics_010["success"],
            "spl_010m": metrics_010["spl"],
            "success_025m": metrics_025["success"],
            "spl_025m": metrics_025["spl"],
            "success_010m_requires_stop": not is_vlnce,
            "success_025m_requires_stop": False if not is_vlnce else None,
            "success_010m_source": (
                "Habitat ObjectNav Success: STOP and final geodesic DTG < 0.10m"
                if not is_vlnce
                else None
            ),
            "success_025m_source": (
                "MTU3D hm3d-online/ovon-nav.py: final geodesic DTG <= 0.25m; no STOP requirement"
                if not is_vlnce
                else None
            ),
            "initial_dtg_m": initial_dtg,
            "official_start_navmesh_snap_distance_m": start_snap_distance,
            "official_start_navmesh_horizontal_snap_distance_m": (
                start_horizontal_snap_distance
            ),
            "official_goal_viewpoint_count": len(official_goals),
            "navmesh_aligned_official_goal_viewpoint_count": navmesh_aligned_goal_count,
            "official_goal_navmesh_snap_distance_min_m": min(
                finite_goal_snap_distances
            ),
            "official_goal_navmesh_snap_distance_max_m": max(
                finite_goal_snap_distances
            ),
            "official_goal_navmesh_horizontal_snap_distance_min_m": min(
                goal_horizontal_snap_distances
            ),
            "official_goal_navmesh_horizontal_snap_distance_max_m": max(
                goal_horizontal_snap_distances
            ),
            "evaluation_uses_all_official_goal_viewpoints": not is_vlnce,
            "evaluation_uses_only_navmesh_aligned_official_goal_viewpoints": False,
            "evaluator_reference": (
                "VLN-CE habitat_extensions/measures.py"
                if is_vlnce
                else "facebookresearch/habitat-lab challenge-2023 "
                "task/objectnav.yaml + tasks/nav/nav.py"
            ),
            "distance_to": "POINT" if is_vlnce else "VIEW_POINTS",
            "success_distance_m": float(args.success_distance),
            "final_dtg_m": final_dtg,
            "path_length_m": path_length,
            "stop_called": stop_called,
            "steps": len(action_trace),
            "nav3r_protocol": {
                "schema": "nav3r-depthspin-protocol/v1",
                "depth_sensor_clip_planes": "habitat_sim_default",
                "occupancy_mapper_depth": "finite depth > 5 m set to 5.0 (free ray, no obstacle)",
                "per_decision_spin": True,
                "spin_turns": NAV3R_SPIN_TURNS,
                "spins_completed": _nav3r_spin_count,
                "spin_actions": _nav3r_spin_actions,
                "decision_input": "<=6 subsampled path views + 12 spin views (first decision: initial 12x30 scan)",
                "confirm_rule": NAV3R_CONFIRM,
                "bfix": "a+b",
                "bfix_a": "failed-object recovery diverts only raw object picks within rejected_object_radius_m of the failed/vetoed target",
                "bfix_b": "object targets exempt from maximum_waypoint_actions",
            },
            "nav3r_component_sha256": NAV3R_COMPONENT_SHAS,
            "maximum_episode_steps": int(args.max_steps),
            "decision_count": len(decision_trace),
            "decision_interval_steps": None,
            "waypoint_commitment_enabled": True,
            "high_level_waypoint_source": "frozen_mtu3d_model_output_only",
            "low_level_follower_input": (
                "model waypoint snapped to current agent navmesh island"
            ),
            "maximum_waypoint_actions": int(args.maximum_waypoint_actions),
            "object_confirmations_required": int(
                args.object_confirmations_required
            ),
            "object_confirmation_radius_m": float(
                args.object_confirmation_radius
            ),
            "planner_subgoal_reached_distance_m": float(
                args.planner_subgoal_reached_distance
            ),
            "stop_rule_v1": {
                "object_stop_rule": str(args.object_stop_rule),
                "object_stop_radius_m": float(args.object_stop_radius_m),
                "object_stop_radius_by_category": dict(args.object_stop_radius_map),
                "object_stop_min_logit": (
                    float(args.object_stop_min_logit)
                    if math.isfinite(args.object_stop_min_logit)
                    else None
                ),
                "object_confirmation_min_logit": (
                    None
                    if args.object_confirmation_min_logit is None
                    else float(args.object_confirmation_min_logit)
                ),
                "object_confirmation_max_vetoes": int(
                    args.object_confirmation_max_vetoes
                ),
                "rejected_object_radius_m": float(args.rejected_object_radius_m),
                "uses_goal_coordinates": False,
                "uses_semantic_labels": False,
            },
            "planner_obstacle_inflation_cells": int(
                args.planner_obstacle_inflation_cells
            ),
            "initial_scan_steps": int(args.initial_scan_turns),
            "initial_scan_action": "TURN_LEFT",
            "initial_scan_turn_degrees": float(args.initial_scan_turn_degrees),
            "initial_scan_full_rotation_degrees": (
                float(args.initial_scan_turn_degrees) * int(args.initial_scan_turns)
            ),
            "navigation_turn_degrees": float(args.navigation_turn_degrees),
            "turn_threshold_degrees": float(args.turn_threshold_deg),
            "move_forward_step_m": float(args.move_forward_step),
            "sensor_resolution": [int(args.sensor_height), int(args.sensor_width)],
            "depth_sensor_resolution": [
                int(
                    args.depth_sensor_height
                    if args.depth_sensor_height > 0
                    else args.sensor_height
                ),
                int(
                    args.depth_sensor_width
                    if args.depth_sensor_width > 0
                    else args.sensor_width
                ),
            ],
            "sensor_hfov_degrees": float(args.hfov_deg),
            "sensor_height_m": 1.31,
            "depth_range_m": [0.01, 1000.0],
            "depth_range_semantics": "habitat-sim render clip planes (defaults); per-simulator read-back in nav3r depth audit",
            "agent_height_m": 1.41,
            "agent_radius_m": 0.17,
            "allow_sliding": bool(is_vlnce),
            "mtu3d_stage2_coordinate_frame": worker.ready.get(
                "stage2_coordinate_frame"
            ),
            "mtu3d_stage1_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("mtu3d_stage1"),
            "mtu3d_stage2_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("mtu3d_stage2"),
            "point_adapter_kind": worker.ready.get("adapter_kind"),
            "point_adapter_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("adapter"),
            "point_adapter_architecture": worker.ready.get("architecture"),
            "point_adapter_training_report": worker.ready.get("adapter_report"),
            "v152_runtime_acceptance": worker.ready.get(
                "v152_runtime_acceptance"
            ),
            "v166_runtime_acceptance": worker.ready.get(
                "v166_runtime_acceptance"
            ),
            "v170_runtime_acceptance": worker.ready.get(
                "v170_runtime_acceptance"
            ),
            "v173_runtime_acceptance": worker.ready.get(
                "v173_runtime_acceptance"
            ),
            "v170_fast_aggregate_report": worker.ready.get(
                "v170_fast_aggregate_report"
            ),
            "v171_runtime_acceptance": worker.ready.get(
                "v171_runtime_acceptance"
            ),
            "v171_fast_aggregate_report": worker.ready.get(
                "v171_fast_aggregate_report"
            ),
            "v172_runtime_acceptance": worker.ready.get(
                "v172_runtime_acceptance"
            ),
            "v178_runtime_acceptance": worker.ready.get(
                "v178_runtime_acceptance"
            ),
            "v182_runtime_acceptance": worker.ready.get(
                "v182_runtime_acceptance"
            ),
            "v183_runtime_acceptance": worker.ready.get(
                "v183_runtime_acceptance"
            ),
            "v183_mechanism_report": worker.ready.get(
                "v183_mechanism_report"
            ),
            "v172_aggregate_report": worker.ready.get(
                "v172_aggregate_report"
            ),
            "v166_deployment_residual_policy": worker.ready.get(
                "v166_deployment_residual_policy"
            ),
            "shared_task_adapter": worker.ready.get("shared_task_adapter"),
            "shared_task_adapter_checkpoint_sha256": (
                (worker.ready.get("shared_task_adapter") or {}).get("sha256")
            ),
            "point_encoder_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("sonata"),
            "zplusm_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("zplusm"),
            "fastsam_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("fastsam"),
            "mvsplat_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("mvsplat"),
            "mvsplat_config_sha256": (
                worker.ready.get("hashes") or {}
            ).get("mvsplat_config"),
            "mtu3d_stage2_checkpoint_report": worker.ready.get(
                "checkpoint_report"
            ),
            "candidate_local_control_mode": worker.ready.get(
                "candidate_local_control_mode", "none"
            ),
            "point_source_mode": worker.ready.get("point_source_mode", "none"),
            "zplusm_runtime_used": worker.ready.get("zplusm_runtime_used"),
            "point_fusion_evidence_mode": worker.ready.get(
                "point_fusion_evidence_mode", "none"
            ),
            "wrong_scene_bank": worker.ready.get("wrong_scene_bank"),
            "minimum_forward_displacement_m": float(
                args.minimum_forward_displacement
            ),
            "collision_feedback_updates_occupancy": True,
            "collision_source": "habitat_sim.step_observations.collided",
            "initial_scan_uses_goal_category": False,
            "initial_scan_uses_goal_coordinates": False,
            "initial_scan_consumes_step_budget": True,
            "initial_scan_collects_multiview_rgbd": True,
            "initial_scan_builds_cumulative_point_cloud": True,
            "initial_scan_builds_native_mtu3d_3d_representation": True,
            "initial_scan_native_mtu3d_views": int(args.initial_scan_turns),
            "initial_scan_builds_zplusm_point_cloud": (
                worker.ready.get("point_source_mode") == "zplusm_reconstruction"
            ),
            "initial_scan_builds_raw_rgbd_point_cloud": (
                worker.ready.get("point_source_mode")
                == "raw_habitat_rgbd_accumulation"
            ),
            "initial_scan_geometry_update_requests": max(
                0, int(args.initial_scan_turns - args.zplusm_reconstruction_window + 1)
            ) if (
                policy == "nav3r_zplusm_mtu3d"
                or args.capture_training_root is not None
            ) else 0,
            "initial_scan_successful_point_updates": sum(
                int(
                    action.get("scan_update") is not None
                    and bool(action["scan_update"].get("point_branch_active"))
                    and (action["scan_update"].get("zplusm_runtime") or {}).get(
                        "zplusm_update_accepted"
                    ) is True
                )
                for action in action_trace[: args.initial_scan_turns]
            ),
            "initial_scan_successful_generic_point_updates": sum(
                int(
                    action.get("scan_update") is not None
                    and (action["scan_update"].get("zplusm_runtime") or {}).get(
                        "point_update_accepted"
                    ) is True
                )
                for action in action_trace[: args.initial_scan_turns]
            ),
            "initial_scan_rejected_point_updates": sum(
                int(
                    action.get("scan_update") is not None
                    and (action["scan_update"].get("zplusm_runtime") or {}).get(
                        "zplusm_update_accepted"
                    ) is False
                )
                for action in action_trace[: args.initial_scan_turns]
            ),
            "initial_scan_skipped_point_updates": sum(
                int(
                    action.get("scan_update") is not None
                    and bool(
                        (action["scan_update"].get("zplusm_runtime") or {}).get(
                            "zplusm_update_skipped", False
                        )
                    )
                )
                for action in action_trace[: args.initial_scan_turns]
            ),
            "zplusm_reconstruction_window_views": int(
                args.zplusm_reconstruction_window
            ),
            "zplusm_rejection_state_policy": args.zplusm_rejection_state_policy,
            "zplusm_navigation_update_schedule": (
                args.zplusm_navigation_update_schedule
            ),
            "navigation_step_budget": int(args.max_steps - args.initial_scan_turns),
            "online_redecision_every_primitive_step": False,
            "online_redecision_every_post_scan_primitive_step": False,
            "navigation_geometry_update_requests": sum(
                int(action.get("navigation_point_update") is not None)
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_point_map_commit_requests": sum(
                int(
                    action.get("navigation_point_update") is not None
                    and bool(
                        (
                            action.get("navigation_point_update_schedule") or {}
                        ).get("commit_point_map", True)
                    )
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_stream_state_advance_requests": sum(
                int(
                    action.get("navigation_point_update") is not None
                    and not bool(
                        (
                            action.get("navigation_point_update_schedule") or {}
                        ).get("commit_point_map", True)
                    )
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_geometry_updates_deferred": sum(
                int(
                    (action.get("navigation_point_update_schedule") or {}).get(
                        "reason"
                    )
                    in {
                        "deferred_until_translation",
                        "stream_state_advance_without_map_commit",
                    }
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_successful_point_updates": sum(
                int(
                    action.get("navigation_point_update") is not None
                    and bool(action["navigation_point_update"].get("point_branch_active"))
                    and (
                        action["navigation_point_update"].get("zplusm_runtime")
                        or {}
                    ).get("zplusm_update_accepted") is True
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_rejected_point_updates": sum(
                int(
                    action.get("navigation_point_update") is not None
                    and (
                        action["navigation_point_update"].get("zplusm_runtime")
                        or {}
                    ).get("zplusm_update_accepted") is False
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_skipped_point_updates": sum(
                int(
                    action.get("navigation_point_update") is not None
                    and bool(
                        (
                            action["navigation_point_update"].get(
                                "zplusm_runtime"
                            )
                            or {}
                        ).get("zplusm_update_skipped", False)
                    )
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "collisions": collision_count,
            "forward_actions": forward_count,
            "collision_per_action_rate": collision_count / max(len(action_trace), 1),
            "collision_per_forward_rate": collision_count / max(forward_count, 1),
            "runtime_seconds": float(time.perf_counter() - started),
            "video": str(video_path.resolve()),
            "official_goal_coordinates_passed_to_policy": False,
            "official_goal_coordinates_passed_to_low_level_controller": False,
            "simulator_observation_modalities": ["rgb", "depth"],
            "simulator_semantic_sensor_enabled": False,
            "semantic_scene_descriptor_used_by_policy": False,
            "semantic_scene_descriptor_used_by_evaluator": False,
            "task_goal_reference_source": (
                "official_vlnce_reference_path"
                if is_vlnce
                else "official_objectnav_episode_goals_by_category_view_points"
            ),
            "oracle_shortest_path_controller_used": True,
            "low_level_controller_is_oracle_navmesh_executor": True,
            "frontier_source": "online_rgbd_free_unknown_boundary",
            "low_level_controller": "Habitat GreedyGeodesicFollower",
            "decision_trace": decision_trace,
            "action_trace": action_trace,
        }
    finally:
        writer.close()
        sim.close()


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_nav3r_json_sanitize(dict(payload)), ensure_ascii=False, allow_nan=False) + "\n")


def read_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    return records


def mean(records: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(record[key]) for record in records]))


def bootstrap_interval(values: np.ndarray, *, seed: int, samples: int = 10_000) -> list[float]:
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(value) for value in np.percentile(means, [2.5, 97.5])]


def aggregate(output_root: Path, record_paths: list[Path], selection: list[dict[str, Any]]) -> dict[str, Any]:
    records = [record for record in read_records(record_paths) if record.get("status") == "complete"]
    if not records:
        raise RuntimeError("no complete records to aggregate")
    tasks = {str(record.get("task", "objectnav")) for record in records}
    if len(tasks) != 1:
        raise RuntimeError(f"mixed tasks cannot be aggregated: {sorted(tasks)}")
    task = next(iter(tasks))
    by_policy = {policy: [r for r in records if r["policy"] == policy] for policy in POLICIES}
    expected_ids = {item["identity_sha256"] for item in selection}
    for policy, values in by_policy.items():
        observed = {item["identity_sha256"] for item in values}
        if observed != expected_ids or len(values) != len(expected_ids):
            raise RuntimeError(f"{policy} pairing incomplete: {len(values)}/{len(expected_ids)}")
    indexed = {
        policy: {record["identity_sha256"]: record for record in values}
        for policy, values in by_policy.items()
    }
    metrics = (
        (
            "success",
            "spl",
            "oracle_success",
            "ndtw",
            "sdtw",
            "soft_spl",
            "final_dtg_m",
            "collision_per_action_rate",
        )
        if task == "vlnce"
        else (
            "success",
            "spl",
            "success_010m",
            "spl_010m",
            "success_025m",
            "spl_025m",
            "soft_spl",
            "final_dtg_m",
            "collision_per_action_rate",
        )
    )
    summary: dict[str, Any] = {
        "schema": (
            "nav3r-vlnce-r2r-mtu3d-ab/v30-ggf-candidate-local"
            if task == "vlnce"
            else "nav3r-hm3d-objectnav-mtu3d-ab/v26-ggf-candidate-local"
        ),
        "task": task,
        "status": "complete",
        "episode_count": len(selection),
        "paired": True,
        "policies": {},
        "paired_delta_nav3r_minus_baseline": {},
        "official_goal_coordinates_passed_to_policy": False,
        "official_goal_coordinates_passed_to_low_level_controller": False,
        "oracle_shortest_path_controller_used": True,
        "low_level_controller_is_oracle_navmesh_executor": True,
    }
    for policy, values in by_policy.items():
        summary["policies"][policy] = {
            "episode_count": len(values),
            **{key: mean(values, key) for key in metrics},
            "mean_initial_dtg_m": mean(values, "initial_dtg_m"),
            "mean_path_length_m": mean(values, "path_length_m"),
            "mean_steps": mean(values, "steps"),
            "mean_decisions": mean(values, "decision_count"),
            "collision_per_forward_rate": (
                sum(int(item["collisions"]) for item in values)
                / max(sum(int(item["forward_actions"]) for item in values), 1)
            ),
        }
    ordered_ids = [item["identity_sha256"] for item in selection]
    for offset, metric in enumerate(metrics):
        deltas = np.asarray(
            [
                float(indexed["nav3r_zplusm_mtu3d"][identity][metric])
                - float(indexed["mtu3d_baseline"][identity][metric])
                for identity in ordered_ids
            ],
            dtype=np.float64,
        )
        summary["paired_delta_nav3r_minus_baseline"][metric] = {
            "mean": float(deltas.mean()),
            "bootstrap_95_percent_ci": bootstrap_interval(deltas, seed=20260814 + offset),
            "wins": int((deltas > 1.0e-12).sum()),
            "ties": int((np.abs(deltas) <= 1.0e-12).sum()),
            "losses": int((deltas < -1.0e-12).sum()),
        }
    nav_decisions = [
        decision
        for record in by_policy["nav3r_zplusm_mtu3d"]
        for decision in record["decision_trace"]
    ]
    active = [
        decision
        for decision in nav_decisions
        if decision["details"].get("nav3r_point_branch_active")
    ]
    summary["nav3r_audit"] = {
        "decision_count": len(nav_decisions),
        "point_branch_active_count": len(active),
        "point_branch_active_rate": len(active) / max(len(nav_decisions), 1),
        "zplusm_error_count": sum(bool(item.get("zplusm_error")) for item in nav_decisions),
        "decision_argmax_equal_all": all(
            bool(item["details"].get("nav3r_decision_argmax_equal")) for item in active
        ),
        "decision_max_abs_delta": max(
            [float(item["details"].get("nav3r_decision_max_abs_delta", 0.0)) for item in active]
            or [0.0]
        ),
        "point_memory_append_enabled_any": any(
            bool(item["details"].get("ptv3_point_memory_append_enabled")) for item in active
        ),
        "point_decision_residual_enabled_any": any(
            bool(item["details"].get("ptv3_point_decision_residual_enabled")) for item in active
        ),
    }
    write_json(output_root / "summary.json", summary)
    flat_path = output_root / "episodes.csv"
    columns = [
        "task", "policy", "identity_sha256", "scene_id", "episode_id",
        "object_category", "instruction_text", "success", "spl",
        "oracle_success", "ndtw", "sdtw", "success_010m", "spl_010m",
        "success_025m", "spl_025m", "soft_spl", "initial_dtg_m", "final_dtg_m",
        "path_length_m", "steps", "decision_count", "collisions",
        "collision_per_action_rate", "runtime_seconds", "video",
    ]
    with flat_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("objectnav", "vlnce"), default="objectnav")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--indices", default="")
    parser.add_argument("--episode-count", type=int, default=12)
    parser.add_argument("--maximum-episodes-per-scene", type=int, default=1)
    parser.add_argument("--selection-seed", type=int, default=20260814)
    parser.add_argument(
        "--selection-candidates-per-category",
        type=int,
        default=0,
        help="deterministic pre-validation cap; zero validates the full candidate pool",
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--sensor-width", type=int, default=360)
    parser.add_argument("--sensor-height", type=int, default=640)
    parser.add_argument("--depth-sensor-width", type=int, default=0)
    parser.add_argument("--depth-sensor-height", type=int, default=0)
    parser.add_argument("--hfov-deg", type=float, default=42.0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--initial-scan-turns", type=int, default=0)
    parser.add_argument("--initial-scan-turn-degrees", type=float, default=15.0)
    parser.add_argument("--zplusm-reconstruction-window", type=int, default=2)
    parser.add_argument(
        "--zplusm-rejection-state-policy",
        choices=(
            "reset_recent_pair",
            "retain_rejected_state",
            "reset_last_accepted_anchor",
            "rollback_last_accepted_state",
            "reset_before_rotation_after_rejection",
        ),
        default="reset_recent_pair",
    )
    parser.add_argument(
        "--zplusm-navigation-update-schedule",
        choices=ZPLUSM_NAVIGATION_UPDATE_SCHEDULES,
        default="every_observation",
        help=(
            "every_observation preserves the historical protocol; "
            "defer_until_translation buffers pure-turn views and requests the "
            "next ZPlusM update only after successful forward translation; "
            "defer_commit_until_translation keeps Stream3R synchronized on "
            "turns but commits the cumulative point map only after translation"
        ),
    )
    parser.add_argument("--maximum-navmesh-snap-m", type=float, default=1.0e-4)
    parser.add_argument(
        "--maximum-navmesh-horizontal-snap-m",
        type=float,
        default=1.0e-4,
        help=(
            "maximum X-Z snap delta; vertical deltas are audited separately "
            "because Habitat is_navigable permits floor-height tolerance"
        ),
    )
    parser.add_argument("--navmesh-alignment-audit-m", type=float, default=1.0e-4)
    parser.add_argument(
        "--maximum-initial-scan-displacement-m", type=float, default=1.0e-4
    )
    parser.add_argument(
        "--decision-interval", type=int, default=0,
        help="deprecated; strict v5 requires 0 and uses waypoint commitment",
    )
    parser.add_argument("--observation-window", type=int, default=8)
    parser.add_argument("--success-distance", type=float, default=0.10)
    parser.add_argument("--object-stop-distance", type=float, default=0.75)
    parser.add_argument("--object-confirmations-required", type=int, default=2)
    parser.add_argument("--object-confirmation-radius", type=float, default=1.0)
    parser.add_argument("--move-forward-step", type=float, default=0.25)
    parser.add_argument("--minimum-forward-displacement", type=float, default=0.05)
    parser.add_argument("--navigation-turn-degrees", type=float, default=30.0)
    parser.add_argument("--turn-threshold-deg", type=float, default=15.0)
    parser.add_argument("--forward-clearance", type=float, default=0.35)
    parser.add_argument("--frontier-reached-distance", type=float, default=0.50)
    parser.add_argument("--visited-frontier-radius", type=float, default=0.80)
    parser.add_argument("--maximum-waypoint-actions", type=int, default=40)
    parser.add_argument("--maximum-waypoint-collisions", type=int, default=2)
    parser.add_argument("--maximum-nonprogress-actions", type=int, default=12)
    parser.add_argument("--maximum-alternating-turn-actions", type=int, default=6)
    parser.add_argument("--maximum-frontier-terminal-turns", type=int, default=6)
    parser.add_argument("--planner-lookahead", type=float, default=0.60)
    parser.add_argument(
        "--planner-subgoal-reached-distance", type=float, default=0.25
    )
    parser.add_argument("--planner-obstacle-inflation-cells", type=int, default=1)
    parser.add_argument("--object-terminal-stop-distance", type=float, default=0.35)
    parser.add_argument(
        "--object-stop-rule",
        choices=("waypoint", "geometric"),
        default="waypoint",
        help=(
            "waypoint: STOP after the navmesh follower reaches the snapped object "
            "waypoint and the object was re-confirmed (paper protocol). geometric: "
            "STOP as soon as the committed object target center is within "
            "--object-stop-radius-m (xz) and its grounding logit is >= "
            "--object-stop-min-logit; lower-logit targets keep the waypoint rule."
        ),
    )
    parser.add_argument("--object-stop-radius-m", type=float, default=1.25)
    parser.add_argument("--object-stop-radius-by-category", type=str, default="")
    parser.add_argument("--object-stop-min-logit", type=float, default=float("-inf"))
    parser.add_argument(
        "--object-confirmation-min-logit",
        type=float,
        default=None,
        help=(
            "If set, a waypoint-rule STOP whose selected object logit is below this "
            "value is vetoed once per object location: the location is suppressed, "
            "the model is re-queried, and its own ranked frontier fallback replaces "
            "re-picks of the suppressed object."
        ),
    )
    parser.add_argument("--object-confirmation-max-vetoes", type=int, default=1)
    parser.add_argument("--rejected-object-radius-m", type=float, default=1.0)
    parser.add_argument("--maximum-object-target-snap", type=float, default=1.00)
    parser.add_argument("--video-fps", type=float, default=6.0)
    parser.add_argument("--mtu3d-python", type=Path)
    parser.add_argument("--worker-script", type=Path)
    parser.add_argument("--mtu3d-root", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--stage2-checkpoint", type=Path)
    parser.add_argument(
        "--stage2-checkpoint-profile",
        choices=("ovon", "pretrain_all", "sg3d"),
        default="ovon",
        help=(
            "declared MTU3D Stage-2 checkpoint family; ovon is allowed to omit "
            "only the four text-goal input projection tensors, whereas "
            "pretrain_all must cover the complete frozen model"
        ),
    )
    parser.add_argument("--sonata-checkpoint", type=Path)
    parser.add_argument(
        "--vlnce-gt-path",
        type=Path,
        help="official split-specific R2R *_gt.json.gz used by nDTW",
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--adapter-report",
        type=Path,
        help="immutable train-heldout causal report required by v152/v170 adapters",
    )
    parser.add_argument(
        "--v170-fast-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v170 fast aggregate, forwarded "
            "fail-closed to the worker"
        ),
    )
    parser.add_argument(
        "--v171-fast-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v171 moderate aggregate, forwarded "
            "fail-closed to the worker"
        ),
    )
    parser.add_argument(
        "--v172-aggregate-report",
        type=Path,
        help=(
            "immutable passed v172 on-policy trust three-seed aggregate, "
            "forwarded unchanged to the MTU3D worker"
        ),
    )
    parser.add_argument(
        "--v178-aggregate-report",
        type=Path,
        help=(
            "immutable passed v178 early-quality three-seed aggregate, "
            "forwarded unchanged to the MTU3D worker"
        ),
    )
    parser.add_argument(
        "--v182-aggregate-report",
        type=Path,
        help=(
            "immutable passed v182 layer3-to-layer4 three-seed aggregate, "
            "forwarded unchanged to the MTU3D worker"
        ),
    )
    parser.add_argument(
        "--enable-v183-active-class-safe",
        action="store_true",
        help=(
            "deploy the accepted frozen v182 early-fusion branch through the "
            "held-out-train-selected v183 active-class safety arbitration"
        ),
    )
    parser.add_argument(
        "--v183-mechanism-report",
        type=Path,
        help="immutable v183 held-out-train mechanism analysis",
    )
    parser.add_argument(
        "--allow-v182b-bare-adapter",
        action="store_true",
        help=(
            "bare-frame program (2026-09-18): forward the v182b bare-reference-"
            "frame adapter admission to the MTU3D worker (no shared point-free "
            "task adapter anywhere); requires the Nav3R point policy, an adapter "
            "report and a v182 aggregate report, and forbids --task-adapter"
        ),
    )
    parser.add_argument(
        "--v182b-pipeline-smoke-only",
        action="store_true",
        help=(
            "bare-frame program: chain-smoke-only companion of "
            "--allow-v182b-bare-adapter (fixture reports admitted, numeric "
            "mechanism gates waived, acceptances stamped pipeline_smoke_only); "
            "requires --allow-v182b-bare-adapter and --allow-objectnav-chain-smoke"
        ),
    )
    parser.add_argument(
        "--allow-v182b-exploratory-provenance",
        action="store_true",
        help=(
            "bare-frame program (2026-09-19, NOT confirmatory): forward the "
            "exploratory best-seed provenance admission to the MTU3D worker "
            "(aggregate / mechanism report marked exploratory=true; efficacy gates "
            "waived and listed, integrity/binding checks kept; records carry "
            "exploratory_best_seed=true, confirmatory=false); requires "
            "--allow-v182b-bare-adapter"
        ),
    )
    parser.add_argument(
        "--allow-v175-bounded-source-pilot",
        action="store_true",
        help=(
            "Forward the strictly scoped always-open bounded v171-source "
            "two-episode ObjectNav direction pilot to the worker"
        ),
    )
    parser.add_argument(
        "--allow-v177-bounded-source-training-capture",
        action="store_true",
        help=(
            "Capture official-train states under the immutable v175 bounded "
            "source; requires training-cache capture and forbids val"
        ),
    )
    parser.add_argument(
        "--task-adapter",
        type=Path,
        help=(
            "optional frozen point-free ObjectNav task adapter; when supplied "
            "it is applied identically to the MTU3D baseline and every point arm"
        ),
    )
    parser.add_argument(
        "--candidate-local-control-mode",
        choices=(
            "none",
            "zero_point_evidence",
            "candidate_binding_shuffle",
            "ptv3_backbone_zero",
            "semantic_zero",
            "coordinate_shuffle",
            "semantic_shuffle",
            "pre_ptv3_coordinate_binding_shuffle",
            "pre_ptv3_axis_scramble",
            "raw_rgbd_ptv3",
            "wrong_scene_1",
            "wrong_scene_2",
            "wrong_scene_3",
        ),
        default="none",
        help="fixed causal ablation for Nav3R candidate-local evidence",
    )
    parser.add_argument(
        "--wrong-scene-bank",
        type=Path,
        help="official-train cache metadata for online wrong_scene_1/2/3 controls",
    )
    parser.add_argument(
        "--shared-counterfactual-audit-v152",
        action="store_true",
        help=(
            "audit correct, zero-point, and PTv3-zero logits inside one "
            "worker process and one immutable candidate snapshot"
        ),
    )
    parser.add_argument(
        "--allow-v166-exploratory-oof",
        action="store_true",
        help=(
            "allow a fold-specific v166 adapter only for an official-HM3D-train "
            "external-fold exploratory rollout; forwarded fail-closed to the worker"
        ),
    )
    parser.add_argument(
        "--allow-objectnav-chain-smoke",
        action="store_true",
        help=(
            "allow exactly one official-train ObjectNav episode to stop after 20 "
            "steps for implementation/video-chain auditing; never an efficacy run"
        ),
    )
    parser.add_argument("--fastsam-checkpoint", type=Path)
    parser.add_argument("--sonata-source", type=Path)
    parser.add_argument("--fastsam-source-parent", type=Path)
    parser.add_argument("--zplusm-weights", type=Path)
    parser.add_argument("--mvsplat-checkpoint", type=Path)
    parser.add_argument("--mvsplat-config", type=Path)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--torch-home", type=Path)
    parser.add_argument(
        "--capture-training-root",
        type=Path,
        help=(
            "optional remote-only root for pre-decision candidate-local caches; "
            "valid only for split=train; defaults to the frozen baseline and "
            "requires the explicit v171 flag for point-policy collection"
        ),
    )
    parser.add_argument(
        "--allow-v171-on-policy-training-capture",
        action="store_true",
        help=(
            "allow only a frozen, accepted v171 point policy to control an "
            "official-HM3D-train cache rollout; the teacher is still computed "
            "after each decision and never controls the trajectory"
        ),
    )
    parser.add_argument(
        "--teacher-object-distance",
        type=float,
        default=1.0,
        help="fixed train-only geodesic radius from a candidate to a goal viewpoint",
    )
    parser.add_argument(
        "--teacher-candidate-snap",
        type=float,
        default=1.0,
        help="maximum navmesh snap used only by the after-decision teacher",
    )
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument(
        "--selection-all-valid",
        action="store_true",
        help=(
            "with --selection-only, retain every reachable official episode "
            "after the declared scene/identity exclusions instead of drawing "
            "a category-balanced subset"
        ),
    )
    parser.add_argument("--selection-template", type=Path)
    parser.add_argument(
        "--exclude-selection", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--exclude-identity-selection",
        type=Path,
        action="append",
        default=[],
        help=(
            "exclude exact episode identities listed under an episodes array "
            "without excluding their scenes; used only to lock a fresh-episode "
            "panel when every public validation scene has historical exposure"
        ),
    )
    parser.add_argument(
        "--exclude-model-result", type=Path, action="append", default=[]
    )
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--record", type=Path, action="append", default=[])
    return parser.parse_args()


def require_runtime(args: argparse.Namespace) -> None:
    paths = (
        args.mtu3d_python, args.worker_script, args.mtu3d_root,
        args.stage1_checkpoint, args.stage2_checkpoint, args.sonata_checkpoint,
        args.adapter, args.fastsam_checkpoint, args.sonata_source,
        args.fastsam_source_parent, args.zplusm_weights, args.mvsplat_checkpoint,
        args.mvsplat_config, args.hf_home, args.torch_home,
    )
    if any(path is None for path in paths):
        raise ValueError("all MTU3D/Nav3R runtime paths are required")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing runtime paths: {missing}")
    if args.task_adapter is not None and not args.task_adapter.exists():
        raise FileNotFoundError(
            f"missing frozen ObjectNav task adapter: {args.task_adapter}"
        )
    if args.adapter_report is not None and not args.adapter_report.exists():
        raise FileNotFoundError(
            f"missing point-adapter training report: {args.adapter_report}"
        )
    if (
        args.v170_fast_aggregate_report is not None
        and not args.v170_fast_aggregate_report.exists()
    ):
        raise FileNotFoundError(
            "missing v170 fast aggregate report: "
            f"{args.v170_fast_aggregate_report}"
        )
    if (
        args.v171_fast_aggregate_report is not None
        and not args.v171_fast_aggregate_report.exists()
    ):
        raise FileNotFoundError(
            "missing v171 fast aggregate report: "
            f"{args.v171_fast_aggregate_report}"
        )
    if (
        args.v172_aggregate_report is not None
        and not args.v172_aggregate_report.exists()
    ):
        raise FileNotFoundError(
            "missing v172 aggregate report: "
            f"{args.v172_aggregate_report}"
        )


def parse_execution_indices(specification: str, selection_size: int) -> list[int]:
    """Parse comma-separated indices and inclusive A-B ranges fail-closed."""

    if not specification:
        return list(range(selection_size))
    indices: list[int] = []
    for raw_token in specification.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            fields = token.split("-", 1)
            if len(fields) != 2 or not all(field.strip() for field in fields):
                raise ValueError(f"invalid index range: {token}")
            start, end = (int(field) for field in fields)
            if end < start:
                raise ValueError(f"descending index range: {token}")
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(token))
    if not indices:
        raise ValueError("execution index specification is empty")
    if len(indices) != len(set(indices)):
        raise ValueError("execution indices contain duplicates")
    if any(index < 0 or index >= selection_size for index in indices):
        raise IndexError(
            f"execution index outside frozen selection of size {selection_size}"
        )
    return indices


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.selection_only:
        if args.task != "objectnav":
            raise ValueError(
                "VLN-CE selections are prepared by prepare_vlnce_selection.py"
            )
        excluded_development_scene_ids: set[str] = set()
        excluded_development_identity_ids: set[str] = set()
        excluded_model_scene_ids: set[str] = set()
        excluded_scene_ids: set[str] = set()
        excluded_identity_ids: set[str] = set()
        excluded_selection_sha256: list[str] = []
        excluded_identity_selection_sha256: list[str] = []
        excluded_identity_only_ids: set[str] = set()
        excluded_model_result_sha256: list[str] = []
        for exclusion_path in args.exclude_selection:
            exclusion = json.loads(exclusion_path.read_text(encoding="utf-8"))
            excluded_selection_sha256.append(sha256_file(exclusion_path))
            for item in exclusion["episodes"]:
                scene_id = str(item["scene_id"])
                identity = str(item["identity_sha256"])
                excluded_development_scene_ids.add(scene_id)
                excluded_development_identity_ids.add(identity)
                excluded_scene_ids.add(scene_id)
                excluded_identity_ids.add(identity)
        for exclusion_path in args.exclude_identity_selection:
            exclusion = json.loads(exclusion_path.read_text(encoding="utf-8"))
            excluded_identity_selection_sha256.append(
                sha256_file(exclusion_path)
            )
            for item in exclusion["episodes"]:
                identity = str(item["identity_sha256"])
                excluded_identity_only_ids.add(identity)
                excluded_identity_ids.add(identity)
        for model_result_path in args.exclude_model_result:
            model_result = json.loads(
                model_result_path.read_text(encoding="utf-8")
            )
            excluded_model_result_sha256.append(
                sha256_file(model_result_path)
            )
            for split_key in ("train_scenes", "validation_scenes"):
                for item in model_result.get(split_key, []):
                    scene_id = str(item["scene_id"])
                    excluded_model_scene_ids.add(scene_id)
                    excluded_scene_ids.add(scene_id)
        official_candidates = collect_official_episodes(
            args.dataset_root, args.split
        )
        official_candidates = [
            candidate
            for candidate in official_candidates
            if str(candidate["scene_id"]) not in excluded_scene_ids
            and str(candidate["identity_sha256"]) not in excluded_identity_ids
        ]
        candidates = balanced_candidates(
            official_candidates,
            seed=args.selection_seed,
        )
        if args.selection_candidates_per_category < 0:
            raise ValueError("selection-candidates-per-category must be non-negative")
        if args.selection_candidates_per_category:
            capped_counts: dict[str, int] = {}
            capped_candidates = []
            for candidate in candidates:
                category = str(candidate["object_category"])
                count = capped_counts.get(category, 0)
                if count >= args.selection_candidates_per_category:
                    continue
                capped_candidates.append(candidate)
                capped_counts[category] = count + 1
            candidates = capped_candidates
        selection_template_sha256 = None
        if args.selection_template is not None:
            template_payload = json.loads(
                args.selection_template.read_text(encoding="utf-8")
            )
            template_ids = [
                str(item["identity_sha256"])
                for item in template_payload["episodes"]
            ]
            by_identity = {
                str(item["identity_sha256"]): item for item in candidates
            }
            missing_template_ids = [
                identity for identity in template_ids if identity not in by_identity
            ]
            if missing_template_ids:
                raise RuntimeError(
                    f"selection template identities missing: {missing_template_ids}"
                )
            candidates = [dict(by_identity[identity]) for identity in template_ids]
            args.episode_count = len(candidates)
            selection_template_sha256 = sha256_file(args.selection_template)
        categories = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
        if args.maximum_episodes_per_scene < 1:
            raise ValueError("maximum-episodes-per-scene must be positive")
        if (
            not args.selection_all_valid
            and args.episode_count % len(categories) != 0
        ):
            raise ValueError(
                "episode-count must be divisible by the six official ObjectNav categories"
            )
        per_category = (
            None
            if args.selection_all_valid
            else args.episode_count // len(categories)
        )
        category_counts = {category: 0 for category in categories}
        selected_scenes: set[str] = set()
        selected_identity_ids: set[str] = set()
        scene_episode_counts: dict[str, int] = {}
        selection: list[dict[str, Any]] = []

        # Validate each HM3D scene in one simulator load. The official candidate
        # pool contains many episodes per scene; reloading the same GLB/navmesh
        # for every start is equivalent but needlessly slow. Selection below is
        # still performed in the original deterministic candidate order.
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for candidate in candidates:
            by_scene.setdefault(str(candidate["scene_id"]), []).append(candidate)
        valid_candidates: dict[str, dict[str, Any]] = {}
        ordered_scene_ids = sorted(by_scene)
        for scene_offset, scene_id in enumerate(ordered_scene_ids):
            print(
                json.dumps(
                    {
                        "type": "selection_scene_progress",
                        "scene_index": scene_offset,
                        "scene_count": len(ordered_scene_ids),
                        "scene_id": scene_id,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            scene_candidates = by_scene[scene_id]
            content = load_gzip_json(Path(scene_candidates[0]["content_path"]))
            scene, navmesh = resolve_scene_assets(args.scene_root, scene_id)
            sim = make_simulator(
                scene=scene, navmesh=navmesh, gpu_index=args.gpu_index,
                width=64, height=64, hfov_deg=args.hfov_deg,
            )
            goal_cache: dict[
                str, tuple[list[list[float]], list[float], list[float], list[bool]]
            ] = {}
            try:
                for candidate in scene_candidates:
                    episode = content["episodes"][int(candidate["episode_index"])]
                    start = np.asarray(episode["start_position"], dtype=np.float32)
                    snapped_start = np.asarray(
                        sim.pathfinder.snap_point(start), dtype=np.float32
                    )
                    start_snap_distance = float(
                        np.linalg.norm(snapped_start - start)
                    )
                    start_horizontal_snap_distance = horizontal_distance(
                        snapped_start, start
                    )
                    if (
                        not math.isfinite(start_snap_distance)
                        or start_snap_distance > args.maximum_navmesh_snap_m
                        or not math.isfinite(start_horizontal_snap_distance)
                        or start_horizontal_snap_distance
                        > args.maximum_navmesh_horizontal_snap_m
                        or not sim.pathfinder.is_navigable(start)
                    ):
                        continue
                    goal_key = str(
                        episode.get("goals_key")
                        or episode.get("object_category")
                    )
                    if goal_key not in goal_cache:
                        goals = episode_goal_positions(content, episode)
                        goal_snap_distances = [
                            float(
                                np.linalg.norm(
                                    np.asarray(
                                        sim.pathfinder.snap_point(
                                            np.asarray(goal, dtype=np.float32)
                                        ),
                                        dtype=np.float32,
                                    )
                                    - np.asarray(goal, dtype=np.float32)
                                )
                            )
                            for goal in goals
                        ]
                        goal_horizontal_snap_distances = [
                            horizontal_distance(
                                sim.pathfinder.snap_point(
                                    np.asarray(goal, dtype=np.float32)
                                ),
                                goal,
                            )
                            for goal in goals
                        ]
                        goal_navigable = [
                            bool(
                                sim.pathfinder.is_navigable(
                                    np.asarray(goal, dtype=np.float32)
                                )
                            )
                            for goal in goals
                        ]
                        goal_cache[goal_key] = (
                            goals,
                            goal_snap_distances,
                            goal_horizontal_snap_distances,
                            goal_navigable,
                        )
                    (
                        goals,
                        goal_snap_distances,
                        goal_horizontal_snap_distances,
                        goal_navigable,
                    ) = goal_cache[goal_key]
                    finite_goal_snap_distances = [
                        value
                        for value in goal_snap_distances
                        if math.isfinite(value)
                    ]
                    if not finite_goal_snap_distances or not any(goal_navigable):
                        continue
                    # Reachability is evaluator-only validity checking. Neither
                    # these goal coordinates nor this distance enters policy input.
                    distance = geodesic_distance(
                        sim.pathfinder, start, goals
                    )
                    if not math.isfinite(distance):
                        continue
                    validated = dict(candidate)
                    validated["runtime_initial_dtg_m_audit"] = distance
                    validated["start_navmesh_snap_distance_m_audit"] = (
                        start_snap_distance
                    )
                    validated[
                        "start_navmesh_horizontal_snap_distance_m_audit"
                    ] = start_horizontal_snap_distance
                    validated["goal_navmesh_snap_distance_max_m_audit"] = max(
                        finite_goal_snap_distances
                    )
                    validated["goal_navmesh_snap_distance_min_m_audit"] = min(
                        finite_goal_snap_distances
                    )
                    validated[
                        "goal_navmesh_horizontal_snap_distance_max_m_audit"
                    ] = max(goal_horizontal_snap_distances)
                    validated[
                        "goal_navmesh_horizontal_snap_distance_min_m_audit"
                    ] = min(goal_horizontal_snap_distances)
                    aligned_goal_viewpoint_count = sum(
                        int(
                            navigable
                            and math.isfinite(horizontal)
                            and horizontal <= args.navmesh_alignment_audit_m
                        )
                        for navigable, horizontal in zip(
                            goal_navigable, goal_horizontal_snap_distances
                        )
                    )
                    validated["official_goal_viewpoint_count_audit"] = len(goals)
                    validated[
                        "navmesh_aligned_official_goal_viewpoint_count_audit"
                    ] = aligned_goal_viewpoint_count
                    valid_candidates[str(candidate["identity_sha256"])] = validated
            finally:
                sim.close()

        if args.selection_all_valid:
            for candidate in candidates:
                validated = valid_candidates.get(
                    str(candidate["identity_sha256"])
                )
                if validated is None:
                    continue
                identity = str(validated["identity_sha256"])
                if identity in selected_identity_ids:
                    raise RuntimeError(
                        f"duplicate official episode identity: {identity}"
                    )
                scene_id = str(validated["scene_id"])
                category = str(validated["object_category"])
                selection.append(validated)
                selected_scenes.add(scene_id)
                selected_identity_ids.add(identity)
                scene_episode_counts[scene_id] = (
                    scene_episode_counts.get(scene_id, 0) + 1
                )
                category_counts[category] += 1
        else:
            for candidate in candidates:
                validated = valid_candidates.get(
                    str(candidate["identity_sha256"])
                )
                if validated is None:
                    continue
                category = str(validated["object_category"])
                if category_counts[category] >= per_category:
                    continue
                # One episode per scene prevents a few large scenes from dominating
                # this small, balanced audit set.
                if validated["scene_id"] in selected_scenes:
                    continue
                selection.append(validated)
                selected_scenes.add(str(validated["scene_id"]))
                selected_identity_ids.add(str(validated["identity_sha256"]))
                scene_episode_counts[str(validated["scene_id"])] = 1
                category_counts[category] += 1
                if len(selection) == args.episode_count:
                    break
        # Preserve the maximum possible scene diversity first.  If a fully
        # held-out category has fewer unique scenes than requested, backfill
        # with a distinct official episode from an already selected scene up
        # to the explicit cap.  No episode identity is ever repeated.
        if (
            not args.selection_all_valid
            and
            len(selection) < args.episode_count
            and args.maximum_episodes_per_scene > 1
        ):
            for candidate in candidates:
                validated = valid_candidates.get(
                    str(candidate["identity_sha256"])
                )
                if validated is None:
                    continue
                identity = str(validated["identity_sha256"])
                if identity in selected_identity_ids:
                    continue
                category = str(validated["object_category"])
                if category_counts[category] >= per_category:
                    continue
                scene_id = str(validated["scene_id"])
                scene_count = scene_episode_counts.get(scene_id, 0)
                if scene_count >= args.maximum_episodes_per_scene:
                    continue
                selection.append(validated)
                selected_scenes.add(scene_id)
                selected_identity_ids.add(identity)
                scene_episode_counts[scene_id] = scene_count + 1
                category_counts[category] += 1
                if len(selection) == args.episode_count:
                    break
        if (
            not args.selection_all_valid
            and len(selection) != args.episode_count
        ):
            raise RuntimeError(
                f"only {len(selection)} reachable held-out episodes selected; "
                f"category_counts={category_counts}"
            )
        payload = {
            "schema": (
                "nav3r-hm3d-objectnav-selection/v7-all-valid-heldout"
                if args.selection_all_valid
                else "nav3r-hm3d-objectnav-selection/v6-heldout-model"
            ),
            "dataset": "official HM3D ObjectNav-v2",
            "split": args.split,
            "seed": args.selection_seed,
            "episode_count": len(selection),
            "selection_mode": (
                "all_reachable_official_episodes_after_exclusions"
                if args.selection_all_valid
                else "balanced_fixed_count"
            ),
            "category_counts": category_counts,
            "unique_scene_count": len(selected_scenes),
            "maximum_episodes_per_scene": int(
                args.maximum_episodes_per_scene
            ),
            "requires_unique_scenes": bool(
                args.maximum_episodes_per_scene == 1
            ),
            "duplicate_scene_episode_count": (
                len(selection) - len(selected_scenes)
            ),
            "scene_episode_counts": dict(sorted(scene_episode_counts.items())),
            "uses_goal_coordinates_for_policy": False,
            "simulator_observation_modalities": ["rgb", "depth"],
            "simulator_semantic_sensor_enabled": False,
            "semantic_scene_descriptor_required": False,
            "maximum_navmesh_snap_m": float(args.maximum_navmesh_snap_m),
            "requires_start_on_navmesh": True,
            "requires_at_least_one_goal_viewpoint_on_navmesh": False,
            "filters_off_navmesh_goal_viewpoints_for_evaluation": False,
            "evaluation_uses_all_official_goal_viewpoints": True,
            "excluded_scene_ids": sorted(excluded_scene_ids),
            "excluded_identity_ids": sorted(excluded_identity_ids),
            "excluded_development_scene_ids": sorted(
                excluded_development_scene_ids
            ),
            "excluded_development_identity_ids": sorted(
                excluded_development_identity_ids
            ),
            "excluded_model_scene_ids": sorted(excluded_model_scene_ids),
            "excluded_selection_file_sha256": sorted(
                excluded_selection_sha256
            ),
            "excluded_identity_selection_file_sha256": sorted(
                excluded_identity_selection_sha256
            ),
            "excluded_identity_only_count": len(excluded_identity_only_ids),
            "excluded_model_result_file_sha256": sorted(
                excluded_model_result_sha256
            ),
            "development_scene_overlap_count": 0,
            "model_scene_overlap_count": 0,
            "selection_template_sha256": selection_template_sha256,
            "episodes": selection,
        }
        payload["selection_sha256"] = canonical_sha(payload)
        write_json(args.selection, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    selection = selection_payload["episodes"]
    if args.aggregate_only:
        summary = aggregate(args.output_root, args.record, selection)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    require_runtime(args)
    if args.policy is None:
        raise ValueError("--policy is required for episode execution")
    if args.policy == "mtu3d_baseline" and args.candidate_local_control_mode != "none":
        raise ValueError("candidate-local controls require policy=nav3r_zplusm_mtu3d")
    if args.allow_v166_exploratory_oof and (
        args.policy != "nav3r_zplusm_mtu3d" or args.split != "train"
    ):
        raise ValueError(
            "--allow-v166-exploratory-oof requires the Nav3R policy on split=train"
        )
    if (
        args.v170_fast_aggregate_report is not None
        and args.policy != "nav3r_zplusm_mtu3d"
    ):
        raise ValueError(
            "--v170-fast-aggregate-report requires the Nav3R point policy"
        )
    if (
        args.v171_fast_aggregate_report is not None
        and args.policy != "nav3r_zplusm_mtu3d"
    ):
        raise ValueError(
            "--v171-fast-aggregate-report requires the Nav3R point policy"
        )
    if (
        args.v172_aggregate_report is not None
        and args.policy != "nav3r_zplusm_mtu3d"
    ):
        raise ValueError(
            "--v172-aggregate-report requires the Nav3R point policy"
        )
    if (
        args.v178_aggregate_report is not None
        and args.policy != "nav3r_zplusm_mtu3d"
    ):
        raise ValueError(
            "--v178-aggregate-report requires the Nav3R point policy"
        )
    if (
        args.v182_aggregate_report is not None
        and args.policy != "nav3r_zplusm_mtu3d"
    ):
        raise ValueError(
            "--v182-aggregate-report requires the Nav3R point policy"
        )
    if args.enable_v183_active_class_safe and not (
        args.policy == "nav3r_zplusm_mtu3d"
        and args.v182_aggregate_report is not None
        and args.v183_mechanism_report is not None
    ):
        raise ValueError(
            "--enable-v183-active-class-safe requires the Nav3R point policy, "
            "v182 aggregate and v183 mechanism report"
        )
    if args.v183_mechanism_report is not None and not args.enable_v183_active_class_safe:
        raise ValueError(
            "--v183-mechanism-report requires --enable-v183-active-class-safe"
        )
    if args.allow_v182b_bare_adapter and not (
        args.policy == "nav3r_zplusm_mtu3d"
        and args.task_adapter is None
        and args.adapter_report is not None
        and args.v182_aggregate_report is not None
    ):
        raise ValueError(
            "--allow-v182b-bare-adapter requires the Nav3R point policy, an adapter "
            "report, a v182 aggregate report, and no --task-adapter"
        )
    if args.v182b_pipeline_smoke_only and not (
        args.allow_v182b_bare_adapter and args.allow_objectnav_chain_smoke
    ):
        raise ValueError(
            "--v182b-pipeline-smoke-only requires --allow-v182b-bare-adapter and "
            "--allow-objectnav-chain-smoke"
        )
    if args.allow_v182b_exploratory_provenance and not args.allow_v182b_bare_adapter:
        raise ValueError(
            "--allow-v182b-exploratory-provenance requires --allow-v182b-bare-adapter"
        )
    if args.allow_v175_bounded_source_pilot:
        pilot_indices = [
            part for part in str(args.indices or "").split(",") if part
        ]
        if not (
            args.task == "objectnav"
            and args.policy == "nav3r_zplusm_mtu3d"
            and args.split == "val"
            and args.max_steps == 500
            and len(pilot_indices) == 2
            and args.candidate_local_control_mode == "none"
            and args.v172_aggregate_report is None
        ):
            raise ValueError(
                "--allow-v175-bounded-source-pilot is restricted to exactly "
                "two ObjectNav val episodes, correct cloud, 500 steps, and no "
                "v172 aggregate"
            )
    if args.allow_v177_bounded_source_training_capture:
        if not (
            args.task == "objectnav"
            and args.policy == "nav3r_zplusm_mtu3d"
            and args.split == "train"
            and args.max_steps == 500
            and args.candidate_local_control_mode == "none"
            and args.v172_aggregate_report is None
            and args.adapter_report is not None
            and args.task_adapter is not None
            and args.capture_training_root is not None
            and not args.allow_v171_on_policy_training_capture
        ):
            raise ValueError(
                "--allow-v177-bounded-source-training-capture requires only "
                "official ObjectNav train, correct cloud, 500 steps, v172 source, "
                "shared task adapter, and causal cache capture"
            )
    if args.allow_objectnav_chain_smoke:
        smoke_indices = [part for part in str(args.indices or "").split(",") if part]
        if (
            args.task != "objectnav"
            or args.split != "train"
            or args.max_steps != 20
            or len(smoke_indices) != 1
            or args.initial_scan_turns != 12
        ):
            raise ValueError(
                "--allow-objectnav-chain-smoke is restricted to one official-train "
                "episode, 20 total steps, and the unchanged 12-turn initial scan"
            )
    wrong_scene_mode = args.candidate_local_control_mode.startswith("wrong_scene_")
    if wrong_scene_mode:
        if args.wrong_scene_bank is None or not args.wrong_scene_bank.is_file():
            raise FileNotFoundError(
                "wrong_scene_1/2/3 requires an existing --wrong-scene-bank"
            )
    elif args.wrong_scene_bank is not None:
        raise ValueError("--wrong-scene-bank is valid only for wrong_scene_1/2/3")
    if args.capture_training_root is not None:
        if args.split != "train":
            raise ValueError(
                "causal cache capture is allowed only on the official train split"
            )
        if args.allow_v171_on_policy_training_capture:
            if not (
                args.policy == "nav3r_zplusm_mtu3d"
                and args.candidate_local_control_mode == "none"
                and args.adapter_report is not None
                and args.v171_fast_aggregate_report is not None
                and args.task_adapter is not None
            ):
                raise ValueError(
                    "v171 on-policy capture requires the unmodified Nav3R policy, "
                    "adapter report, accepted v171 aggregate, and shared task adapter"
                )
        elif args.allow_v177_bounded_source_training_capture:
            if not (
                args.policy == "nav3r_zplusm_mtu3d"
                and args.candidate_local_control_mode == "none"
                and args.adapter_report is not None
                and args.task_adapter is not None
                and args.v172_aggregate_report is None
            ):
                raise ValueError(
                    "v177 bounded-source capture requires the unmodified Nav3R "
                    "policy, immutable v172 report, and shared task adapter"
                )
        elif args.policy != "mtu3d_baseline":
            raise ValueError(
                "point-policy cache capture requires the explicit v171 on-policy flag"
            )
        if args.teacher_object_distance <= 0 or args.teacher_candidate_snap <= 0:
            raise ValueError("teacher distance and candidate snap must be positive")
        args.capture_training_root = args.capture_training_root.resolve()
        (args.capture_training_root / "decision_caches").mkdir(
            parents=True, exist_ok=True
        )
    elif (
        args.allow_v171_on_policy_training_capture
        or args.allow_v177_bounded_source_training_capture
    ):
        raise ValueError(
            "point-policy on-policy capture requires --capture-training-root"
        )
    if args.task == "objectnav":
        if args.stage2_checkpoint_profile != "ovon":
            raise ValueError("ObjectNav requires checkpoint profile ovon")
        if (args.sensor_width, args.sensor_height) != (360, 640):
            raise ValueError(
                "strict MTU3D ObjectNav alignment requires a 360x640 RGB-D camera"
            )
        if args.depth_sensor_width or args.depth_sensor_height:
            raise ValueError("ObjectNav uses the RGB sensor resolution for depth")
        if not math.isclose(args.hfov_deg, 42.0, abs_tol=1.0e-9):
            raise ValueError("strict ObjectNav-v2 alignment requires hfov=42 degrees")
        if args.max_steps != 500 and not args.allow_objectnav_chain_smoke:
            raise ValueError(
                "strict MTU3D/ObjectNav alignment requires 500 maximum steps"
            )
    else:
        if args.stage2_checkpoint_profile not in {"pretrain_all", "sg3d"}:
            raise ValueError(
                "VLN-CE requires checkpoint profile pretrain_all or sg3d"
            )
        if args.vlnce_gt_path is None or not args.vlnce_gt_path.is_file():
            raise FileNotFoundError(
                "VLN-CE requires the official split-specific *_gt.json.gz"
            )
        if (args.sensor_width, args.sensor_height) != (224, 224):
            raise ValueError("strict VLN-CE alignment requires RGB 224x224")
        if (args.depth_sensor_width, args.depth_sensor_height) != (256, 256):
            raise ValueError("strict VLN-CE alignment requires depth 256x256")
        if not math.isclose(args.hfov_deg, 90.0, abs_tol=1.0e-9):
            raise ValueError("strict VLN-CE alignment requires hfov=90 degrees")
        if not math.isclose(args.success_distance, 3.0, abs_tol=1.0e-9):
            raise ValueError("strict VLN-CE alignment requires success distance 3 m")
        if args.max_steps != 500:
            raise ValueError("strict VLN-CE alignment requires 500 maximum steps")
        if not math.isclose(args.navigation_turn_degrees, 15.0, abs_tol=1.0e-9):
            raise ValueError("strict VLN-CE alignment requires 15-degree turns")
    if args.task == "objectnav" and args.vlnce_gt_path is not None:
        raise ValueError("--vlnce-gt-path is valid only for task=vlnce")
    if not 0 <= args.initial_scan_turns < args.max_steps:
        raise ValueError("initial-scan-turns must be in [0, max-steps)")
    if args.initial_scan_turn_degrees <= 0:
        raise ValueError("initial-scan-turn-degrees must be positive")
    if args.initial_scan_turns and not math.isclose(
        args.initial_scan_turns * args.initial_scan_turn_degrees,
        360.0,
        abs_tol=1.0e-6,
    ):
        raise ValueError("initial scan must complete exactly 360 degrees")
    if not 2 <= args.zplusm_reconstruction_window <= args.observation_window:
        raise ValueError(
            "zplusm-reconstruction-window must be in [2, observation-window]"
        )
    if args.maximum_navmesh_snap_m < 0:
        raise ValueError("maximum-navmesh-snap-m must be non-negative")
    if min(
        args.navmesh_alignment_audit_m,
        args.maximum_initial_scan_displacement_m,
    ) < 0:
        raise ValueError("navmesh/scan audit distances must be non-negative")
    if args.decision_interval != 0:
        raise ValueError(
            "strict waypoint-commitment protocol requires --decision-interval 0"
        )
    if min(
        args.maximum_waypoint_actions,
        args.maximum_waypoint_collisions,
        args.maximum_nonprogress_actions,
        args.maximum_alternating_turn_actions,
        args.maximum_frontier_terminal_turns,
    ) < 1:
        raise ValueError("waypoint commitment limits must be positive")
    if args.planner_subgoal_reached_distance <= 0:
        raise ValueError("planner subgoal reached distance must be positive")
    if args.visited_frontier_radius <= 0:
        raise ValueError("visited-frontier-radius must be positive")
    if args.planner_obstacle_inflation_cells < 0:
        raise ValueError("planner obstacle inflation must be non-negative")
    if args.navigation_turn_degrees <= 0:
        raise ValueError("navigation turn degrees must be positive")
    if not 0 < args.minimum_forward_displacement <= args.move_forward_step:
        raise ValueError(
            "minimum forward displacement must be in (0, move-forward-step]"
        )
    if args.turn_threshold_deg < 0.5 * args.navigation_turn_degrees:
        raise ValueError(
            "turn threshold must be at least half the discrete navigation turn "
            "quantum to prevent left/right limit cycles"
        )
    if (
        args.object_confirmations_required < 1
        or args.object_confirmation_radius <= 0
    ):
        raise ValueError("object confirmation settings must be positive")
    if args.object_stop_radius_m <= 0 or args.rejected_object_radius_m <= 0:
        raise ValueError("object stop / rejected-object radii must be positive")
    if args.object_confirmation_max_vetoes < 1:
        raise ValueError("object confirmation max vetoes must be positive")
    args.object_stop_radius_map = parse_radius_by_category(
        args.object_stop_radius_by_category
    )
    indices = parse_execution_indices(args.indices, len(selection))
    vlnce_gt = (
        load_gzip_json(args.vlnce_gt_path)
        if args.task == "vlnce" and args.vlnce_gt_path is not None
        else None
    )
    worker = MTU3DWorker(
        args, args.policy, Path(os.environ["NAV3R_NAVFIX_REQUEST_ROOT"]) / f"{args.policy}_{os.getpid()}"
    )
    provenance_path = args.output_root / f"provenance_{args.policy}_{os.getpid()}.json"
    write_json(
        provenance_path,
        {
            "protocol_schema": (
                "nav3r-vlnce-r2r-mtu3d-ab/v30-ggf-candidate-local"
                if args.task == "vlnce"
                else "nav3r-hm3d-objectnav-mtu3d-ab/v26-ggf-candidate-local"
            ),
            "task": args.task,
            "worker_ready": worker.ready,
            "selection_sha256": selection_payload["selection_sha256"],
            "policy": args.policy,
            "navigation_backbone_scope": (
                "official MTU3D "
                + (
                    "stage2-fine-tune-sg3d"
                    if args.stage2_checkpoint_profile == "sg3d"
                    else "stage2-pretrain-all"
                )
                + " text-goal checkpoint"
                if args.task == "vlnce"
                else "official MTU3D stage2-fine-tune-ovon text-goal checkpoint"
            ),
            "official_goal_coordinates_passed_to_policy": False,
            "official_goal_coordinates_passed_to_low_level_controller": False,
            "simulator_observation_modalities": ["rgb", "depth"],
            "simulator_semantic_sensor_enabled": False,
            "semantic_scene_descriptor_used_by_policy": False,
            "semantic_scene_descriptor_used_by_evaluator": False,
            "task_goal_reference_source": (
                "official_vlnce_reference_path"
                if args.task == "vlnce"
                else "official_objectnav_episode_goals_by_category_view_points"
            ),
            "oracle_shortest_path_controller_used": True,
            "low_level_controller_is_oracle_navmesh_executor": True,
            "habitat_challenge_tag": (
                "VLN-CE R2R" if args.task == "vlnce" else "challenge-2023"
            ),
            "distance_to": "POINT" if args.task == "vlnce" else "VIEW_POINTS",
            "success_distance_m": float(args.success_distance),
            "vlnce_ndtw_method": (
                "fastdtw_official_default" if args.task == "vlnce" else None
            ),
            "vlnce_ndtw_gt_path": (
                str(args.vlnce_gt_path.resolve())
                if args.task == "vlnce" and args.vlnce_gt_path is not None
                else None
            ),
            "vlnce_ndtw_gt_sha256": (
                sha256_file(args.vlnce_gt_path)
                if args.task == "vlnce" and args.vlnce_gt_path is not None
                else None
            ),
            "evaluation_uses_all_official_goal_viewpoints": True,
            "decision_interval_steps": None,
            "waypoint_commitment_enabled": True,
            "maximum_waypoint_actions": int(args.maximum_waypoint_actions),
            "maximum_waypoint_collisions": int(args.maximum_waypoint_collisions),
            "maximum_nonprogress_actions": int(args.maximum_nonprogress_actions),
            "maximum_alternating_turn_actions": int(
                args.maximum_alternating_turn_actions
            ),
            "low_level_planner": (
                "Habitat GreedyGeodesicFollower on navmesh; input is only the "
                "model-selected waypoint snapped to the current agent island"
            ),
            "planner_subgoal_commitment_enabled": False,
            "planner_subgoal_reached_distance_m": float(
                args.planner_subgoal_reached_distance
            ),
            "planner_obstacle_inflation_cells": int(
                args.planner_obstacle_inflation_cells
            ),
            "failed_object_waypoint_recovery": (
                "model_ranked_sensor_frontier_after_stall"
            ),
            "failed_object_recovery_uses_goal_coordinates": False,
            "failed_object_recovery_uses_navmesh": False,
            "frontier_memory_exhaustion_recovery": (
                "recycle_sensor_frontier_pool"
            ),
            "frontier_terminal_escape": "bounded_depth_scan_then_clear_forward",
            "empty_stage1_rgbd_handling": (
                "reuse_accumulated_object_memory_and_current_sensor_frontiers"
            ),
            "maximum_frontier_terminal_turns": int(
                args.maximum_frontier_terminal_turns
            ),
            "object_confirmations_required_before_stop": int(
                args.object_confirmations_required
            ),
            "object_confirmation_radius_m": float(
                args.object_confirmation_radius
            ),
            "object_confirmation_uses_oracle_semantics": False,
            "stop_rule_v1": {
                "object_stop_rule": str(args.object_stop_rule),
                "object_stop_radius_m": float(args.object_stop_radius_m),
                "object_stop_radius_by_category": dict(args.object_stop_radius_map),
                "object_stop_min_logit": (
                    float(args.object_stop_min_logit)
                    if math.isfinite(args.object_stop_min_logit)
                    else None
                ),
                "object_confirmation_min_logit": (
                    None
                    if args.object_confirmation_min_logit is None
                    else float(args.object_confirmation_min_logit)
                ),
                "object_confirmation_max_vetoes": int(
                    args.object_confirmation_max_vetoes
                ),
                "rejected_object_radius_m": float(args.rejected_object_radius_m),
                "uses_goal_coordinates": False,
                "uses_semantic_labels": False,
            },
            "initial_scan_steps": int(args.initial_scan_turns),
            "initial_scan_action": "TURN_LEFT",
            "initial_scan_turn_degrees": float(args.initial_scan_turn_degrees),
            "initial_scan_full_rotation_degrees": (
                float(args.initial_scan_turn_degrees) * int(args.initial_scan_turns)
            ),
            "navigation_turn_degrees": float(args.navigation_turn_degrees),
            "turn_threshold_degrees": float(args.turn_threshold_deg),
            "move_forward_step_m": float(args.move_forward_step),
            "sensor_resolution": [int(args.sensor_height), int(args.sensor_width)],
            "depth_sensor_resolution": [
                int(
                    args.depth_sensor_height
                    if args.depth_sensor_height > 0
                    else args.sensor_height
                ),
                int(
                    args.depth_sensor_width
                    if args.depth_sensor_width > 0
                    else args.sensor_width
                ),
            ],
            "sensor_hfov_degrees": float(args.hfov_deg),
            "sensor_height_m": 1.31,
            "depth_range_m": [0.01, 1000.0],
            "depth_range_semantics": "habitat-sim render clip planes (defaults); per-simulator read-back in nav3r depth audit",
            "agent_height_m": 1.41,
            "agent_radius_m": 0.17,
            "allow_sliding": args.task == "vlnce",
            "minimum_forward_displacement_m": float(
                args.minimum_forward_displacement
            ),
            "collision_feedback_updates_occupancy": True,
            "collision_recovery_uses_oracle": False,
            "initial_scan_uses_goal_category": False,
            "initial_scan_uses_goal_coordinates": False,
            "initial_scan_consumes_step_budget": True,
            "initial_scan_collects_multiview_rgbd": True,
            "initial_scan_builds_cumulative_point_cloud": True,
            "initial_scan_builds_native_mtu3d_3d_representation": True,
            "initial_scan_native_mtu3d_views": int(args.initial_scan_turns),
            "initial_scan_builds_zplusm_point_cloud": (
                worker.ready.get("point_source_mode") == "zplusm_reconstruction"
            ),
            "initial_scan_builds_raw_rgbd_point_cloud": (
                worker.ready.get("point_source_mode")
                == "raw_habitat_rgbd_accumulation"
            ),
            "point_source_mode": worker.ready.get("point_source_mode", "none"),
            "zplusm_runtime_used": worker.ready.get("zplusm_runtime_used"),
            "point_fusion_evidence_mode": worker.ready.get(
                "point_fusion_evidence_mode", "none"
            ),
            "wrong_scene_bank": worker.ready.get("wrong_scene_bank"),
            "initial_scan_geometry_update_requests": max(
                0, int(args.initial_scan_turns - args.zplusm_reconstruction_window + 1)
            ) if (
                args.policy == "nav3r_zplusm_mtu3d"
                or args.capture_training_root is not None
            ) else 0,
            "zplusm_reconstruction_window_views": int(
                args.zplusm_reconstruction_window
            ),
            "zplusm_rejection_state_policy": args.zplusm_rejection_state_policy,
            "zplusm_navigation_update_schedule": (
                args.zplusm_navigation_update_schedule
            ),
            "navigation_step_budget": int(args.max_steps - args.initial_scan_turns),
            "navigation_point_cloud_update_every_observation": (
                (
                    args.policy == "nav3r_zplusm_mtu3d"
                    or args.capture_training_root is not None
                )
                and args.zplusm_navigation_update_schedule == "every_observation"
            ),
            "navigation_point_cloud_deferred_views_retained": True,
            "online_redecision_every_primitive_step": False,
            "online_redecision_every_post_scan_primitive_step": False,
        },
    )
    record_path = args.output_root / f"records_{args.policy}_{os.getpid()}.jsonl"
    try:
        for index in indices:
            record = run_episode(
                args=args,
                selected=selection[index],
                policy=args.policy,
                worker=worker,
                video_root=args.output_root / "videos",
                vlnce_gt=vlnce_gt,
            )
            append_jsonl(record_path, record)
            print(
                json.dumps(
                    {
                        "index": index,
                        "policy": args.policy,
                        "success": record["success"],
                        "spl": record["spl"],
                        "final_dtg_m": record["final_dtg_m"],
                        "record": str(record_path),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
