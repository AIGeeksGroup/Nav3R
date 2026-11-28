"""Navmesh-protocol fix (user 2026-10-05: "导航修正重跑吧"): runtime patch of the UNCHANGED deployed episode runner
(staging/memory_fix_20260921/code/scripts/run_mtu3d_objectnav_ab.py), launched by run_objectnav_v26_eval_h100.sh in
place of the runner itself (the scheduler swaps the exec line).  Patches, all asserted to apply exactly once:
  (1) make_simulator: after the Simulator has loaded the shipped <scene>.basis.navmesh, re-bake the navmesh exactly as
      MTU3D's own HabitatSimulator wrapper does (common/embodied_utils/simulator.py + configs/habitat/goat_sim_config.yaml):
      NavMeshSettings.set_defaults() + agent_height 1.41, agent_radius 0.17, agent_max_climb 0.10, cell_height 0.05.
      This is the navmesh the objectnav_hm3d_v2 episodes were generated on (bare_navmesh_offset_20261004_r1: 983/983
      starts and 100% of viewpoints within 1 cm, geodesic 100% within 2 cm).  The settings are asserted after the bake
      and one audit row per simulator (scene, settings, area, vertex fingerprint) is appended to NAV3R_NAVFIX_AUDIT_PATH;
      the scheduler checks every fingerprint against the offline bake of the same scene.
  (2) video: the imageio H.264 writer is replaced by a null writer (frames are still produced, nothing is written) --
      records only, to save disk; the record keeps the would-be video path.
  (3) v2 (I/O only, ADDENDUM_NAVFIX_IO_ZH.md): the transient runner<->worker request/response npz files go to
      NAV3R_NAVFIX_REQUEST_ROOT (/dev/shm) instead of <run>/rollout/requests (a smoke shard died with ENOSPC while the
      shared disk was momentarily full); the worker stderr log moves to the run's rollout dir so it persists.
Everything else (policy, sensors, actions, stop rules, step budget, success definition) is untouched."""
import hashlib
import json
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
assert os.environ.get("NAV3R_NAVFIX_REQUEST_ROOT", "").startswith("/dev/shm/")
text = source.read_text()


def patch(anchor, new):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:80])
    text = text.replace(anchor, new)


# (0) helpers right after the imports
patch("import numpy as np\n", '''import numpy as np


NAVFIX_SETTINGS = %s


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


class _NavfixNullWriter:
    """records-only run: frames are produced exactly as before but no video file is written"""
    def append_data(self, *a, **k):
        return None

    def close(self):
        return None
''' % json.dumps(SETTINGS))

# (1) re-bake right after the shipped navmesh is loaded
patch('''        raise RuntimeError(f"could not load navmesh {navmesh}")
    return sim
''', '''        raise RuntimeError(f"could not load navmesh {navmesh}")
    _navfix_rebake(sim, scene)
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

sys.argv[0] = str(source)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
