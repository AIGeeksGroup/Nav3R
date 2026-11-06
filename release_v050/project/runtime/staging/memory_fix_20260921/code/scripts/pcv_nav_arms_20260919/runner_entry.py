"""pcv nav-arm runner wrapper: the only place official goal coordinates can reach the policy.

Same in-memory, sha-pinned patch discipline as worker_entry.py (scripts/run_mtu3d_objectnav_ab.py is
pre-existing, byte-pinned by the finished E5X panel, and must not be rewritten on disk).

Three things change, and only under an arm whose spec says oracle=true:
  1. a helper `pcv_goal_instance_centers(content, episode)` is injected.  It returns the official
     goal INSTANCE CENTERS (goal["position"], HM3D world [x, y, z]) for the episode's category,
     resolved from content["goals_by_category"] exactly the way episode_goal_positions resolves its
     key -- note that episode_goal_positions itself returns goal VIEWPOINTS, which is the teacher's
     navigation notion and NOT what the oracle grounding rule needs.
  2. the per-episode centers are bound right after official_goals, and the decide request carries a
     NEW, explicitly named field `pcv_oracle_goal_instance_positions_world`.  A non-oracle arm never
     adds the field, and worker_entry.py asserts its absence.
  3. every record and the run summary carry official_goal_coordinates_passed_to_policy=true,
     oracle=true, pcv_cheating_upper_bound=true and the arm name, so no downstream analysis can mix
     these records with honest ones by accident.  _to_low_level_controller stays false: the
     GreedyGeodesicFollower is untouched.

scripts/bare_frame_package/record_checks.py asserts official_goal_coordinates_passed_to_policy is
False and will therefore REFUSE these records by design; record_checks.py in this package is the
oracle-aware checker that must be used instead.
"""
import hashlib
import json
import os
import sys
from pathlib import Path


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text())
C = Path(CFG["code_root"])
source = C / "scripts/run_mtu3d_objectnav_ab.py"
assert _sha(source) == CFG["code_sha256"]["scripts/run_mtu3d_objectnav_ab.py"], "runner source pin mismatch"
ARM = os.environ["NAV3R_PCV_ARM"]
SPEC = json.loads(os.environ["NAV3R_PCV_ARM_SPEC"])
assert SPEC == CFG["arms"][ARM] and SPEC["runs"] is True
ORACLE = bool(SPEC["oracle"])
if ORACLE:
    assert CFG["allow_oracle_cheating_arm"] is True
    assert os.environ.get("NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM") == "1", \
        "an oracle arm requires NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM=1 (--allow-oracle-cheating-arm)"
sys.path.insert(0, str(C))
text = source.read_text()

header = "def episode_goal_positions(\n"
assert text.count(header) == 1
text = text.replace(header, '''PCV_ARM = __import__("os").environ["NAV3R_PCV_ARM"]
PCV_SPEC = __import__("json").loads(__import__("os").environ["NAV3R_PCV_ARM_SPEC"])
PCV_ORACLE = bool(PCV_SPEC["oracle"])
PCV_STATE = {"goal_instance_centers": None}


def pcv_goal_instance_centers(content, episode):
    """Official goal-instance CENTERS for this episode's category, HM3D world [x, y, z].

    HM3D ObjectNav-v2 stores no bounding box for a goal instance: a goal record has only
    `position`, `view_points`, `object_id`, `object_name` (radius is None).  The oracle rule can
    therefore only use the instance center plus the CANDIDATE's own box.
    """
    raw = episode.get("goals")
    if not raw:
        by_category = content.get("goals_by_category", {})
        key = episode.get("goals_key")
        if key in by_category:
            raw = by_category[key]
        else:
            category = str(episode["object_category"])
            matches = [v for k, v in by_category.items()
                       if k == category or k.endswith("_" + category)]
            if len(matches) != 1:
                raise RuntimeError(f"cannot resolve official goal instances for {category}")
            raw = matches[0]
    centers = [[float(c) for c in goal["position"]] for goal in (raw or [])]
    if not centers:
        raise RuntimeError("episode has no official goal instances")
    return centers


''' + header)

bind = "        official_goals = episode_goal_positions(content, episode)\n"
assert text.count(bind) == 1
text = text.replace(bind, bind + '''        PCV_STATE["goal_instance_centers"] = (
            pcv_goal_instance_centers(content, episode) if PCV_ORACLE else None
        )
''')

request_end = '                    "update_geometry": bool(update_geometry),\n                }\n'
assert text.count(request_end) == 1
text = text.replace(request_end, request_end + '''            if PCV_ORACLE:
                assert PCV_STATE["goal_instance_centers"], "oracle arm: goal instances not bound"
                request["pcv_oracle_goal_instance_positions_world"] = PCV_STATE["goal_instance_centers"]
''')

flag = '"official_goal_coordinates_passed_to_policy": False,'
assert text.count(flag) == 3, text.count(flag)
text = text.replace(flag, '"official_goal_coordinates_passed_to_policy": PCV_ORACLE, '
                          '"oracle": PCV_ORACLE, "pcv_arm": PCV_ARM, '
                          '"pcv_cheating_upper_bound": PCV_ORACLE, "pcv_confirmatory": False, '
                          '"pcv_arm_spec": PCV_SPEC,')

used = '"goal_coordinates_used": False,'
assert text.count(used) == 1
text = text.replace(used, '"goal_coordinates_used": PCV_ORACLE,')

dump = os.environ.get("NAV3R_PCV_PATCHED_RUNNER_PATH")
if dump:
    Path(dump).write_text(text)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
