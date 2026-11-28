"""CPU-only checks for the v1.1 files (label_v3_1.py, gt_cloud_v2_1.py, run_und_capture_v1_1.py).  No simulator is created.
Run with the habitat39 python:  CUDA_VISIBLE_DEVICES= python test_und_cpu_v1_1.py   (writes tests_out/test_report_v1_1.json)"""
import ast
import difflib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
REPORT = {}


def changed(a, b):
    d = [l for l in difflib.unified_diff((P / a).read_text().splitlines(), (P / b).read_text().splitlines(), lineterm="", n=0)
         if not l.startswith(("---", "+++", "@@"))]
    return sum(l.startswith("-") for l in d), sum(l.startswith("+") for l in d)


def main():
    for a, b in (("label_v3.py", "label_v3_1.py"), ("gt_cloud_v2.py", "gt_cloud_v2_1.py"), ("run_und_capture_v1.py", "run_und_capture_v1_1.py")):
        REPORT[f"diff {a} -> {b} (removed, added)"] = changed(a, b)
        ast.parse((P / b).read_text())
    import habitat_sim  # noqa: F401  (habitat39 env)
    import label_v3_1
    import gt_cloud_v2_1
    assert gt_cloud_v2_1.label_v3 is label_v3_1 and label_v3_1.cfg()["schema"] == "nav3r-und-route-package-config/v1.1"
    v2, lhs, _ = label_v3_1.v2_modules()
    label_v3_1.semantic_config()
    try:
        label_v3_1.make_v3("x", "y", {}, rgb=False)
        raise SystemError("rgb=False accepted")
    except ValueError:
        pass
    src = (P / "gt_cloud_v2_1.py").read_text()
    sem_lines = [l for l in src.splitlines() if "SensorType.SEMANTIC" in l and not l.strip().startswith("#")]
    assert sem_lines and all("SensorType.COLOR" in l for l in sem_lines), sem_lines
    assert 'pose_uuid = "rgb"' in src and "rgb=False" not in src.split('"""', 2)[2]
    import run_und_capture_v1_1 as s
    c = s.cfg()
    s.verify_pins(c)
    v1 = json.loads((P / "package_config.json").read_text())
    assert c["arms"] == v1["arms"] and c["code_sha256"]["package_config.json"] == s.sha(P / "package_config.json")
    assert c["und"]["label_out"] == "semantic_evaluation_v3_1" and c["und"]["gt_out"] == "gt_clouds_v2_1"
    out, env, text, _, _ = s.config("und_route", 4, "dry_never_launched", "smoke64", P / "tests_out" / "never")
    assert not out.exists() and "NAV3R_TEACHER_PATH" not in env and env["OBJECTNAV_V26_MAX_STEPS"] == "64"
    for k in ("und_runner_entry_v1.py", "und_capture_worker_entry_v1.py", "und_support.py"):
        assert c["code_sha256"][k] == v1["code_sha256"][k], k
    REPORT["status"] = "all passed"


if __name__ == "__main__":
    try:
        main()
    finally:
        (P / "tests_out").mkdir(exist_ok=True)
        (P / "tests_out" / "test_report_v1_1.json").write_text(json.dumps(REPORT, indent=1))
        print(json.dumps(REPORT, indent=1))
