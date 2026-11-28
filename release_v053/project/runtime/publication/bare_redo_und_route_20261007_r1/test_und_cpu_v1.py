"""CPU-only build tests for the UND route package (2026-10-07, build-und).  No GPU, no habitat simulator, no capture.
Run with the MTU3D worker env python (numpy + torch on CPU):  CUDA_VISIBLE_DEVICES= python test_und_cpu_v1.py
Writes only inside <package>/tests_out/ (patched-text dumps, a json report, temporary files removed at the end).
Reads (never writes) the redo package, the pinned code root, the v2 labeler, E7X chunk00 outputs and one depthspin record.
"""
import ast
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
R = P.parents[1]
sys.path.insert(0, str(P))
import und_support  # noqa: E402

CFG = json.loads((P / "package_config.json").read_text())
CODE = Path(CFG["code_root"])
REDO = R / "publication/bare_redo_train_capture_20261007_r1"
HAB_PY = CFG["und"]["habitat_python"]
MTU_PY = str(R / "physbench_envs/envs/physbench-objectnav-mtu3d/bin/python")
OUT = P / "tests_out"
OUT.mkdir(exist_ok=True)
REPORT = {}


def sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def run(cmd, env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("NAV3R_", "OBJECTNAV_"))}
    e.update(env)
    e.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, (cmd, p.stdout[-3000:], p.stderr[-3000:])
    return p.stdout


def only_additions(old, new, label, allowed_changes=()):
    """the copied entry = original + inserted lines only (no deleted / changed original line), except the explicitly
    listed (old line -> new line) changes."""
    d = [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
    removed = [l for l in d if l.startswith("-")]
    added = {l for l in d if l.startswith("+")}
    # tolerated: the original docstring's opening line moved under the new docstring header
    removed = [l for l in removed if not (l.startswith('-"""') and ("+" + l[4:]) in added)]
    removed = [l for l in removed if not any(l == "-" + a and ("+" + b) in added for a, b in allowed_changes)]
    assert not removed, (label, removed[:5])
    return sum(1 for l in d if l.startswith("+"))


WORKER_EXEC_CHANGE = ('exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))',
                      'exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source), und_support=und_support))')


def test_copies_are_verbatim_plus_additions():
    r = {}
    for mine, theirs, allowed in (("und_runner_entry_v1.py", "redo_runner_entry_v1.py", ()),
                                  ("und_capture_worker_entry_v1.py", "redo_capture_worker_entry_v1.py", (WORKER_EXEC_CHANGE,))):
        r[mine] = only_additions((REDO / theirs).read_text(), (P / mine).read_text(), mine, allowed)
    assert (P / "writeoff_control.py").read_bytes() == (REDO / "writeoff_control.py").read_bytes()
    REPORT["copies_verbatim_plus_added_lines"] = r


def test_runner_dryrun():
    out = OUT / "patched_runner_und_dryrun.py"
    env = dict(NAV3R_DEPTHSPIN_DRYRUN=str(out), NAV3R_NAVFIX_AUDIT_PATH=str(OUT / "x_navfix.jsonl"), NAV3R_DEPTHSPIN_AUDIT_PATH=str(OUT / "x_depth.jsonl"),
               NAV3R_NAVFIX_REQUEST_ROOT="/dev/shm/nav3r_und_dryrun", NAV3R_BFIX="a+b", NAV3R_CONFIRM_RULE='{"name": "C0"}',
               NAV3R_COMPONENT_SHAS=json.dumps(CFG["code_sha256"], sort_keys=True), NAV3R_LONG_HISTORY_RUN_KIND="formal",
               NAV3R_UNDERSTANDING_OUTPUT=str(OUT))
    stdout = run([HAB_PY, str(P / "und_runner_entry_v1.py")], env)
    t = out.read_text()
    assert t.count("from long_history_support import write_row") == 1 and t.count("write_row(out=args.output_root") == 1
    assert t.count('os.environ.get("NAV3R_LONG_HISTORY_RUN_KIND") == "smoke"') == 1
    # write_row sits after worker.decide and before the (disabled) teacher block, inside the decision branch
    i_dec, i_row, i_teach = t.index("target_decision = worker.decide("), t.index("write_row(out=args.output_root"), t.index('if os.environ.get("NAV3R_TEACHER_PATH"):')
    assert i_dec < i_row < i_teach
    # vs the redo dry run: only the UND insertions (component-sha line excluded)
    ref = (REDO / "patched_runner_dryrun_C0_v2.py").read_text()
    strip = lambda s: "\n".join(l for l in s.splitlines() if not l.startswith("NAV3R_COMPONENT_SHAS = "))
    d = [l for l in difflib.unified_diff(strip(ref).splitlines(), strip(t).splitlines(), lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
    removed = [l for l in d if l.startswith("-")]
    added = [l for l in d if l.startswith("+")]
    assert removed == ["-        if args.max_steps != 500 and not args.allow_objectnav_chain_smoke:"], removed
    assert len(added) == 8, added
    ast.parse(t)
    REPORT["runner_dryrun"] = dict(stdout=stdout.strip()[-200:], sha256=sha_text(t), diff_vs_redo_dryrun_added=len(added), removed=removed)


def redo_worker_text(tmp, spec):
    """the redo entry's own patched worker text (redo entry byte copy run in a temp dir with the exec replaced by a dump)."""
    src = (REDO / "redo_capture_worker_entry_v1.py").read_text()
    tail = 'exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))'
    assert src.count(tail) == 1
    d = Path(tmp) / "redo_copy"
    d.mkdir()
    (d / "redo_capture_worker_entry_v1.py").write_text(src.replace(tail, 'Path(os.environ["DUMP"]).write_text(text)'))
    shutil.copy(P / "writeoff_control.py", d / "writeoff_control.py")
    cfg = dict(CFG)
    cfg["arms"] = {"und_route": spec}
    (d / "package_config.json").write_text(json.dumps(cfg))
    dump = Path(tmp) / "redo_worker_text.py"
    run([MTU_PY, str(d / "redo_capture_worker_entry_v1.py")], dict(NAV3R_BARE_ARM="und_route", NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), DUMP=str(dump)))
    return dump.read_text()


def test_worker_dryrun(tmp):
    spec = CFG["arms"]["und_route"]
    out = OUT / "patched_worker_und_dryrun.py"
    env = dict(NAV3R_BARE_ARM="und_route", NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_UND_WORKER_DRYRUN=str(out),
               NAV3R_UNDERSTANDING_OUTPUT=str(OUT), NAV3R_UND_AUDIT_PATH=str(OUT / "x_und.jsonl"))
    stdout = run([MTU_PY, str(P / "und_capture_worker_entry_v1.py")], env)
    t = out.read_text()
    tree = ast.parse(t)
    for needle, n in (("und_support.inflow_snapshot(NAV3R_INFLOW, cumulative)", 1), ("und_support.inflow_rollback(NAV3R_INFLOW, _nav3r_tx, cumulative, error)", 1),
                      ("und_support.inflow_tx_dump(NAV3R_INFLOW, last_tx_path", 1), ("und_support.build_pair(", 1), ("und_support.record_views(", 1),
                      ("und_support.export_support(", 1), ("nonlocal last_understanding_pair", 1), ('NAV3R_INFLOW.setdefault("tx", []).clear()', 1)):
        assert t.count(needle) == n, (needle, t.count(needle))
    # structure: snapshot right before the snapshot of the previous arrays, rollback first in the except handler,
    # sidecar written before the redo inflow dump (buffer not yet cleared), pair built after the redo head cache
    assert t.index("_nav3r_tx = und_support.inflow_snapshot") < t.index("        previous_points = cumulative.points")
    assert "        except Exception as error:\n            und_support.inflow_rollback(" in t
    assert t.index("und_support.inflow_tx_dump(") < t.index('_buf = NAV3R_INFLOW["buf"]') < t.index("_buf.clear()")
    assert t.index("head_path = capture_root /") < t.index("last_understanding_pair = und_support.build_pair(") < t.index('output["_nav3r_agent_frame_output"] = False')
    assert t.index("und_support.record_views(") < t.index('geometry_update_requested = bool(request.get("update_geometry", True))')
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "update_point_branch" in fns and "stage2_runner" in fns
    s2 = ast.unparse(fns["stage2_runner"])
    assert "nonlocal last_understanding_pair" in s2 and "last_tx_path = None" in s2
    upb = fns["update_point_branch"]
    handlers = [h for h in ast.walk(upb) if isinstance(h, ast.ExceptHandler) and h.name == "error"]
    assert any(ast.unparse(h.body[0]).startswith("und_support.inflow_rollback(") for h in handlers)
    # vs the redo entry's own patched text: only additions
    ref = redo_worker_text(tmp, spec)
    added = only_additions(ref, t, "patched worker vs redo patched worker")
    REPORT["worker_dryrun"] = dict(stdout=stdout.strip()[-200:], sha256=sha_text(t), added_lines_vs_redo_patched=added)
    return t


def cumulative_class(worker_text):
    """CumulativeZPlusM (with the redo inflow hook + UND reset hook) extracted from the patched worker text."""
    a = worker_text.index('NAV3R_INFLOW = {"buf": [], "pose": None}')
    b = worker_text.index("class CumulativeRawRGBD")
    ns = dict(np=np, os=os, Any=object, und_support=und_support)
    exec(compile("from __future__ import annotations\n" + worker_text[a:b], "<cumulative>", "exec"), ns)
    return ns


def map_sha(cum):
    h = hashlib.sha256()
    for arr, dt in ((cum.points, np.float32), (cum.colors, np.uint8), (cum.confidence, np.float32), (cum.observation_count, np.float32), (cum.last_observed_step, np.int64)):
        h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    return h.hexdigest()


def test_inflow_transactions(worker_text, tmp):
    """Simulated update_point_branch transactions on the REAL patched CumulativeZPlusM._merge (LRU, small cap):
    rolled-back merges leave the inflow -> committed-only replay reproduces every decision map sha; the old recorder
    behaviour (replay every recorded merge) does not."""
    os.environ["NAV3R_MEMORY_EVICT"] = "lru"
    ns = cumulative_class(worker_text)
    INF = ns["NAV3R_INFLOW"]
    cum = ns["CumulativeZPlusM"](provider=None, maximum_points=1500, voxel_m=0.03, minimum_scale_matches=10, maximum_median_depth_error_m=0.1, maximum_p90_depth_error_m=0.2)
    cum.reset()
    rng = np.random.default_rng(7)
    files, all_merges = [], []
    n_rb = 0
    for dec in range(12):
        for t_ in range(int(rng.integers(1, 5))):
            snap = und_support.inflow_snapshot(INF, cum)
            prev = (cum.points, cum.colors, cum.confidence, cum.observation_count, cum.last_observed_step, cum.step)
            mode = rng.choice(["commit", "rollback_after_merge", "rollback_before_merge"], p=[0.6, 0.25, 0.15])
            if mode != "rollback_before_merge":
                pts = (rng.normal(size=(400, 3)) * 2 + dec).astype(np.float32)
                INF["pose"] = np.eye(4, dtype=np.float32)
                cum._merge(pts, rng.integers(0, 255, size=(400, 3)).astype(np.uint8), rng.random(400).astype(np.float32))
                all_merges.append(INF["buf"][-1])
            if mode.startswith("rollback"):
                und_support.inflow_rollback(INF, snap, cum, ValueError("Only 5 trusted voxels remain"))
                cum.points, cum.colors, cum.confidence, cum.observation_count, cum.last_observed_step, cum.step = prev
                n_rb += mode == "rollback_after_merge"
        if not len(cum.points):
            continue
        tx = Path(tmp) / f"inflowtx_{dec:04d}.npz"
        und_support.inflow_tx_dump(INF, tx, committed_count=len(INF["buf"]))
        buf = INF["buf"]
        inflow = Path(tmp) / f"inflow_{dec:04d}.npz"
        np.savez_compressed(inflow, update_steps=np.asarray([b[0] for b in buf], np.int64), update_counts=np.asarray([len(b[1]) for b in buf], np.int64),
                            points=(np.concatenate([b[1] for b in buf]) if buf else np.zeros((0, 3), np.float32)),
                            colors=(np.concatenate([b[2] for b in buf]) if buf else np.zeros((0, 3), np.uint8)),
                            confidence=(np.concatenate([b[3] for b in buf]) if buf else np.zeros((0,), np.float32)), map_sha256=np.array(map_sha(cum)))
        buf.clear()
        und_support.check_tx_against_inflow(inflow, tx)
        files.append((inflow, tx))
    assert n_rb > 0, "simulation produced no rollback after a merge"

    def replay(include_rolled_back):
        c2 = ns["CumulativeZPlusM"](provider=None, maximum_points=1500, voxel_m=0.03, minimum_scale_matches=10, maximum_median_depth_error_m=0.1, maximum_p90_depth_error_m=0.2)
        c2.reset()
        ok = 0
        for inflow, tx in files:
            with np.load(inflow) as f, np.load(tx) as x:
                merges = []
                offs = np.concatenate([[0], np.cumsum(f["update_counts"])])
                committed = [(int(f["update_steps"][i]), f["points"][offs[i]:offs[i + 1]], f["colors"][offs[i]:offs[i + 1]], f["confidence"][offs[i]:offs[i + 1]])
                             for i in range(len(f["update_steps"]))]
                if include_rolled_back:
                    roffs = np.concatenate([[0], np.cumsum(x["rb_counts"])])
                    rolled = {int(x["tx_buf_start"][x["rb_tx_index"][i]]): (int(x["rb_steps"][i]), x["rb_points"][roffs[i]:roffs[i + 1]], x["rb_colors"][roffs[i]:roffs[i + 1]],
                                                                            x["rb_confidence"][roffs[i]:roffs[i + 1]]) for i in range(len(x["rb_steps"]))}
                    for i in range(len(committed) + 1):
                        if i in rolled:
                            merges.append(rolled[i])
                        if i < len(committed):
                            merges.append(committed[i])
                else:
                    merges = committed
                for step, p, cc, cf in merges:
                    if not include_rolled_back:
                        assert c2.step == step, (c2.step, step)
                    c2._merge(p, cc, cf)
                ok += map_sha(c2) == str(f["map_sha256"])
        return ok

    good = replay(False)
    bad = replay(True)
    assert good == len(files), (good, len(files))
    assert bad < len(files), "negative control: replaying rolled-back merges should break the map sha"
    REPORT["inflow_transactions"] = dict(decision_files=len(files), merges_recorded=len(all_merges), rolled_back_after_merge=int(n_rb),
                                         committed_replay_sha_match=good, old_recorder_replay_sha_match=bad)


class FakeManager:
    def __init__(self, n, m, rng):
        self.point_cloud = np.concatenate([rng.normal(size=(n, 3)), rng.integers(0, 255, size=(n, 3))], 1)
        self.object_mask = rng.random((n, m)) < 0.2
        self.object_box = rng.normal(size=(m, 6))


def test_views_and_support(tmp):
    os.environ["NAV3R_UNDERSTANDING_OUTPUT"] = str(Path(tmp) / "run")
    und_support._FRAMES.clear()
    rng = np.random.default_rng(1)
    ident = "a" * 64
    H, W = 64, 36
    frames = [(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (rng.random((H, W)) * 9).astype(np.float32), np.eye(4, dtype=np.float32) + i, np.full(3, i, np.float32)) for i in range(10)]
    st = lambda sl: [np.stack([f[k] for f in frames[sl]]) for k in range(4)]
    und_support.record_views(ident, *st(slice(0, 8)), request_type="scan_update", request_index=1, decision_index=-1)
    und_support.record_views(ident, *st(slice(6, 10)), request_type="decide", request_index=0, decision_index=0)
    man = und_support.read_manifest(und_support.manifest_path(Path(tmp) / "run", ident))
    assert len(man) == 10 and [m["request_type"] for m in man[8:]] == ["decide", "decide"]
    v2key = hashlib.sha256(frames[3][2].tobytes() + frames[3][1].tobytes()).hexdigest()
    assert man[3]["key"] == v2key and und_support.sha(Path(tmp) / "run/observed_frames" / ident / man[3]["file"]) == man[3]["file_sha256"]
    mgr = FakeManager(500, 7, rng)
    pair = dict(episode_identity_sha256=ident, decision_index=0, candidate_is_object=[True] * 7 + [False] * 3)
    sup = und_support.export_support(mgr, pair, identity=ident, decision_index=0, category="bed", poses=st(slice(6, 10))[2], agent_positions=st(slice(6, 10))[3])
    with np.load(sup["support_path"]) as d:
        mask = np.unpackbits(d["mask_packed"], axis=0)[:int(d["mask_shape"][0])].astype(bool)
        assert np.array_equal(mask, mgr.object_mask) and np.allclose(d["points_mtu_xzy"], mgr.point_cloud[:, :3].astype(np.float32))
    assert sup["observed_frame_count"] == 10 and sup["current_observation_key"] == man[9]["key"] and len(sup["decision_input_frame_keys"]) == 4
    json.dumps(sup, allow_nan=False)
    caught = []
    for bad, di in ((dict(pair, decision_index=1), 2), (dict(pair, decision_index=2, candidate_is_object=[False] + [True] * 7 + [False] * 2), 2),
                    (pair, 0)):
        try:
            und_support.export_support(mgr, bad, identity=ident, decision_index=di, category="bed", poses=frames[0][2][None], agent_positions=frames[0][3][None])
            raise SystemError("bad pair accepted")
        except (RuntimeError, AssertionError, FileExistsError) as e:
            caught.append(type(e).__name__)
    assert caught == ["RuntimeError", "AssertionError", "FileExistsError"], caught
    REPORT["views_and_support"] = dict(frames=len(man), support_keys=sorted(sup))


def test_build_pair(tmp):
    import torch
    sys.path.insert(0, str(CODE))
    head = Path(tmp) / "head.npz"
    np.savez_compressed(head, x=np.arange(3))
    batch = dict(query_pad_masks=torch.ones(1, 6, dtype=torch.bool), real_obj_pad_masks=torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool),
                 query_locs=torch.randn(1, 6, 6))
    g = torch.randn(1, 6); g[0, 4] = float("-inf"); dlog = torch.randn(1, 2)
    out = dict(ground_logits=g.clone(), og3d_logits=g.clone(), decision_logits=dlog.clone())
    pair = und_support.build_pair(batch=batch, output=out, raw_ground=g, raw_decision=dlog, identity="b" * 64, scene="s", decision_index=3,
                                  fusion_active=False, head_path=head, inflow_path=None, tx_path=None, highres_point_count=-1)
    assert pair["executed_equals_raw_bare_logits"] and pair["bare"]["ground_logits"][4] is None and pair["cache_sha256"] == und_support.sha(head)
    json.dumps(pair, allow_nan=False)
    out["ground_logits"] = g + 1
    assert not und_support.build_pair(batch=batch, output=out, raw_ground=g, raw_decision=dlog, identity="b" * 64, scene="s", decision_index=3,
                                      fusion_active=False, head_path=head, inflow_path=None, tx_path=None, highres_point_count=-1)["executed_equals_raw_bare_logits"]
    REPORT["build_pair"] = dict(keys=len(pair))


def mtu3d_projection():
    src = (CODE / "third_party/MTU3D/hm3d-online/data_utils.py").read_text()
    tree = ast.parse(src)
    ns = dict(np=np)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("make_intrinsic_hfov", "convert_from_uvd"):
            exec(compile(ast.Module(body=[n], type_ignores=[]), "<mtu3d>", "exec"), ns)
    return ns["make_intrinsic_hfov"], ns["convert_from_uvd"]


def test_labeler_functions():
    import label_v3
    v2, lhs, pps = label_v3.v2_modules()
    assert "near" not in "".join(l for l in Path(P / "label_v3.py").read_text().splitlines() if "s.near" in l or "s.far" in l), "v3 must not set depth planes"
    # (a) the v2 point join on full-range depth (up to 11.5 m) with MTU3D's own projection (extracted, pinned data_utils)
    make_intr, uvd = mtu3d_projection()
    H, W = 640, 360
    rng = np.random.default_rng(3)
    depth = (0.3 + rng.random((H, W)) * 11.2).astype(np.float32)
    sem = rng.integers(1, 50, size=(H, W)).astype(np.uint32)
    ang = 0.7
    pose = np.eye(4); pose[:3, :3] = [[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]]; pose[:3, 3] = [1.0, 1.31, -2.0]
    ww, hh = np.meshgrid(np.linspace(-1, 1, W), np.linspace(1, -1, H))
    sel = rng.choice(H * W, 4000, replace=False)
    xyz = uvd(ww.reshape(-1)[sel], hh.reshape(-1)[sel], depth.reshape(-1)[sel] * 1000, make_intr(42.0, H / W), pose)
    pts = xyz[:, [0, 2, 1]].astype(np.float32)
    labels, err = v2.point_labels(pts, [dict(pose=pose.astype(np.float32), depth=depth, gt_depth=depth, semantic=sem)])
    assert np.array_equal(labels, sem.reshape(-1)[sel].astype(np.int32)) and float(np.max(err)) <= 1e-3, (float(np.mean(labels == sem.reshape(-1)[sel])), float(np.max(err)))
    far = depth.reshape(-1)[sel] > 5.0
    # (b) slot rule + purity helper reproduce the E7X labeller outputs (chunk00, read-only)
    e7 = R / "publication/bare_e7x_understanding144_20260929_r1/runs/e7bare_chunk00_g5_a1"
    rows = [json.loads(l) for l in (e7 / "rollout/paired_evaluation.jsonl").read_text().splitlines() if l.strip()]
    sel_rows = lhs.select_rows(rows)
    done = json.loads((e7 / "semantic_evaluation/evaluation_complete.json").read_text())
    assert sorted(f"{r['pair']['episode_identity_sha256']}_{r['pair']['decision_index']:04d}.json" for r in sel_rows) == sorted(done["results"])
    n_pos = 0
    for f in done["results"]:
        res = json.loads((e7 / "semantic_evaluation" / f).read_text())
        shares = label_v3.purity(res["candidates"], res["official_target_instance_ids"])
        rules = label_v3.positives_by_rule(shares)
        assert rules["single_gt_050"] == res["positive_candidates"], f
        n_pos += len(res["positive_candidates"])
    REPORT["labeler"] = dict(point_join_points=int(len(sel)), point_join_far_gt5m=int(far.sum()), max_join_error_m=float(np.max(err)),
                             e7x_chunk00_slot_states=len(sel_rows), e7x_positive_candidates_reproduced=n_pos)


def test_gt_cloud_functions():
    import gt_cloud_v2
    import label_v3
    _, lhs, _ = label_v3.v2_modules()
    rec_file = R / "publication/bare_depthspin_rerun_20261006_r1/runs/E1_chunk0002_g6/rollout/records_mtu3d_baseline_1106804.jsonl"
    n_ep = n_plan = 0
    for l in rec_file.read_text().splitlines():
        rec = json.loads(l)
        if rec.get("status") != "complete":
            continue
        dsteps = [int(d["step"]) for d in rec["decision_trace"]]
        first = {}
        for k, s in enumerate(dsteps):  # slot rule on action_count (= step at the decision)
            sl = lhs.slot_for(s)
            if sl is not None and sl not in first:
                first[sl] = k
        plan = gt_cloud_v2.replay_plan(rec, sorted(first.values()))
        assert sum(a == "scan_turn_left" for a in plan["actions"]) == 12
        assert sum(a == "turn_left" and e["phase"] == "decision_spin" for a, e in zip(plan["actions"], rec["action_trace"])) == rec["nav3r_protocol"]["spin_actions"]
        assert set(plan["slot_steps"]) <= set(dsteps) and len(plan["slot_steps"]) == len(first)
        n_ep += 1; n_plan += len(plan["slot_steps"])
    # pinhole unprojection inverts habitat's projection at pixel centres; range filter; exact voxel de-dup
    H, W = 640, 360
    un = gt_cloud_v2.Unprojector(H, W, 42.0, 4)
    depth = np.full((H, W), 7.5, np.float32); depth[:10] = 0.0; depth[10:20] = 13.0; depth[20:22] = 0.02
    p, lab = un(depth, np.arange(H * W).reshape(H, W), np.eye(4, dtype=np.float32), 0.03, 12.0)
    fx = (W / 2) / np.tan(np.radians(21))
    u = p[:, 0] / -p[:, 2] * fx + W / 2 - 0.5
    v = -p[:, 1] / -p[:, 2] * fx + H / 2 - 0.5
    assert np.allclose(u, lab % W, atol=1e-3) and np.allclose(v, lab // W, atol=1e-3) and np.allclose(-p[:, 2], 7.5)
    assert (lab // W).min() >= 22
    q = np.array([[0.001, 0, 0], [0.02, 0.01, 0.0], [0.031, 0, 0], [-0.001, 0, 0]], np.float32)
    qd, ld = gt_cloud_v2.voxel_dedupe(q, np.arange(4))
    assert list(ld) == [0, 2, 3], ld
    # runner-identical helpers are textually identical to the pinned runner
    rt = (CODE / "scripts/run_mtu3d_objectnav_ab.py").read_text()
    for fn in ("quaternion_matrix", "geodesic_distance", "episode_goal_positions"):
        a = [n for n in ast.parse(rt).body if isinstance(n, ast.FunctionDef) and n.name == fn][0]
        b = [n for n in ast.parse(Path(gt_cloud_v2.__file__).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == fn][0]
        strip = lambda n: ast.dump(ast.Module(body=[x for x in n.body if not (isinstance(x, ast.Expr) and isinstance(getattr(x, "value", None), ast.Constant))], type_ignores=[]))
        same = strip(a) == strip(b)
        REPORT.setdefault("gt_helper_ast_equal_to_runner", {})[fn] = same
    redo_dry = (REDO / "patched_runner_dryrun_C0_v2.py").read_text()
    fp_src = redo_dry[redo_dry.index("def _navfix_fingerprint"):redo_dry.index("def _navfix_rebake")]
    assert "np.round(np.array(pf.build_navmesh_vertices(), np.float64), 4)" in fp_src and "hexdigest()[:16]" in fp_src
    REPORT["gt_cloud"] = dict(depthspin_episodes=n_ep, slot_states_planned=n_plan)


def test_scheduler_config():
    import run_und_capture_v1 as s
    s.verify_pins(CFG)
    out, env, text, prov, flags = s.config("und_route", 4, "dry_tag_never_launched", "formal", OUT / "never")
    assert not out.exists()
    assert env["OBJECTNAV_V26_EVAL_SPLIT"] == "val" and env["OBJECTNAV_V26_MAX_STEPS"] == "500" and "NAV3R_TEACHER_PATH" not in env
    assert env["NAV3R_NAVFIX_RUNNER"].endswith("und_runner_entry_v1.py") and env["NAV3R_BARE_WORKER"].endswith("und_capture_worker_entry_v1.py")
    assert json.loads(env["NAV3R_CONFIRM_RULE"]) == {"name": "C0"} and env["NAV3R_LONG_HISTORY_RUN_KIND"] == "formal"
    assert '--worker-script "$NAV3R_BARE_WORKER"' in text and 'exec "$driver" "$NAV3R_NAVFIX_RUNNER"' in text and "--capture-training-root" not in text
    _, env64, _, _, _ = s.config("und_route", 4, "dry_tag_never_launched", "smoke64", OUT / "never")
    assert env64["OBJECTNAV_V26_MAX_STEPS"] == "64" and env64["NAV3R_LONG_HISTORY_RUN_KIND"] == "smoke"
    ch = s.chunks()
    eps = s.episodes()
    assert len(eps) == 180 and len(ch) == 45 and [e["subset"] for e in eps[:36]] == ["val36"] * 36
    REPORT["scheduler"] = dict(chunks=len(ch), first_chunk=ch[0], last_chunk=ch[-1], selection_sha256=json.loads(Path(CFG["selection_file"]).read_text())["selection_sha256"])


def test_compile_all():
    n = 0
    for f in sorted(P.glob("*.py")):
        compile(f.read_text(), str(f), "exec"); n += 1
    REPORT["compiled_files"] = n


if __name__ == "__main__":
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="und_cpu_test_", dir="/dev/shm")
    try:
        test_compile_all()
        test_copies_are_verbatim_plus_additions()
        test_runner_dryrun()
        wt = test_worker_dryrun(tmp)
        test_inflow_transactions(wt, tmp)
        test_views_and_support(tmp)
        test_build_pair(tmp)
        test_labeler_functions()
        test_gt_cloud_functions()
        test_scheduler_config()
        REPORT["status"] = "all passed"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        REPORT["seconds"] = round(time.time() - t0, 1)
        (OUT / "test_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
        print(json.dumps(REPORT, indent=1, default=str))
