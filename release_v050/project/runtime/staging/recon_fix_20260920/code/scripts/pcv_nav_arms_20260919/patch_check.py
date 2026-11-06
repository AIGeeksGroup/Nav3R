"""Compile-only check of the in-memory worker/runner patches: every anchor, for every arm.

Runs the entry scripts with their final exec() neutralised, so the patched text is produced and
compiled but nothing is imported, no model is built and no GPU is touched.  It then asserts the
injected code is actually present, that the provenance stamps flipped exactly where they should,
and that a non-oracle arm never gets the goal-coordinate field or the cheating gate.

    python patch_check.py --package .
"""
import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path

NEUTRALISE = [
    ('exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))',
     'PATCHED_TEXT = text\ncompile(text, str(source), "exec")'),
]


def run_entry(entry: Path, env: dict) -> str:
    src = entry.read_text()
    for old, new in NEUTRALISE:
        assert src.count(old) == 1, f"{entry.name}: cannot neutralise the exec"
        src = src.replace(old, new)
    ns = {"__name__": "__pcv_patch_check__", "__file__": str(entry)}
    saved = dict(os.environ)
    try:
        os.environ.update(env)
        exec(compile(src, str(entry), "exec"), ns)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return ns["PATCHED_TEXT"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--cache", type=Path, default=None,
                    help="a v26 decision cache for the offline/online mix-equivalence test")
    a = ap.parse_args(argv)
    pkg = a.package.resolve()
    cfg = json.loads((pkg / "package_config.json").read_text())
    sys.path.insert(0, str(pkg))
    report = {}
    for arm, spec in cfg["arms"].items():
        if not spec["runs"]:
            continue
        env = {"NAV3R_PCV_ARM": arm, "NAV3R_PCV_ARM_SPEC": json.dumps(spec, sort_keys=True)}
        if spec["oracle"]:
            env["NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM"] = "1"
        worker = run_entry(pkg / "worker_entry.py", env)
        runner = run_entry(pkg / "runner_entry.py", env)
        ast.parse(worker)
        ast.parse(runner)
        checks = dict(
            worker_setup="pcv_write_control = WriteControl" in worker,
            worker_native_clone="pcv_native_ground = baseline" in worker,
            worker_local_memory='pcv_local_memory = locals().get("local_memory")' in worker,
            worker_goal_bind="pcv_oracle_goal_instance_positions_world" in worker,
            worker_audit='"nav3r-pcv-nav-arm-audit/v1"' in worker,
            worker_oracle_rule="pcv_oracle_distance_m <= pcv_radius" in worker,
            # the online delta MUST come from the offline harness's own mix_delta, so the lambda
            # that `pcv_eval_understanding_v1.py lambda` validated is the lambda that runs
            worker_rerank_rule="pcv_delta = mix_delta(" in worker,
            worker_no_unscaled_rerank=("pcv_lambda * standardize(" not in worker),
            worker_mix_scale_checked='assert pcv_mix_scale in MIX_SCALES' in worker,
            worker_object_subset_is_deployed_rule="pcv_object_mask = pcv_real" in worker,
            worker_real_subset_of_valid="pcv_real & (~pcv_valid)" in worker,
            worker_query_locs_crosscheck=(
                'assert torch.equal(output["query_locs"], official_world_batch["query_locs"])' in worker),
            worker_world_sha="candidate_world_xyz_sha256=pcv_world_sha" in worker,
            worker_fused_batch_stash="pcv_fused_batch = fused_batch" in worker,
            worker_features_from_fused=('"batch": pcv_fused_batch, "local_memory": pcv_local_memory' in worker),
            worker_frontier_guard="frontier candidate logits were modified" in worker,
            worker_no_stale_goal_false=('"goal_coordinates_used": False,' not in worker
                                        and '"goal_coordinates_supported": False,' not in worker),
            runner_helper="def pcv_goal_instance_centers(content, episode):" in runner,
            runner_bind='PCV_STATE["goal_instance_centers"] = (' in runner,
            runner_request='request["pcv_oracle_goal_instance_positions_world"]' in runner,
            runner_flag_flipped=('"official_goal_coordinates_passed_to_policy": PCV_ORACLE,' in runner
                                 and '"official_goal_coordinates_passed_to_policy": False,' not in runner),
            runner_llc_flag_untouched=(
                runner.count('"official_goal_coordinates_passed_to_low_level_controller": False,') == 3),
            runner_oracle_stamp='"oracle": PCV_ORACLE,' in runner,
        )
        assert all(checks.values()), (arm, {k: v for k, v in checks.items() if not v})
        # the patched worker must still contain exactly one copy of each original anchor's neighbour
        assert worker.count('output["_nav3r_agent_frame_output"] = False') == 1, arm
        assert runner.count("official_goals = episode_goal_positions(content, episode)") == 1, arm
        # no stray debugging / no doubled injection
        for marker in ("pcv_native_ground = baseline",
                       'pcv_local_memory = locals().get("local_memory")'):
            assert worker.count(marker) == 1, (arm, marker)
        report[arm] = dict(
            oracle=bool(spec["oracle"]), rerank=bool(spec["rerank"]),
            worker_lines=len(worker.splitlines()), runner_lines=len(runner.splitlines()),
            checks_passed=len(checks))
    # a non-oracle arm must refuse the cheating gate even if the environment tries to set it
    non_oracle = [k for k, v in cfg["arms"].items() if v["runs"] and not v["oracle"]]
    if non_oracle:
        arm = non_oracle[0]
        txt = run_entry(pkg / "worker_entry.py", {
            "NAV3R_PCV_ARM": arm,
            "NAV3R_PCV_ARM_SPEC": json.dumps(cfg["arms"][arm], sort_keys=True),
            "NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM": "1"})
        assert "a non-oracle arm must never receive goal coordinates" in txt
    # an oracle arm must refuse to build without the gate
    oracle = [k for k, v in cfg["arms"].items() if v["runs"] and v["oracle"]]
    if oracle:
        arm = oracle[0]
        try:
            run_entry(pkg / "worker_entry.py", {
                "NAV3R_PCV_ARM": arm,
                "NAV3R_PCV_ARM_SPEC": json.dumps(cfg["arms"][arm], sort_keys=True)})
            raise SystemExit("an oracle arm must refuse to run without NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM=1")
        except AssertionError as error:
            assert "NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM" in str(error), error
        try:
            run_entry(pkg / "runner_entry.py", {
                "NAV3R_PCV_ARM": arm,
                "NAV3R_PCV_ARM_SPEC": json.dumps(cfg["arms"][arm], sort_keys=True)})
            raise SystemExit("the oracle runner must refuse to run without the gate")
        except AssertionError as error:
            assert "NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM" in str(error), error
    # a tampered arm spec must be rejected against the package
    arm = sorted(report)[0]
    try:
        run_entry(pkg / "worker_entry.py", {
            "NAV3R_PCV_ARM": arm,
            "NAV3R_PCV_ARM_SPEC": json.dumps(dict(cfg["arms"][arm], rerank_lambda=999.0), sort_keys=True),
            "NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM": "1"})
        raise SystemExit("a tampered arm spec must be rejected")
    except AssertionError as error:
        assert "arm spec does not match the package" in str(error), error
    equivalence = mix_equivalence_test(cfg, a.cache)
    print(json.dumps(dict(package=str(pkg), arms=report, mix_equivalence=equivalence,
                          note="compile-only for the patches (no import, no model, no GPU); the "
                               "mix-equivalence test does load one cached v26 payload"), indent=2))
    return 0


def mix_equivalence_test(cfg, cache_path) -> dict:
    """The offline mix@L and the online rerank delta must be the SAME vector, on real cached data.

    They now are by construction -- worker_entry.py imports mix_delta from the harness -- and this
    test is what keeps it that way: it recomputes both sides independently and compares the whole
    delta vector and the resulting argmax, for every lambda in a grid and both mix scales.
    """
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(cfg["code_root"]) / "scripts"))
    from pcv_eval_understanding_v1 import (mix_delta, mix_sigma, object_ids, readout_scores,
                                           MIX_SCALES)
    path = Path(cache_path) if cache_path else default_cache(cfg)
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    batch = payload["batch"]
    ids = object_ids(batch)
    real = batch["real_obj_pad_masks"][0].bool().numpy()
    valid = batch["query_pad_masks"][0].bool().numpy()
    assert not (real & ~valid).any(), "this cache has a real-but-invalid candidate"
    bare = payload["baseline_ground_logits"][0].numpy().astype(np.float64)[ids]
    rng = np.random.default_rng(20260919)
    scores = rng.normal(size=ids.size)
    out = dict(cache=str(path), object_candidates=int(ids.size),
               bare_sigma=float(np.std(bare)), checks=[])
    for scale in MIX_SCALES:
        sigma, _ = mix_sigma(bare, scale)
        for lam in (0.0, 0.25, 0.5, 1.0, 2.0):
            offline = readout_scores(bare, scores, [lam], scale)[f"mix@{lam:g}"]
            online = bare + mix_delta(bare, scores, lam, scale)
            assert np.array_equal(offline, online), (scale, lam)
            assert int(np.argmax(offline)) == int(np.argmax(online))
            out["checks"].append(dict(mix_scale=scale, lam=lam, sigma=sigma,
                                      max_abs_delta=float(np.abs(online - bare).max()),
                                      identical=True))
    # the defect this test exists for: the old online formula omitted sigma
    old = bare + 1.0 * ((scores - scores.mean()) / scores.std())
    new = bare + mix_delta(bare, scores, 1.0, "standardized")
    out["old_formula_effective_lambda_ratio"] = float(
        np.abs(new - bare).max() / max(np.abs(old - bare).max(), 1e-12))
    out["old_formula_would_have_run_at_lambda_over"] = out["bare_sigma"]
    return out


def default_cache(cfg) -> Path:
    root = Path(cfg["runtime_root"]) / ("objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_"
                                        "20260918/decision_caches")
    for p in sorted(root.glob("*.pt")):
        return p
    raise SystemExit("no v26 cache found for the mix-equivalence test; pass --cache")


if __name__ == "__main__":
    raise SystemExit(main())
