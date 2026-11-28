#!/usr/bin/env python3
"""Generate a pcv nav-arm package (Exp 0 oracle ceiling / Exp 3 PTv3 rerank).

Writes a NEW package directory containing package_config.json, the selection, and byte-copies of
worker_entry.py / runner_entry.py / run_panel.py / record_checks.py from
scripts/pcv_nav_arms_20260919/, every source sha256-pinned.  It never modifies a pre-existing file
and never launches anything; `run_panel.py schedule` does that, separately and explicitly.

  --selection balanced66   66 val episodes / 36 scenes, 11 per category (v187_cpl_val36_balanced66)
  --selection full983      the whole 983-episode val pool that E1 measured
  --selection smoke_train  one HM3D TRAIN episode, for the one-episode GPU smoke of each arm

Arms (see worker_entry.py for the mechanism and its per-decision assertions):
  bare          not launched; the E1 bare records are reused as the comparator
  oracle_object CHEATING upper bound; requires --allow-oracle-cheating-arm
  rerank        Ground += lambda * z(scorer) on object candidates of object-class decisions
  rerank_zero   the same path with the scorer forced to zero; must reproduce bare bitwise
  bare_rerun    point substrate with no rerank; identity control against the E1 records

The rerank arms stand on the v182b bare adapter with its layer3->4 write forced to zero, because
that is what builds the candidate-local PTv3 memory the scorer reads.  E5X measured that exact
configuration (arm writeoff_new) to reproduce the E1 bare StopSR@0.25 of 0.46970 on the same 66
episodes, so the substrate is bare in effect as well as by assertion.  That provenance is
exploratory (best-seed, NOT confirmatory) and the package is stamped accordingly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

RUNTIME = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
               "physbench_nav3r_objectnav_20260814/runtime")
CODE = RUNTIME / "staging/bare_frame_20260918/code"
SRC = CODE / "scripts/pcv_nav_arms_20260919"
E5X = RUNTIME / "publication/bare_e5x_panel66_20260919_r1"
E1 = RUNTIME / "publication/bare_e1_full983_20260918_r1"
SELECTIONS = {
    "balanced66": RUNTIME / ("staging/objectnav_v187_v189_v191_cpl_20260901/selections/"
                             "v187_cpl_val36_balanced66.json"),
    "full983": E1 / "selection983.json",
    "smoke_train": RUNTIME / ("objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918/"
                              "selection_used.json"),
}
PACKAGE_FILES = ("worker_entry.py", "runner_entry.py", "run_panel.py", "record_checks.py",
                 "patch_check.py")
BANNER = ("NOT_CONFIRMATORY / EXPLORATORY. The oracle_object arm READS OFFICIAL GOAL COORDINATES AT "
          "DECISION TIME and is a CHEATING UPPER BOUND on what perfect object grounding could buy; "
          "it is not a method and can never be reported as one. The rerank arms stand on an "
          "exploratory best-seed v182b provenance used only as the carrier of the candidate-local "
          "PTv3 memory, with its layer3->4 write forced to zero.")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arm(policy, *, runs=True, oracle=False, rerank=False, scorer_zero=False, point_substrate=False,
        expect_exact_bare=False, rerank_lambda=None, scorer=None, description="", source=None,
        mix_scale="standardized"):
    return dict(runs=runs, policy=policy, oracle=oracle, rerank=rerank, scorer_zero=scorer_zero,
                point_substrate=point_substrate, point_control="none",
                expect_exact_bare=expect_exact_bare,
                rerank_lambda=(float(rerank_lambda) if rerank_lambda is not None else None),
                mix_scale=str(mix_scale),
                oracle_radius_m=None, minimum_object_decision_index=None, scorer=scorer,
                description=description, exploratory=True, confirmatory=False,
                **({"source": source} if source else {}))


def build_arms(args, scorer_spec):
    a = {
        "bare": arm("mtu3d_baseline", runs=False, expect_exact_bare=True,
                    description="bare frozen MTU3D; E1 records reused, nothing launched",
                    source=dict(records_root=str(E1), records_glob="runs/*/rollout/records_*.jsonl",
                                experiment="E1", summary=str(E1 / "final_results/summary.json"))),
        "oracle_object": arm("mtu3d_baseline", oracle=True,
                             description="CHEATING UPPER BOUND: on object-class decisions the Ground "
                                         "argmax becomes the object candidate nearest a true goal "
                                         "instance of the target category within the radius"),
        "bare_rerun": arm("nav3r_zplusm_mtu3d", point_substrate=True, expect_exact_bare=True,
                          description="point substrate (v182b, layer3->4 write zeroed), no rerank; "
                                      "identity control against the E1 bare records"),
        "rerank": arm("nav3r_zplusm_mtu3d", rerank=True, point_substrate=True,
                      rerank_lambda=args.rerank_lambda, scorer=scorer_spec,
                      description="Ground += lambda * z(scorer) on the object candidates of "
                                  "object-class decisions only"),
        "rerank_zero": arm("nav3r_zplusm_mtu3d", rerank=True, scorer_zero=True, point_substrate=True,
                           expect_exact_bare=True, rerank_lambda=args.rerank_lambda,
                           scorer=scorer_spec,
                           description="--scorer-zero control: the same code path with the scorer "
                                       "forced to zero; must reproduce bare bitwise"),
    }
    for spec in a.values():
        spec["oracle_radius_m"] = float(args.oracle_radius_m)
        spec["minimum_object_decision_index"] = int(args.minimum_object_decision_index)
        spec["mix_scale"] = str(args.mix_scale)
        spec["oracle_only_when_bare_wrong"] = bool(args.oracle_only_when_bare_wrong)
    if not args.allow_oracle_cheating_arm:
        a["oracle_object"]["runs"] = False
        a["oracle_object"]["description"] += " [DISABLED: --allow-oracle-cheating-arm was not given]"
    for name in args.disable_arm or []:
        assert name in a, name
        a[name]["runs"] = False
    return a


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="NEW package directory (must not exist)")
    p.add_argument("--experiment", default="pcv0")
    p.add_argument("--selection", choices=sorted(SELECTIONS), default="balanced66")
    p.add_argument("--split", default="val")
    p.add_argument("--allow-oracle-cheating-arm", action="store_true",
                   help="REQUIRED to run oracle_object: it reads official goal coordinates at "
                        "decision time and produces a cheating upper bound, not a result")
    p.add_argument("--oracle-object-candidate", action="store_true",
                   help="alias kept for the task's naming; implied by --allow-oracle-cheating-arm")
    p.add_argument("--oracle-radius-m", type=float, default=1.0)
    p.add_argument("--oracle-only-when-bare-wrong", action="store_true",
                   help="fire the oracle ONLY when the bare pick is already outside the radius. "
                        "The literal rule (default) re-targets 43.5%% of object-class decisions at "
                        "1.0 m while only 14.5%% were wrong by that criterion, so it conflates "
                        "'repairs a grounding error' with 'moves an already-good target'. Which "
                        "one is run is a PREREGISTRATION decision; both are implemented.")
    p.add_argument("--minimum-object-decision-index", type=int, default=3)
    p.add_argument("--mix-scale", choices=("standardized", "logprob"), default="standardized",
                   help="must match the mix_scale the lambda was selected under; the arm asserts it")
    p.add_argument("--lambda-selection", type=Path, default=None,
                   help="lambda_selection.json from `pcv_eval_understanding_v1.py lambda`: its "
                        "selected_lambda and mix_scale are pinned into the package and override "
                        "--rerank-lambda, so the arm cannot run a lambda nobody validated")
    p.add_argument("--external-candidate-scorer", type=Path, default=None)
    p.add_argument("--scorer-module", type=Path, default=None)
    p.add_argument("--scorer-adapter", choices=("builtin", "taska_loader"), default="builtin",
                   help="taska_loader: the checkpoint is a Task A pcv_semantic_scorer*.pt driven "
                        "through scripts/pcv_scorer_loader_v1.py; online it reads "
                        "mtu3d_query_features straight out of the frozen stage-2 output")
    p.add_argument("--scorer-kind", default="concat")
    p.add_argument("--allow-stub-scorer", action="store_true",
                   help="let the rerank arm run with RANDOM weights (plumbing smoke only)")
    p.add_argument("--stub-seed", type=int, default=20260919)
    p.add_argument("--mtu3d-feature-source", default="mv_seg_fts")
    p.add_argument("--ptv3-pooling", default="masked_mean")
    p.add_argument("--rerank-lambda", type=float, default=1.0)
    p.add_argument("--disable-arm", action="append")
    p.add_argument("--chunk-size", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--order-seed", type=int, default=20260919)
    p.add_argument("--smoke-episodes", type=int, default=1)
    a = p.parse_args(argv)
    if a.oracle_object_candidate and not a.allow_oracle_cheating_arm:
        raise SystemExit("--oracle-object-candidate requires --allow-oracle-cheating-arm")
    out = Path(a.out)
    assert not out.exists(), f"{out} exists; a package directory is written once"
    assert "20260919" in out.name and out.name.startswith(("pcv_", "bare_")), \
        "package directories must be new dirs named pcv_*/bare_* containing 20260919"

    selection_source = SELECTIONS[a.selection]
    selection = json.loads(selection_source.read_text())
    episodes = selection["episodes"]
    if isinstance(episodes, dict):
        episodes = [dict(v, identity_sha256=k) for k, v in episodes.items()]
    if a.selection == "smoke_train":
        # one HM3D TRAIN episode: the GPU smoke must never touch a val episode of a real panel
        episodes = episodes[: max(1, int(a.smoke_episodes))]
        selection = dict(selection, episodes=episodes, episode_count=len(episodes),
                         pcv_smoke_subset_of=str(selection_source),
                         pcv_smoke_subset_sha256=sha(selection_source))

    lambda_pin = None
    if a.lambda_selection:
        sel = json.loads(Path(a.lambda_selection).read_text())
        lambda_pin = dict(path=str(a.lambda_selection), sha256=sha(a.lambda_selection),
                          selected_lambda=float(sel["selected_lambda"]),
                          declined_to_mix=bool(sel.get("declined_to_mix")),
                          mix_scale=sel.get("mix_scale"),
                          selection_rule=sel.get("selection_rule"))
        assert lambda_pin["mix_scale"] in (None, a.mix_scale), (
            f"the lambda was selected under mix_scale={lambda_pin['mix_scale']!r} but the package "
            f"is being built with {a.mix_scale!r}; the two are not interchangeable")
        a.rerank_lambda = lambda_pin["selected_lambda"]
        if lambda_pin["declined_to_mix"]:
            print("[warn] the lambda selection DECLINED TO MIX (selected_lambda = 0.0); the rerank "
                  "arm will reproduce bare bitwise. That is a result, not a bug.")

    scorer_spec = dict(checkpoint=(str(a.external_candidate_scorer) if a.external_candidate_scorer else None),
                       checkpoint_sha256=(sha(a.external_candidate_scorer) if a.external_candidate_scorer else None),
                       module=(str(a.scorer_module) if a.scorer_module else None),
                       module_sha256=(sha(a.scorer_module) if a.scorer_module else None),
                       kind=a.scorer_kind, adapter=a.scorer_adapter,
                       allow_stub=bool(a.allow_stub_scorer), stub_seed=int(a.stub_seed),
                       mtu3d_feature_source=a.mtu3d_feature_source, ptv3_pooling=a.ptv3_pooling)

    e5x_cfg = json.loads((E5X / "package_config.json").read_text())
    prov = dict(e5x_cfg["provenance"])
    prov["role_in_this_package"] = (
        "carrier only: the v182b bare adapter is loaded so that the candidate-local PTv3 memory is "
        "built, and its layer3->4 write is forced to zero by WriteControl, so the published MTU3D "
        "logits are asserted bitwise equal to the native bare baseline on every decision")

    worker_text = (CODE / "scripts/mtu3d_objectnav_worker.py").read_text()
    runner_text = (CODE / "scripts/run_mtu3d_objectnav_ab.py").read_text()
    cfg = dict(
        schema="nav3r-pcv-nav-arm-package-config/v1", experiment=a.experiment,
        program="pcv_pointcloud_value_20260919", generated=time.time(),
        role="oracle_ceiling_and_ptv3_rerank_panel", confirmatory=False, exploratory=True,
        cheating_upper_bound=bool(a.allow_oracle_cheating_arm), banner=BANNER,
        allow_oracle_cheating_arm=bool(a.allow_oracle_cheating_arm),
        runtime_root=str(RUNTIME), code_root=str(CODE), package_source=str(SRC),
        code_sha256={
            "scripts/mtu3d_objectnav_worker.py": sha(CODE / "scripts/mtu3d_objectnav_worker.py"),
            "scripts/run_mtu3d_objectnav_ab.py": sha(CODE / "scripts/run_mtu3d_objectnav_ab.py"),
            "scripts/run_objectnav_v26_eval_h100.sh": sha(CODE / "scripts/run_objectnav_v26_eval_h100.sh"),
            "scripts/pcv_eval_understanding_v1.py": sha(CODE / "scripts/pcv_eval_understanding_v1.py"),
        },
        anchor_counts={
            "worker_goal_coordinates_used": worker_text.count('"goal_coordinates_used": False,'),
            "worker_goal_coordinates_supported": worker_text.count('"goal_coordinates_supported": False,'),
            "runner_goal_flag": runner_text.count('"official_goal_coordinates_passed_to_policy": False,'),
        },
        write_control=dict(path=str(E5X / "writeoff_control.py"), sha256=sha(E5X / "writeoff_control.py"),
                           source="publication/bare_e5x_panel66_20260919_r1/writeoff_control.py"),
        package_file_sha256={f: sha(SRC / f) for f in PACKAGE_FILES},
        allowed_gpus=[4, 5, 6, 7], max_jobs_per_gpu={"4": 3, "5": 5, "6": 5, "7": 5},
        min_free_mib=14 * 1024, launch_spacing_seconds=45.0, nvidia_smi_sample_seconds=30.0,
        gpu_policy_note="GPU 4 hosts another user's resident ~19.4 GB process, hence the lower cap; "
                        "min_free_mib keeps >= 14 GiB free on any card at dispatch time",
        chunk_size=int(a.chunk_size), max_steps=int(a.max_steps), order_seed=int(a.order_seed),
        split=a.split, selection_source=str(selection_source), selection_file="selection.json",
        selection_sha256=sha(selection_source), episode_count=len(episodes),
        scene_count=len({e["scene_id"] for e in episodes}),
        arm_order=["bare", "oracle_object", "bare_rerun", "rerank_zero", "rerank"],
        arms=build_arms(a, scorer_spec), provenance=prov,
        oracle_rule=dict(
            applies_to="object-class decisions only (frontier_probability <= 0.5 and decision_index "
                       "> minimum_object_decision_index, or no frontier candidates)",
            rule="replace the Ground argmax by the object candidate nearest (Euclidean, HM3D world "
                 "frame) to any official goal instance of the target category, if that distance is "
                 "<= oracle_radius_m; otherwise keep the bare choice",
            untouched=["frontier candidate logits", "object/frontier Decision logits", "STOP logic",
                       "the low-level GreedyGeodesicFollower"],
            goal_source="content['goals_by_category'][f'{scene}.basis.glb_{category}'][i]['position'] "
                        "(instance CENTERS; HM3D ObjectNav-v2 stores no bounding box for a goal)",
            only_when_bare_wrong=bool(a.oracle_only_when_bare_wrong),
            only_when_bare_wrong_note="false = the literal rule from the task (re-targets 43.5 % of "
                                      "object-class decisions at 1.0 m to fix 14.5 %); true = fire "
                                      "only when the bare pick is itself outside the radius, which "
                                      "measures 'repair the grounding errors' instead. The audit "
                                      "row records oracle_bare_distance_m either way, so the "
                                      "fired/suppressed split is recoverable from a run of either.",
            candidate_subset="real_obj_pad_masks alone, matching data_utils.py:652/:671; the arm "
                             "asserts real is a subset of valid and that object candidates occupy "
                             "the first S global indices",
            not_a_method=True),
        rerank_rule=dict(
            applies_to="object candidates of object-class decisions only",
            rule="final Ground logits = bare Ground logits + "
                 "pcv_eval_understanding_v1.mix_delta(bare_over_object_candidates, scorer, "
                 "rerank_lambda, mix_scale) -- the SAME function the offline harness uses for "
                 "mix@lambda, imported, not re-implemented, so the lambda that was validated is "
                 "the lambda that runs",
            mix_scale=str(a.mix_scale),
            mix_scale_meaning="standardized: delta = lambda * sigma * z(scorer) with sigma = std of "
                              "the bare Ground logits over the scored candidates; logprob: sigma = 1",
            lambda_selection=lambda_pin,
            control="rerank_zero forces the scorer output to zero and must reproduce bare bitwise"),
    )
    out.mkdir(parents=True)
    (out / "package_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    for f in PACKAGE_FILES:
        shutil.copy2(SRC / f, out / f)
    (out / "cpu_preflight.json").write_text(json.dumps(dict(
        passed=False, note="run `python run_panel.py selftest && python patch_check.py --package . "
                           "&& python run_panel.py dryrun` and the "
                           "one-episode GPU smoke of every arm, then set passed=true"), indent=2))
    (out / "README.md").write_text(
        f"# {a.experiment} pcv nav arms\n\n{BANNER}\n\n"
        f"selection: {a.selection} ({len(episodes)} episodes / {cfg['scene_count']} scenes, "
        f"split {a.split})\n\n"
        "```\npython run_panel.py selftest\npython patch_check.py --package .\npython run_panel.py dryrun\n"
        "python run_panel.py schedule   # only after cpu_preflight.json says passed\n"
        "python record_checks.py --package .\n```\n")
    print(json.dumps(dict(package=str(out), episodes=len(episodes), scenes=cfg["scene_count"],
                          arms={k: v["runs"] for k, v in cfg["arms"].items()},
                          allow_oracle_cheating_arm=cfg["allow_oracle_cheating_arm"],
                          package_file_sha256=cfg["package_file_sha256"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
