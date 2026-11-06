#!/usr/bin/env python3
"""pcv_controls_v2 -- calibrated controls + scene K-fold re-estimation for pcv_probes_20260919_r1.

WHY THIS EXISTS
---------------
The r1 preregistered control for C1 was `ptv3_perm`: the PTv3 blocks deranged across same-class
candidates inside each decision.  Review showed that control is NOT calibrated.  `geom_only` --
a strict SUBSET of the `ptv3` feature set that contains no point evidence whatsoever -- beats
`ptv3_perm` on every task.  So a large part of C1's +16..18 pp is the cost of handing the probe
~2198 unbound feature dimensions, not the worth of the point evidence.  Two further confounds:
the permuted arm was free to pick a different model class than the unpermuted arm, and the r1
confirmation set is only 21-24 scenes, so every delta has a +-8 pp CI.

This script fixes all three, WITHOUT touching the pinned r1 script or any r1 output file:

  1. `controls`  re-scores the frozen r1 arms on the r1 confirmation scenes (asserting it
                 reproduces the published numbers), adds the missing calibration deltas, and
                 trains two new control arms:
                   * `*_gperm`  -- dimension-matched, marginal-preserving GLOBAL permutation
                                  (same width as the treatment, all binding destroyed)
                   * `*_perm_pinned` / `*_gperm_pinned` -- the controls refit with the model
                                  class AND hyper-parameters pinned to the treatment's choice.
  2. `kfold`     re-estimates every delta with 5-fold scene-disjoint cross-validation over all
                 145 S2 scenes (every scene is a test scene exactly once), which raises the
                 bootstrap cluster count from 21-24 to ~145 and the decision count from ~560 to
                 ~3700.  Model choice happens on an INNER selection split of each fold's training
                 scenes; no test scene is ever seen during fitting or selection.
  3. `summary`   writes one cross-task table.

Everything here is EXPLORATORY and POST-HOC with respect to the r1 preregistration: the deltas
added were chosen after seeing r1's results.  The r1 C1/C2 verdicts are neither replaced nor
re-run -- they stand as registered.  No policy is run, nothing confirmatory is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

R = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
         "physbench_nav3r_objectnav_20260814/runtime")
CODE = R / "staging/bare_frame_20260918/code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from scripts import pcv_probes_v1 as P  # noqa: E402

OUT = R / "ptv3/pcv_probes_20260919_r1"
R1_ARMS = ["geom_only", "mtu3d", "ptv3", "ptv3_perm", "concat", "concat_perm",
           "ptv3_lifted", "concat_lifted"]
TASKS = ["sem", "sem15", "teacher_object", "teacher_frontier"]
METRICS = ("top1", "auc", "nll")


# --------------------------------------------------------------------------- #
# feature sets: r1 sets + the new dimension-matched global-permutation controls
# --------------------------------------------------------------------------- #
def feature_sets() -> dict[str, dict[str, Any]]:
    sets = {name: dict(spec) for name, spec in P.FEATURE_SETS.items()}
    for base, new in (("ptv3", "ptv3_gperm"), ("concat", "concat_gperm")):
        sets[new] = {
            "blocks": list(P.FEATURE_SETS[base]["blocks"]),
            "goal": True,
            "permute": ["ptv3_pool", "ptv3_geom"],
            "perm_source": "global",
            "doc": (f"CONTROL (new in r2): identical feature set and width to '{base}' with the "
                    "PTv3 blocks permuted GLOBALLY across every valid same-class candidate in the "
                    "whole corpus. Each dimension's marginal distribution is preserved EXACTLY "
                    "(it is a relabelling of the same rows), while candidate-, decision- and "
                    "scene-level binding are all destroyed. This is the reference that tells you "
                    "how much of a permuted arm's deficit is simply the cost of extra dimensions."),
        }
    return sets


# pinned control arms: (arm name, feature set it uses, arm whose config it copies)
PINNED = [
    ("ptv3_perm_pinned", "ptv3_perm", "ptv3"),
    ("ptv3_gperm_pinned", "ptv3_gperm", "ptv3"),
    ("concat_perm_pinned", "concat_perm", "concat"),
    ("concat_gperm_pinned", "concat_gperm", "concat"),
]
GRID_ARMS = ["ptv3_gperm", "concat_gperm"]

# every delta reported, for every task and every metric
DELTAS: list[tuple[str, str, str, str]] = [
    ("C1_r1_ptv3_vs_ptv3_perm", "ptv3", "ptv3_perm",
     "r1 PREREGISTERED C1. Uncalibrated: the control loses dimensions' worth of accuracy on top of "
     "losing binding (see CAL_geom_vs_ptv3_perm)."),
    ("C1_arch_pinned", "ptv3", "ptv3_perm_pinned",
     "C1 with the control's model class and hyper-parameters pinned to the treatment's choice, "
     "removing the model-selection confound."),
    ("C1_vs_global_null", "ptv3", "ptv3_gperm",
     "C1 against a dimension-matched, marginal-preserving global permutation."),
    ("C1_vs_global_null_pinned", "ptv3", "ptv3_gperm_pinned",
     "as above, model class pinned to the treatment."),
    ("NESTED_ptv3_vs_geom_only", "ptv3", "geom_only",
     "THE HONEST POINT-EVIDENCE TEST. geom_only is a strict SUBSET of ptv3 (candidate box geometry "
     "+ goal tokens, zero point evidence), so this asks directly whether the PTv3 local memory buys "
     "anything over a no-point-evidence prior. Conservative: ptv3 also pays the extra-dimension cost."),
    ("CAL_geom_only_vs_ptv3_perm", "geom_only", "ptv3_perm",
     "DIAGNOSTIC that exposes the miscalibration: how far the r1 permuted control sits BELOW an arm "
     "with no point evidence at all. Anything above zero is pure artefact."),
    ("CAL_geom_only_vs_ptv3_gperm", "geom_only", "ptv3_gperm",
     "the same cost measured against the marginal-preserving global null."),
    ("CAL_ptv3_perm_vs_ptv3_gperm", "ptv3_perm", "ptv3_gperm",
     "value of DECISION-LEVEL (unbound) PTv3 structure: the within-decision control keeps it, the "
     "global control does not."),
    ("C2_r1_concat_vs_mtu3d", "concat", "mtu3d",
     "r1 PREREGISTERED C2 (complementarity)."),
    ("C1b_r1_concat_vs_concat_perm", "concat", "concat_perm",
     "r1 C1b. Same miscalibration as C1 -- see CAL_concat_perm_vs_geom_only."),
    ("C1b_arch_pinned", "concat", "concat_perm_pinned",
     "C1b with the control's model class pinned to concat's choice."),
    ("C1b_vs_global_null", "concat", "concat_gperm",
     "C1b against the dimension-matched global null."),
    ("CAL_concat_perm_vs_geom_only", "concat_perm", "geom_only",
     "whether the permuted concat arm is even above a no-point-evidence arm."),
    ("NESTED_concat_vs_geom_only", "concat", "geom_only", "descriptive."),
    ("D_mtu3d_vs_bare_logit", "mtu3d", "bare_mtu3d_logit",
     "READOUT HEADROOM: a trained probe over the frozen MTU3D per-candidate state vs the deployed "
     "frozen ground head. Read this label-by-label: L_teacher is a NAVIGATION label the OVON head "
     "was never fit to, so a large value there is largely label mismatch."),
    ("D_concat_vs_bare_logit", "concat", "bare_mtu3d_logit", "descriptive."),
    ("D_mtu3d_vs_geom_only", "mtu3d", "geom_only", "descriptive."),
    ("D_ptv3_lifted_vs_mtu3d", "ptv3_lifted", "mtu3d",
     "DESCRIPTIVE ONLY, NOT independent point evidence: ptv3_lifted adds local_semantic_features, "
     "which the cache itself labels same_source_semantic_lifting -- the same RGB source as MTU3D's "
     "mv_seg_fts. It shows a point-cloud-SHAPED reader is competitive, not that geometry alone is."),
    ("D_ptv3_lifted_vs_bare_logit", "ptv3_lifted", "bare_mtu3d_logit", "same caveat as above."),
    ("D_ptv3_lifted_vs_ptv3", "ptv3_lifted", "ptv3",
     "how much of ptv3_lifted is the shared-RGB channel rather than the point tokens."),
    ("D_concat_lifted_vs_concat", "concat_lifted", "concat", "descriptive."),
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def global_class_permutation(data, seed: int):
    """One random n-cycle over every VALID candidate of each class, corpus-wide.

    Guaranteed derangement (no candidate keeps its own PTv3 block) and an exact relabelling, so
    every per-dimension marginal of the permuted block equals the real one.
    """
    rng = np.random.default_rng(seed)
    total = int(data.features.shape[0])
    source = np.arange(total, dtype=np.int64)
    valid = data.valid.cpu().numpy()
    is_object = data.is_object.cpu().numpy()
    moved = 0
    for want_object in (True, False):
        members = np.nonzero(valid & (is_object == want_object))[0]
        if members.size < 2:
            continue
        cycle = members[rng.permutation(members.size)]
        source[cycle] = np.roll(cycle, 1)
        moved += int(members.size)
    return torch.tensor(source, dtype=torch.long, device=data.device), moved


def build(data, view, spec: Mapping[str, Any], perms: Mapping[str, Any]):
    source = perms["global"] if spec.get("perm_source") == "global" else perms["within"]
    return P.build_matrix(data, view, spec, source, torch)


def bare_scores(data, view, rows):
    return data.block("mtu3d_scalar", view.src.index_select(0, rows))[:, 0].float()


def score_arm(model, X, view, groups_t, mean, std):
    rows, _, _, _ = P.rows_for_groups(view, groups_t, torch)
    with torch.no_grad():
        return P.score_rows(model, X, rows, mean, std, torch)


def boot(values, scenes, seed: int, replicates: int) -> dict[str, float]:
    point, lo, hi, *_ = P.scene_bootstrap(np.asarray(values, dtype=np.float64),
                                          np.asarray(scenes), replicates=replicates, seed=seed)
    return {"value": point, "ci95_low": lo, "ci95_high": hi}


def delta_table(per_arm: Mapping[str, Mapping[str, np.ndarray]], scenes, seed, replicates):
    out: dict[str, Any] = {}
    for label, a, b, note in DELTAS:
        if a not in per_arm or b not in per_arm:
            continue
        entry: dict[str, Any] = {"a": a, "b": b, "note": note}
        for metric in METRICS:
            entry[metric] = P.paired_delta(per_arm[a][metric], per_arm[b][metric], scenes,
                                           replicates=replicates, seed=seed)
        entry["significant_top1"] = bool(entry["top1"]["ci95_low"] > 0 or entry["top1"]["ci95_high"] < 0)
        out[label] = entry
    return out


def prepare(task: str, device, cap: int, seed: int):
    data = P.ProbeData(OUT / "features", cap=cap, device=device, torch=torch)
    view = P.TaskView(data, task, torch)
    within = P.derangement_rows(data, torch, seed=seed + 101)          # identical to r1
    glob, moved = global_class_permutation(data, seed=seed + 20261021)
    return data, view, {"within": within, "global": glob, "global_moved": moved}


# --------------------------------------------------------------------------- #
# command: controls (r1 confirmation scenes, frozen r1 arms + new control arms)
# --------------------------------------------------------------------------- #
def command_controls(args) -> None:
    device = torch.device(args.device)
    task = args.task
    started = time.time()
    data, view, perms = prepare(task, device, args.cap, args.seed)
    split = P.load_split()
    groups = {name: view.subset(set(scenes)) for name, scenes in split.items()}
    sets = feature_sets()
    published = json.loads((OUT / f"confirmation_{task}.json").read_text())

    conf_t = torch.tensor(groups["confirmation"], device=device, dtype=torch.long)
    scenes = view.scene[groups["confirmation"]]
    rows, _, _, _ = P.rows_for_groups(view, conf_t, torch)

    per_arm: dict[str, dict[str, np.ndarray]] = {}
    arm_info: dict[str, Any] = {}
    drift: dict[str, float] = {}

    # --- 1. frozen r1 arms, reproduced ------------------------------------
    for name in R1_ARMS:
        spec = sets[name]
        blob = torch.load(OUT / "arms" / task / f"{name}.pt", map_location=device, weights_only=False)
        X = build(data, view, spec, perms)
        if int(blob["dim"]) != int(X.shape[1]):
            raise RuntimeError(f"{name}: width drift {blob['dim']} vs {X.shape[1]}")
        model = P.make_model(blob["config"]["kind"], X.shape[1], torch).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        scores = score_arm(model, X, view, conf_t, blob["mean"].to(device), blob["std"].to(device))
        per_arm[name] = P.full_metrics(scores, view, conf_t, torch)
        arm_info[name] = {"doc": spec["doc"], "config": blob["config"], "dim": int(X.shape[1]),
                          "source": "frozen r1 checkpoint", "trained": "r1 training scenes"}
        drift[name] = abs(float(np.mean(per_arm[name]["top1"]))
                          - float(published["results"][name]["top1"]["value"]))
        del X, model
        torch.cuda.empty_cache()
    per_arm["bare_mtu3d_logit"] = P.full_metrics(bare_scores(data, view, rows), view, conf_t, torch)
    arm_info["bare_mtu3d_logit"] = {"doc": "reference: bare frozen MTU3D baseline_ground_logits",
                                    "config": None, "dim": 1, "source": "cache", "trained": "none"}
    drift["bare_mtu3d_logit"] = abs(float(np.mean(per_arm["bare_mtu3d_logit"]["top1"]))
                                    - float(published["results"]["bare_mtu3d_logit"]["top1"]["value"]))
    worst = max(drift.values())
    if worst > 1e-6:
        raise RuntimeError(f"failed to reproduce the r1 confirmation Top-1 (max drift {worst:.3e})")
    print(f"[{task}] reproduced all {len(drift)} r1 arms, max Top-1 drift {worst:.2e}", flush=True)

    # --- 2. new control arms ----------------------------------------------
    arms_dir = OUT / "arms_r2" / task
    arms_dir.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, dict[str, Any]] = {name: arm_info[name]["config"] for name in R1_ARMS}
    for name in GRID_ARMS:
        spec = sets[name]
        X = build(data, view, spec, perms)
        best = None
        trials = []
        for config in P.GRID:
            model, mean, std, info = P.fit_probe(
                X, view, groups["training"], groups["selection"],
                kind=config["kind"], lr=config["lr"], wd=config["wd"],
                epochs=args.epochs, patience=args.patience, batch_groups=args.batch_groups,
                seed=args.seed, torch=torch)
            trials.append({**config, "selection_top1": info["top1"], "best_epoch": info["epoch"]})
            if best is None or info["top1"] > best["selection_top1"]:
                best = {**config, "selection_top1": info["top1"], "best_epoch": info["epoch"]}
                torch.save({"schema": "nav3r-pcv-probe-arm-r2/v1", "task": task, "feature_set": name,
                            "blocks": list(spec["blocks"]), "permute": list(spec["permute"]),
                            "perm_source": spec.get("perm_source", "within_decision"),
                            "dim": int(X.shape[1]), "config": config, "state_dict": info["state"],
                            "mean": mean.cpu(), "std": std.cpu(),
                            "selection_top1": info["top1"], "best_epoch": info["epoch"],
                            "seed": args.seed, "cap": args.cap}, arms_dir / f"{name}.pt")
            del model
            torch.cuda.empty_cache()
        blob = torch.load(arms_dir / f"{name}.pt", map_location=device, weights_only=False)
        model = P.make_model(blob["config"]["kind"], X.shape[1], torch).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        scores = score_arm(model, X, view, conf_t, blob["mean"].to(device), blob["std"].to(device))
        per_arm[name] = P.full_metrics(scores, view, conf_t, torch)
        chosen[name] = blob["config"]
        arm_info[name] = {"doc": spec["doc"], "config": blob["config"], "dim": int(X.shape[1]),
                          "source": "trained in r2 (grid selected on the r1 selection scenes)",
                          "trained": "r1 training scenes", "trials": trials}
        print(f"[{task}] {name:20s} dim={X.shape[1]:5d} chosen={blob['config']} "
              f"conf_top1={100*float(np.mean(per_arm[name]['top1'])):.2f}", flush=True)
        del X, model
        torch.cuda.empty_cache()

    for name, source_set, pin_from in PINNED:
        spec = sets[source_set]
        config = chosen[pin_from]
        X = build(data, view, spec, perms)
        model, mean, std, info = P.fit_probe(
            X, view, groups["training"], groups["selection"],
            kind=config["kind"], lr=config["lr"], wd=config["wd"],
            epochs=args.epochs, patience=args.patience, batch_groups=args.batch_groups,
            seed=args.seed, torch=torch)
        torch.save({"schema": "nav3r-pcv-probe-arm-r2/v1", "task": task, "feature_set": name,
                    "base_feature_set": source_set, "pinned_to": pin_from, "dim": int(X.shape[1]),
                    "config": config, "state_dict": info["state"], "mean": mean.cpu(),
                    "std": std.cpu(), "selection_top1": info["top1"], "best_epoch": info["epoch"],
                    "seed": args.seed, "cap": args.cap}, arms_dir / f"{name}.pt")
        model.eval()
        scores = score_arm(model, X, view, conf_t, mean, std)
        per_arm[name] = P.full_metrics(scores, view, conf_t, torch)
        arm_info[name] = {
            "doc": (f"CONTROL (new in r2): the '{source_set}' features refit with the model class "
                    f"and hyper-parameters PINNED to the '{pin_from}' arm's choice, so the "
                    f"comparison isolates binding rather than model selection."),
            "config": config, "dim": int(X.shape[1]),
            "source": f"trained in r2, config pinned to arm '{pin_from}'",
            "trained": "r1 training scenes", "selection_top1": info["top1"]}
        print(f"[{task}] {name:20s} pinned={config} conf_top1="
              f"{100*float(np.mean(per_arm[name]['top1'])):.2f}", flush=True)
        del X, model
        torch.cuda.empty_cache()

    results = {name: {metric: boot(metrics[metric], scenes, args.seed + 7, args.bootstrap)
                      for metric in METRICS} for name, metrics in per_arm.items()}
    report = {
        "schema": "nav3r-pcv-calibrated-controls/v1",
        "exploratory": True, "post_hoc": True,
        "banner": ("EXPLORATORY, POST-HOC. The deltas here were chosen AFTER the r1 preregistered "
                   "evaluation, in response to a review. They do NOT replace or re-run the r1 C1/C2 "
                   "verdicts, which stand as registered. No policy was run or changed."),
        "task": task, "task_doc": P.TASKS[task]["doc"],
        "r1_confirmation_report_sha256": sha(OUT / f"confirmation_{task}.json"),
        "r1_preregistration_sha256": sha(OUT / "preregistration.json"),
        "reproduction_of_r1_arms": {"max_abs_top1_drift": worst, "per_arm_abs_drift": drift},
        "confirmation_decisions": int(len(groups["confirmation"])),
        "confirmation_scenes": sorted(set(scenes.tolist())),
        "within_decision_permutation_seed": args.seed + 101,
        "global_permutation_seed": args.seed + 20261021,
        "global_permutation_candidates_moved": int(perms["global_moved"]),
        "cap_decisions_per_scene": args.cap, "seed": args.seed,
        "bootstrap_replicates": args.bootstrap,
        "arms": arm_info, "results": results,
        "paired_deltas": delta_table(per_arm, scenes, args.seed + 7, args.bootstrap),
        "seconds": round(time.time() - started, 1),
    }
    path = OUT / f"calibrated_controls_{task}.json"
    if path.exists() and not args.force:
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------- #
# command: kfold (all 145 S2 scenes, scene-disjoint 5-fold)
# --------------------------------------------------------------------------- #
def scene_folds(scenes_all: list[str], k: int, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(scenes_all))
    folds: list[list[str]] = [[] for _ in range(k)]
    for rank, index in enumerate(order):
        folds[rank % k].append(scenes_all[int(index)])
    return [sorted(fold) for fold in folds]


def command_kfold(args) -> None:
    device = torch.device(args.device)
    task = args.task
    started = time.time()
    data, view, perms = prepare(task, device, args.cap, args.seed)
    split = P.load_split()
    scenes_all = sorted(set(split["training"]) | set(split["selection"]) | set(split["confirmation"]))
    folds = scene_folds(scenes_all, args.folds, args.fold_seed)
    sets = feature_sets()

    kfold_arms = R1_ARMS + GRID_ARMS
    order_positions: list[np.ndarray] = []
    fold_of: list[int] = []
    for index, fold in enumerate(folds):
        positions = view.subset(set(fold))
        order_positions.append(positions)
        fold_of.extend([index] * len(positions))
    positions_all = np.concatenate(order_positions) if order_positions else np.array([], dtype=int)
    scenes = view.scene[positions_all]
    print(f"[{task}] kfold decisions={len(positions_all)} scenes={len(set(scenes.tolist()))} "
          f"folds={[len(p) for p in order_positions]}", flush=True)

    # X is independent of the fold: build each arm's matrix once, reuse it across folds, free it
    fold_train: list[np.ndarray] = []
    fold_inner: list[np.ndarray] = []
    fold_test: list[torch.Tensor] = []
    for index, fold in enumerate(folds):
        test_scenes = set(fold)
        rest = [s for s in scenes_all if s not in test_scenes]
        rng = np.random.default_rng(args.fold_seed + 1000 + index)
        inner = set(rng.choice(rest, size=max(2, len(rest) // 5), replace=False).tolist())
        fold_train.append(np.asarray([g for g in range(view.n_groups)
                                      if view.scene[g] not in test_scenes and view.scene[g] not in inner]))
        fold_inner.append(np.asarray([g for g in range(view.n_groups) if view.scene[g] in inner]))
        fold_test.append(torch.tensor(order_positions[index], device=device, dtype=torch.long))

    per_arm: dict[str, dict[str, np.ndarray]] = {}
    arm_info: dict[str, Any] = {}
    chosen_per_fold: dict[str, list[dict[str, Any]]] = {}

    # reference arm (no training)
    pieces = {metric: [] for metric in METRICS}
    for index in range(len(folds)):
        rows, _, _, _ = P.rows_for_groups(view, fold_test[index], torch)
        metrics = P.full_metrics(bare_scores(data, view, rows), view, fold_test[index], torch)
        for metric in METRICS:
            pieces[metric].append(metrics[metric])
    per_arm["bare_mtu3d_logit"] = {m: np.concatenate(pieces[m]) for m in METRICS}
    arm_info["bare_mtu3d_logit"] = {"doc": "reference: bare frozen MTU3D baseline_ground_logits",
                                    "config": None, "dim": 1}

    for name in kfold_arms:
        spec = sets[name]
        X = build(data, view, spec, perms)
        pieces = {metric: [] for metric in METRICS}
        picks = []
        for index in range(len(folds)):
            best = None
            for config in P.GRID:
                model, mean, std, info = P.fit_probe(
                    X, view, fold_train[index], fold_inner[index],
                    kind=config["kind"], lr=config["lr"], wd=config["wd"],
                    epochs=args.epochs, patience=args.patience,
                    batch_groups=args.batch_groups, seed=args.seed, torch=torch)
                if best is None or info["top1"] > best["inner_top1"]:
                    best = {**config, "inner_top1": info["top1"], "best_epoch": info["epoch"],
                            "state": info["state"], "mean": mean, "std": std}
                del model
            model = P.make_model(best["kind"], X.shape[1], torch).to(device)
            model.load_state_dict(best["state"])
            model.eval()
            scores = score_arm(model, X, view, fold_test[index], best["mean"], best["std"])
            metrics = P.full_metrics(scores, view, fold_test[index], torch)
            for metric in METRICS:
                pieces[metric].append(metrics[metric])
            picks.append({k: best[k] for k in ("kind", "lr", "wd", "inner_top1", "best_epoch")})
            del model
            torch.cuda.empty_cache()
        per_arm[name] = {m: np.concatenate(pieces[m]) for m in METRICS}
        chosen_per_fold[name] = picks
        arm_info[name] = {"doc": spec["doc"], "dim": int(X.shape[1]),
                          "config_per_fold": picks,
                          "model_kinds": sorted({p["kind"] for p in picks})}
        print(f"[{task}] kfold {name:16s} dim={X.shape[1]:5d} "
              f"top1={100*float(np.mean(per_arm[name]['top1'])):.2f} "
              f"kinds={sorted({p['kind'] for p in picks})} ({time.time()-started:.0f}s)", flush=True)
        del X
        torch.cuda.empty_cache()

    for name, source_set, pin_from in PINNED:
        spec = sets[source_set]
        X = build(data, view, spec, perms)
        pieces = {metric: [] for metric in METRICS}
        picks = []
        for index in range(len(folds)):
            config = chosen_per_fold[pin_from][index]
            model, mean, std, info = P.fit_probe(
                X, view, fold_train[index], fold_inner[index],
                kind=config["kind"], lr=config["lr"], wd=config["wd"],
                epochs=args.epochs, patience=args.patience,
                batch_groups=args.batch_groups, seed=args.seed, torch=torch)
            model.eval()
            scores = score_arm(model, X, view, fold_test[index], mean, std)
            metrics = P.full_metrics(scores, view, fold_test[index], torch)
            for metric in METRICS:
                pieces[metric].append(metrics[metric])
            picks.append({"kind": config["kind"], "lr": config["lr"], "wd": config["wd"],
                          "inner_top1": info["top1"], "best_epoch": info["epoch"],
                          "pinned_to": pin_from})
            del model
            torch.cuda.empty_cache()
        per_arm[name] = {m: np.concatenate(pieces[m]) for m in METRICS}
        arm_info[name] = {
            "doc": (f"CONTROL (new in r2): '{source_set}' features, model class and "
                    f"hyper-parameters pinned per fold to the '{pin_from}' arm's choice."),
            "dim": int(X.shape[1]), "config_per_fold": picks}
        print(f"[{task}] kfold {name:20s} top1={100*float(np.mean(per_arm[name]['top1'])):.2f} "
              f"({time.time()-started:.0f}s)", flush=True)
        del X
        torch.cuda.empty_cache()

    results = {name: {metric: boot(metrics[metric], scenes, args.seed + 7, args.bootstrap)
                      for metric in METRICS} for name, metrics in per_arm.items()}
    report = {
        "schema": "nav3r-pcv-kfold-controls/v1",
        "exploratory": True, "post_hoc": True,
        "banner": ("EXPLORATORY, POST-HOC re-estimation with more statistical power. Scene-disjoint "
                   "5-fold CV over all 145 S2 scenes: every scene is a test scene exactly once, "
                   "model choice happens on an INNER selection split of each fold's training scenes, "
                   "and no test scene is ever fitted or selected on. This is NOT a new preregistered "
                   "confirmation -- the arms, the grid and the deltas were all chosen with knowledge "
                   "of r1, and 22-24 of these 145 scenes were the r1 confirmation scenes, so the "
                   "estimate is not independent of r1. It is reported because the r1 confirmation "
                   "set (21-24 scenes) cannot resolve effects smaller than about +-8 pp."),
        "task": task, "task_doc": P.TASKS[task]["doc"],
        "folds": {"k": args.folds, "fold_seed": args.fold_seed,
                  "scenes_per_fold": [len(f) for f in folds], "assignment": folds,
                  "inner_selection_fraction": 0.2},
        "decisions": int(len(positions_all)),
        "scenes": int(len(set(scenes.tolist()))),
        "decisions_per_fold": [int(len(p)) for p in order_positions],
        "within_decision_permutation_seed": args.seed + 101,
        "global_permutation_seed": args.seed + 20261021,
        "cap_decisions_per_scene": args.cap, "seed": args.seed,
        "bootstrap_replicates": args.bootstrap,
        "mean_eligible_per_decision": float(np.mean(view.eligible_count[positions_all])),
        "mean_positives_per_decision": float(np.mean(view.positive_count[positions_all])),
        "group_drop_reasons": view.drop_reasons,
        "arms": arm_info, "results": results,
        "paired_deltas": delta_table(per_arm, scenes, args.seed + 7, args.bootstrap),
        "seconds": round(time.time() - started, 1),
    }
    path = OUT / f"kfold_{task}.json"
    if path.exists() and not args.force:
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------- #
# command: summary
# --------------------------------------------------------------------------- #
def command_summary(args) -> None:
    summary: dict[str, Any] = {
        "schema": "nav3r-pcv-controls-summary/v1", "exploratory": True, "post_hoc": True,
        "banner": ("Cross-task view of the calibrated controls. The r1 preregistered C1/C2 verdicts "
                   "are quoted unchanged; everything else is post-hoc."),
        "stages": {}, "sources": {},
    }
    for stage, prefix in (("r1_confirmation_scenes", "calibrated_controls"), ("kfold_145_scenes", "kfold")):
        block: dict[str, Any] = {}
        for task in TASKS:
            path = OUT / f"{prefix}_{task}.json"
            if not path.exists():
                continue
            report = json.loads(path.read_text())
            summary["sources"][path.name] = sha(path)
            block[task] = {
                "decisions": report.get("confirmation_decisions", report.get("decisions")),
                "scenes": (len(report["confirmation_scenes"]) if "confirmation_scenes" in report
                           else report["scenes"]),
                "top1": {arm: report["results"][arm]["top1"] for arm in sorted(report["results"])},
                "auc": {arm: report["results"][arm]["auc"] for arm in sorted(report["results"])},
                "deltas_top1": {label: {"delta": entry["top1"]["delta"],
                                        "ci95_low": entry["top1"]["ci95_low"],
                                        "ci95_high": entry["top1"]["ci95_high"],
                                        "significant": entry["significant_top1"]}
                                for label, entry in sorted(report["paired_deltas"].items())},
                "deltas_auc": {label: {"delta": entry["auc"]["delta"],
                                       "ci95_low": entry["auc"]["ci95_low"],
                                       "ci95_high": entry["auc"]["ci95_high"]}
                               for label, entry in sorted(report["paired_deltas"].items())},
                "model_kinds": {arm: info.get("model_kinds", info.get("config"))
                                for arm, info in sorted(report["arms"].items())},
            }
        summary["stages"][stage] = block
    summary["r1_preregistered_claims_unchanged"] = {
        task: json.loads((OUT / f"confirmation_{task}.json").read_text())["claims"]
        for task in TASKS if (OUT / f"confirmation_{task}.json").exists()}
    summary["delta_definitions"] = {label: {"a": a, "b": b, "note": note}
                                    for label, a, b, note in DELTAS}
    path = OUT / "calibrated_controls_summary.json"
    if path.exists() and not args.force:
        raise FileExistsError(path)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {path}")


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("controls", command_controls), ("kfold", command_kfold)):
        node = sub.add_parser(name)
        node.add_argument("--task", required=True, choices=TASKS)
        node.add_argument("--device", default="cuda:0")
        node.add_argument("--cap", type=int, default=96)
        node.add_argument("--seed", type=int, default=20260919)
        node.add_argument("--epochs", type=int, default=30)
        node.add_argument("--patience", type=int, default=6)
        node.add_argument("--batch-groups", type=int, default=256)
        node.add_argument("--bootstrap", type=int, default=10000)
        node.add_argument("--force", action="store_true")
        if name == "kfold":
            node.add_argument("--folds", type=int, default=5)
            node.add_argument("--fold-seed", type=int, default=20260919)
        node.set_defaults(func=func)
    node = sub.add_parser("summary")
    node.add_argument("--force", action="store_true")
    node.set_defaults(func=command_summary)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
