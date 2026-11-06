#!/usr/bin/env python3
"""pcv_posthoc_v1 -- EXPLORATORY, POST-HOC slicing of the pcv_probes_20260919_r1 confirmation run.

Everything here is decided AFTER the preregistered C1/C2 evaluation and is therefore exploratory:
it can generate hypotheses about WHERE the reconstructed point cloud would help, but it cannot
support a claim.  It re-scores the same frozen arms on the same 24 confirmation scenes; it trains
nothing and writes no new model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
         "physbench_nav3r_objectnav_20260814/runtime")
sys.path[:0] = [str(R / "staging/bare_frame_20260918/code")]
from scripts import pcv_probes_v1 as P  # noqa: E402

OUT = R / "ptv3/pcv_probes_20260919_r1"
ARMS = ["bare_mtu3d_logit", "geom_only", "mtu3d", "ptv3", "ptv3_perm", "concat",
        "concat_perm", "ptv3_lifted", "concat_lifted"]


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boot(values, scenes, seed=20260926, replicates=10000):
    point, lo, hi, *_ = P.scene_bootstrap(np.asarray(values, dtype=np.float64),
                                          np.asarray(scenes), replicates=replicates, seed=seed)
    return {"value": point, "ci95_low": lo, "ci95_high": hi, "n": int(len(values))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--tasks", default="sem,teacher_object")
    args = parser.parse_args()

    device = torch.device(args.device)
    data = P.ProbeData(OUT / "features", cap=args.cap, device=device, torch=torch)
    perm = P.derangement_rows(data, torch, seed=args.seed + 101)
    split = P.load_split()
    token_share = data.block("ptv3_geom", torch.arange(data.features.shape[0], device=device))[:, 0].float()

    report = {"schema": "nav3r-pcv-probe-posthoc/v1", "exploratory": True,
              "not_confirmatory_banner": "POST-HOC EXPLORATORY SLICING; hypothesis generation only",
              "preregistration_sha256": sha(OUT / "preregistration.json"), "tasks": {}}

    for task in args.tasks.split(","):
        view = P.TaskView(data, task, torch)
        positions = view.subset(set(split["confirmation"]))
        groups_t = torch.tensor(positions, dtype=torch.long, device=device)
        scenes = view.scene[positions]
        rows, _, _, _ = P.rows_for_groups(view, groups_t, torch)
        data_rows = view.src.index_select(0, rows)
        meta = [data.meta[view.groups[p]] for p in positions]

        scored = {}
        for name in ARMS:
            if name == "bare_mtu3d_logit":
                scores = data.block("mtu3d_scalar", data_rows)[:, 0].float()
            else:
                spec = P.FEATURE_SETS[name]
                blob = torch.load(OUT / "arms" / task / f"{name}.pt", map_location=device,
                                  weights_only=False)
                X = P.build_matrix(data, view, spec, perm, torch)
                model = P.make_model(blob["config"]["kind"], X.shape[1], torch).to(device)
                model.load_state_dict(blob["state_dict"])
                model.eval()
                with torch.no_grad():
                    scores = P.score_rows(model, X, rows, blob["mean"].to(device),
                                          blob["std"].to(device), torch)
                del X, model
                torch.cuda.empty_cache()
            scored[name] = P.full_metrics(scores, view, groups_t, torch)

        # per-decision descriptors -----------------------------------------
        counts = view.eligible_count[positions]
        positives = view.positive_count[positions]
        gpos = torch.repeat_interleave(torch.arange(groups_t.numel(), device=device),
                                       view.sizes.index_select(0, groups_t))
        tokens = torch.zeros(groups_t.numel(), device=device)
        tokens.scatter_add_(0, gpos, token_share.index_select(0, data_rows))
        tokens = (tokens / view.sizes.index_select(0, groups_t).float() * 64).cpu().numpy()

        entry = {
            "decisions": int(len(positions)), "scenes": sorted(set(scenes.tolist())),
            "overall_top1": {a: boot(scored[a]["top1"], scenes) for a in ARMS},
            "slices": {}, "contingency": {},
        }
        slices = {
            "decision_index<=3 (forced-frontier regime)": np.asarray([m["decision_index"] <= 3 for m in meta]),
            "decision_index>=4": np.asarray([m["decision_index"] >= 4 for m in meta]),
            "eligible_candidates<=40": counts <= 40,
            "eligible_candidates>40": counts > 40,
            "positives==1 (unique target)": positives == 1,
            "positives>=2": positives >= 2,
            "mean_ptv3_tokens<=32 (sparse reconstruction)": tokens <= 32,
            "mean_ptv3_tokens>32 (dense reconstruction)": tokens > 32,
        }
        for category in sorted({m["object_category"] for m in meta}):
            slices[f"category={category}"] = np.asarray([m["object_category"] == category for m in meta])
        for name, mask in slices.items():
            if mask.sum() < 20:
                continue
            block = {"n": int(mask.sum()), "scenes": int(len(set(scenes[mask].tolist())))}
            for arm in ("bare_mtu3d_logit", "mtu3d", "ptv3", "ptv3_perm", "concat"):
                block[arm] = boot(scored[arm]["top1"][mask], scenes[mask])
            block["ptv3_minus_perm"] = P.paired_delta(
                scored["ptv3"]["top1"][mask], scored["ptv3_perm"]["top1"][mask],
                scenes[mask], replicates=10000, seed=20260926)
            block["concat_minus_mtu3d"] = P.paired_delta(
                scored["concat"]["top1"][mask], scored["mtu3d"]["top1"][mask],
                scenes[mask], replicates=10000, seed=20260926)
            entry["slices"][name] = block

        # rescue / damage contingency --------------------------------------
        for a, b in (("concat", "mtu3d"), ("concat", "bare_mtu3d_logit"), ("ptv3", "mtu3d")):
            va, vb = scored[a]["top1"] > 0.5, scored[b]["top1"] > 0.5
            entry["contingency"][f"{a}_vs_{b}"] = {
                "both_correct": int((va & vb).sum()),
                f"{a}_only_rescued": int((va & ~vb).sum()),
                f"{b}_only_broken": int((~va & vb).sum()),
                "both_wrong": int((~va & ~vb).sum()),
                "net_rescue": P.paired_delta((va & ~vb).astype(np.float64),
                                             (~va & vb).astype(np.float64), scenes,
                                             replicates=10000, seed=20260926),
            }
        # how often is the target reachable at all in this candidate set ----
        all_groups = np.arange(len(data.meta))
        conf_all = [g for g in all_groups if data.meta[g]["scene_id"] in set(split["confirmation"])]
        entry["proposal_coverage"] = {
            "confirmation_decisions_total": int(len(conf_all)),
            "kept_after_label_filter": int(len(positions)),
            "dropped_no_positive_candidate": int(view.drop_reasons["no_positive"]),
            "note": ("decisions with no label-positive candidate are excluded from every Top-1 above; "
                     "for L_sem that is the 'target not yet reconstructed as a candidate' case"),
        }
        report["tasks"][task] = entry
        print(f"[{task}] decisions={len(positions)} scenes={len(set(scenes.tolist()))}", flush=True)
        for name, block in entry["slices"].items():
            print(f"  {name:46s} n={block['n']:4d} mtu3d={100*block['mtu3d']['value']:5.1f} "
                  f"ptv3={100*block['ptv3']['value']:5.1f} perm={100*block['ptv3_perm']['value']:5.1f} "
                  f"concat={100*block['concat']['value']:5.1f}  "
                  f"ptv3-perm {100*block['ptv3_minus_perm']['delta']:+6.2f}"
                  f"[{100*block['ptv3_minus_perm']['ci95_low']:+6.2f},{100*block['ptv3_minus_perm']['ci95_high']:+6.2f}]  "
                  f"concat-mtu3d {100*block['concat_minus_mtu3d']['delta']:+6.2f}"
                  f"[{100*block['concat_minus_mtu3d']['ci95_low']:+6.2f},{100*block['concat_minus_mtu3d']['ci95_high']:+6.2f}]",
                  flush=True)
        for key, value in entry["contingency"].items():
            print(f"  contingency {key}: {json.dumps({k: v for k, v in value.items() if k != 'net_rescue'})} "
                  f"net_rescue {100*value['net_rescue']['delta']:+.2f} pp "
                  f"[{100*value['net_rescue']['ci95_low']:+.2f},{100*value['net_rescue']['ci95_high']:+.2f}]", flush=True)

    path = OUT / "posthoc_slices.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
