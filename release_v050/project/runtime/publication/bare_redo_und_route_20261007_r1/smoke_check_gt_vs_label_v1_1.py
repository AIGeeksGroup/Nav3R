"""CPU cross-check of one smoke run (v1.1): per slot state, GT-cloud instance-id counts, target points, and for every
MTU3D candidate the target share of its support points measured against the GT cloud (nearest GT point within 5 cm)
next to label v3.1's share (ray-joined).  Read-only on the run; prints JSON and writes <run>/smoke_check_v1_1.json.
Usage: python smoke_check_gt_vs_label_v1_1.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

run = Path(sys.argv[1]).resolve()
c = json.loads((run.parents[1] / "package_config_v1_1.json").read_text())
u = c["und"]
rows = {(json.loads(l)["pair"]["episode_identity_sha256"], json.loads(l)["pair"]["decision_index"]): json.loads(l)
        for l in (run / "rollout/paired_evaluation.jsonl").read_text().splitlines() if l.strip()}
out = []
for g in (json.loads(l) for l in (run / u["gt_out"] / "index.jsonl").read_text().splitlines() if l.strip()):
    for w in g["written"]:
        stem = f"{g['identity']}_{w['decision_index']:04d}"
        with np.load(run / u["gt_out"] / f"{stem}.npz") as f:
            xyz = f["xyz_rel_fp16"].astype(np.float64) + f["origin"].astype(np.float64)
            inst = f["instance"]
            targets = set(int(t) for t in f["targets"])
        lab = json.loads((run / u["label_out"] / f"{stem}.json").read_text())
        sup = rows[(g["identity"], w["decision_index"])]["support"]
        with np.load(sup["support_path"]) as d:
            pts = d["points_mtu_xzy"][:, [0, 2, 1]].astype(np.float64)
            mask = np.unpackbits(d["mask_packed"], axis=0)[:int(d["mask_shape"][0])].astype(bool)
        dist, idx = cKDTree(xyz).query(pts, k=1)
        near = dist <= 0.05
        is_t = np.isin(inst[idx], list(targets)) & near
        ids, counts = np.unique(inst, return_counts=True)
        cand = []
        for s in lab["candidate_target_shares"]:
            j = s["index"]
            m = mask[:, j]
            n_near = int((m & near).sum())
            cand.append(dict(index=j, label_total=s["total_support"], label_single_share=round(s["single_share"], 3),
                             gt_near_points=n_near, gt_target_share=(round(float((m & is_t).sum()) / n_near, 3) if n_near else None),
                             label_positive=j in lab["positive_candidates"]))
        pos = [x for x in cand if x["label_positive"]]
        out.append(dict(state=stem[:12] + "_" + stem[-4:], observed=lab["observed_target"], gt_points=int(len(inst)),
                        gt_distinct_ids=int(len(ids)), gt_zero_id_fraction=round(float(counts[ids == 0].sum()) / len(inst), 4) if (ids == 0).any() else 0.0,
                        gt_target_points=int(np.isin(inst, list(targets)).sum()), support_points_within_5cm=round(float(near.mean()), 4),
                        positives=pos, max_gt_target_share_nonpositive=max([x["gt_target_share"] or 0 for x in cand if not x["label_positive"]], default=0)))
res = dict(run=run.name, states=out)
(run / "smoke_check_v1_1.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
