"""GT semantic point cloud per decision, v2 (train side of the 2026-10-07 redo; package bare_redo_gt_train_20261007_r1).

Successor of bare_train_semantic_labels_20260920_r1/gt_cloud_export_v1.py.  OUTPUT FORMAT UNCHANGED (consumers:
s1_prepare_clouds_v1 / r2_* / r1_* --gt-index / mh_replay_v3 --gt-root read it with a path change only):
  <out>/<identity>_<decision:04d>.npz   xyz_rel_fp16 (N,3) fp16 world xyz - origin, origin (3,) fp32 = episode start,
                                        instance (N,) int32 HM3D semantic id, targets (T,) int32 official goal object ids,
                                        step () int = decision step; points = stride-4 unprojected depth+semantic of every
                                        frame f_0..f_s up to the decision, 0.03 m voxel de-duplicated (first observation kept)
  <out>/index_<tag>.jsonl               identity, scene, category, decisions, targets (one row per finished episode)
  <out>/categories_<scene>.json         semantic_id -> category name (sim.semantic_scene)
  <out>/done_<tag>.json                 episodes, seconds (+ v2 check totals)
  <out>/replay_audit_<tag>.jsonl        NEW: per-episode fidelity audit (navmesh fingerprint, sensor planes, DTG / displacement
                                        / collision / camera-pose check counts and max errors)
Changes vs v1 (see README_ZH.md): records of the protocol-fixed train600 capture (bare_redo_train_capture_20261007_r1) only;
habitat-sim default depth/semantic clip planes (v1 read the record's depth_range_m = clipped 0.5/5.0); navmesh re-baked and
fingerprint-asserted (v1: shipped navmesh); per-step hard fidelity checks + camera-pose checks (v1: none in the export);
initial_scan and decision_spin turns replayed; range window z in (z_min, z_max) = (0.03, 12.0) m by default (DECISION FOR THE
LEAD; v1: (near+0.02, far-0.02) = (0.52, 4.98)); one fresh simulator per episode (as the capture runner); an episode's files
are written to a temporary directory and moved into place only after its whole replay passed every check.
Dedup schedule: v1 de-duplicated whenever the accumulated cloud exceeded 600k points; v2 de-duplicates when it exceeds
max(600k, 2 x size after the previous de-duplication).  The exported cloud is identical (de-dup keeps, per voxel hash, the
earliest observed point regardless of when it runs; export always de-duplicates), only the CPU cost differs.
Usage (habitat39 env, 1 GPU, CUDA_VISIBLE_DEVICES=<4|6|7>):
  python gt_cloud_export_v2.py --out <pkg>/gt_clouds/train --tag 00 [--shard i --nshards n] [--records-glob GLOB]
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import gt_replay_common_v2 as G

MAX_POINTS = 600_000


class Accumulator:
    def __init__(self):
        self.P = [np.zeros((0, 3), np.float32)]
        self.L = [np.zeros((0,), np.int32)]
        self.n = 0
        self.threshold = MAX_POINTS

    def add(self, p, s):
        self.P.append(p)
        self.L.append(s)
        self.n += len(p)
        if self.n > self.threshold:
            P, L = G.voxel_dedupe(np.concatenate(self.P), np.concatenate(self.L))
            self.P, self.L, self.n = [P], [L], len(P)
            self.threshold = max(MAX_POINTS, 2 * len(P))

    def export(self):
        P, L = G.voxel_dedupe(np.concatenate(self.P), np.concatenate(self.L))
        self.P, self.L, self.n = [P], [L], len(P)
        self.threshold = max(MAX_POINTS, 2 * len(P))
        return P, L


def main():
    a = G.add_common_args(argparse.ArgumentParser()).parse_args()
    out = G.guard_out(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = G.Capture(a.records_glob)
    todo = G.episode_list(cap, a)
    idx_path = out / f'index_{a.tag}.jsonl'
    done = set()
    if idx_path.exists():
        done = {json.loads(l)['identity'] for l in open(idx_path) if l.strip()}
    index = idx_path.open('a')
    audit_f = (out / f'replay_audit_{a.tag}.jsonl').open('a')
    t0 = time.time()
    n_ep = 0
    tot = dict(decisions=0, points=0, dtg_checked=0, disp_checked=0, upd_pose_checked=0, ref_pose_checked=0, inflow_missing=0)
    for scene, ident in todo:
        if ident in done:
            continue
        tmp = out / f'.tmp_{ident}'
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        ctx = {}

        def on_sim(sim, info, rec, hw):
            cats = {o.semantic_id: o.category.name() for o in sim.semantic_scene.objects if o is not None}
            cf = out / f'categories_{scene}.json'
            txt = json.dumps(cats)
            if cf.exists():
                assert cf.read_text() == txt, f'category table of {scene} changed between simulators'
            else:
                (tmp / cf.name).write_text(txt)
            ctx.update(info=info, rec=rec, acc=Accumulator(), n_dec=0,
                       unproj=G.Unprojector(hw[0], hw[1], float(rec['sensor_hfov_degrees']), a.z_min, a.z_max),
                       origin=np.asarray(info['ep']['start_position'], np.float32))

        def frame_cb(obs, dst):
            p, s = ctx['unproj'](obs['depth'], obs['semantic'], dst)
            ctx['acc'].add(p, s)

        def decision_cb(k, step, d):
            Pd, Ld = ctx['acc'].export()
            np.savez_compressed(tmp / f'{ident}_{k:04d}.npz', xyz_rel_fp16=(Pd - ctx['origin']).astype(np.float16), origin=ctx['origin'],
                                instance=Ld.astype(np.int32), targets=np.asarray(ctx['info']['targets'], np.int32), step=np.array(step))
            ctx['n_dec'] += 1
            tot['points'] += len(Pd)

        audit = G.replay_episode(cap, ident, a, on_sim=on_sim, frame_cb=frame_cb, decision_cb=decision_cb)
        if ctx['n_dec'] != len(ctx['rec']['decision_trace']):
            raise G.ReplayMismatch(f'{ident}: exported {ctx["n_dec"]} of {len(ctx["rec"]["decision_trace"])} decisions')
        for f in sorted(tmp.iterdir()):
            os.replace(f, out / f.name)
        tmp.rmdir()
        n_ep += 1
        tot['decisions'] += ctx['n_dec']
        for k in ('dtg_checked', 'disp_checked', 'upd_pose_checked', 'ref_pose_checked', 'inflow_missing'):
            tot[k] += audit[k]
        audit.update(kind='gt_cloud_export_v2', z_range_m=[a.z_min, a.z_max], exported_decisions=ctx['n_dec'], final_points=int(ctx['acc'].n))
        audit_f.write(json.dumps(audit) + '\n')
        audit_f.flush()
        index.write(json.dumps(dict(identity=ident, scene=scene, category=ctx['info']['ep']['object_category'], decisions=ctx['n_dec'], targets=ctx['info']['targets'])) + '\n')
        index.flush()
        print(json.dumps(dict(ep=n_ep, ident=ident[:10], scene=scene, decisions=ctx['n_dec'], pts=int(ctx['acc'].n), dtg_err=audit['dtg_max_err'],
                              pose_err=max(audit['upd_pose_max_err'], audit['ref_pose_max_err']), s=audit['seconds'], t=round(time.time() - t0))), flush=True)
    index.close()
    audit_f.close()
    json.dump(dict(episodes=n_ep, seconds=time.time() - t0, z_range_m=[a.z_min, a.z_max], records_glob=a.records_glob, **tot), open(out / f'done_{a.tag}.json', 'w'))


if __name__ == '__main__':
    main()
