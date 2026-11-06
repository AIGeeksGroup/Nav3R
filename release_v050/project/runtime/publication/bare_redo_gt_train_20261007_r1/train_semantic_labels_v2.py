"""TRUE instance labels for the redo train600 decisions via semantic replay, v2 (package bare_redo_gt_train_20261007_r1).

Successor of bare_train_semantic_labels_20260920_r1/train_semantic_labels_v1.py.  LABEL RULES UNCHANGED:
  support = raw (non-de-duplicated) GT points accumulated over frames f_0..f_s that fall inside the candidate box
            (MTU3D (a,b,c) -> habitat (a,c,b), half sizes + 0.15 m margin); positive iff support >= 50 and one official
            target-category instance holds > 50 % of it;
  observed_so_far = max over frames so far of the per-target full-resolution pixel count >= 231;
  target_ids_ok = every goal object id exists in sim.semantic_scene with the goal's object_name.
OUTPUT FORMAT UNCHANGED (r1_* / r2_* --labels DIR read DIR/*/labels_*.jsonl; mh_eval_v1 reads L/out/*/labels_*.jsonl):
  one row per decision: identity, decision_index, step, scene, category, target_ids, target_ids_ok, observed_so_far,
  max_target_px_so_far, n_gt_points, positives, teacher_positives, candidates [[i, support, majority id, target mass,
  positive]], teacher_kind; plus three NEW keys (ignored by every consumer): label_schema, n_gt_points_voxdedup and
  positives_voxdedup (sensitivity: the same rule on the 0.03 m voxel-de-duplicated cloud = the exported GT cloud).
Inputs and changes vs v1 (see README_ZH.md):
  * candidates: v1 read candidate_boxes.json (= the record's decision_trace[k].details candidate_locs_mtu3d_xzy rounded to
    4 decimals + candidate_real_object_mask, only for decisions with a .pt training cache).  The redo capture writes a slim
    head cache at EVERY decision: clouds/head_<id>_<k>.npz query_locs_mtu3d (fp32) + real_obj_mask; v2 uses these at full
    precision and asserts they equal the record's details (and teacher candidate_count / real_object_count);
  * teacher: run_dir/teacher_labels.jsonl (schema nav3r-redo-teacher/v1, one row per decision, fields nested under
    'teacher', which can be null) instead of teacher_labels_complete600.jsonl; teacher_kind is null when the teacher is null;
  * a label row is written for EVERY decision that has a head cache (v1: only decisions with a .pt cache, ~55 %);
  * replay = gt_replay_common_v2 (default clip planes, re-baked navmesh, spin turns, hard per-step DTG <= 1e-4 m instead of
    v1's soft per-episode <= 0.05 m flag, camera-pose checks); range window (z_min, z_max) = (0.03, 12.0) m by default;
  * box test vectorised by an x-sorted slab (exactly v1's inequality on the slab); rows of an episode are written only
    after the whole episode replayed and passed every check.
Usage (habitat39 env, 1 GPU):  python train_semantic_labels_v2.py --out <pkg>/out/shard_00 --tag 00 [--shard i --nshards n]
"""
import argparse
import collections
import json
import time

import numpy as np

import gt_replay_common_v2 as G

SEEN_PX = 231
MIN_SUPPORT = 50
MARGIN = 0.15


def box_labels(P, L, ql, real, targets):
    """v1 rule per real candidate: [i, n, majority id, target mass, positive]."""
    order = np.argsort(P[:, 0], kind='stable')
    px = P[order, 0].astype(np.float64)
    rows = []
    for i in np.nonzero(real)[0]:
        c = np.array([ql[i, 0], ql[i, 2], ql[i, 1]], np.float64)
        half = np.array([ql[i, 3], ql[i, 5], ql[i, 4]], np.float64) * 0.5 + MARGIN
        if not (np.isfinite(c).all() and np.isfinite(half).all()):
            rows.append([int(i), 0, -1, 0.0, False])
            continue
        lo = np.searchsorted(px, c[0] - half[0] - 1e-6, 'left')
        hi = np.searchsorted(px, c[0] + half[0] + 1e-6, 'right')
        sub = order[lo:hi]
        inside = np.all(np.abs(P[sub] - c) <= half, axis=1)          # v1: np.all(np.abs(P - c) <= half, axis=1)
        lab = L[sub[inside]]
        n = int(len(lab))
        if n == 0:
            rows.append([int(i), 0, -1, 0.0, False])
            continue
        u, cnt = np.unique(lab, return_counts=True)
        j = int(cnt.argmax())
        maj = int(u[j])
        frac = float(cnt[j] / n)
        tmass = float(sum(cnt[u == t].sum() for t in targets) / n)
        rows.append([int(i), n, maj, round(tmass, 3), bool(n >= MIN_SUPPORT and maj in targets and frac > 0.5)])
    return rows


def main():
    a = G.add_common_args(argparse.ArgumentParser()).parse_args()
    out = G.guard_out(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = G.Capture(a.records_glob)
    todo = G.episode_list(cap, a)
    lab_path = out / f'labels_{a.tag}.jsonl'
    done_ids = set()
    if lab_path.exists():
        done_ids = {json.loads(l)['identity'] for l in open(lab_path) if l.strip()}
    fh = lab_path.open('a')
    audit_f = (out / f'replay_audit_{a.tag}.jsonl').open('a')
    t0 = time.time()
    n_ep = 0
    stats = collections.Counter()
    for scene, ident in todo:
        if ident in done_ids:
            continue
        run_dir = cap.run_dir(ident)
        teacher = cap.teacher(run_dir)
        ctx = dict(rows=[], pts=[], labs=[], max_px=0)

        def on_sim(sim, info, rec, hw):
            objmap = {o.semantic_id: o for o in sim.semantic_scene.objects if o is not None}
            targets = set(info['targets'])
            ctx.update(info=info, rec=rec, targets=targets, tarr=np.asarray(sorted(targets)),
                       id_ok=all(t in objmap and objmap[t].id == info['names'][t] for t in targets),
                       unproj=G.Unprojector(hw[0], hw[1], float(rec['sensor_hfov_degrees']), a.z_min, a.z_max))

        def frame_cb(obs, dst):
            p, s = ctx['unproj'](obs['depth'], obs['semantic'], dst)
            ctx['pts'].append(p)
            ctx['labs'].append(s)
            sem = np.asarray(obs['semantic'])
            px = max(int(np.count_nonzero(sem == t)) for t in ctx['targets'])    # v1: max over target ids
            ctx['max_px'] = max(ctx['max_px'], px)

        def decision_cb(k, step, d):
            hp = run_dir / 'clouds' / f'head_{ident}_{k:04d}.npz'
            if not hp.exists():
                stats['decision_without_cache'] += 1
                return
            z = np.load(hp)
            if int(z['decision_index']) != k or str(z['identity']) != ident:
                raise G.ReplayMismatch(f'{hp.name}: decision_index/identity mismatch')
            ql32 = z['query_locs_mtu3d']
            real = z['real_obj_mask'].astype(bool)
            det = d['details']
            if not (np.array_equal(np.asarray(det['candidate_locs_mtu3d_xzy'], np.float32), ql32)
                    and np.array_equal(np.asarray(det['candidate_real_object_mask'], bool), real)):
                raise G.ReplayMismatch(f'{hp.name}: head cache candidates != record decision_trace[{k}].details')
            trs = [t for t in teacher.get((ident, k), []) if int(t['step']) == step]
            if len(trs) != 1:
                raise G.ReplayMismatch(f'{ident}:{k}: {len(trs)} teacher rows with step {step}')
            trow = trs[0]
            if int(trow['candidate_count']) != len(real) or int(trow['real_object_count']) != int(real.sum()):
                raise G.ReplayMismatch(f'{ident}:{k}: teacher candidate counts differ from the head cache')
            tt = trow['teacher']
            P = np.concatenate(ctx['pts'])
            L = np.concatenate(ctx['labs'])
            ql = ql32.astype(np.float64)
            lab_rows = box_labels(P, L, ql, real, ctx['targets'])
            Pd, Ld = G.voxel_dedupe(P, L)
            lab_dd = box_labels(Pd, Ld, ql, real, ctx['targets'])
            pos = [x[0] for x in lab_rows if x[4]]
            info = ctx['info']
            ctx['rows'].append(dict(identity=ident, decision_index=k, step=step, scene=scene, category=info['ep']['object_category'], target_ids=sorted(ctx['targets']),
                                    target_ids_ok=ctx['id_ok'], observed_so_far=bool(ctx['max_px'] >= SEEN_PX), max_target_px_so_far=int(ctx['max_px']), n_gt_points=int(len(P)),
                                    positives=pos,
                                    teacher_positives=([int(x) for x in tt['target_candidate_indices']] if tt is not None and tt['target_kind'].startswith('object') else []),
                                    candidates=lab_rows, teacher_kind=(tt['target_kind'] if tt is not None else None),
                                    label_schema='nav3r-redo-train-semantic-labels/v2', n_gt_points_voxdedup=int(len(Pd)), positives_voxdedup=[x[0] for x in lab_dd if x[4]]))
            # keep the accumulated cloud as one chunk (cheaper next concatenation)
            ctx['pts'], ctx['labs'] = [P], [L]

        audit = G.replay_episode(cap, ident, a, on_sim=on_sim, frame_cb=frame_cb, decision_cb=decision_cb)
        for row in ctx['rows']:
            fh.write(json.dumps(row) + '\n')
        fh.flush()
        n_ep += 1
        stats['decisions'] += len(ctx['rows'])
        stats['pos_rows'] += sum(bool(r['positives']) for r in ctx['rows'])
        stats['pos_rows_voxdedup'] += sum(bool(r['positives_voxdedup']) for r in ctx['rows'])
        stats['observed_rows'] += sum(r['observed_so_far'] for r in ctx['rows'])
        stats['faithful'] += 1          # every written episode passed the hard per-step checks
        audit.update(kind='train_semantic_labels_v2', z_range_m=[a.z_min, a.z_max], label_rows=len(ctx['rows']), target_ids_ok=ctx['id_ok'], max_px=ctx['max_px'])
        audit_f.write(json.dumps(audit) + '\n')
        audit_f.flush()
        print(json.dumps(dict(ep=n_ep, ident=ident[:10], scene=scene, decisions=len(ctx['rec']['decision_trace']), rows=len(ctx['rows']), faithful=True,
                              dtg_err=audit['dtg_max_err'], max_px=ctx['max_px'], s=audit['seconds'], t=round(time.time() - t0))), flush=True)
    fh.close()
    audit_f.close()
    json.dump(dict(episodes=n_ep, seconds=time.time() - t0, z_range_m=[a.z_min, a.z_max], records_glob=a.records_glob, **stats), open(out / f'done_{a.tag}.json', 'w'))
    print('done', n_ep, dict(stats))


if __name__ == '__main__':
    main()
