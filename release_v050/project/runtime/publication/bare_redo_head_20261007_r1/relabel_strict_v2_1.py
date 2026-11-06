"""REDO identity head v2.1 (2026-10-07), step 2: strict labels for a multi-source q-row file (pack_q_rows_v2_1.py:
train600 + sup145).  New file; relabel_strict_v2.py is unchanged.  ONLY change vs v2: the episode selections are read
from the q-row provenance ('sources': selection_file + selection_sha256, sha re-checked here) instead of the fixed
train600 selection, so sup145 episodes resolve; per-source statistics added (strict_rows_by_source).  Rule, functions,
output format identical (v2 docstring follows).
--- v2 docstring ---
REDO identity head v2 (2026-10-07), step 2: strict 'candidate IS the goal instance' labels for the q-rows of the
protocol-fixed train600 capture.

Rule (identical to relabel_strict_v1.py; functions mtu3d_to_hab / goal_positions / strict_labels copied verbatim): a real
object candidate is strict-positive iff the 3D distance between its MTU3D centre (MTU3D frame (a,b,c) == habitat (a,c,b))
and the nearest official goal object centre (episode goals_by_category[].position) is <= tau_i = max(0.5 m, 0.5 * max
(candidate box dims)).  The navmesh is not used.  The teacher label (geodesic to a goal viewpoint <= 1 m; now nested
under "teacher" and possibly null) is kept for the comparison statistics only.

Changes vs v1 (and why):
  * inputs: candidate boxes / real mask come from the v2 q-row file (pack_q_rows_v2.py; = query_locs_mtu3d /
    real_obj_mask of the slim capture cache) instead of torch-loading the old 21.9 MB decision caches; episodes come
    from the capture's selection_train600.json (== the old selection_used.json, sha asserted equal);
  * the val E7 agreement / PR-curve block is REMOVED (it read val E7 states; audit M1 leakage -- nothing from val is
    read by this script);
  * additive sanity asserts (episode_id / category of the content episode == selection), strict_rows_by_partition filled,
    teacher_null rows counted, explicit int/float casting (v1 crashed once on numpy int64 in json.dump).
Output format identical: <out>/strict_positives.json ({'<identity>:<decision_index>': sorted strict indices}, every
q-row present, possibly []), <out>/relabel_stats.json (summary + per_decision).
Usage: python relabel_strict_v2_1.py <qrows_v2_1.pt> <out_dir>
"""
import sys
sys.dont_write_bytecode = True
import collections
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch



def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mtu3d_to_hab(p):
    p = np.asarray(p, float); return np.stack([p[..., 0], p[..., 2], p[..., 1]], -1)


def goal_positions(content, ep):
    key = ep['scene_id'].split('/')[-1] + '_' + ep['object_category']
    return np.asarray([g['position'] for g in content['goals_by_category'][key]], float)


def strict_labels(ql, real, gpos):
    c = mtu3d_to_hab(ql[:, :3]); size = ql[:, 3:6]
    d = np.linalg.norm(c[:, None, :] - gpos[None, :, :], axis=-1).min(1)
    tau = np.maximum(0.5, 0.5 * size.max(1))
    return (d <= tau) & real, d, tau


def main():
    qpath = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for f in ('strict_positives.json', 'relabel_stats.json'):
        if (out / f).exists():
            raise SystemExit(f'refusing to overwrite {out / f}')
    Q = torch.load(qpath, map_location='cpu', weights_only=False)
    assert Q['schema'] == 'nav3r-redo-qrows/v2' and Q.get('schema_minor') == 'v2.1', (Q.get('schema'), Q.get('schema_minor'))
    sel = {}; sel_files = []
    for src in Q['provenance']['sources']:
        assert sha256_file(src['selection_file']) == src['selection_sha256'], src['selection_file']
        sel_files.append(dict(source=src['name'], selection=src['selection_file'], selection_sha256=src['selection_sha256']))
        for e in json.load(open(src['selection_file']))['episodes']:
            if e['identity_sha256'] in sel:
                assert sel[e['identity_sha256']] == e, e['identity_sha256']  # only identical entries (shared selection file, smoke stand-in)
            sel[e['identity_sha256']] = e
    off = Q['offsets'].numpy(); QL = Q['query_locs'].numpy(); RL = Q['real'].numpy()
    cache_content = {}; strict = {}; stats = collections.Counter(); dist_pos = []; per_dec = []; by_part = collections.Counter(); by_src = collections.Counter()
    for k, r in enumerate(Q['meta']):
        assert r['decision_row'] == k
        e = sel[r['episode']]
        if e['content_path'] not in cache_content: cache_content[e['content_path']] = json.loads(gzip.open(e['content_path'], 'rt').read())
        content = cache_content[e['content_path']]; ep = content['episodes'][e['episode_index']]
        assert str(ep['episode_id']) == str(e['episode_id']) and ep['object_category'] == e['object_category'] == r['category'], (ep['episode_id'], e['episode_id'], r['category'])
        gpos = goal_positions(content, ep)
        ql = QL[off[k]:off[k + 1]].astype(float); real = RL[off[k]:off[k + 1]].astype(bool)
        sp, dist, tau = strict_labels(ql, real, gpos)
        teacher = set(int(i) for i in r['teacher']['target_candidate_indices']) if (r['teacher'] is not None and str(r['teacher']['target_kind']).startswith('object')) else set()
        s = set(int(i) for i in np.nonzero(sp)[0]); key = f"{r['episode']}:{int(r['decision_index'])}"
        assert key not in strict, key
        strict[key] = sorted(s)
        stats['decisions'] += 1; stats['strict_rows'] += bool(s); stats['teacher_rows'] += bool(teacher)
        stats['both_rows'] += bool(s and teacher); stats['strict_only_rows'] += bool(s and not teacher); stats['teacher_only_rows'] += bool(teacher and not s)
        stats['strict_pos'] += len(s); stats['teacher_pos'] += len(teacher); stats['teacher_pos_strict_neg'] += len(teacher - s); stats['strict_pos_teacher_neg'] += len(s - teacher)
        stats['teacher_null_rows'] += bool(r['teacher_null'])
        by_part[r['partition']] += bool(s); by_part[r['partition'] + '_decisions'] += 1
        assert e['content_path'] == r['content_path'], key
        by_src[r['source']] += bool(s); by_src[r['source'] + '_decisions'] += 1
        dist_pos += [float(dist[i]) for i in teacher]
        per_dec.append(dict(key=key, scene=r['scene'], category=r['category'], partition=r['partition'], source=r['source'], n_real=int(real.sum()), n_strict=len(s), n_teacher=len(teacher),
                            teacher_null=bool(r['teacher_null']), min_goal_dist_real=float(dist[real].min()) if real.any() else None))
    json.dump(strict, open(out / 'strict_positives.json', 'w'))
    summary = dict(train={k: int(v) for k, v in stats.items()},
                   teacher_pos_goal_center_distance_quantiles=[float(np.percentile(dist_pos, q)) for q in (25, 50, 75, 90)] if dist_pos else None,
                   strict_rows_by_partition={k: int(v) for k, v in by_part.items()}, strict_rows_by_source={k: int(v) for k, v in by_src.items()},
                   e7_agreement='REMOVED in v2 (v1 read val E7 states; audit M1)', e7_precision_recall_by_tolerance='REMOVED in v2',
                   rule='strict positive iff 3D distance(MTU3D center -> nearest goal center) <= max(0.5, 0.5*max box dim)',
                   inputs=dict(qrows=str(qpath), qrows_sha256=sha256_file(qpath), qrows_smoke=bool(Q.get('smoke')), selections=sel_files),
                   script_sha256=sha256_file(Path(__file__).resolve()), strict_positives_sha256=sha256_file(out / 'strict_positives.json'),
                   created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(dict(summary=summary, per_decision=per_dec), open(out / 'relabel_stats.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
