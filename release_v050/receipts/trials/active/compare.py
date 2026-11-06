"""Frozen versus reproduced, per episode.  Frozen values are read from the ORIGINAL tree ($HOME/_orig, read-only inside the sandbox);
reproduced values from the trial run dirs in the restored tree.  Writes $HOME/trial/active/compare_<arm>.json and prints a summary.
Usage: compare.py ARM TAG IDX[,IDX...] [SCORE_DIR]"""
import collections, glob, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
HOME = Path(os.environ['HOME']); WS = 'workspace/physbench_nav3r_objectnav_20260814'
W = HOME / WS; ORIG = HOME / '_orig'
arm, tag, idxs = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]
PK = {'E1': 'bare_active_osg_conf360_20261012_r1', 'e1p1': 'bare_active_osg_conf360_20261012_r1'}.get(arm, 'bare_active_und_abl_conf360_20261019_r1')
PKO = ORIG / 'runtime/publication' / PK; PKR = W / 'runtime/publication' / PK
SCO = (PKO / 'ref_scores_r1' / PK / arm) if arm in ('E1', 'e1p1') else (PKO / 'ref_scores' / PK / arm)
RUN = PKR / arm / 'runs' / tag
SDIR = Path(sys.argv[4]) if len(sys.argv) > 4 else None
sel = json.loads((PKO / 'selection360.json').read_text())['episodes']
SKIP = re.compile(r'(^|\.)(\w*_seconds|seconds|elapsed\w*|video|wall\w*|time|timestamp|started|finished|pid|path|points_path|observed_frame_manifest|run)$')


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = path + '.' + str(k) if path else str(k)
            if k not in a or k not in b: out.append((p, 'missing_key', None)); continue
            walk(a[k], b[k], p, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append((path, 'len %d vs %d' % (len(a), len(b)), None))
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, path + '[%d]' % i, out)
    else:
        out.append((path, 'eq' if a == b else 'ne', (a, b)))


def deep(a, b):
    """leaf statistics, ignoring wall-clock fields and absolute output paths"""
    L = []; walk(a, b, '', L); tot = eq = 0; maxd = 0.; pats = collections.Counter(); ex = {}
    for p, st, v in L:
        norm = re.sub(r'\[\d+\]', '[]', p)
        if SKIP.search(norm): continue
        tot += 1
        if st == 'eq': eq += 1; continue
        pats[norm] += 1
        if st == 'ne' and isinstance(v[0], (int, float)) and isinstance(v[1], (int, float)) and not isinstance(v[0], bool):
            d = abs(float(v[0]) - float(v[1])); maxd = max(maxd, d) if math.isfinite(d) else maxd
            ex[norm] = max(ex.get(norm, 0.), d)
        else:
            ex.setdefault(norm, repr(v)[:160])
    return dict(leaves=tot, equal=eq, differing=tot - eq, max_abs_diff=maxd, diff_patterns=[(k, n, ex.get(k)) for k, n in pats.most_common(40)])


def recs(rundirs):
    out = {}
    for d in rundirs:
        for f in glob.glob(str(d) + '/rollout/records_*.jsonl'):
            for l in open(f):
                if not l.endswith('\n'): continue
                r = json.loads(l)
                if r.get('status') == 'complete': out[r['identity_sha256']] = (r, Path(d))
    return out


frozen_dirs = [p for p in (PKO / arm / 'runs').iterdir() if (p / 'capture_validation.json').exists()]
FR = recs(frozen_dirs); RR = recs([RUN])
res = dict(arm=arm, tag=tag, episodes={})
for i in idxs:
    ident = sel[i]['identity_sha256']; fr, fd = FR[ident]; rr, rd = RR[ident]; e = dict(index=i, scene=fr['scene_id'], category=fr['object_category'], frozen_run=fd.name)
    # rollout scalars
    e['scalars'] = {k: dict(frozen=fr.get(k), reproduced=rr.get(k), same=fr.get(k) == rr.get(k)) for k in
                    ('steps', 'decision_count', 'stop_called', 'success', 'success_010m', 'success_025m', 'spl_010m', 'spl_025m', 'soft_spl', 'final_dtg_m', 'path_length_m', 'collisions', 'oracle_success')}
    fa = [t.get('action') for t in fr['action_trace']]; ra = [t.get('action') for t in rr['action_trace']]
    e['action_sequence_identical'] = fa == ra; e['actions_n'] = (len(fa), len(ra))
    if fa != ra: e['first_action_divergence'] = next((k for k, (p, q) in enumerate(zip(fa, ra)) if p != q), min(len(fa), len(ra)))
    e['record_deep'] = deep(fr, rr)
    # recorder rows
    def rows(run):
        x = [json.loads(l) for l in (run / 'understanding/active_decisions.jsonl').read_text().splitlines()]
        return {r['decision']: r for r in x if r['identity'] == ident}
    a = rows(fd); b = rows(rd); dec = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x is None or y is None: dec.append(dict(decision=k, only_in='frozen' if y is None else 'reproduced')); continue
        ng = max([abs(p - q) for p, q in zip(x['native_ground'], y['native_ground']) if p is not None and q is not None] or [0.])
        dec.append(dict(decision=k, native_n=(x['native_n'], y['native_n']), selected_n=(x['selected_n'], y['selected_n']), point_selected=(x['point_selected'], y['point_selected']),
                        points_sha_same=x['points_sha256'] == y['points_sha256'], membership_same=x['membership_sha'] == y['membership_sha'],
                        frames=(x['observed_frame_count'], y['observed_frame_count']), current_frame_same=x['current_frame_key'] == y['current_frame_key'],
                        native_candidate=(x['native_candidate'], y['native_candidate']), native_ground_max_abs_diff=ng))
    e['decisions'] = dec; e['recorder_deep'] = deep(a, b)
    e['all_points_sha_same'] = all(d.get('points_sha_same') for d in dec)
    # observed frames: frozen manifest survives although the frames were deleted
    mf = [json.loads(l) for l in (fd / 'understanding/observed_frames_manifest' / (ident + '.jsonl')).read_text().splitlines()]
    mr = [json.loads(l) for l in (rd / 'understanding/observed_frames_manifest' / (ident + '.jsonl')).read_text().splitlines()]
    e['frames'] = dict(frozen=len(mf), reproduced=len(mr), key_same=sum(p['key'] == q['key'] for p, q in zip(mf, mr)), file_sha_same=sum(p['file_sha256'] == q['file_sha256'] for p, q in zip(mf, mr)))
    ff = fd / 'understanding/observed_frames' / ident
    e['frames']['frozen_frame_files_on_disk'] = len(list(ff.glob('*.npz'))) if ff.exists() else 0
    e['frames']['reproduced_frame_files_on_disk'] = len(list((rd / 'understanding/observed_frames' / ident).glob('*.npz')))
    # audit rows
    def audit(run):
        return {int(x['decision_index']): x for x in (json.loads(l) for l in (run / 'actual_execution_audit.jsonl').read_text().splitlines()) if x.get('identity_sha256') == ident}
    e['audit_deep'] = deep(audit(fd), audit(rd))
    # scores
    if SDIR is not None:
        sf = {}
        for f in glob.glob(str(SCO) + '/*/state_scores_ref.jsonl'):
            for l in open(f):
                r = json.loads(l)
                if r['identity'] == ident: sf[r['decision']] = r
        sr = {}
        for l in (SDIR / 'state_scores_ref.jsonl').read_text().splitlines():
            r = json.loads(l)
            if r['identity'] == ident: sr[r['decision']] = r
        e['scored_states'] = dict(frozen=sorted(sf), reproduced=sorted(sr))
        e['scores_deep'] = deep(sf, sr)
        tab = []
        for k in sorted(set(sf) & set(sr)):
            x, y = sf[k], sr[k]
            g = lambda r, w, s, q, rad='0.1': r['ref'][w][rad][s][q]
            tab.append(dict(decision=k, step=(x['step'], y['step']), last=x['last_natural_decision'], visible_ref=(x['visible_ref'], y['visible_ref']), point_selected=(x['point_selected'], y['point_selected']),
                            reference_n=(x['reference_n'], y['reference_n']),
                            deployed_cat_overlap_010=(g(x, 'deployed', 'category', 'overlap'), g(y, 'deployed', 'category', 'overlap')),
                            deployed_cat_precision_010=(g(x, 'deployed', 'category', 'precision'), g(y, 'deployed', 'category', 'precision')),
                            deployed_cat_recall_010=(g(x, 'deployed', 'category', 'recall'), g(y, 'deployed', 'category', 'recall')),
                            deployed_inst_overlap_010=(g(x, 'deployed', 'instance', 'overlap'), g(y, 'deployed', 'instance', 'overlap')),
                            native_cat_overlap_010=(g(x, 'native', 'category', 'overlap'), g(y, 'native', 'category', 'overlap')),
                            orig_success_010=(x['orig']['0.1']['deployed']['success'], y['orig']['0.1']['deployed']['success']),
                            orig_f1_010=(x['orig']['0.1']['deployed']['f1'], y['orig']['0.1']['deployed']['f1'])))
        e['scores_table'] = tab
    res['episodes'][ident] = e
    print('---', arm, 'idx', i, e['scene'], e['category'], 'frozen', e['frozen_run'])
    print(' actions identical', e['action_sequence_identical'], e['actions_n'], '| scalars same', all(v['same'] for v in e['scalars'].values()))
    print(' record deep', {k: v for k, v in e['record_deep'].items() if k != 'diff_patterns'}, 'patterns', len(e['record_deep']['diff_patterns']))
    print(' all points sha same', e['all_points_sha_same'], '| frames', e['frames'])
    print(' recorder deep', {k: v for k, v in e['recorder_deep'].items() if k != 'diff_patterns'})
    print(' audit deep', {k: v for k, v in e['audit_deep'].items() if k != 'diff_patterns'})
    if SDIR is not None:
        print(' scored states', e['scored_states'], 'scores deep', {k: v for k, v in e['scores_deep'].items() if k != 'diff_patterns'}, e['scores_deep']['diff_patterns'][:6])
        for t in e['scores_table']: print('  ', t['decision'], 'last' if t['last'] else '', 'cat_overlap', t['deployed_cat_overlap_010'], 'native', t['native_cat_overlap_010'])
(HOME / 'trial/active' / ('compare_%s_%s.json' % (arm, tag))).write_text(json.dumps(res, indent=1, default=str))
