"""REDO identity head v2 (2026-10-07), step 1: pack the slim identity-head caches of the protocol-fixed train600 capture
(publication/bare_redo_train_capture_20261007_r1) into ONE q-row file, with per-row validity checks incl. G0'.

Replaces f3_pack_decisions_v1.py (which packed the old 21.9 MB decision caches: full stage-2 batch + local memory).
The new capture writes per decision runs/<tag>/clouds/head_<identity>_<dddd>.npz (qfeat fp16 = MTU3D query features of
the live stage-2 forward, query_locs_mtu3d, real_obj_mask, baseline ground/decision logits, goal_category,
decision_index, identity), runs/<tag>/teacher_labels.jsonl (nav3r-redo-teacher/v1, teacher dict NESTED under "teacher",
possibly null) and runs/<tag>/rollout/records_*.jsonl.

Episode / row inclusion (review RISK 2):
  * production: only run dirs runs/cap_train_chunk* (smoke_* and anything else excluded); --smoke: only the dirs given
    with --run-dirs (test mode, rows flagged smoke, partitions overridden, see below);
  * an episode is used only from a run dir that holds a COMPLETE record ("status": "complete", full line) for its
    identity; partial outputs of crashed / OOM-retried shards (head files, teacher rows without a complete record in the
    same dir) are ignored;
  * dedupe by identity: if an identity is complete in more than one dir, the dir with the earliest launch.json
    "started" (then dir name) is used and the duplicate is reported;
  * every decision 0..decision_count-1 of a used episode must have exactly one head file and one teacher row in that
    dir, nothing extra (else the pack FAILS);
  * ROW INCLUSION (decision, see README): every decision of a used episode is a q-row, including decisions whose
    teacher is null (v1 packed the rows of teacher_labels_complete600.jsonl = 6,599 of 6,653 decisions, i.e. it dropped
    the decisions without a teacher row as a side effect of keying on that file; the strict labels, the trainer and
    theta_D never use the teacher).  --require-teacher reproduces the v1-style exclusion (teacher null -> no row).
Per-row checks (any failure -> the pack FAILS, nothing is written):
  * head npz identity / decision_index / goal_category == file name / record / teacher row; category in the 6 classes;
  * N == len(query_locs) == len(real) == len(logits) == teacher candidate_count == record candidate count;
    real.sum() == teacher real_object_count; real == record candidate_real_object_mask;
  * query_locs == record candidate_locs_mtu3d_xzy, ground / decision logits == record ground_logits / decision_logits
    (max |diff| <= 1e-5); query_locs centre (a,b,c) -> (a,c,b) == record candidate_locs_habitat_world_xyz (the frame
    convention the strict labels rely on, checked against the runner's own conversion); teacher step == record
    decision step; all logits and qfeat finite (=> no padded queries);
  * G0': frozen MTU3D ground head (g0prime_v2.py; capture code root + stage-2 checkpoint, sha asserted == the record's
    mtu3d_stage2_checkpoint_sha256) on qfeat.float() reproduces baseline_ground_logits over the REAL candidates within
    --g0-tol (default 1e-2; fp16 storage of qfeat).  Informational: all candidates, Decision head.  A negative control
    (qfeat rows rolled by one) must exceed the tolerance, proving the check has power.
  * scene -> S2 partition from ptv3/bare_v182b_scene_split_S2_20260919.json (unchanged, sha asserted); unknown scene
    -> FAIL (v1 silently used 'none').
Output (torch file, schema nav3r-redo-qrows/v2): meta (one dict per row, ordered by selection index then decision
index; decision_row = position), offsets (R+1), qfeat fp16 (sumN,768), query_locs f32 (sumN,6), real bool (sumN),
ground_logits f32 (sumN), decision_logits f32 (R,2), provenance; plus <out>.report.json.
Production writes only when all 600 episodes are complete (else --allow-missing); --count-only checks + report only.
Usage: python pack_q_rows_v2.py --out qrows/qrows_v2.pt [--capture DIR] [--require-teacher] [--count-only] [--allow-missing]
       python pack_q_rows_v2.py --smoke --run-dirs <capture>/runs/smoke_cap_g4 --out smoke/qrows_smoke.pt
"""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from g0prime_v2 import FrozenStage2Heads, sha256_file  # noqa: E402

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CAPTURE = R / 'publication/bare_redo_train_capture_20261007_r1'
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
SPLIT_SHA256 = '85cab51619282f904f28ca9effae112faf16b1705e8250b6feb199523ecc6918'
CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
HEAD_RE = re.compile(r'^head_([0-9a-f]{64})_(\d{4})\.npz$')
EXACT_TOL = 1e-5
SMOKE_PARTITIONS = ('training', 'selection', 'confirmation')  # smoke only: partition := SMOKE_PARTITIONS[decision_index % 3]


class PackError(RuntimeError):
    pass


def full_lines(path):
    """Complete (newline-terminated) non-empty lines of a jsonl file that may still be appended to."""
    n_partial = 0
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.endswith('\n'):
                n_partial += 1
                continue
            if line.strip():
                out.append(line)
    return out, n_partial


def scan_dir(d):
    """-> dict(records={identity: slim record}, teacher={(identity, idx): [rows]}, heads={(identity, idx): path}, started, partial_lines)."""
    recs = {}
    partial = 0
    for f in sorted((d / 'rollout').glob('records_*.jsonl')):
        lines, p = full_lines(f)
        partial += p
        for line in lines:
            r = json.loads(line)
            if r.get('status') != 'complete':
                continue
            ident = r['identity_sha256']
            if ident in recs:
                raise PackError(f'identity {ident} complete twice in {d}')
            trace = r['decision_trace']
            recs[ident] = dict(
                identity=ident, scene_id=r['scene_id'], object_category=r['object_category'], episode_index=r['episode_index'],
                episode_id=str(r['episode_id']), decision_count=int(r['decision_count']), stage2_sha=r.get('mtu3d_stage2_checkpoint_sha256'),
                record_file=f.name,
                trace=[dict(step=t.get('step'), ground=t['details'].get('ground_logits'), decision=t['details'].get('decision_logits'),
                            locs=t['details'].get('candidate_locs_mtu3d_xzy'), hab=t['details'].get('candidate_locs_habitat_world_xyz'),
                            real=t['details'].get('candidate_real_object_mask'),
                            category=t.get('official_goal_category')) for t in trace])
    teacher = collections.defaultdict(list)
    tf = d / 'teacher_labels.jsonl'
    if tf.exists():
        lines, p = full_lines(tf)
        partial += p
        for line in lines:
            t = json.loads(line)
            teacher[(t['episode_identity_sha256'], int(t['decision_index']))].append(t)
    heads = {}
    for f in (d / 'clouds').glob('head_*.npz') if (d / 'clouds').is_dir() else []:
        m = HEAD_RE.match(f.name)
        if m:
            heads[(m.group(1), int(m.group(2)))] = f
    started = None
    try:
        started = float(json.loads((d / 'launch.json').read_text())['started'])
    except Exception:
        pass
    return dict(records=recs, teacher=teacher, heads=heads, started=started, partial_lines=partial)


def maxabs(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float('inf')
    return float(np.abs(a - b).max()) if a.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--capture', default=str(CAPTURE))
    ap.add_argument('--run-dirs', nargs='*', default=None, help='smoke only: explicit run dirs')
    ap.add_argument('--smoke', action='store_true', help='test mode: explicit --run-dirs, rows flagged smoke, partition := decision_index % 3')
    ap.add_argument('--require-teacher', action='store_true', help='v1-style: drop decisions whose teacher is null')
    ap.add_argument('--g0-tol', type=float, default=1e-2)
    ap.add_argument('--count-only', action='store_true', help='run every check and write only the report (no q-row file)')
    ap.add_argument('--allow-missing', action='store_true', help='production: write a q-row file although not all 600 episodes are complete')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path = out.with_name(out.name + '.report.json')
    if out.exists() or report_path.exists():
        raise SystemExit(f'refusing to overwrite {out} / {report_path}')
    cap = Path(a.capture)
    cfg = json.loads((cap / 'package_config.json').read_text())
    sel_path = Path(cfg['selection_file'])
    selection = json.loads(sel_path.read_text())['episodes']
    sel_index = {e['identity_sha256']: i for i, e in enumerate(selection)}
    assert len(sel_index) == len(selection) == 600, len(selection)
    assert sha256_file(SPLIT) == SPLIT_SHA256
    split = json.load(open(SPLIT))
    part = {}
    for k in ('training', 'selection', 'confirmation'):
        for s in split[f'{k}_scenes']:
            assert s not in part, s
            part[s] = k
    # ---- run dirs
    if a.smoke:
        assert a.run_dirs, '--smoke needs --run-dirs'
        dirs = [Path(x).resolve() for x in a.run_dirs]
    else:
        assert not a.run_dirs, 'production mode scans runs/cap_train_chunk* only (use --smoke for explicit dirs)'
        dirs = sorted(d for d in (cap / 'runs').glob('cap_train_chunk*') if d.is_dir())
    dirs = [d.resolve() for d in dirs]
    for d in dirs:
        assert d.is_dir() and d.parent == (cap / 'runs').resolve(), d
        if not a.smoke:
            assert d.name.startswith('cap_train_chunk'), d
    scans = {d: scan_dir(d) for d in dirs}
    # ---- complete-record rule + dedupe by identity
    by_ident = collections.defaultdict(list)
    for d, s in scans.items():
        for ident in s['records']:
            by_ident[ident].append(d)
    duplicates = {}
    chosen = {}
    for ident, ds in by_ident.items():
        ds = sorted(ds, key=lambda d: (scans[d]['started'] if scans[d]['started'] is not None else float('inf'), d.name))
        chosen[ident] = ds[0]
        if len(ds) > 1:
            duplicates[ident] = [x.name for x in ds]
    unknown = sorted(i for i in chosen if i not in sel_index)
    if unknown:
        raise PackError(f'identities not in the train600 selection: {unknown[:5]}')
    # ignored partial outputs (identities with head files / teacher rows in a dir without a complete record there)
    ignored = collections.Counter()
    for d, s in scans.items():
        idents_files = {k[0] for k in s['heads']} | {k[0] for k in s['teacher']}
        for ident in idents_files:
            if ident not in s['records']:
                ignored['partial_episode_in_dir'] += 1
            elif chosen[ident] != d:
                ignored['duplicate_complete_episode_not_used'] += 1
    # ---- rows
    heads_model = FrozenStage2Heads(a.device)
    errors = []
    meta = []
    arrays = dict(qfeat=[], query_locs=[], real=[], ground_logits=[], decision_logits=[])
    offsets = [0]
    g0 = dict(real=[], all=[], decision=[])
    xchk = collections.Counter()
    neg_control = None
    counts = collections.Counter()
    episodes_used = sorted(chosen, key=lambda i: sel_index[i])
    for ident in episodes_used:
        d = chosen[ident]
        s = scans[d]
        rec = s['records'][ident]
        e = selection[sel_index[ident]]
        D = rec['decision_count']
        if len(rec['trace']) != D:
            errors.append(f'{ident[:12]} {d.name}: decision_count {D} != len(decision_trace) {len(rec["trace"])}')
            continue
        if rec['stage2_sha'] != heads_model.ckpt_sha256:
            errors.append(f'{ident[:12]} {d.name}: record stage-2 sha {rec["stage2_sha"]} != G0 checkpoint sha')
        if rec['scene_id'] != e['scene_id'] or rec['object_category'] != e['object_category'] or int(rec['episode_index']) != int(e['episode_index']):
            errors.append(f'{ident[:12]} {d.name}: record scene/category/episode_index != selection')
        hidx = sorted(i for (x, i) in s['heads'] if x == ident)
        tidx = sorted(i for (x, i) in s['teacher'] if x == ident)
        if hidx != list(range(D)):
            errors.append(f'{ident[:12]} {d.name}: head files {hidx[:3]}..(n={len(hidx)}) != 0..{D - 1}')
            continue
        if tidx != list(range(D)) or any(len(s['teacher'][(ident, i)]) != 1 for i in range(D)):
            errors.append(f'{ident[:12]} {d.name}: teacher rows {tidx[:3]}..(n={len(tidx)}) != one per decision 0..{D - 1}')
            continue
        scene = rec['scene_id']
        if scene not in part:
            errors.append(f'{ident[:12]}: scene {scene} not in S2 split')
            continue
        counts['episodes'] += 1
        for i in range(D):
            t = s['teacher'][(ident, i)][0]
            tr = rec['trace'][i]
            z = np.load(s['heads'][(ident, i)], allow_pickle=False)
            qf = z['qfeat']
            ql = z['query_locs_mtu3d']
            real = z['real_obj_mask']
            gl = z['baseline_ground_logits']
            dl = z['baseline_decision_logits']
            tag = f'{ident[:12]}#{i} ({d.name})'
            n = len(gl)
            ok = (qf.dtype == np.float16 and qf.shape == (n, 768) and ql.dtype == np.float32 and ql.shape == (n, 6) and real.dtype == np.bool_
                  and real.shape == (n,) and gl.dtype == np.float32 and dl.dtype == np.float32 and dl.shape == (2,))
            if not ok:
                errors.append(f'{tag}: dtype/shape {qf.dtype}{qf.shape} {ql.dtype}{ql.shape} {real.dtype}{real.shape} {gl.dtype}{gl.shape} {dl.dtype}{dl.shape}')
                continue
            cat = str(z['goal_category'])
            if str(z['identity']) != ident or int(z['decision_index']) != i or cat != rec['object_category'] or cat != t['object_category'] or cat not in CATS:
                errors.append(f'{tag}: identity/decision/category mismatch npz={str(z["identity"])[:12]},{int(z["decision_index"])},{cat} rec={rec["object_category"]} teacher={t["object_category"]}')
            if t['scene_id'] != scene or t['schema'] != 'nav3r-redo-teacher/v1' or t['episode_identity_sha256'] != ident:
                errors.append(f'{tag}: teacher row scene/schema/identity mismatch')
            if n != int(t['candidate_count']) or int(real.sum()) != int(t['real_object_count']):
                errors.append(f'{tag}: N/real {n}/{int(real.sum())} != teacher {t["candidate_count"]}/{t["real_object_count"]}')
            if tr['real'] is None or len(tr['real']) != n or not np.array_equal(real, np.asarray(tr['real'], bool)):
                errors.append(f'{tag}: real mask != record')
            dq = maxabs(ql, tr['locs']) if tr['locs'] is not None else float('inf')
            dg = maxabs(gl, tr['ground']) if tr['ground'] is not None and None not in tr['ground'] else float('inf')
            dd = maxabs(dl, tr['decision']) if tr['decision'] is not None and None not in tr['decision'] else float('inf')
            xchk['max_query_locs_vs_record'] = max(xchk['max_query_locs_vs_record'], dq)
            xchk['max_ground_vs_record'] = max(xchk['max_ground_vs_record'], dg)
            xchk['max_decision_vs_record'] = max(xchk['max_decision_vs_record'], dd)
            # frame convention used by the strict labels (MTU3D (a,b,c) -> habitat (a,c,b)) == the runner's own conversion
            dh = maxabs(ql[:, [0, 2, 1]], tr['hab']) if tr['hab'] is not None else 0.0
            xchk['max_habitat_frame_vs_record'] = max(xchk['max_habitat_frame_vs_record'], dh)
            xchk['rows_with_record_habitat_locs'] += int(tr['hab'] is not None)
            if max(dq, dg, dd, dh) > EXACT_TOL:
                errors.append(f'{tag}: npz vs record locs/ground/decision/habitat-frame diff {dq:.2e}/{dg:.2e}/{dd:.2e}/{dh:.2e}')
            if int(t['step']) != int(tr['step']):
                errors.append(f'{tag}: teacher step {t["step"]} != record step {tr["step"]}')
            if tr['category'] is not None and str(tr['category']) != cat:
                errors.append(f'{tag}: record decision category {tr["category"]} != {cat}')
            if not (np.isfinite(gl).all() and np.isfinite(dl).all() and np.isfinite(qf).all() and np.isfinite(ql).all()):
                errors.append(f'{tag}: non-finite values')
                continue
            g, dhat = heads_model(qf)
            g0r = float(np.abs(g - gl)[real].max()) if real.any() else 0.0
            g0a = float(np.abs(g - gl).max())
            g0d = float(np.abs(dhat - dl).max())
            g0['real'].append(g0r)
            g0['all'].append(g0a)
            g0['decision'].append(g0d)
            if g0r > a.g0_tol:
                errors.append(f"{tag}: G0' max|ground_head(qfeat) - baseline| over real = {g0r:.3e} > {a.g0_tol}")
            if neg_control is None and real.sum() >= 2:
                gr, _ = heads_model(np.roll(qf, 1, axis=0))
                neg_control = dict(row=tag, max_abs_diff_real_rolled=float(np.abs(gr - gl)[real].max()))
                if neg_control['max_abs_diff_real_rolled'] <= a.g0_tol:
                    errors.append(f"G0' negative control has no power: {neg_control}")
            tt = t['teacher']
            teacher_null = tt is None
            if teacher_null:
                counts['teacher_null_decisions'] += 1
                if a.require_teacher:
                    counts['dropped_teacher_null'] += 1
                    continue
            tpos = sorted(int(x) for x in tt['target_candidate_indices']) if (tt is not None and str(tt['target_kind']).startswith('object')) else []
            partition_s2 = part[scene]
            partition = SMOKE_PARTITIONS[i % 3] if a.smoke else partition_s2
            meta.append(dict(decision_row=len(meta), episode=ident, decision_index=i, scene=scene, category=cat, partition=partition,
                             partition_s2=partition_s2, selection_index=sel_index[ident], episode_index=int(rec['episode_index']), episode_id=rec['episode_id'],
                             step=int(tr['step']), run_dir=d.name, n_cand=int(n), n_real=int(real.sum()), teacher=tt, teacher_null=teacher_null,
                             teacher_kind=None if tt is None else tt['target_kind'], teacher_object_positives=tpos,
                             g0p_max_abs_real=g0r, g0p_max_abs_all=g0a, g0p_decision_max_abs=g0d, smoke=bool(a.smoke)))
            arrays['qfeat'].append(qf)
            arrays['query_locs'].append(ql)
            arrays['real'].append(real)
            arrays['ground_logits'].append(gl)
            arrays['decision_logits'].append(dl[None])
            offsets.append(offsets[-1] + n)
            counts['rows'] += 1
            counts['candidates'] += int(n)
            counts['real_candidates'] += int(real.sum())
            counts[f'rows_{partition}'] += 1
            counts['rows_decision_index_ge4'] += int(i >= 4)
            counts['rows_teacher_object'] += int(bool(tpos))
            counts[f'rows_cat_{cat}'] += 1
    missing = [e['identity_sha256'] for e in selection if e['identity_sha256'] not in chosen]
    if missing and not (a.smoke or a.count_only or a.allow_missing):
        errors.append(f'{len(missing)} of 600 train600 episodes have no complete record (capture unfinished?); --allow-missing to override')
    pct = lambda v, q: float(np.percentile(v, q)) if v else None
    rep = dict(
        schema='nav3r-redo-qrows-report/v2', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script=str(Path(__file__).resolve()),
        script_sha256=sha256_file(Path(__file__).resolve()), g0prime_sha256=sha256_file(PKG / 'g0prime_v2.py'), smoke=bool(a.smoke),
        mode='count_only' if a.count_only else 'write', require_teacher=bool(a.require_teacher),
        row_inclusion=('decisions with a non-null teacher (v1-style)' if a.require_teacher else 'every decision of every used episode (teacher null included)'),
        capture=str(cap), capture_package_config_sha256=sha256_file(cap / 'package_config.json'), selection_file=str(sel_path), selection_sha256=sha256_file(sel_path),
        split_file=str(SPLIT), split_sha256=SPLIT_SHA256, g0prime=heads_model.provenance, g0_tol=a.g0_tol,
        run_dirs_scanned=[d.name for d in dirs], run_dirs_used=sorted({chosen[i].name for i in episodes_used}),
        partial_jsonl_lines_skipped=sum(s['partial_lines'] for s in scans.values()), ignored_outputs=dict(ignored),
        duplicates_complete_in_multiple_dirs=duplicates, episodes_complete=len(chosen), episodes_missing_from_selection=len(missing),
        counts=dict(counts), counts_note='rows_* count packed rows; teacher_null_decisions counts all decisions of used episodes with teacher null',
        g0prime_stats={k: dict(max=max(v) if v else None, p99=pct(v, 99), p50=pct(v, 50), n=len(v)) for k, v in g0.items()},
        g0prime_negative_control=neg_control, crosscheck_max_abs=dict(xchk), crosscheck_tol=EXACT_TOL,
        errors=errors[:200], n_errors=len(errors), seconds=None)
    if errors:
        rep['seconds'] = time.time() - t0
        report_path.write_text(json.dumps(rep, indent=1))
        print('\n'.join(errors[:30]))
        raise SystemExit(f'PACK FAILED: {len(errors)} errors (report {report_path}); nothing else written')
    if not a.count_only:
        cat_ = lambda xs, dt: (np.concatenate(xs) if xs else np.zeros((0,), dt))
        payload = dict(
            schema='nav3r-redo-qrows/v2', smoke=bool(a.smoke), meta=meta, offsets=torch.tensor(offsets, dtype=torch.int64),
            qfeat=torch.from_numpy(np.concatenate(arrays['qfeat']) if meta else np.zeros((0, 768), np.float16)),
            query_locs=torch.from_numpy(np.concatenate(arrays['query_locs']) if meta else np.zeros((0, 6), np.float32)),
            real=torch.from_numpy(cat_(arrays['real'], np.bool_)), ground_logits=torch.from_numpy(cat_(arrays['ground_logits'], np.float32)),
            decision_logits=torch.from_numpy(np.concatenate(arrays['decision_logits']) if meta else np.zeros((0, 2), np.float32)),
            provenance=dict((k, rep[k]) for k in ('created', 'script_sha256', 'g0prime_sha256', 'row_inclusion', 'capture', 'capture_package_config_sha256',
                                                  'selection_sha256', 'split_sha256', 'g0prime', 'g0_tol', 'run_dirs_used', 'duplicates_complete_in_multiple_dirs')))
        assert payload['qfeat'].dtype == torch.float16 and payload['offsets'][-1] == payload['qfeat'].shape[0] == payload['real'].shape[0]
        tmp = out.with_name(out.name + '.tmp')
        torch.save(payload, tmp)
        os.replace(tmp, out)
        rep['qrows_file'] = str(out)
        rep['qrows_sha256'] = sha256_file(out)
        rep['qrows_bytes'] = out.stat().st_size
    rep['seconds'] = time.time() - t0
    report_path.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('episodes_complete', 'episodes_missing_from_selection', 'counts', 'g0prime_stats', 'g0prime_negative_control',
                                          'crosscheck_max_abs', 'duplicates_complete_in_multiple_dirs', 'ignored_outputs', 'seconds')}, indent=1))


if __name__ == '__main__':
    main()
