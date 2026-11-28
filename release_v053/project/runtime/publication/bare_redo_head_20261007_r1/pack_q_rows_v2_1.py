"""REDO identity head v2.1 (2026-10-07): pack the slim identity-head caches of SEVERAL capture sources into ONE q-row
file -- train600 (bare_redo_train_capture_20261007_r1, runs/cap_train_chunk*) + sup145 (bare_redo_train_capture_sup_
20261007_r1, runs/cap_sup_chunk*; PREREG_SUP_CAPTURE_ZH.md: identity-head pipeline uses train600 + sup145, gates
unchanged and checked on the union, partitions by S2 scene).  New file; pack_q_rows_v2.py is unchanged.

Per source (identical to v2): only the source's run dirs matching its glob (smoke_* dirs refused unless --smoke); an
episode is used only from a dir with a COMPLETE record for it; within a source, an identity complete in several dirs ->
earliest launch.json "started" (then name) wins, duplicate reported; each decision 0..D-1 needs exactly one head file
and one teacher row in that dir; per-row checks (npz <-> record <-> teacher cross-checks incl. the habitat-frame
convention, finite values, G0' frozen ground head on qfeat within --g0-tol over real candidates, negative control),
scene -> S2 partition (unknown -> FAIL).  The source's package_config.json must name the G0' code root and its
selection file; records' stage-2 sha must equal the G0' checkpoint.
Across sources (new): an identity COMPLETE in two sources is a hard error; an identity listed in two DIFFERENT selection
files (different sha) is a hard error (sources sharing one selection file are allowed -- only for smoke stand-ins).
Row inclusion (changed default, coordinator decision 2026-10-07): --require-teacher is the DEFAULT (decisions whose
teacher is null are not rows, v1-style); --include-teacher-null restores the v2 default.
Production (no --count-only) writes only when every source's selection is fully complete (else --allow-missing).
Output: same schema / layout as v2 ('nav3r-redo-qrows/v2', schema_minor 'v2.1'; export_trainer_inputs_v2.py, the
trainer, median_seed_v2.py and dec_override_calibration_v2.py read it unchanged); meta gains 'source' and
'content_path'; provenance gains 'sources' (root, glob, selection file + sha, package_config sha, dirs, counts).
Strict labels for v2.1 files: relabel_strict_v2_1.py (reads the selections from the provenance).
Usage: python pack_q_rows_v2_1.py --out qrows/qrows_v2_1.pt [--source NAME=ROOT:GLOB ...] [--count-only] [--allow-missing]
       default sources: main=<train600 capture>:cap_train_chunk*  sup=<sup145 capture>:cap_sup_chunk*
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
from g0prime_v2 import CODE as G0_CODE, FrozenStage2Heads, sha256_file  # noqa: E402

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
DEFAULT_SOURCES = ['main=' + str(R / 'publication/bare_redo_train_capture_20261007_r1') + ':cap_train_chunk*',
                   'sup=' + str(R / 'publication/bare_redo_train_capture_sup_20261007_r1') + ':cap_sup_chunk*']
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
SPLIT_SHA256 = '85cab51619282f904f28ca9effae112faf16b1705e8250b6feb199523ecc6918'
CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
HEAD_RE = re.compile(r'^head_([0-9a-f]{64})_(\d{4})\.npz$')
EXACT_TOL = 1e-5
SMOKE_PARTITIONS = ('training', 'selection', 'confirmation')  # --smoke-partitions only: partition := SMOKE_PARTITIONS[decision_index % 3]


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




def parse_source(spec):
    name, rest = spec.split('=', 1)
    root, glob = rest.rsplit(':', 1)
    assert re.fullmatch(r'[A-Za-z0-9_]+', name) and glob and '/' not in glob, spec
    return name, Path(root), glob


def check_episode(ident, sname, d, s, e, heads_model, part, a, errors, xchk, g0, state, counts, cs, meta, arrays, offsets, sel_idx):
    """Per-episode / per-row checks and row emission: identical rules to pack_q_rows_v2.py."""
    rec = s['records'][ident]
    D = rec['decision_count']
    if len(rec['trace']) != D:
        errors.append(f'{ident[:12]} {sname}/{d.name}: decision_count {D} != len(decision_trace) {len(rec["trace"])}')
        return
    if rec['stage2_sha'] != heads_model.ckpt_sha256:
        errors.append(f'{ident[:12]} {sname}/{d.name}: record stage-2 sha {rec["stage2_sha"]} != G0 checkpoint sha')
    if rec['scene_id'] != e['scene_id'] or rec['object_category'] != e['object_category'] or int(rec['episode_index']) != int(e['episode_index']):
        errors.append(f'{ident[:12]} {sname}/{d.name}: record scene/category/episode_index != selection')
    hidx = sorted(i for (x, i) in s['heads'] if x == ident)
    tidx = sorted(i for (x, i) in s['teacher'] if x == ident)
    if hidx != list(range(D)):
        errors.append(f'{ident[:12]} {sname}/{d.name}: head files {hidx[:3]}..(n={len(hidx)}) != 0..{D - 1}')
        return
    if tidx != list(range(D)) or any(len(s['teacher'][(ident, i)]) != 1 for i in range(D)):
        errors.append(f'{ident[:12]} {sname}/{d.name}: teacher rows {tidx[:3]}..(n={len(tidx)}) != one per decision 0..{D - 1}')
        return
    scene = rec['scene_id']
    if scene not in part:
        errors.append(f'{ident[:12]} {sname}: scene {scene} not in S2 split')
        return
    for c_ in (counts, cs):
        c_['episodes'] += 1
    for i in range(D):
        t = s['teacher'][(ident, i)][0]
        tr = rec['trace'][i]
        z = np.load(s['heads'][(ident, i)], allow_pickle=False)
        qf = z['qfeat']
        ql = z['query_locs_mtu3d']
        real = z['real_obj_mask']
        gl = z['baseline_ground_logits']
        dl = z['baseline_decision_logits']
        tag = f'{ident[:12]}#{i} ({sname}/{d.name})'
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
        dh = maxabs(ql[:, [0, 2, 1]], tr['hab']) if tr['hab'] is not None else 0.0  # strict-label frame convention vs the runner's own conversion
        xchk['max_query_locs_vs_record'] = max(xchk['max_query_locs_vs_record'], dq)
        xchk['max_ground_vs_record'] = max(xchk['max_ground_vs_record'], dg)
        xchk['max_decision_vs_record'] = max(xchk['max_decision_vs_record'], dd)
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
        gh, dhat = heads_model(qf)
        g0r = float(np.abs(gh - gl)[real].max()) if real.any() else 0.0
        g0a = float(np.abs(gh - gl).max())
        g0d = float(np.abs(dhat - dl).max())
        g0['real'].append(g0r)
        g0['all'].append(g0a)
        g0['decision'].append(g0d)
        if g0r > a.g0_tol:
            errors.append(f"{tag}: G0' max|ground_head(qfeat) - baseline| over real = {g0r:.3e} > {a.g0_tol}")
        if state['neg_control'] is None and real.sum() >= 2:
            gr, _ = heads_model(np.roll(qf, 1, axis=0))
            state['neg_control'] = dict(row=tag, max_abs_diff_real_rolled=float(np.abs(gr - gl)[real].max()))
            if state['neg_control']['max_abs_diff_real_rolled'] <= a.g0_tol:
                errors.append(f"G0' negative control has no power: {state['neg_control']}")
        tt = t['teacher']
        teacher_null = tt is None
        if teacher_null:
            for c_ in (counts, cs):
                c_['teacher_null_decisions'] += 1
            if a.require_teacher:
                for c_ in (counts, cs):
                    c_['dropped_teacher_null'] += 1
                continue
        tpos = sorted(int(x) for x in tt['target_candidate_indices']) if (tt is not None and str(tt['target_kind']).startswith('object')) else []
        partition_s2 = part[scene]
        partition = SMOKE_PARTITIONS[i % 3] if a.smoke_partitions else partition_s2
        meta.append(dict(decision_row=len(meta), episode=ident, decision_index=i, scene=scene, category=cat, partition=partition,
                         partition_s2=partition_s2, source=sname, selection_index=sel_idx, content_path=e['content_path'],
                         episode_index=int(rec['episode_index']), episode_id=rec['episode_id'],
                         step=int(tr['step']), run_dir=d.name, n_cand=int(n), n_real=int(real.sum()), teacher=tt, teacher_null=teacher_null,
                         teacher_kind=None if tt is None else tt['target_kind'], teacher_object_positives=tpos,
                         g0p_max_abs_real=g0r, g0p_max_abs_all=g0a, g0p_decision_max_abs=g0d, smoke=bool(a.smoke)))
        arrays['qfeat'].append(qf)
        arrays['query_locs'].append(ql)
        arrays['real'].append(real)
        arrays['ground_logits'].append(gl)
        arrays['decision_logits'].append(dl[None])
        offsets.append(offsets[-1] + n)
        for c_ in (counts, cs):
            c_['rows'] += 1
            c_['candidates'] += int(n)
            c_['real_candidates'] += int(real.sum())
            c_[f'rows_{partition}'] += 1
            c_['rows_decision_index_ge4'] += int(i >= 4)
            c_['rows_teacher_object'] += int(bool(tpos))
            c_[f'rows_cat_{cat}'] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', action='append', default=None, help='NAME=CAPTURE_ROOT:RUN_DIR_GLOB (repeatable; order = row order)')
    ap.add_argument('--smoke', action='store_true', help='test mode: smoke_* run dirs allowed, rows flagged smoke (export needs --allow-smoke)')
    ap.add_argument('--smoke-partitions', action='store_true', help='smoke only: partition := decision_index % 3 (when S2 partitions are not all populated)')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--require-teacher', dest='require_teacher', action='store_true', default=True, help='DEFAULT: drop decisions whose teacher is null')
    g.add_argument('--include-teacher-null', dest='require_teacher', action='store_false', help='keep teacher-null decisions as rows (v2 default)')
    ap.add_argument('--g0-tol', type=float, default=1e-2)
    ap.add_argument('--count-only', action='store_true', help='run every check and write only the report (no q-row file)')
    ap.add_argument('--allow-missing', action='store_true', help='production: write although some selected episodes are not complete')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    assert not a.smoke_partitions or a.smoke, '--smoke-partitions needs --smoke'
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path = out.with_name(out.name + '.report.json')
    if out.exists() or report_path.exists():
        raise SystemExit(f'refusing to overwrite {out} / {report_path}')
    assert sha256_file(SPLIT) == SPLIT_SHA256
    split = json.load(open(SPLIT))
    part = {}
    for k in ('training', 'selection', 'confirmation'):
        for sc in split[f'{k}_scenes']:
            assert sc not in part, sc
            part[sc] = k
    errors = []
    # ---- per source: selection, run dirs, scans, complete-record rule + within-source dedupe (same as v2)
    sources = []
    union_sel = {}   # identity -> (source name, selection sha)
    for spec in (a.source or DEFAULT_SOURCES):
        name, root, glob = parse_source(spec)
        assert name not in [x['name'] for x in sources], f'duplicate source name {name}'
        root = root.resolve()
        cfgp = root / 'package_config.json'
        if not cfgp.is_file():
            raise PackError(f'source {name}: {cfgp} missing (capture not set up yet?)')
        cfg = json.loads(cfgp.read_text())
        if Path(cfg['code_root']).resolve() != G0_CODE.resolve():
            raise PackError(f"source {name}: code_root {cfg['code_root']} != G0' code root {G0_CODE}")
        sel_path = Path(cfg['selection_file'])
        sel_sha = sha256_file(sel_path)
        selection = json.loads(sel_path.read_text())['episodes']
        sel_index = {e['identity_sha256']: i for i, e in enumerate(selection)}
        assert len(sel_index) == len(selection), f'source {name}: duplicate identities inside its selection'
        shared = False
        for ident in sel_index:
            if ident in union_sel:
                if union_sel[ident][1] != sel_sha:
                    errors.append(f'identity {ident[:12]} is in the selections of sources {union_sel[ident][0]} and {name} (different selection files)')
                shared = True
            else:
                union_sel[ident] = (name, sel_sha)
        dirs = sorted(d.resolve() for d in (root / 'runs').glob(glob) if d.is_dir())
        for d in dirs:
            assert d.parent == (root / 'runs').resolve(), d
            if not a.smoke:
                assert not d.name.startswith('smoke_') and '_chunk' in d.name, f'source {name}: non-production run dir {d.name} (use --smoke)'
        scans = {d: scan_dir(d) for d in dirs}
        by_ident = collections.defaultdict(list)
        for d, sc in scans.items():
            for ident in sc['records']:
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
            errors.append(f'source {name}: complete identities not in its selection: {[u[:12] for u in unknown[:5]]}')
        ignored = collections.Counter()
        for d, sc in scans.items():
            for ident in {k[0] for k in sc['heads']} | {k[0] for k in sc['teacher']}:
                if ident not in sc['records']:
                    ignored['partial_episode_in_dir'] += 1
                elif chosen[ident] != d:
                    ignored['duplicate_complete_episode_not_used'] += 1
        missing = [i for i in sel_index if i not in chosen]
        sources.append(dict(name=name, root=root, glob=glob, cfg_sha=sha256_file(cfgp), sel_path=sel_path, sel_sha=sel_sha, selection=selection,
                            sel_index=sel_index, shared_selection=shared, dirs=dirs, scans=scans, chosen=chosen, duplicates=duplicates,
                            ignored=ignored, missing=missing, unknown=set(unknown)))
    # ---- across sources: an identity complete in two sources is a hard error
    owner = {}
    for src in sources:
        for ident in src['chosen']:
            if ident in owner:
                errors.append(f'identity {ident[:12]} is COMPLETE in sources {owner[ident]} and {src["name"]} (hard error)')
            else:
                owner[ident] = src['name']
    for src in sources:
        if src['missing'] and not (a.smoke or a.count_only or a.allow_missing):
            errors.append(f"source {src['name']}: {len(src['missing'])} of {len(src['selection'])} selected episodes have no complete record; --allow-missing to override")
    # ---- rows (only when the source-level checks passed)
    heads_model = FrozenStage2Heads(a.device)
    meta = []
    arrays = dict(qfeat=[], query_locs=[], real=[], ground_logits=[], decision_logits=[])
    offsets = [0]
    g0 = dict(real=[], all=[], decision=[])
    xchk = collections.Counter()
    state = dict(neg_control=None)
    counts = collections.Counter()
    counts_by_source = {src['name']: collections.Counter() for src in sources}
    if not errors:
        for src in sources:
            for ident in sorted(src['chosen'], key=lambda i: src['sel_index'][i]):
                d = src['chosen'][ident]
                check_episode(ident, src['name'], d, src['scans'][d], src['selection'][src['sel_index'][ident]], heads_model, part, a, errors, xchk, g0,
                              state, counts, counts_by_source[src['name']], meta, arrays, offsets, src['sel_index'][ident])
    pct = lambda v, q: float(np.percentile(v, q)) if v else None
    src_rep = [dict(name=x['name'], root=str(x['root']), glob=x['glob'], package_config_sha256=x['cfg_sha'], selection_file=str(x['sel_path']),
                    selection_sha256=x['sel_sha'], selection_episodes=len(x['selection']), shares_selection_with_earlier_source=x['shared_selection'],
                    run_dirs_scanned=[d.name for d in x['dirs']], run_dirs_used=sorted({x['chosen'][i].name for i in x['chosen']}),
                    episodes_complete=len(x['chosen']), episodes_missing=len(x['missing']), duplicates_complete_in_multiple_dirs=x['duplicates'],
                    ignored_outputs=dict(x['ignored']), partial_jsonl_lines_skipped=sum(y['partial_lines'] for y in x['scans'].values()),
                    counts=dict(counts_by_source[x['name']])) for x in sources]
    gates = dict(rows=counts['rows'], rows_ge_5000=counts['rows'] >= 5000, rows_decision_index_ge4=counts['rows_decision_index_ge4'],
                 decision_index_ge4_ge_2500=counts['rows_decision_index_ge4'] >= 2500,
                 teacher_object_fraction=(counts['rows_teacher_object'] / counts['rows']) if counts['rows'] else None,
                 note='v1 E2 gate quantities evaluated on the UNION of the sources; descriptive here (gates unchanged, decided by the pipeline owner)')
    rep = dict(
        schema='nav3r-redo-qrows-report/v2.1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script=str(Path(__file__).resolve()),
        script_sha256=sha256_file(Path(__file__).resolve()), g0prime_sha256=sha256_file(PKG / 'g0prime_v2.py'), smoke=bool(a.smoke),
        smoke_partitions=bool(a.smoke_partitions), mode='count_only' if a.count_only else 'write', require_teacher=bool(a.require_teacher),
        row_inclusion=('decisions with a non-null teacher (v1-style; v2.1 default)' if a.require_teacher else 'every decision incl. teacher null (--include-teacher-null)'),
        sources=src_rep, split_file=str(SPLIT), split_sha256=SPLIT_SHA256, g0prime=heads_model.provenance, g0_tol=a.g0_tol,
        counts=dict(counts), gates_on_union=gates,
        g0prime_stats={k: dict(max=max(v) if v else None, p99=pct(v, 99), p50=pct(v, 50), n=len(v)) for k, v in g0.items()},
        g0prime_negative_control=state['neg_control'], crosscheck_max_abs=dict(xchk), crosscheck_tol=EXACT_TOL,
        errors=errors[:200], n_errors=len(errors), seconds=None)
    if errors:
        rep['seconds'] = time.time() - t0
        report_path.write_text(json.dumps(rep, indent=1))
        print('\n'.join(errors[:30]))
        raise SystemExit(f'PACK FAILED: {len(errors)} errors (report {report_path}); nothing else written')
    if not a.count_only:
        cat_ = lambda xs, dt: (np.concatenate(xs) if xs else np.zeros((0,), dt))
        payload = dict(
            schema='nav3r-redo-qrows/v2', schema_minor='v2.1', smoke=bool(a.smoke), meta=meta, offsets=torch.tensor(offsets, dtype=torch.int64),
            qfeat=torch.from_numpy(np.concatenate(arrays['qfeat']) if meta else np.zeros((0, 768), np.float16)),
            query_locs=torch.from_numpy(np.concatenate(arrays['query_locs']) if meta else np.zeros((0, 6), np.float32)),
            real=torch.from_numpy(cat_(arrays['real'], np.bool_)), ground_logits=torch.from_numpy(cat_(arrays['ground_logits'], np.float32)),
            decision_logits=torch.from_numpy(np.concatenate(arrays['decision_logits']) if meta else np.zeros((0, 2), np.float32)),
            provenance=dict((k, rep[k]) for k in ('created', 'script_sha256', 'g0prime_sha256', 'row_inclusion', 'require_teacher', 'sources', 'split_sha256',
                                                  'g0prime', 'g0_tol', 'counts')))
        assert payload['qfeat'].dtype == torch.float16 and payload['offsets'][-1] == payload['qfeat'].shape[0] == payload['real'].shape[0]
        tmp = out.with_name(out.name + '.tmp')
        torch.save(payload, tmp)
        os.replace(tmp, out)
        rep['qrows_file'] = str(out)
        rep['qrows_sha256'] = sha256_file(out)
        rep['qrows_bytes'] = out.stat().st_size
    rep['seconds'] = time.time() - t0
    report_path.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('counts', 'gates_on_union', 'g0prime_stats', 'g0prime_negative_control', 'crosscheck_max_abs', 'seconds')}, indent=1))
    print(json.dumps([{k: x[k] for k in ('name', 'episodes_complete', 'episodes_missing', 'counts', 'duplicates_complete_in_multiple_dirs', 'ignored_outputs')} for x in src_rep], indent=1))


if __name__ == '__main__':
    main()
