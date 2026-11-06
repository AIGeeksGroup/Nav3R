#!/usr/bin/env python3
"""Build the compact results bundle behind every number of the paper (read-only on all experiment outputs; standard library only).

The bundle holds per-episode and per-state results, not summaries, so that recompute_paper_tables.py can derive each number again.
It contains identifiers, poses-free metrics and counts only: no frames, point clouds or other HM3D-derived geometry.

Selection rules are those of the original analysis scripts: first complete record per identity in sorted file order, insertions
from the audit of the same chunk directory (one row per decision, last row wins), state order as in the score files.

Usage:  build_results_bundle.py OUT_DIR        (OUT_DIR must not exist)
"""
import glob
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
ABL = PUB / 'bare_paper_ablations_20261012_r2'
NAV_RUNS = {
    'E1': [PUB / 'bare_redo_closedloop_20261007_r1/runs/E1_chunk*', PUB / 'bare_redo_closedloop_c1000_E1_20261011_r1/runs/E1_chunk*'],
    'NAV3R': [PUB / 'bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*', PUB / 'bare_redo_closedloop_c1000_e1p1_20261011_r1/runs/e1p1_chunk*'],
}
for key, arm in (('RAW', 'abl_raw'), ('WS1', 'abl_ws1'), ('WS2', 'abl_ws2'), ('WS3', 'abl_ws3'), ('COORD', 'abl_coord'), ('NOGATE', 'abl_nogate'),
                 ('PTV3Z', 'abl_ptv3zero'), ('FSHUF', 'abl_fshuf'), ('EVERY', 'abl_everyobs')):
    NAV_RUNS[key] = [ABL / f'runs/{arm}_chunk*']
F = PUB / 'bare_und_fixed_abl_ext360_20261019_r1/arms'
FIXED_SCORES = {
    ('ext360', 'published'): PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1/scores_actual_r2',
    ('dev180', 'published'): PUB / 'bare_understanding_actual_clusters_20261011_r1/scores_actual_r1',
    ('ext360', 'nav3r_repro'): F / 'nav3r_repro_r1/scores', ('ext360', 'raw'): F / 'raw_r1/scores', ('ext360', 'ws1'): F / 'ws1_r2/scores',
    ('ext360', 'ws2'): F / 'ws2_r2/scores', ('ext360', 'ws3'): F / 'ws3_r2/scores', ('ext360', 'coord'): F / 'coord_r2/scores',
    ('ext360', 'nogate'): F / 'nogate_r1/scores', ('ext360', 'ptv3z'): F / 'ptv3z_r1/scores', ('ext360', 'fshuf'): F / 'fshuf_r2/scores',
    ('ext360', 'every'): F / 'every_v1_2_r1/scores',
}
CONF = PUB / 'bare_active_osg_conf360_20261012_r1'
ACT_ABL = PUB / 'bare_active_und_abl_conf360_20261019_r1'
EXT = PUB / 'bare_active_osg_ext360_20261011_r1'
READOUT = PUB / 'bare_redo_und_readout_20261007_r1/runs'
FROZEN = {
    'ablation_summary_final.json': PUB / 'paper_tables_20261012/ablation_summary_final.json',
    'table4_e1_vs_e1p1.json': PUB / 'paper_tables_20261012/table4_e1_vs_e1p1.json',
    'insertion_stats_v1.json': PUB / 'paper_tables_20261012/insertion_stats_v1.json',
    'report_ext360.json': PUB / 'und_ext_report_20261012/final_r1/report_ext360.json',
    'und_fixed_analysis_r1.json': PUB / 'bare_und_fixed_abl_ext360_20261019_r1/analysis_r1/analysis.json',
    'und_active_analysis.json': ACT_ABL / 'ANALYSIS_UND_ABL_CONF360.json',
    'conf360_primary.json': CONF / 'ANALYSIS_CONF360_PRIMARY.json',
    'dev180_summary.json': PUB / 'bare_understanding_actual_clusters_20261011_r1/scores_actual_r1/summary.json',
    'ext360_osg_summary.json': EXT / 'summary_r1/summary.json',
    'r6_results.json': READOUT / 'r6_v1_2/r6_results.json',
    'params_half0.json': PUB / 'bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Writer:
    """Deterministic gzip JSONL writer: same rows give the same bytes."""

    def __init__(self, path):
        self.path = path; self.n = 0
        self.raw = open(path, 'wb'); self.gz = gzip.GzipFile(filename='', mode='wb', fileobj=self.raw, mtime=0)

    def row(self, r):
        self.gz.write((json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n').encode()); self.n += 1

    def close(self):
        self.gz.close(); self.raw.close(); print(os.path.basename(self.path), self.n, 'rows', flush=True)


def complete_records(run_globs, keep):
    """identity -> (record, chunk directory); first complete record in sorted file order per glob, as paper_nav_tables_v1.load."""
    out = {}
    for pat in run_globs:
        for f in sorted(glob.glob(str(pat) + '/rollout/records_*.jsonl')):
            for line in open(f):
                if not (line.strip() and line.endswith('\n')):
                    continue
                r = json.loads(line); i = r['identity_sha256']
                if r.get('status') != 'complete' or i in out or i not in keep:
                    continue
                out[i] = (r, os.path.dirname(os.path.dirname(f)))
    return out


def audit_counts(sources):
    by_dir = {}
    for i, (_, d) in sources.items():
        by_dir.setdefault(d, set()).add(i)
    dec = {}
    for d, ids in by_dir.items():
        f = os.path.join(d, 'actual_execution_audit.jsonl')
        if not os.path.exists(f):
            continue
        for line in open(f):
            if not (line.strip() and line.endswith('\n')):
                continue
            r = json.loads(line)
            if r['identity_sha256'] in ids:
                dec[(r['identity_sha256'], int(r['decision_index']))] = bool(r.get('p1_proposal_inserted'))
    return dec


def nav(out, sel):
    w = Writer(out / 'nav_episodes.jsonl.gz'); u = Writer(out / 'nav3r_updates.jsonl.gz')
    for arm, globs in NAV_RUNS.items():
        rec = complete_records(globs, sel); assert len(rec) == len(sel) == 1000, (arm, len(rec))
        dec = audit_counts(rec); decisions, inserted = {}, {}
        for (i, _), v in dec.items():
            decisions[i] = decisions.get(i, 0) + 1; inserted[i] = inserted.get(i, 0) + int(v)
        for i in sorted(rec):
            r = rec[i][0]
            w.row(dict(arm=arm, identity=i, scene=r['scene_id'], category=r['object_category'], stop=bool(r.get('stop_called')), dtg=float(r['final_dtg_m']),
                       spl010=float(r.get('spl_010m') or 0.0), spl025=float(r.get('spl_025m') or 0.0), softspl=float(r.get('soft_spl') or 0.0),
                       collisions=float(r.get('collisions') or 0), steps=int(r['steps']),
                       upd_ok=int(r.get('navigation_successful_point_updates') or 0) + int(r.get('initial_scan_successful_point_updates') or 0),
                       upd_rej=int(r.get('navigation_rejected_point_updates') or 0) + int(r.get('initial_scan_rejected_point_updates') or 0),
                       upd_skip=int(r.get('navigation_skipped_point_updates') or 0), decisions=decisions.get(i), insertions=inserted.get(i, 0)))
            if arm == 'NAV3R':
                for a in r['action_trace']:
                    for src in ('navigation_point_update', 'scan_update'):
                        x = a.get(src)
                        z = (x.get('zplusm_runtime') or {}) if isinstance(x, dict) else {}
                        if z.get('metric_depth_error_median_m') is not None:
                            u.row(dict(identity=i, step=a.get('step'), src=src, commit=x.get('point_map_commit_requested'), update_accepted=z.get('zplusm_update_accepted'),
                                       point_accepted=z.get('point_update_accepted'), e50=z['metric_depth_error_median_m'], e90=z.get('metric_depth_error_p90_m')))
    w.close(); u.close()


def slim(side):
    return {scope: {k: v[k] for k in ('overlap', 'precision', 'recall') if k in v} for scope, v in side.items() if isinstance(v, dict)}


def und_fixed(out):
    w = Writer(out / 'und_fixed_states.jsonl.gz')
    for (panel, arm), d in FIXED_SCORES.items():
        for line in open(d / 'state_scores.jsonl'):
            if not line.strip():
                continue
            r = json.loads(line)
            m = {rad: {side: slim(v[side]) for side in ('baseline', 'point')} for rad, v in r['metrics'].items()} if r.get('metrics') else None
            w.row(dict(panel=panel, arm=arm, identity=r['identity'], decision=r['decision'], scene=r['scene'], category=r['category'], visible=bool(r['visible']),
                       point_selected=bool(r['point_selected']), metrics=m))
    w.close()


def und_active(out):
    w = Writer(out / 'und_active_states.jsonl.gz')
    for d in (CONF / 'ref_scores_r1', ACT_ABL / 'ref_scores'):
        for f in sorted(glob.glob(str(d) + '/*/*/*/state_scores_ref.jsonl')):
            arm = Path(f).parts[-3]
            for line in open(f):
                r = json.loads(line)
                ref = {which: {rad: slim(v) for rad, v in sides.items()} for which, sides in r['ref'].items()} if r.get('ref') else None
                w.row(dict(arm=arm, identity=r['identity'], decision=r['decision'], scene=r['scene'], category=r.get('category'), last=bool(r['last_natural_decision']),
                           visible_ref=bool(r['visible_ref']), point_selected=bool(r['point_selected']), ref=ref))
    w.close()


def earlier_readouts(out):
    # the original bootstrap maps draws to scenes in selection order, so the order is part of the data
    order = [e['identity_sha256'] for e in json.loads((EXT / 'selection360.json').read_text())['episodes']]
    (out / 'ext360_selection_order.json').write_text(json.dumps(dict(identities=order)))
    w = Writer(out / 'und_ext360_active_episodes.jsonl.gz')
    for r in json.loads((EXT / 'object_choice_review_r2/per_episode.json').read_text()):
        w.row(dict(arm=r['arm'], identity=r['identity'], scene=r['scene'], category=r['category'], deployed=bool(r['radii']['0.1']['deployed']['category_correct'])))
    w.close()
    w = Writer(out / 'und_ext360_osg_last.jsonl.gz')
    for line in open(EXT / 'summary_r1/all_state_scores.jsonl'):
        r = json.loads(line)
        if r['last_natural_decision']:
            w.row(dict(arm=r['arm'], identity=r['identity'], scene=r['scene'], success=bool(r['metrics']['0.1']['deployed']['success'])))
    w.close()
    spec = json.loads((READOUT / 'r6_v1_2/r6_results.json').read_text())['endpoints']['PRIMARY']
    w = Writer(out / 'und_single_instance_pairs.jsonl.gz')
    for line in open(READOUT / 'r5_v1_2/readout_rows.jsonl'):
        r = json.loads(line)
        if r['subset'] != spec['subset']:
            continue
        x = r['rules'][spec['rule']]
        if not x['observed'] or any(r['p1_exclusion'][p] is not None for p in spec['need']):
            continue
        w.row(dict(identity=r['identity'], decision=r['decision'], scene=r['scene'], a=int(x[spec['a']]), b=int(x[spec['b']])))
    w.close()


def reproducibility(out, sel):
    w = Writer(out / 'nav_rerun_720.jsonl.gz')
    for arm, key in (('E1', 'E1'), ('e1p1', 'NAV3R')):
        act = {}
        for f in sorted(glob.glob(str(EXT / arm / 'runs/*/rollout/records_*.jsonl'))):
            for line in open(f):
                if line.endswith('\n') and line.strip():
                    r = json.loads(line)
                    if r.get('status') == 'complete':
                        act.setdefault(r['identity_sha256'], r)
        prod = complete_records(NAV_RUNS[key], set(act))
        for i in sorted(act):
            if i in prod:
                p = prod[i][0]
                seq = lambda q: [a.get('action') if isinstance(a, dict) else a for a in q['action_trace']]
                w.row(dict(arm=key, identity=i, success_rerun=act[i]['success_010m'], success_production=p['success_010m'],
                           steps_equal=act[i]['steps'] == p['steps'], actions_equal=seq(act[i]) == seq(p)))
    w.close()


def first_paired(out, sel):
    """Episodes of the pre-registered interim analysis: complete in both packages before the extension to 1,000."""
    first = [complete_records([PUB / 'bare_redo_closedloop_20261007_r1/runs/E1_chunk*'], sel), complete_records([PUB / 'bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*'], sel)]
    ids = sorted(set(first[0]) & set(first[1]))
    frozen_n = json.loads((PUB / 'bare_redo_closedloop_e1p1_20261008_r1/analysis_final_20261011/final_paired.json').read_text())['n_paired']
    assert len(ids) == frozen_n, (len(ids), frozen_n)
    (out / 'nav_first752.json').write_text(json.dumps(dict(identities=ids)))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=False, exist_ok=False); (out / 'frozen').mkdir()
    sel_doc = json.loads((ABL / 'selection1000.json').read_text()); sel = {e['identity_sha256'] for e in sel_doc['episodes']}
    assert len(sel) == 1000
    nav(out, sel); first_paired(out, sel); und_fixed(out); und_active(out); earlier_readouts(out); reproducibility(out, sel)
    for name, src in FROZEN.items():
        shutil.copyfile(src, out / 'frozen' / name)
    files = sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file())
    (out / 'MANIFEST.json').write_text(json.dumps(dict(
        schema='nav3r-results-bundle/v1', built_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), builder_sha256=sha256(__file__),
        files={f: dict(bytes=os.path.getsize(out / f), sha256=sha256(out / f)) for f in files},
        frozen_sources={k: str(v) for k, v in FROZEN.items()}), indent=1))
    print('done', sum(os.path.getsize(out / f) for f in files) / 1e6, 'MB')


if __name__ == '__main__':
    main()
