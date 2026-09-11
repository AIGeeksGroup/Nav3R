#!/usr/bin/env python3
"""Non-mutating union/audit of prior66 + interim216 + remainder701.

Original records, failed attempts, videos and frozen inference code are untouched.
Only identity/status are used for inclusion; duplicates/incomplete rows are fatal.
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
CPL = ROOT / 'runtime/staging/objectnav_v187_v189_v191_cpl_20260901'
RUNS = ROOT / 'runtime/objectnav_hm3d_v2'
OUT = RUNS / 'v191_cpl_full983_final_r21_20260908'
PARTS = {
    'prior66': (RUNS / 'v187_cpl_val36_balanced66_r1_20260901', 'v187_cpl_val36_balanced66.json', 66),
    'interim216': (RUNS / 'v191_cpl_interim216_val36_r1_20260902', 'v191_cpl_interim216_val36.json', 216),
    'remainder701': (RUNS / 'v191_cpl_remainder701_val36_r1_20260905', 'v191_cpl_remainder701.json', 701),
}
ADAPTER_SHA = '39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b'

def now():
    return datetime.now(timezone.utc).isoformat()

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def ids(selection):
    rows = json.loads(selection.read_text())['episodes']
    values = [str(x['identity_sha256']) for x in rows]
    if len(values) != len(set(values)):
        raise RuntimeError('duplicate selection identity: ' + str(selection))
    return set(values)

def prepare():
    manifest = {'schema': 'nav3r-cpl983-source-union/r21', 'created_at': now(),
                'selection_uses_outcomes': False, 'sources': [], 'files': []}
    union = {a: set() for a in ('baseline', 'correct')}
    for part, (source, selection_name, count) in PARTS.items():
        selection = CPL / 'selections' / selection_name
        expected = ids(selection)
        if len(expected) != count:
            raise RuntimeError('selection count mismatch')
        for arm in union:
            actual = set()
            destination = OUT / ('prior66' if part == 'prior66' else 'fresh917') / arm
            destination.mkdir(parents=True, exist_ok=True)
            for i, file in enumerate(sorted((source / arm).rglob('records_*.jsonl'))):
                row_count = 0
                with file.open() as stream:
                    for line_number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        identity = str(row.get('identity_sha256', ''))
                        if row.get('status') != 'complete' or identity not in expected or identity in actual:
                            raise RuntimeError(f'incomplete/unknown/duplicate row: {file}:{line_number}')
                        actual.add(identity)
                        row_count += 1
                link = destination / f'records_{part}_{i:04d}.jsonl'
                link.symlink_to(file.resolve())
                manifest['files'].append({'path': str(file), 'sha256': sha(file),
                                          'bytes': file.stat().st_size, 'rows': row_count,
                                          'view_link': str(link)})
            if actual != expected or union[arm] & actual:
                raise RuntimeError(f'missing/overlapping identities: {part}/{arm}')
            union[arm] |= actual
            manifest['sources'].append({'part': part, 'arm': arm, 'count': len(actual),
                'selection': str(selection), 'selection_sha256': sha(selection)})
    full = ids(CPL / 'selections/full_val36_all_valid.json')
    fresh = ids(CPL / 'selections/v191_cpl_fresh917.json')
    prior = ids(CPL / 'selections/v187_cpl_val36_balanced66.json')
    if any(values != full or len(values) != 983 for values in union.values()) or fresh & prior or fresh | prior != full:
        raise RuntimeError('full983 partition mismatch')
    manifest['status'] = 'passed'
    manifest['original_records_modified'] = False
    manifest['metrics_read_for_inclusion'] = False
    manifest['code_sha256'] = {str(p): sha(p) for p in [Path(__file__),
        CPL / 'scripts/analyze_cpl983.py', CPL / 'code/scripts/audit_objectnav_v26_ggf_chain.py',
        CPL / 'code/scripts/audit_navigation_videos_v30.py']}
    write(OUT / 'source_manifest.json', manifest)

def audit(part, arm):
    view = OUT / part
    selection_name, count = ('v187_cpl_val36_balanced66.json', 66) if part == 'prior66' else ('v191_cpl_fresh917.json', 917)
    records = [str(p) for p in sorted((view / arm).glob('records_*.jsonl'))]
    common = [arg for record in records for arg in ('--record', record)]
    args = [sys.executable, str(CPL / 'code/scripts/audit_objectnav_v26_ggf_chain.py'),
        '--selection', str(CPL / 'selections' / selection_name), '--indices', f'0-{count-1}',
        '--expected-control-mode', 'none', '--expected-zplusm-rejection-state-policy',
        'reset_before_rotation_after_rejection', '--minimum-zplusm-acceptance', '0.0',
        '--expected-policy', 'mtu3d_baseline' if arm == 'baseline' else 'nav3r_zplusm_mtu3d',
        '--output', str(view / f'{arm}_chain_audit.json')] + common
    if arm == 'correct':
        args += ['--expected-adapter-kind', 'candidate_local_v182', '--expected-adapter-sha256',
                 ADAPTER_SHA, '--allow-cpl-no-point-baseline-abstention', '--require-zplusm']
    video = [sys.executable, str(CPL / 'code/scripts/audit_navigation_videos_v30.py'),
             '--output', str(view / f'{arm}_video_audit.json')] + common
    for kind, command in [('chain', args), ('video', video)]:
        with (OUT / 'logs' / f'{part}_{arm}_{kind}.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        print(now(), part, arm, kind, result.returncode, flush=True)
        if result.returncode:
            return {'part': part, 'arm': arm, 'status': 'failed', 'stage': kind, 'exit_code': result.returncode}
    return {'part': part, 'arm': arm, 'status': 'passed'}

def main():
    OUT.mkdir(exist_ok=False)
    (OUT / 'logs').mkdir()
    write(OUT / 'status.json', {'status': 'running', 'pid': os.getpid(), 'started_at': now()})
    try:
        prepare()
        print(now(), 'identity union passed; auditing original videos and chain, two CPU jobs', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(audit, p, a) for p in ('prior66', 'fresh917') for a in ('baseline', 'correct')]
            results = [j.result() for j in jobs]
        write(OUT / 'audit_jobs.json', results)
        if any(x['status'] != 'passed' for x in results):
            raise RuntimeError('chain/video audit failure; inspect logs; no records removed')
        command = [sys.executable, str(CPL / 'scripts/analyze_cpl983.py'),
            '--new-root', str(OUT / 'fresh917'), '--fresh-selection', str(CPL / 'selections/v191_cpl_fresh917.json'),
            '--full-selection', str(CPL / 'selections/full_val36_all_valid.json'),
            '--prior-selection', str(CPL / 'selections/v187_cpl_val36_balanced66.json'),
            '--prior-main-root', str(OUT / 'prior66'), '--prior-control-root', str(PARTS['prior66'][0]),
            '--preregistration', str(CPL / 'protocol/preregistration_v187_v189_v191_cpl.json'),
            '--skip-fresh-raw-rgbd', '--output', str(OUT / 'analysis_full983.json')]
        with (OUT / 'logs/analysis.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        write(OUT / 'status.json', {'status': 'complete', 'completed_at': now(), 'audit_jobs': results})
    except Exception as exc:
        write(OUT / 'status.json', {'status': 'failed', 'updated_at': now(), 'error': repr(exc)})
        raise

if __name__ == '__main__':
    main()
