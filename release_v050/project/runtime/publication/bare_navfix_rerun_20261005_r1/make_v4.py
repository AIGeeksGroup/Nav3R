"""Build run_navfix_v4.py from run_navfix_v3.py with asserted replacements (operational change only)."""
s = open('run_navfix_v3.py', encoding='utf-8').read()

OLD_COMPLETE = r"""def complete():
    out = {a: {} for a in cfg()['arms']}
    for f in P.glob('runs/*/rollout/records_*.jsonl'):
        arm = f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for l in f.open():
            if not l.endswith('\n') or not l.strip(): continue
            r = json.loads(l)
            if r.get('status') == 'complete': out[arm].setdefault(r['identity_sha256'], r)
    return out
"""
NEW_COMPLETE = r"""_REC_CACHE = {}
_STATUS_RE = re.compile(r'"status": "([a-z_]+)"'); _ID_RE = re.compile(r'"identity_sha256": "([0-9a-f]{64})"')


def _complete_ids(f):
    st = f.stat().st_size; ent = _REC_CACHE.get(f)
    if ent is not None and ent[0] == st:
        return ent[1]
    ids = set()
    for l in f.open():
        if not l.endswith('\n') or not l.strip(): continue
        head = l[:600]; ms = _STATUS_RE.search(head); mi = _ID_RE.search(head)
        if ms and mi:
            if ms.group(1) == 'complete': ids.add(mi.group(1))
        else:
            r = json.loads(l)
            if r.get('status') == 'complete': ids.add(r['identity_sha256'])
    _REC_CACHE[f] = (st, ids)
    return ids


def complete(run_dir=None):
    # run_dir given: only that shard's records (used by shard() at its end)
    out = {a: {} for a in cfg()['arms']}
    files = run_dir.glob('rollout/records_*.jsonl') if run_dir is not None else P.glob('runs/*/rollout/records_*.jsonl')
    for f in files:
        arm = f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for i in _complete_ids(f):
            out[arm].setdefault(i, True)
    return out
"""

OLD_SHARD_DONE = "    done = complete()[arm]\n    j.update(exit_code=proc.returncode"
NEW_SHARD_DONE = "    done = complete(out)[arm]\n    j.update(exit_code=proc.returncode"

OLD_AUDIT_HEAD = r"""def audit_ok():
    c = cfg(); n = 0; exp = c['navfix_expected_fp']
    for f in P.glob('runs/*/navfix_navmesh_audit.jsonl'):
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            assert x['schema'] == 'nav3r-navfix-navmesh-audit/v1' and x['settings'] == c['navfix_navmesh_settings'], x
            e = exp[x['scene']]; assert x['sha'] == e['sha'] and x['n_vert'] == e['n_vert'], (x, e)
    for f in P.glob('runs/*/actual_execution_audit.jsonl'):
        for l in f.open():
"""
NEW_AUDIT_HEAD = r"""_AUDIT_CACHE = {}


def audit_ok():
    # per-file cache keyed by size: only files that grew are re-validated
    c = cfg(); n = 0; exp = c['navfix_expected_fp']
    for f in list(P.glob('runs/*/navfix_navmesh_audit.jsonl')) + list(P.glob('runs/*/actual_execution_audit.jsonl')):
        st = f.stat().st_size; ent = _AUDIT_CACHE.get(f)
        if ent is not None and ent[0] == st:
            n += ent[1]; continue
        k = _audit_file(f, c, exp); _AUDIT_CACHE[f] = (st, k); n += k
    return n


def _audit_file(f, c, exp):
    n = 0
    if f.name == 'navfix_navmesh_audit.jsonl':
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            assert x['schema'] == 'nav3r-navfix-navmesh-audit/v1' and x['settings'] == c['navfix_navmesh_settings'], x
            e = exp[x['scene']]; assert x['sha'] == e['sha'] and x['n_vert'] == e['n_vert'], (x, e)
        return n
    if True:
        for l in f.open():
"""

DOC_OLD = '"""v3 (operational only, 2026-10-05 09:45 UTC):'
DOC_NEW = ('"""v4 (operational only, 2026-10-05 15:10 UTC): complete() / audit_ok() re-parsed every record (2.9 GB of JSON) and\n'
           'every audit row on every scheduler loop (8.8 GB RSS, ~50 % CPU, page-cache churn under system memory pressure); v4\n'
           'caches per file (size-keyed), reads status / identity from the record prefix (fallback json.loads), and shard() checks\n'
           'completion in its own run dir only.  Scheduling semantics unchanged.\n'
           'v3 (operational only, 2026-10-05 09:45 UTC):')

for a, b in ((DOC_OLD, DOC_NEW),
             ("import argparse, collections, hashlib, json, os, random, shutil, subprocess, sys, time\n",
              "import argparse, collections, hashlib, json, os, random, re, shutil, subprocess, sys, time\n"),
             (OLD_COMPLETE, NEW_COMPLETE), (OLD_SHARD_DONE, NEW_SHARD_DONE), (OLD_AUDIT_HEAD, NEW_AUDIT_HEAD)):
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b)
open('run_navfix_v4.py', 'w', encoding='utf-8', newline='\n').write(s)
print('ok')
