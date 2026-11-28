#!/usr/bin/env python3
"""Build the release file closure for the Nav3R paper (read-only on every input; standard library only).

For every root in closure_roots.json this tool
  1. lists the source files (bulk output trees are only summarised) with size and sha256,
  2. extracts the paths and package names that the live code and configs refer to, to find dependencies outside the roots
     (Python: string constants from the AST, so comments and docstrings do not count),
  3. checks every path/sha256 pair recorded in the frozen manifests against the file as it is today.

Usage:  build_file_closure.py ROOTS_JSON OUT_DIR        (OUT_DIR must not exist)
Outputs in OUT_DIR:
  closure_files.tsv     one row per file in the closure
  bulk_dirs.tsv         output trees that were summarised, not listed
  external_paths.tsv    every referenced path outside the closure, with size, sha256 and who references it
  sha_checks.tsv        recorded sha256 versus the file today; a recorded sha found anywhere in the closure counts as located
  closure_summary.json  totals by kind and release target
"""
import ast
import collections
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

BULK_DIR_NAMES = {
    'runs', 'rollout', 'clouds', 'observed_frames', 'observed_frames_manifest', 'semantic_support', 'gt_clouds_v2_1', 'frames_r1',
    'frames_every_r1', 'smoke_frames_r1', 'smoke_frames_every_r1', 'sample_frames_r1', '__pycache__', 'logs', 'controller_logs',
    'replay', 'replay_full_r1', 'ref_scores_r1', 'smoke_ref_scores', 'scores', 'scores_actual_r1', 'scores_actual_r2', 'point_sets',
    'selftest_r1', 'smoke_runs', 'smoke_deletion_test', '_analysis_pipeline_test', 'rescore_dev', 'trial', 'explore',
    'qrows', 'trainer_inputs', 'strict_labels', 'runs_strict', 'logs_prod', 'tests_out', 'prepared_train_v2_ident_index', 'prepared_val36_EMPTY',
    'ref_scores',
}
BULK_DIR_PREFIXES = ('smoke_', 'superseded_', 'scores_', 'replay_', 'semantic_scores')
HASH_LIMIT = 1 << 30          # files above 1 GiB are listed without a hash
SCAN_LIMIT = 4 << 20          # text files above 4 MiB are not scanned
TEXT_EXT = {'.py', '.sh', '.json', '.md', '.txt', '.yaml', '.yml', '.toml', '.cfg', '.ini'}
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
SHA_LINE_RE = re.compile(r'^([0-9a-f]{64})\s+\*?(\S.*)$')
PATH_TAIL = r'''[^\s"'`<>|;,)\]}\\]*'''
HISTORIC_RE = re.compile(r'(superseded|/tests?/|/tests_out/|provenance|/source_refs/|/smoke|_smoke|smoke_|/build/|/visual_audit/)')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def classify(rel):
    """(kind, release target, note) for one file, by name only; these rules are the release policy."""
    p = Path(rel); name = p.name; ext = p.suffix.lower(); low = name.lower()
    if name.startswith(('PREREG', 'ADDENDUM')) or low.startswith(('sha256', 'freeze')) or 'prereg' in low:
        return 'prereg', 'github', 'preregistration record'
    if ext in ('.pt', '.pth', '.ckpt', '.safetensors', '.bin'):
        return 'weights', 'hf_or_private', 'decided per file in the release manifest'
    if name.startswith('lead_') or low.startswith(('ops_log', 'status', 'scheduler_status')) or 'controller_' in low \
            or low.endswith(('.log', '.out', '.lock', '.pid')) or 'events' in low:
        return 'ops', 'private_only', 'operations record'
    if ext in ('.py', '.sh'):
        return 'code', 'github', ''
    if ext in ('.yaml', '.yml', '.toml', '.cfg', '.ini'):
        return 'config', 'github', ''
    if ext == '.json':
        if re.search(r'(analysis|summary|report|table|stats|validation|selftest|self_test|audit)', low):
            return 'result', 'results_bundle', ''
        return 'config', 'github', ''
    if ext in ('.md', '.txt', ''):
        return 'doc', 'github', ''
    if ext in ('.gz', '.tar', '.zip'):
        return 'archive', 'exclude', 'bundled copy; sources are listed separately'
    return 'data', 'exclude', 'data file; the results bundle is built separately'


def is_bulk(name):
    return name in BULK_DIR_NAMES or name.startswith(BULK_DIR_PREFIXES)


def walk_root(root):
    files, bulk = [], []
    for cur, dirs, names in os.walk(root):
        keep = []
        for d in dirs:
            full = os.path.join(cur, d)
            if os.path.islink(full):
                continue
            if is_bulk(d):
                n = b = 0
                for c2, _, n2 in os.walk(full):
                    for fn in n2:
                        try:
                            b += os.lstat(os.path.join(c2, fn)).st_size; n += 1
                        except OSError:
                            pass
                bulk.append((full, n, b))
            else:
                keep.append(d)
        dirs[:] = keep
        for fn in names:
            full = os.path.join(cur, fn)
            if not os.path.islink(full):
                files.append(full)
    return files, bulk


def json_pairs(obj, out):
    """Collect (path-like value or key, sha256) pairs from a parsed JSON manifest."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and SHA_RE.match(v):
                if k == 'sha256':
                    for pk in ('path', 'file', 'name'):
                        if isinstance(obj.get(pk), str):
                            out.append((obj[pk], v))
                elif k.endswith('_sha256'):
                    stem = k[:-len('_sha256')]
                    if isinstance(obj.get(stem), str):
                        out.append((obj[stem], v))
                elif '/' in k or re.search(r'\.[a-z0-9]{1,8}$', k):
                    out.append((k, v))
            json_pairs(v, out)
    elif isinstance(obj, list):
        for v in obj:
            json_pairs(v, out)


def json_strings(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(k); json_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            json_strings(v, out)
    elif isinstance(obj, str):
        out.append(obj)


def string_constants(text):
    """String constants of a Python file without docstrings or comments; None if the file does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant):
                docs.add(id(first.value))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def referrer_class(rel, suffix):
    """How much a reference counts: live code or config, a historic record, or prose."""
    if HISTORIC_RE.search(rel):
        return 'historic'
    if suffix in ('.py', '.sh'):
        return 'code'
    if suffix in ('.json', '.yaml', '.yml', '.toml', '.cfg', '.ini'):
        return 'config'
    return 'doc'


def module_file(name, dirs):
    """Python file of a dotted module name under the search dirs, or None."""
    rel = name.replace('.', '/')
    for d in dirs:
        for cand in (os.path.join(d, rel + '.py'), os.path.join(d, rel, '__init__.py')):
            if os.path.isfile(cand):
                return cand
    return None


def import_reachable(code_root, entries, search_dirs):
    """Static import closure of the deployed entry points inside the code root.
    Follows import statements (at any nesting level), importlib-style string constants and string constants naming a file."""
    dirs = [os.path.normpath(os.path.join(code_root, d)) for d in search_dirs]
    seen, todo = set(), [os.path.join(code_root, e) for e in entries]
    while todo:
        f = todo.pop()
        if f in seen or not os.path.isfile(f):
            continue
        seen.add(f)
        try:
            text = open(f, errors='replace').read(); tree = ast.parse(text)
        except (SyntaxError, ValueError, OSError):
            continue
        local = [os.path.dirname(f)] + dirs
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    up = os.path.dirname(f)
                    for _ in range(node.level - 1):
                        up = os.path.dirname(up)
                    for a in node.names:
                        m = module_file(((node.module or '') + '.' + a.name).strip('.'), [up])
                        todo.append(m) if m else None
                    m = module_file(node.module or '', [up]) if node.module else None
                    todo.append(m) if m else None
                elif node.module:
                    names.append(node.module); names += [node.module + '.' + a.name for a in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
                v = node.value
                if v.endswith('.py'):
                    for d in local:
                        c = os.path.normpath(os.path.join(d, v))
                        if os.path.isfile(c):
                            todo.append(c)
                elif re.fullmatch(r'[A-Za-z_][\w.]*', v) and '.' in v:
                    names.append(v)
        for n in names:
            parts = n.split('.')
            for i in range(1, len(parts) + 1):        # every package __init__ on the way is executed too
                m = module_file('.'.join(parts[:i]), local)
                if m:
                    todo.append(m)
    return seen


def main():
    roots_json, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=False, exist_ok=False)
    cfg = json.loads(roots_json.read_text()); base = cfg['base'].rstrip('/')
    abs_re = re.compile(re.escape(base) + '/' + PATH_TAIL)
    pub = Path(base) / 'runtime/publication'
    known = sorted((p.name for p in pub.iterdir() if p.is_dir()), key=len, reverse=True)
    pkg_re = re.compile(r'''(?:^|[/\s'"])(''' + '|'.join(map(re.escape, known)) + r')(/' + PATH_TAIL + ')?')

    closure, bulk_rows, root_dirs = {}, [], set()
    for group, spec in cfg['groups'].items():
        for rel in spec['roots']:
            root = os.path.join(base, rel); root_dirs.add(root)
            assert os.path.isdir(root), root
            files, bulk = walk_root(root)
            for f in files:
                closure.setdefault(f, set()).add(group)
            bulk_rows += [(group, b[0][len(base) + 1:], b[1], b[2]) for b in bulk]
    roles = {}
    for dep in cfg['dependency_files']:
        full = os.path.join(base, dep['path'])
        assert os.path.exists(full), ('dependency not found', dep['path'])
        items = [full] if os.path.isfile(full) else [os.path.join(c, n) for c, _, ns in os.walk(full) if '__pycache__' not in c for n in ns]
        for f in items:
            closure.setdefault(f, set()).add(dep['group']); roles[f] = dep['role']

    tr = cfg['runtime_trace']; code_root = os.path.join(base, tr['code_root'])
    reachable = import_reachable(code_root, tr['entries'], tr['search_dirs'])
    classes = [(c['class'], re.compile(c['regex']), c['action']) for c in cfg['external_classes']]

    def external_class(rel):
        for name, rx, action in classes:
            if rx.search(rel):
                return name, action
        return 'UNCLASSIFIED', ''

    def unreached(f):
        return f.startswith(code_root + '/') and f.endswith('.py') and f not in reachable

    hashes = {}

    def file_sha(p):
        if p not in hashes:
            try:
                hashes[p] = sha256(p) if os.path.getsize(p) <= HASH_LIMIT else 'over_hash_limit'
            except OSError:
                hashes[p] = 'unreadable'
        return hashes[p]

    # hash the closure first, so that a recorded sha can be located anywhere in it
    by_sha = collections.defaultdict(list)
    for f in closure:
        by_sha[file_sha(f)].append(f)

    covered_dirs = {str(q) for f in closure for q in Path(f).parents}
    ext, sha_rows = {}, []
    for f in sorted(closure):
        p = Path(f); suffix = p.suffix.lower()
        if suffix not in TEXT_EXT or os.path.getsize(f) > SCAN_LIMIT:
            continue
        try:
            text = p.read_text(errors='replace')
        except OSError:
            continue
        rel = f[len(base) + 1:]; cls = 'historic' if unreached(f) else referrer_class(rel, suffix); parsed = None
        if suffix == '.py':
            strings = string_constants(text)
            strings = [text] if strings is None else strings
        elif suffix == '.json':
            try:
                parsed = json.loads(text); strings = []; json_strings(parsed, strings)
            except ValueError:
                strings = [text]
        else:
            strings = [text]
        found = set()
        for st in strings:
            found.update(m.rstrip('.:') for m in abs_re.findall(st))
            for m in pkg_re.finditer(st):
                found.add(str(pub / (m.group(1) + (m.group(2) or ''))).rstrip('/.:'))
        for t in found:
            cut = re.search(r'[*?{$%\[]', t)
            probe = t[:cut.start()].rstrip('/') if cut else t
            if probe in closure or probe in root_dirs or (not cut and probe in covered_dirs):
                continue
            e = ext.setdefault(t, dict(probe=probe, pattern=bool(cut), code=0, config=0, doc=0, historic=0, sample='', live_sample=''))
            e[cls] += 1
            e['sample'] = e['sample'] or rel
            if cls in ('code', 'config'):
                e['live_sample'] = e['live_sample'] or rel
        pairs = []
        if parsed is not None:
            json_pairs(parsed, pairs)
        elif suffix != '.json':
            for line in text.splitlines():
                m = SHA_LINE_RE.match(line.strip())
                if m:
                    pairs.append((m.group(2), m.group(1)))
        for target, recorded in pairs:
            tgt = target[5:] if target.startswith('code:') else target
            cands = [tgt] if tgt.startswith('/') else [str(p.parent / tgt), str(p.parent.parent / tgt), os.path.join(base, 'runtime', tgt), os.path.join(base, tgt)]
            hit = next((c for c in cands if os.path.isfile(c)), None)
            cur = file_sha(hit) if hit else ''
            if cur == recorded:
                status, where = 'match', ''
            elif recorded in by_sha:
                status, where = 'located_elsewhere', by_sha[recorded][0][len(base) + 1:]
            elif hit:
                status, where = ('over_hash_limit', '') if cur == 'over_hash_limit' else ('MISMATCH', '')
            else:
                status, where = ('missing' if tgt.startswith('/') else 'unresolved'), ''
            sha_rows.append((rel, cls, target, recorded, cur, status, where))

    with open(out_dir / 'closure_files.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(['path', 'groups', 'kind', 'target', 'bytes', 'sha256', 'note'])
        totals = collections.Counter(); bytes_by = collections.Counter()
        for f in sorted(closure):
            rel = f[len(base) + 1:]; kind, target, note = classify(rel); size = os.path.getsize(f)
            if unreached(f):
                target, note = 'private_only', 'not reachable from the deployed entry points (static import trace)'
            if f in roles:
                note = roles[f]
            w.writerow([rel, ','.join(sorted(closure[f])), kind, target, size, file_sha(f), note])
            totals[(kind, target)] += 1; bytes_by[(kind, target)] += size
    with open(out_dir / 'bulk_dirs.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n'); w.writerow(['group', 'path', 'files', 'bytes'])
        for r in sorted(bulk_rows, key=lambda x: -x[3]):
            w.writerow(r)
    with open(out_dir / 'external_paths.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(['path', 'class', 'form', 'state', 'bytes', 'sha256', 'code_refs', 'config_refs', 'doc_refs', 'historic_refs', 'sample_referrer'])
        ext_classes = collections.Counter(); unclassified = 0
        for t, e in sorted(ext.items(), key=lambda kv: (-(kv[1]['code'] + kv[1]['config']), kv[0])):
            pr = e['probe']; exists = os.path.exists(pr); isf = os.path.isfile(pr)
            rel = t[len(base) + 1:] if t.startswith(base) else t
            live = e['code'] + e['config']
            name = external_class(rel)[0] if live else 'no_live_reference'
            ext_classes[name] += 1; unclassified += name == 'UNCLASSIFIED'
            w.writerow([rel, name, 'pattern' if e['pattern'] else ('file' if isf else ('dir' if exists else 'path')),
                        'present' if exists else 'missing', os.path.getsize(pr) if isf else '', file_sha(pr) if isf else '',
                        e['code'], e['config'], e['doc'], e['historic'], e['live_sample'] or e['sample']])
    with open(out_dir / 'sha_checks.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(['manifest', 'referrer_class', 'target', 'recorded', 'current', 'status', 'located_at'])
        w.writerows(sha_rows)
    summary = dict(paper_version=cfg['paper_version'], files=len(closure), bytes=sum(bytes_by.values()),
                   by_kind_target={f'{k[0]}/{k[1]}': dict(files=totals[k], bytes=bytes_by[k]) for k in sorted(totals)},
                   bulk_dirs=len(bulk_rows), bulk_bytes=sum(r[3] for r in bulk_rows),
                   sha_checks=dict(collections.Counter(r[5] for r in sha_rows)), external_paths=len(ext), external_classes=dict(ext_classes),
                   unclassified_live_references=unclassified, runtime_reachable_py=len(reachable))
    (out_dir / 'closure_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
