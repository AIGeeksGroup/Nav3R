#!/usr/bin/env python3
"""Build the release file closure for the Nav3R paper (read-only on every input; standard library only).

For every root in closure_roots.json this tool
  1. lists the source files (bulk output trees are only summarised) with size and sha256,
  2. scans the text files for absolute paths and package names, to find dependencies outside the roots,
  3. checks every path/sha256 pair recorded in the frozen manifests against the file as it is today.

Usage:  build_file_closure.py ROOTS_JSON OUT_DIR        (OUT_DIR must not exist)
Outputs in OUT_DIR:
  closure_files.tsv     one row per file in the closure
  bulk_dirs.tsv         output trees that were summarised, not listed
  external_refs.tsv     referenced paths outside the closure, grouped by location
  package_refs.tsv      directories named in the closure text that are not roots
  sha_checks.tsv        recorded sha256 versus current sha256
  closure_summary.json  totals by group, kind and release target
"""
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
}
BULK_DIR_PREFIXES = ('smoke_', 'superseded_', 'scores_', 'replay_', 'semantic_scores')
HASH_LIMIT = 1 << 30          # files above 1 GiB are listed without a hash
SCAN_LIMIT = 4 << 20          # text files above 4 MiB are not scanned
TEXT_EXT = {'.py', '.sh', '.json', '.md', '.txt', '.yaml', '.yml', '.toml', '.cfg', '.ini'}
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
SHA_LINE_RE = re.compile(r'^([0-9a-f]{64})\s+\*?(\S.*)$')
PKG_RE = re.compile(r'\b[A-Za-z0-9_]*20\d{6}[A-Za-z0-9_]*\b')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def classify(rel):
    """(kind, release target, reason) for one file, by name only; the rules are the release policy."""
    p = Path(rel); name = p.name; ext = p.suffix.lower(); low = name.lower()
    if name.startswith(('PREREG', 'ADDENDUM')) or low.startswith(('sha256', 'freeze')) or 'prereg' in low:
        return 'prereg', 'github', 'preregistration record'
    if ext in ('.pt', '.pth', '.ckpt', '.safetensors', '.bin'):
        return 'weights', 'hf_or_private', 'decided per file in the release manifest'
    if name.startswith('lead_') or low.startswith(('ops_log', 'status', 'scheduler_status')) or 'controller_' in low or low.endswith(('.log', '.out', '.lock', '.pid')) \
            or 'events' in low:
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
    return 'data', 'exclude', 'data file; bundled results are built separately'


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


def main():
    roots_json, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=False, exist_ok=False)
    cfg = json.loads(roots_json.read_text()); base = cfg['base'].rstrip('/')
    abs_re = re.compile(re.escape(base) + r'''/[^\s"'`<>|;,)\]}\\]+''')
    pub = Path(base) / 'runtime/publication'
    known_dirs = {p.name for p in pub.iterdir() if p.is_dir()}

    closure, bulk_rows, root_dirs = {}, [], {}
    for group, spec in cfg['groups'].items():
        for rel in spec['roots']:
            root = os.path.join(base, rel); root_dirs[root] = group
            assert os.path.isdir(root), root
            files, bulk = walk_root(root)
            for f in files:
                closure.setdefault(f, set()).add(group)
            bulk_rows += [(group, b[0][len(base) + 1:], b[1], b[2]) for b in bulk]

    hashes = {}

    def file_sha(p):
        if p not in hashes:
            try:
                hashes[p] = sha256(p) if os.path.getsize(p) <= HASH_LIMIT else 'over_hash_limit'
            except OSError:
                hashes[p] = 'unreadable'
        return hashes[p]

    # references and recorded hashes
    ext_refs = collections.defaultdict(lambda: dict(n=0, sample=''))
    pkg_refs = collections.defaultdict(lambda: dict(n=0, sample=''))
    sha_rows = []
    for f in sorted(closure):
        p = Path(f)
        if p.suffix.lower() not in TEXT_EXT or os.path.getsize(f) > SCAN_LIMIT:
            continue
        try:
            text = p.read_text(errors='replace')
        except OSError:
            continue
        rel = f[len(base) + 1:]
        for m in set(abs_re.findall(text)):
            t = m.rstrip('.:')
            cut = re.search(r'[*?{$%\[]', t)
            probe = t[:cut.start()].rstrip('/') if cut else t
            pattern = bool(cut)
            if not pattern and t in closure:
                continue
            if any(probe == r or probe.startswith(r + '/') for r in root_dirs):
                under_root = True
            else:
                under_root = False
            exists = os.path.exists(probe)
            trel = t[len(base) + 1:]
            parts = trel.split('/')
            where = '/'.join(parts[:3]) if parts[0] == 'runtime' else '/'.join(parts[:2])
            key = (where, 'in_root' if under_root else 'outside_roots', 'present' if exists else 'missing', 'pattern' if pattern else 'path')
            ext_refs[key]['n'] += 1
            ext_refs[key]['sample'] = ext_refs[key]['sample'] or f'{trel} <- {rel}'
        for name in set(PKG_RE.findall(text)):
            if name in known_dirs and not any(r.endswith('/' + name) for r in root_dirs):
                pkg_refs[name]['n'] += 1
                pkg_refs[name]['sample'] = pkg_refs[name]['sample'] or rel
        pairs = []
        if p.suffix.lower() == '.json':
            try:
                json_pairs(json.loads(text), pairs)
            except ValueError:
                pass
        else:
            for line in text.splitlines():
                m = SHA_LINE_RE.match(line.strip())
                if m:
                    pairs.append((m.group(2), m.group(1)))
        for target, recorded in pairs:
            cands = [target] if target.startswith('/') else [str(p.parent / target), str(p.parent.parent / target), os.path.join(base, 'runtime', target), os.path.join(base, target)]
            hit = next((c for c in cands if os.path.isfile(c)), None)
            if hit is None:
                status, cur = ('missing' if target.startswith('/') else 'unresolved'), ''
            else:
                cur = file_sha(hit)
                status = 'over_hash_limit' if cur == 'over_hash_limit' else ('match' if cur == recorded else 'MISMATCH')
            sha_rows.append((rel, target, recorded, cur, status))

    # outputs
    with open(out_dir / 'closure_files.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(['path', 'groups', 'kind', 'target', 'bytes', 'sha256', 'note'])
        totals = collections.Counter(); bytes_by = collections.Counter()
        for f in sorted(closure):
            rel = f[len(base) + 1:]; kind, target, note = classify(rel); size = os.path.getsize(f)
            w.writerow([rel, ','.join(sorted(closure[f])), kind, target, size, file_sha(f), note])
            totals[(kind, target)] += 1; bytes_by[(kind, target)] += size
    with open(out_dir / 'bulk_dirs.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n'); w.writerow(['group', 'path', 'files', 'bytes'])
        for r in sorted(bulk_rows, key=lambda x: -x[3]):
            w.writerow(r)
    with open(out_dir / 'external_refs.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n'); w.writerow(['location', 'scope', 'state', 'form', 'references', 'sample'])
        for k, v in sorted(ext_refs.items(), key=lambda kv: (kv[0][1], -kv[1]['n'])):
            w.writerow(list(k) + [v['n'], v['sample']])
    with open(out_dir / 'package_refs.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n'); w.writerow(['directory', 'files_mentioning', 'sample'])
        for k, v in sorted(pkg_refs.items(), key=lambda kv: -kv[1]['n']):
            w.writerow([k, v['n'], v['sample']])
    with open(out_dir / 'sha_checks.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n'); w.writerow(['manifest', 'target', 'recorded', 'current', 'status'])
        w.writerows(sha_rows)
    summary = dict(paper_version=cfg['paper_version'], files=len(closure), bytes=sum(bytes_by.values()),
                   by_kind_target={f'{k[0]}/{k[1]}': dict(files=totals[k], bytes=bytes_by[k]) for k in sorted(totals)},
                   bulk_dirs=len(bulk_rows), bulk_bytes=sum(r[3] for r in bulk_rows),
                   sha_checks=dict(collections.Counter(r[4] for r in sha_rows)),
                   external_locations=len(ext_refs), package_refs=len(pkg_refs))
    (out_dir / 'closure_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
