#!/usr/bin/env python3
"""Tests of recompute_paper_tables.py: a checker is only worth trusting if it fails when something is wrong.

Each case runs the real script as a subprocess.
  baseline          the delivered bundle and paper pass, and two runs give identical numbers
  old_paper         the v049 text, which gave the pair count of one contrast only, must fail on exactly that string
  older_paper       the v048 text, which also had two double-rounded numbers, must fail on those strings and the pair count
  paper_digit       one digit changed in a table must fail
  paper_text        one number changed in running text must fail
  nav_episode       one Nav3R episode flipped to failure must fail, although the manifest is re-signed
  fixed_state       one fixed-trajectory overlap value changed must fail
  active_state      one active-exploration overlap value changed must fail
  manifest          a data file changed without re-signing must be refused

Usage:  test_recompute.py --bundle DIR --tex V050_ROOT.TEX --old-tex V049_ROOT.TEX --older-tex V048_ROOT.TEX --work DIR
"""
import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(bundle, tex, out):
    p = subprocess.run([sys.executable, str(HERE / 'recompute_paper_tables.py'), '--bundle', str(bundle), '--tex', str(tex), '--out', str(out)], capture_output=True, text=True, encoding='utf-8', errors='replace')
    return p.returncode, p.stdout + p.stderr


def rewrite(path, edit):
    rows = [json.loads(line) for line in gzip.open(path, 'rt', encoding='utf-8')]
    edit(rows)
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
        for r in rows:
            gz.write((json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n').encode())


def resign(bundle, rel):
    m = json.loads((bundle / 'MANIFEST.json').read_text())
    m['files'][rel]['sha256'] = hashlib.sha256((bundle / rel).read_bytes()).hexdigest()
    (bundle / 'MANIFEST.json').write_text(json.dumps(m, indent=1))


def main():
    ap = argparse.ArgumentParser()
    for k in ('--bundle', '--tex', '--old-tex', '--older-tex', '--work'):
        ap.add_argument(k, required=True)
    a = ap.parse_args(); work = Path(a.work); work.mkdir(parents=True, exist_ok=False); tex = Path(a.tex).read_text(encoding='utf-8'); res = {}

    def case(name, ok, detail):
        res[name] = dict(passed=bool(ok), detail=detail); print(('PASS ' if ok else 'FAIL ') + name, '::', detail, flush=True)

    rc1, _ = run(a.bundle, a.tex, work / 'base1'); rc2, _ = run(a.bundle, a.tex, work / 'base2')
    same = (work / 'base1/recomputed_numbers.json').read_bytes() == (work / 'base2/recomputed_numbers.json').read_bytes()
    case('baseline', rc1 == 0 and rc2 == 0 and same, f'exit codes {rc1},{rc2}; identical numbers across runs: {same}')

    rc, log = run(a.bundle, a.old_tex, work / 'old')
    hits = [l for l in log.splitlines() if l.startswith('MISSING')]
    case('old_paper', rc != 0 and len(hits) == 1 and '309--315' in hits[0], f'{len(hits)} string flagged, about 309--315: {all("309--315" in l for l in hits)}')

    rc, log = run(a.bundle, a.older_tex, work / 'older')
    hits = [l for l in log.splitlines() if l.startswith('MISSING')]
    known = all(('31.2' in l or '61.1' in l or '309--315' in l) for l in hits)
    case('older_paper', rc != 0 and known and sum('309--315' in l for l in hits) == 1 and len(hits) >= 3, f'{len(hits)} strings flagged, all about 31.2, 61.1 or 309--315: {known}')

    for name, old, new in (('paper_digit', 'Feature shuffle & 64.9 & 17.74', 'Feature shuffle & 64.8 & 17.74'), ('paper_text', r'by 4.63 SR points', r'by 4.64 SR points')):
        assert tex.count(old) >= 1, old
        t = work / (name + '.tex'); t.write_text(tex.replace(old, new), encoding='utf-8')
        rc, log = run(a.bundle, t, work / name)
        case(name, rc != 0 and 'MISSING' in log, f'exit {rc}')

    def tampered(name, rel, edit):
        b = work / ('bundle_' + name); shutil.copytree(a.bundle, b)
        rewrite(b / rel, edit); resign(b, rel)
        rc, log = run(b, a.tex, work / name)
        case(name, rc != 0 and ('MISSING' in log or 'FROZEN' in log), f'exit {rc}; missing {log.count("MISSING")}, frozen {log.count("FROZEN ")}')
        shutil.rmtree(b)

    def flip_nav(rows):
        r = next(x for x in rows if x['arm'] == 'NAV3R' and x['stop'] and x['dtg'] < 0.10)
        r['stop'] = False

    def edit_fixed(rows):
        r = next(x for x in rows if x['panel'] == 'ext360' and x['arm'] == 'published' and x['visible'])
        r['metrics']['0.1']['point']['category']['overlap'] += 0.5

    def edit_active(rows):
        r = next(x for x in rows if x['arm'] == 'e1p1' and x['last'] and x['visible_ref'])
        r['ref']['deployed']['0.1']['category']['overlap'] += 0.5

    tampered('nav_episode', 'nav_episodes.jsonl.gz', flip_nav)
    tampered('fixed_state', 'und_fixed_states.jsonl.gz', edit_fixed)
    tampered('active_state', 'und_active_states.jsonl.gz', edit_active)

    b = work / 'bundle_manifest'; shutil.copytree(a.bundle, b); rewrite(b / 'nav_episodes.jsonl.gz', flip_nav)
    rc, log = run(b, a.tex, work / 'manifest'); shutil.rmtree(b)
    case('manifest', rc != 0 and 'differ from MANIFEST' in log, f'exit {rc}')

    (work / 'test_results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print(sum(v['passed'] for v in res.values()), 'of', len(res), 'cases passed')
    sys.exit(0 if all(v['passed'] for v in res.values()) else 1)


if __name__ == '__main__':
    main()
