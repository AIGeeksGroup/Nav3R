"""EXT360 route package builder (2026-10-11; prereg und_ext_prereg_20261011/PREREG_UND_FIXEDSTATE_EXT360_ZH.md s.4).

Run ONCE from bare_und_route_ext360_20261011_r1/build/ (refuses if any target file exists):
  1. byte copies of the route code of bare_redo_und_route_20261007_r1 (sha256 of source == sha256 of copy, verified);
  2. byte copy of the frozen prereg (sha256 9e30fa8a... verified);
  3. string patches - each asserted to match EXACTLY once - applied to the three scheduler copies only
     (run_und_capture_v1.py / _v1_1.py / _v1_2.py):
       * SHM root '/dev/shm/nav3r_und_route_20261007' -> '/dev/shm/nav3r_und_route_ext360_20261011' (assignment line);
       * selection file literal 'selection180.json' -> SEL_NAME, defined next to SHM:
         'selection360.json', or 'selection_smoke_old.json' only when NAV3R_EXT360_SMOKE_SELECTION=1 is set while
         running `setup` (engineering smoke on 4 ORIGINAL identities; production configs are re-generated without it);
       * v1_2 only: other_window_s 7200 -> 1800 (other-user peak window of the GPU budget);
       * docstring header naming the copy.
     All other files (runner / worker entries, und_support, writeoff_control, labelers, GT exporters, arm spec,
     navmesh fingerprints) stay byte-identical.  label_v3.py / gt_cloud_v2.py are copied only because the unchanged v1
     setup pins them (never executed here).
  4. checks: every patched file compiles; no operative old-package literal remains in any file of the package
     ('selection180.json' as a quoted literal, the old SHM root, 'bare_redo_und_route').
Writes build/build_manifest_route.json.  Writes nothing outside this package; reads the source package only."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
SRC = PUB / 'bare_redo_und_route_20261007_r1'
DST = PUB / 'bare_und_route_ext360_20261011_r1'
PREREG = PUB / 'und_ext_prereg_20261011/PREREG_UND_FIXEDSTATE_EXT360_ZH.md'
PREREG_SHA = '9e30fa8a084b17e86a3862542b529664043a1b6c9c4c40543cfd69eaa7258689'
COPY = ['und_runner_entry_v1.py', 'und_capture_worker_entry_v1.py', 'und_support.py', 'writeoff_control.py',
        'label_v3.py', 'label_v3_1.py', 'label_v3_2.py', 'gt_cloud_v2.py', 'gt_cloud_v2_1.py',
        'run_und_capture_v1.py', 'run_und_capture_v1_1.py', 'run_und_capture_v1_2.py',
        'arms_und_route.json', 'expected_fp_val36.json']

OLD_SHM = "SHM = Path('/dev/shm/nav3r_und_route_20261007')\n"
NEW_SHM = ("SHM = Path('/dev/shm/nav3r_und_route_ext360_20261011')\n"
           "SEL_NAME = 'selection_smoke_old.json' if os.environ.get('NAV3R_EXT360_SMOKE_SELECTION') == '1' else 'selection360.json'"
           "  # EXT360: selection file of this package (smoke name only for the old-identity engineering smoke setup)\n")
HDR = ("EXT360 COPY (2026-10-11, bare_und_route_ext360_20261011_r1): byte copy of the 2026-10-07 UND route package's {name} with the\n"
       "string patches listed in build/build_manifest_route.json (selection file SEL_NAME instead of selection180.json, SHM root{extra}).\n"
       "--- original docstring ---\n")
SEL_LOAD = ("sel = json.loads((P / 'selection180.json').read_text())", "sel = json.loads((P / SEL_NAME).read_text())")
SEL_FILE = ("selection_file=str(P / 'selection180.json')", "selection_file=str(P / SEL_NAME)")
ORDER = ("order='manifest (val-36 then E7X-144), no shuffle')", "order='manifest (' + SEL_NAME + ' order), no shuffle')")
IMPORT_OS = 'import argparse, collections, hashlib, json, os, re, shutil, subprocess, sys, time\n'

PATCHES = {
    'run_und_capture_v1.py': [
        ('docstring header', '"""UND route scheduler (2026-10-07, build-und;',
         '"""' + HDR.format(name='run_und_capture_v1.py', extra='') + 'UND route scheduler (2026-10-07, build-und;'),
        ('SHM root + SEL_NAME', OLD_SHM, NEW_SHM),
        ('PKG_FILES selection', "'gt_cloud_v2.py', 'selection180.json', 'expected_fp_val36.json')",
         "'gt_cloud_v2.py', SEL_NAME, 'expected_fp_val36.json')"),
        ('setup selection load',) + SEL_LOAD,
        ('setup selection_file',) + SEL_FILE,
        ('setup und.order',) + ORDER,
    ],
    'run_und_capture_v1_1.py': [
        ('docstring header', '"""UND route scheduler v1.1 (2026-10-07, build-und)',
         '"""' + HDR.format(name='run_und_capture_v1_1.py', extra='') + 'UND route scheduler v1.1 (2026-10-07, build-und)'),
        ('SHM root + SEL_NAME', OLD_SHM, NEW_SHM),
        ('PKG_FILES selection', "'gt_cloud_v2_1.py', 'selection180.json', 'expected_fp_val36.json', 'package_config.json')",
         "'gt_cloud_v2_1.py', SEL_NAME, 'expected_fp_val36.json', 'package_config.json')"),
        ('setup selection load',) + SEL_LOAD,
        ('setup selection_file',) + SEL_FILE,
        ('setup und.order',) + ORDER,
    ],
    'run_und_capture_v1_2.py': [
        ('docstring header', '"""UND route scheduler v1.2 (2026-10-07, build-und)',
         '"""' + HDR.format(name='run_und_capture_v1_2.py', extra=', other_window_s 1800') + 'UND route scheduler v1.2 (2026-10-07, build-und)'),
        ('SHM root + SEL_NAME', OLD_SHM, NEW_SHM),
        ('PKG_FILES selection', "'selection180.json', 'expected_fp_val36.json', 'package_config.json', 'package_config_v1_1.json')",
         "SEL_NAME, 'expected_fp_val36.json', 'package_config.json', 'package_config_v1_1.json')"),
        ('setup selection load',) + SEL_LOAD,
        ('setup selection_file',) + SEL_FILE,
        ('setup und.order',) + ORDER,
        ('other-user window 7200 -> 1800 s', 'margin_mib=2560, other_window_s=7200,', 'margin_mib=2560, other_window_s=1800,'),
    ],
}
FORBIDDEN_IN_PKG = ("'selection180.json'", '/dev/shm/nav3r_und_route_20261007', 'bare_redo_und_route')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.time()
    here = Path(__file__).resolve().parent
    assert here == DST / 'build', here
    assert sorted(p.name for p in DST.iterdir()) == ['build'], 'package must be empty except build/'
    man = dict(schema='nav3r-und-route-ext360-build/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), source_package=str(SRC),
               package=str(DST), builder=str(Path(__file__).resolve()), builder_sha256=sha(__file__), copies={}, patches={}, prereg={})
    for name in COPY:
        s, d = SRC / name, DST / name
        assert s.is_file() and not d.exists(), name
        shutil.copyfile(s, d)
        hs, hd = sha(s), sha(d)
        assert hs == hd, ('copy not byte-identical', name)
        man['copies'][name] = dict(source_sha256=hs, copy_sha256=hd, byte_identical=True)
    pdir = DST / 'prereg'; pdir.mkdir()
    shutil.copyfile(PREREG, pdir / PREREG.name)
    assert sha(PREREG) == PREREG_SHA and sha(pdir / PREREG.name) == PREREG_SHA, 'prereg sha mismatch'
    man['prereg'] = dict(source=str(PREREG), copy=str(pdir / PREREG.name), sha256=PREREG_SHA, verified=True)
    for name, plist in PATCHES.items():
        p = DST / name; text = p.read_text()
        assert IMPORT_OS in text, (name, 'os import anchor')
        rec = []
        for label, old, new in plist:
            n = text.count(old)
            assert n == 1, (name, label, 'anchor count', n)
            text = text.replace(old, new)
            rec.append(dict(label=label, old=old, new=new, count_before=1))
        compile(text, name, 'exec')
        p.write_text(text)
        man['patches'][name] = dict(source_sha256=man['copies'][name]['source_sha256'], patched_sha256=sha(p), patches=rec)
        man['copies'][name]['byte_identical'] = False
        man['copies'][name]['copy_sha256_after_patch'] = sha(p)
    t = (DST / 'run_und_capture_v1_2.py').read_text()
    assert 'other_window_s=1800' in t and 'other_window_s=7200' not in t
    # no operative old-package literal anywhere in the package code / json
    hits = {}
    for f in sorted(DST.glob('*.py')) + sorted(DST.glob('*.json')):
        txt = f.read_text()
        bad = [x for x in FORBIDDEN_IN_PKG if x in txt]
        if bad:
            hits[f.name] = bad
    assert not hits, ('old-package literal left', hits)
    man['forbidden_literal_check'] = dict(patterns=list(FORBIDDEN_IN_PKG), files_checked=len(list(DST.glob('*.py'))) + len(list(DST.glob('*.json'))), hits={})
    for name in COPY:
        if name not in PATCHES:
            assert sha(DST / name) == sha(SRC / name), ('unpatched copy drifted', name)
    man['seconds'] = round(time.time() - t0, 2)
    out = here / 'build_manifest_route.json'
    assert not out.exists()
    out.write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(copied=len(COPY), patched=sorted(PATCHES), prereg_verified=True, manifest=str(out)), indent=1))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
