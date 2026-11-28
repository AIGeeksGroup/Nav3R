"""EXT360 package builder (new file).  Writes only inside this package directory:
  * byte-identical copies (sha256-verified): frozen prereg, active_capture.py, production worker entries (source_refs/),
    and provenance copies of the original package code/protocol files (provenance_original/);
  * patched copies of the original scripts: each patch from ext360_patches.json is a string replacement asserting
    count(old) == 1; source and final sha256 are checked against the locally generated values;
  * build_manifest.json with every sha256.  Never overwrites (exclusive creation)."""
import hashlib, json, shutil, sys, time
from pathlib import Path

H = Path(__file__).resolve().parent; PUB = H.parent
ORIG = PUB / 'bare_active_osg_e1p1_20261011_r1'
NAV = PUB / 'bare_redo_closedloop_e1p1_20261008_r1'
MAIN = PUB / 'bare_redo_closedloop_20261007_r1'
PREREG_SRC = PUB / 'und_ext_prereg_20261011/PREREG_ACTIVE_EXT360_ZH.md'
PREREG_SHA = '4d6f3a688c653caa5a9db11f768e502804a6fb85ff1ad577ee6e806228009abe'
COPIES = {  # destination (relative to H) -> (source, expected sha256 or None = take source)
    'PREREG_ACTIVE_EXT360_ZH.md': (PREREG_SRC, PREREG_SHA),
    'active_capture.py': (ORIG / 'active_capture.py', 'adce4bb99cf65c7c82be5ebb372ad447083e8d48047aca49d5b55f57e1fffaf5'),
    'source_refs/e1p1_worker_entry_v1.py': (NAV / 'e1p1_worker_entry_v1.py', '8ae75269c8815686bc6c555ea1651829ae78211161c0eb2fae13b9b159d32df5'),
    'source_refs/e1_worker_entry_redo_v1.py': (MAIN / 'e1_worker_entry_redo_v1.py', 'a0250ca0c41700a1ca9ef46e673d14b5c83f12f7c1e6a090babd1ca64f627836'),
}
for name in ('setup_and_run.py', 'score_active.py', 'score_controller.py', 'score_identity_r1.py', 'object_choice_review_r2.py', 'test_metric_revision_r2.py',
             'EXPERIMENT_PLAN_ZH.md', 'METRIC_REVISION_R2_PLAN_ZH.md', 'IDENTITY_MATCH_PLAN_R1_ZH.md', 'freeze.json', 'scoring_freeze.json', 'selection36.json'):
    COPIES['provenance_original/' + name] = (ORIG / name, None)
NEW_FILES = ('build_ext360.py', 'ext360_patches.json', 'ext360_common.py', 'validate_orig36.py', 'smoke_pipeline.py')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert H.name == 'bare_active_osg_ext360_20261011_r1' and PUB.name == 'publication'
    assert not (H / 'build_manifest.json').exists() and not (H / 'freeze.json').exists()
    man = dict(schema='nav3r-ext360-build/v1', created=time.time(), copies={}, patched={}, new_files={})
    for dest, (src, want) in COPIES.items():
        d = H / dest; assert not d.exists(), d
        d.parent.mkdir(parents=True, exist_ok=True)
        s = sha(src); assert want is None or s == want, ('unexpected source sha256', str(src), s)
        shutil.copyfile(src, d); assert sha(d) == s, ('copy not byte-identical', dest)
        man['copies'][dest] = dict(source=str(src), sha256=s, byte_identical=True)
    pj = json.loads((H / 'ext360_patches.json').read_text(encoding='utf-8'))
    for name, spec in pj['files'].items():
        src = ORIG / name; raw = src.read_bytes(); assert hashlib.sha256(raw).hexdigest() == spec['source_sha256'], ('original changed', name)
        text = raw.decode('utf-8'); log = []
        for k, p in enumerate(spec['patches']):
            n = text.count(p['old']); assert n == 1, (name, k, p['description'], n)
            text = text.replace(p['old'], p['new'])
            log.append(dict(index=k, description=p['description'], old_sha256=hashlib.sha256(p['old'].encode()).hexdigest(),
                            new_sha256=hashlib.sha256(p['new'].encode()).hexdigest(), count_old=1))
        data = text.encode('utf-8'); assert hashlib.sha256(data).hexdigest() == spec['final_sha256'], ('final sha256 differs from the local build', name)
        compile(text, name, 'exec')
        with open(H / name, 'xb') as f: f.write(data)
        man['patched'][name] = dict(source=str(src), source_sha256=spec['source_sha256'], final_sha256=spec['final_sha256'], patches=log)
    for name in NEW_FILES: man['new_files'][name] = sha(H / name)
    sys.path.insert(0, str(H)); import ext360_common
    man['ext360_common_tests'] = ext360_common.tests()
    with open(H / 'build_manifest.json', 'x') as f: f.write(json.dumps(man, indent=2))
    print(json.dumps(dict(copies=len(man['copies']), patched={k: len(v['patches']) for k, v in man['patched'].items()}, tests=man['ext360_common_tests'])))


if __name__ == '__main__':
    main()
