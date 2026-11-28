"""EXT360 build fix 1 (2026-10-11): audit_and_render.py patch used the name `a` for the argparse namespace, but the original
main() reuses `a` as a loop variable ('for a in [...]'), so `a.expect_scenes` failed after the loop (validation run on the
original scores, validation_orig180/audit_render.log).  This script re-creates audit_and_render.py from the original
(sha256 verified) with the SAME patch list except that the namespace is called `cli` (each patch asserted to match exactly
once), after checking that the current file is the one recorded in build_manifest_clusters.json.  Record:
build/build_manifest_clusters_fix1.json.  Nothing else is changed."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
SRC = PUB / 'bare_understanding_actual_clusters_20261011_r1/audit_and_render.py'
DST = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1/audit_and_render.py'
SRC_SHA = 'c691e2fb98245e1d0da5740e38a4ece222d079157caae64721eb3b03b7b2b865'
NOTE = 'EXT360 copy (2026-10-11) of the original 2026-10-11 actual-clusters package file audit_and_render.py; string patches listed in build/build_manifest_clusters.json (+ build_manifest_clusters_fix1.json).\n'
PATCHES = [
    ('docstring', '"""Read-only independent score audit and deterministic actual-point figures."""',
     '"""' + NOTE + 'Paths via --scores/--replay/--out, counts from the data.  Read-only independent score audit and deterministic actual-point figures."""'),
    ('args / paths (namespace `cli`)', "def main():\n    assert not O.exists();O.mkdir();(O/'figures').mkdir()",
     "def main():\n    global S,O\n"
     "    import argparse;ap=argparse.ArgumentParser();ap.add_argument('--scores',default=str(S));ap.add_argument('--replay',required=True);ap.add_argument('--out',default=str(O));ap.add_argument('--expect-scenes',type=int,default=36);cli=ap.parse_args()\n"
     "    S=Path(cli.scores);O=Path(cli.out).resolve();assert H in O.parents,'outputs only inside this package'\n"
     "    assert not O.exists();O.mkdir();(O/'figures').mkdir()"),
    ('state count', "read_text());assert len(rows)==1010", "read_text());assert len(rows)==summary['states']"),
    ('replay path', "(H/'replay_full_r1/deployment.jsonl')", "(Path(cli.replay)/'deployment.jsonl')"),
    ('scene count', "assert len(scenes)==36", "assert len(scenes)==cli.expect_scenes"),
    ('bootstrap size from data', "w=rng.multinomial(36,np.ones(36)/36,size=10000)", "w=rng.multinomial(len(scenes),np.ones(len(scenes))/len(scenes),size=10000)"),
    ('audit state count', "audit={'states':1010,", "audit={'states':len(rows),"),
    ('no old map sha', "'map_sha_different':sum(not r['old_map_equal'] for r in rows),'map_sha_different_and_point_selected':sum(not r['old_map_equal'] and r['point_selected'] for r in rows),",
     "'native_from_head_cache':sum(r.get('native_source','deployment_replay')!='deployment_replay' for r in rows),"),
    ('contact sheets', "    for k in range(6):", "    for k in range((len(index)+5)//6):"),
]
FORBIDDEN = ['1010', 'old_map_equal', 'multinomial(36', 'range(6)', "H/'replay_full_r1", 'bare_understanding_actual_clusters_20261011_r1', 'a.expect_scenes', 'a.replay', 'a.scores']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    man0 = json.loads((here / 'build_manifest_clusters.json').read_text())
    before = sha(DST)
    assert before == man0['patches']['audit_and_render.py']['patched_sha256'], 'current file is not the recorded build output'
    assert sha(SRC) == SRC_SHA
    tmp = DST.with_suffix('.py.fix1tmp'); assert not tmp.exists()
    shutil.copyfile(SRC, tmp); assert sha(tmp) == SRC_SHA, 'copy not byte-identical'
    text = tmp.read_text(); rec = []
    for label, old, new in PATCHES:
        n = text.count(old); assert n == 1, (label, n)
        text = text.replace(old, new); rec.append(dict(label=label, old=old, new=new, count_before=1))
    compile(text, 'audit_and_render.py', 'exec')
    bad = [x for x in FORBIDDEN if x in text]; assert not bad, bad
    tmp.write_text(text); tmp.replace(DST)
    out = here / 'build_manifest_clusters_fix1.json'; assert not out.exists()
    out.write_text(json.dumps(dict(schema='nav3r-und-actual-clusters-ext360-build-fix/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), file='audit_and_render.py',
                                   reason='argparse namespace `a` shadowed by the original loop variable `a`; renamed to `cli`', replaced_sha256=before,
                                   source_sha256=SRC_SHA, patched_sha256=sha(DST), patches=rec, forbidden_absent=FORBIDDEN, fixer_sha256=sha(__file__)), indent=1))
    print(json.dumps(dict(replaced=before[:12], patched=sha(DST)[:12], patches=len(rec))))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
