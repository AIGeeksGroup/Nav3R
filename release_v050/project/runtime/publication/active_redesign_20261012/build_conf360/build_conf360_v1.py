"""CONF360 package builder (2026-10-12).  Creates bare_active_osg_conf360_20261012_r1 from the EXT360 package code
(read-only): byte copies + asserted single-replacement patches of setup_and_run.py (ranks 11..20, /dev/shm root, protocol
file, overlap check against EXT360).  Never writes outside the new package; verifies the EXT360 package is unchanged."""
import hashlib, json, shutil, sys, time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
SRC = PUB / 'bare_active_osg_ext360_20261011_r1'
H = PUB / 'bare_active_osg_conf360_20261012_r1'
HERE = Path(__file__).resolve().parent
PROTOCOL = 'PROTOCOL_ACTIVE_CONF360_CAPTURE_ZH.md'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(p): return {str(x.relative_to(p)): (x.stat().st_size, x.stat().st_mtime_ns) for x in p.iterdir() if x.is_file()}


def main():
    assert not H.exists()
    before = snap(SRC)
    proto = HERE / PROTOCOL; psha = sha(proto)
    t = (SRC / 'setup_and_run.py').read_text(); src_sha = sha(SRC / 'setup_and_run.py')

    def rep(old, new):
        nonlocal t
        assert t.count(old) == 1, (old[:80], t.count(old)); t = t.replace(old, new)
    rep("# ===================== EXT360 patched copy", "# ===================== CONF360 (2026-10-12): copy of the EXT360 setup_and_run.py with ranks 11..20 (build_conf360_v1.py) =====================\n# ===================== EXT360 patched copy")
    rep("PREREG = H / 'PREREG_ACTIVE_EXT360_ZH.md'", f"PREREG = H / '{PROTOCOL}'")
    rep("PREREG_SHA256 = '4d6f3a688c653caa5a9db11f768e502804a6fb85ff1ad577ee6e806228009abe'", f"PREREG_SHA256 = '{psha}'")
    rep("RANKS = tuple(range(1, 11))", "RANKS = tuple(range(11, 21))")
    rep("SHM_ROOT = '/dev/shm/nav3r_active_osg_ext360_20261011/'", "SHM_ROOT = '/dev/shm/nav3r_active_osg_conf360_20261012/'")
    rep("selection_mode='scene_balanced_identity_hash_ranks_1_to_10_no_outcome'", "selection_mode='scene_balanced_identity_hash_ranks_11_to_20_no_outcome'")
    rep("    assert len(eps) == N_EPISODES and len(set(ids)) == N_EPISODES and not (set(ids) & old), 'no original identity may be re-selected'\n",
        "    assert len(eps) == N_EPISODES and len(set(ids)) == N_EPISODES and not (set(ids) & old), 'no original identity may be re-selected'\n"
        "    ext = {e['identity_sha256'] for e in json.loads((PUB / 'bare_active_osg_ext360_20261011_r1' / 'selection360.json').read_text())['episodes']}\n"
        "    assert len(ext) == 360 and not (set(ids) & ext), 'CONF360: no EXT360 (dev) identity may be re-selected'\n")
    compile(t, 'setup_and_run.py', 'exec')
    H.mkdir()
    copies = {}
    for name in ('active_capture.py', 'ext360_common.py'):
        shutil.copyfile(SRC / name, H / name); assert sha(H / name) == sha(SRC / name); copies[name] = sha(H / name)
    (H / 'source_refs').mkdir()
    for f in (SRC / 'source_refs').iterdir():
        shutil.copyfile(f, H / 'source_refs' / f.name); copies['source_refs/' + f.name] = sha(H / 'source_refs' / f.name)
    (H / 'provenance_ext360').mkdir()
    for name in ('setup_and_run.py', 'freeze.json', 'build_manifest.json', 'selection360.json'):
        shutil.copyfile(SRC / name, H / 'provenance_ext360' / name); copies['provenance_ext360/' + name] = sha(H / 'provenance_ext360' / name)
    shutil.copyfile(proto, H / PROTOCOL); assert sha(H / PROTOCOL) == psha
    (H / 'setup_and_run.py').write_text(t)
    man = dict(schema='nav3r-conf360-build/v1', created=time.time(), builder_sha256=sha(__file__), source_package=str(SRC), copies=copies,
               protocol=dict(file=PROTOCOL, sha256=psha), setup_and_run=dict(source_sha256=src_sha, patched_sha256=sha(H / 'setup_and_run.py')))
    (H / 'build_manifest_conf360.json').write_text(json.dumps(man, indent=1))
    assert snap(SRC) == before, 'EXT360 package changed?!'
    print(json.dumps(man['setup_and_run']), 'built', H.name)


if __name__ == '__main__':
    main()
