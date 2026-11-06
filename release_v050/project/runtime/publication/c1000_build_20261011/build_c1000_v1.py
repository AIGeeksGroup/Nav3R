"""Build the two NEW complete-to-1000 packages (ADDENDUM_C1000_ZH.md).  Reads the old packages only; every patch is an
asserted single replacement; refuses if a target exists; verifies the old packages' files are unchanged afterwards."""
import hashlib, json, os, sys
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
OLD_M = PUB / 'bare_redo_closedloop_20261007_r1'
OLD_E = PUB / 'bare_redo_closedloop_e1p1_20261008_r1'
NEW_M = PUB / 'bare_redo_closedloop_c1000_E1_20261011_r1'
NEW_E = PUB / 'bare_redo_closedloop_c1000_e1p1_20261011_r1'
HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rep(t, old, new):
    assert t.count(old) == 1, ('patch anchor count != 1', old[:120], t.count(old))
    return t.replace(old, new)


def snapshot(pkg):
    return {str(p.relative_to(pkg)): (p.stat().st_size, p.stat().st_mtime_ns) for p in pkg.iterdir() if p.is_file()}


MERGED = '''

def complete_merged():
    """c1000: identities already complete in the OLD package (read-only) count as done, so only missing episodes are queued."""
    out = complete()
    for f in OLD.glob('runs/*_chunk*/rollout/records_*.jsonl'):
        arm = f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for i in _complete_ids(f):
            out[arm].setdefault(i, True)
    return out


def shard('''

M_FILES = ('redo_runner_entry_v1.py', 'e1_worker_entry_redo_v1.py', 'f3_worker_entry_redo_v1.py', 'p1_worker_entry_redo_v1.py', 'f4_head_patch.py',
           'components_v1_1.py', 'f3_head_infer.py', 'p1_proposals.py', 'mh_policy_patch.py', 'writeoff_control.py', 'selection1000.json', 'navfix_expected_fp.json',
           'depthspin_validate_v1.py', 'redo_closedloop_validate_v1_1.py', 'redo_closedloop_compare_v1.py',
           'PREREG_REDO_CLOSEDLOOP_ZH.md', 'PREREG_REDO_CLOSEDLOOP_DRAFT_ZH.md')
E_FILES = ('redo_runner_entry_v1.py', 'e1p1_worker_entry_v1.py', 'components_e1p1_v1.py', 'components_v1_1.py', 'p1_proposals.py', 'mh_policy_patch.py',
           'writeoff_control.py', 'selection1000.json', 'navfix_expected_fp.json',
           'depthspin_validate_v1.py', 'redo_closedloop_validate_e1p1_v1.py', 'redo_closedloop_compare_e1p1_v1.py',
           'PREREG_E1P1_ADDENDUM_ZH.md', 'PREREG_E1P1_ADDENDUM_DRAFT_ZH.md')


def patch_common(t, old_pkg_name, shm_old, shm_new):
    t = rep(t, shm_old, shm_new)
    t = rep(t, "\nSHM = Path(", f"\nOLD = R / 'publication/{old_pkg_name}'   # c1000: OLD package, READ-ONLY (its complete identities are not re-run)\nSHM = Path(")
    t = rep(t, "\n\ndef shard(", MERGED)
    t = rep(t, "eps = episodes(); done = complete(); ix = panel_indices()", "eps = episodes(); done = complete_merged(); ix = panel_indices()")
    t = rep(t, "        done = complete()\n        state['gpu_samples']", "        done = complete_merged()\n        state['gpu_samples']")
    t = rep(t, "    done = complete()\n    state.update(status=", "    done = complete_merged()\n    state.update(status=")
    return t


def main():
    assert not NEW_M.exists() and not NEW_E.exists(), 'target package exists: refusing'
    before = {OLD_M: snapshot(OLD_M), OLD_E: snapshot(OLD_E)}
    assert sha(OLD_M / 'run_redo_closedloop_v1_1.py') == '3f56203e2f91d3f1c81843d8176ac491139d06827991ff6efe5e37651d7eddc3'
    assert sha(OLD_E / 'run_redo_closedloop_e1p1_v1.py') == 'cc0df67b01e3b2fb7d6fc2a22e57d5533b82e27ca42dcf127117fc77b6de35e0'
    tm = (OLD_M / 'run_redo_closedloop_v1_1.py').read_text()
    tm = patch_common(tm, OLD_M.name, "Path('/dev/shm/nav3r_redo_closedloop_20261007')", "Path('/dev/shm/nav3r_redo_c1000_E1_20261011')")
    te = (OLD_E / 'run_redo_closedloop_e1p1_v1.py').read_text()
    te = patch_common(te, OLD_E.name, "Path('/dev/shm/nav3r_redo_closedloop_e1p1_20261008')", "Path('/dev/shm/nav3r_redo_c1000_e1p1_20261011')")
    te = rep(te, "\nOLD = R / ", f"\nNEWM = R / 'publication/{NEW_M.name}'   # c1000: the new E1 package (shared GPU accounting, read-only)\nOLD = R / ")
    te = rep(te, "if u == me and (str(P) in args_ or str(MAIN) in args_):", "if u == me and (str(P) in args_ or str(MAIN) in args_ or str(NEWM) in args_):")
    te = rep(te, "    for d in MAIN.glob('runs/*_chunk*'):\n        if d.is_dir() and not (d / 'completion.json').exists():\n            try:\n                lj = json.loads((d / 'launch.json').read_text())\n                if _alive(lj.get('pid')):",
             "    for d in list(MAIN.glob('runs/*_chunk*')) + list(NEWM.glob('runs/*_chunk*')):\n        if d.is_dir() and not (d / 'completion.json').exists():\n            try:\n                lj = json.loads((d / 'launch.json').read_text())\n                if _alive(lj.get('pid')):")
    for t in (tm, te):
        compile(t, 'runner', 'exec')
        assert 'complete_merged()' in t and t.count('done = complete()') == 0
    add = (HERE / 'ADDENDUM_C1000_ZH.md').read_bytes()
    for new, old, files, runner, text in ((NEW_M, OLD_M, M_FILES, 'run_redo_closedloop_v1_1.py', tm), (NEW_E, OLD_E, E_FILES, 'run_redo_closedloop_e1p1_v1.py', te)):
        new.mkdir()
        for f in files:
            b = (old / f).read_bytes(); (new / f).write_bytes(b); assert sha(new / f) == sha(old / f), f
        (new / runner).write_text(text)
        (new / 'ADDENDUM_C1000_ZH.md').write_bytes(add)
        prov = dict(built_by=str(Path(__file__).resolve()), builder_sha256=sha(Path(__file__)), source_package=str(old),
                    copied={f: sha(new / f) for f in files}, runner=dict(source_sha256=sha(old / runner), patched_sha256=sha(new / runner)),
                    addendum_sha256=sha(new / 'ADDENDUM_C1000_ZH.md'))
        (new / 'C1000_PROVENANCE.json').write_text(json.dumps(prov, indent=1))
        print(new.name, 'runner', prov['runner'])
    after = {OLD_M: snapshot(OLD_M), OLD_E: snapshot(OLD_E)}
    assert before == after, 'old package changed?!'
    print('old packages unchanged; built', NEW_M.name, NEW_E.name)


if __name__ == '__main__':
    main()
