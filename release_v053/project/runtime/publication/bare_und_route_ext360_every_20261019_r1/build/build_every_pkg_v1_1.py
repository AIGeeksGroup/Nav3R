"""Builds run_every_capture_v1_1.py (2026-10-19, lead decision after und_every_chunk0004_g7) from the FROZEN run_every_capture_v1.py
(sha e94e06e5...) + the string patches in PATCHES (each anchor asserted unique).  Writes only NEW files:
  run_every_capture_v1_1.py, build/build_manifest_every_v1_1.json.  Refuses to overwrite.  Usage: python3 build/build_every_pkg_v1_1.py
Changes vs v1 (nothing else):
  * post validation = validate_every_v1_1 (natives / candidate sets / baseline answer are diagnostics, never gates); its record is
    every_validation_v1_1_<ts>.json (the read-out takes the newest every_validation_*.json of a run by its trailing timestamp);
  * own config package_config_every_v1_1.json (setup), own scheduler status scheduler_status_v1_1.json and lock scheduler_v1_1.lock
    (the frozen v1 status / lock files are only READ: history + retries are taken from scheduler_status.json if no v1.1 status
    exists; schedule refuses to start while the v1 scheduler.lock exists);
  * post_run writes completion_post_every_v1_1_<ts>.json; runs_needing_post accepts a validated post of either version;
    repair no longer waits for free GPU memory (the EVERY post is CPU only);
  * cleanup writes semantic_support_deleted_v1_1_<ts>.json (never overwrites a v1 deletion manifest).
Scheduling, OOM re-queue, per-launch >= 14 GiB check, chunking, entries and post order (validation -> RAW-frame extraction -> frame /
support deletion) are unchanged; episodes with a complete record in any runs/*_chunk* dir are never re-navigated (v1 rule)."""
import hashlib
import json
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]
SRC = ('run_every_capture_v1.py', 'e94e06e5260207a15181f816831c25fc8bb373ba3096ccdee85ee2943c491c38')
DST = 'run_every_capture_v1_1.py'

HEADER = '''"""EVERY re-capture scheduler v1.1 (2026-10-19): = run_every_capture_v1.py (sha e94e06e5...) + the patches of
build/build_every_pkg_v1_1.py (validate_every_v1_1: MTU3D natives are diagnostics; own config / status / lock / post-record names;
CPU-only repair).  Everything else unchanged.
--- v1 docstring ---
'''

PATCHES = [
    ('docstring', '"""EVERY re-capture scheduler (2026-10-19, bare_und_route_ext360_every_20261019_r1;', HEADER + 'EVERY re-capture scheduler (2026-10-19, bare_und_route_ext360_every_20261019_r1;'),
    ('pkg_files', "PKG_FILES = ('und_runner_entry_v1.py', 'und_capture_worker_entry_v1.py', 'und_support.py', 'writeoff_control.py', 'validate_every_v1.py',\n",
     "PKG_FILES = ('und_runner_entry_v1.py', 'und_capture_worker_entry_v1.py', 'und_support.py', 'writeoff_control.py', 'validate_every_v1.py', 'validate_every_v1_1.py',\n"),
    ('config_name', "CONFIG_NAME = 'package_config_every_v1.json'", "CONFIG_NAME = 'package_config_every_v1_1.json'"),
    ('post_import', "        sys.path.insert(0, str(P)); import validate_every_v1 as VE", "        sys.path.insert(0, str(P)); import validate_every_v1_1 as VE  # v1.1: natives are diagnostics"),
    ('post_record', "    vp = out / f'every_validation_{int(time.time())}.json'; assert not vp.exists()",
     "    vp = out / f'every_validation_v1_1_{int(time.time())}.json'; assert not vp.exists()"),
    ('cleanup_manifest', "    (out / 'semantic_support_deleted.json').write_text(",
     "    (out / f'semantic_support_deleted_v1_1_{int(time.time())}.json').write_text("),
    ('lock', "    with (P / 'scheduler.lock').open('x') as f:\n",
     "    assert not (P / 'scheduler.lock').exists(), 'the v1 scheduler is still running (scheduler.lock): wait until it has exited'\n    with (P / 'scheduler_v1_1.lock').open('x') as f:\n"),
    ('status_read', "    old = P / 'scheduler_status.json'\n",
     "    old = P / 'scheduler_status_v1_1.json' if (P / 'scheduler_status_v1_1.json').exists() else P / 'scheduler_status.json'  # v1 file read only\n"),
    ('status_save_loop', "        save(P / 'scheduler_status.json', state)\n", "        save(P / 'scheduler_status_v1_1.json', state)\n"),
    ('status_save_end', "    save(P / 'scheduler_status.json', state); (P / 'scheduler.lock').unlink(missing_ok=True)",
     "    save(P / 'scheduler_status_v1_1.json', state); (P / 'scheduler_v1_1.lock').unlink(missing_ok=True)"),
    ('needing_post', "        if any(json.loads(f.read_text()).get('validated') for f in d.glob('completion_post_v1_2_*.json')):",
     "        if any(json.loads(f.read_text()).get('validated') for pat in ('completion_post_v1_2_*.json', 'completion_post_every_v1_1_*.json') for f in d.glob(pat)):"),
    ('post_run_name', "    save(rd / f'completion_post_v1_2_{int(t0)}.json', j)", "    save(rd / f'completion_post_every_v1_1_{int(t0)}.json', j)"),
    ('repair_wait', "            while gpu_free_mib(a.gpu) < POST_MIN_FREE_MIB:\n                time.sleep(60)\n", "            pass  # v1.1: the EVERY post is CPU only (no GPU memory wait)\n"),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    man = H / 'build' / 'build_manifest_every_v1_1.json'; dst = H / DST
    assert not man.exists() and not dst.exists(), 'already built'
    assert sha(H / SRC[0]) == SRC[1], 'frozen v1 scheduler drifted'
    text = (H / SRC[0]).read_text(); pl = []
    for name, old, new in PATCHES:
        assert text.count(old) == 1, (name, text.count(old))
        text = text.replace(old, new)
        pl.append(dict(name=name, old_sha256=hashlib.sha256(old.encode()).hexdigest(), new_sha256=hashlib.sha256(new.encode()).hexdigest(), old_head=old[:90], new_head=new[:90]))
    compile(text, DST, 'exec')
    dst.write_text(text)
    man.write_text(json.dumps(dict(built=time.time(), source=dict(path=str(H / SRC[0]), sha256=SRC[1]), output=dict(path=str(dst), sha256=sha(dst)), patches=pl,
                                   builder_sha256=sha(__file__)), indent=1))
    print(sha(dst))


if __name__ == '__main__':
    main()
