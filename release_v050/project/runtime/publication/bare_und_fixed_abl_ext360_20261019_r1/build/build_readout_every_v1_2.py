"""EVERY read-out v1.2 (2026-10-19): one robustness fix found while testing v1.1, written as NEW files (v1.1 files are kept, superseded):
  replay_abl_v1_2.py       <- replay_abl_v1_1.py: every_pairs() takes only the same-state rows of the episodes listed as validated in the
                              run's newest every_validation record.  An OOM-interrupted run keeps the paired rows of its unfinished
                              episode, which the scheduler re-captures in another run; v1 / v1.1 would then stop on 'duplicate every pair'.
  run_abl_pipeline_v1_2.py <- run_abl_pipeline_v1_1.py: runs replay_abl_v1_2.py, pins it, default tag v1_2_r1 (-> arms/every_v1_2_r1).
  build/build_manifest_readout_every_v1_2.json.
validate_abl_v1_1.py and every_natives_v1_1.py are used unchanged.  Usage: python3 build/build_readout_every_v1_2.py"""
import hashlib
import json
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]
SRCS = {'replay_abl_v1_1.py': '425bd62a2a486bdf', 'run_abl_pipeline_v1_1.py': '8217a660696fe622'}

REPLAY = [
    ('docstring', '"""EXT360 fixed-trajectory understanding ablations - EVERY arm read-out v1.1 (2026-10-19):',
     '"""v1.2 (2026-10-19): = replay_abl_v1_1.py + every_pairs() restricted to the episodes validated in each run\'s newest every_validation\n'
     'record (rows of an OOM-interrupted, re-captured episode are ignored).\n--- v1.1 docstring ---\n'
     'EXT360 fixed-trajectory understanding ablations - EVERY arm read-out v1.1 (2026-10-19):'),
    ('valid_ids', """        for row in A.jsonl(d / 'rollout/paired_evaluation.jsonl'):
            k = (row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))
            assert k not in out, ('duplicate every pair', k)""", """        valid_ids = {i for i, v in ((json.loads(vs[-1].read_text()).get('every') or {}).get('per_episode') or {}).items() if v.get('validated') is True}
        VALIDATORS[str(d)]['validated_identities'] = len(valid_ids)
        for row in A.jsonl(d / 'rollout/paired_evaluation.jsonl'):
            k = (row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))
            if k[0] not in valid_ids:
                continue  # v1.2: unfinished / unvalidated episode of this run (re-captured elsewhere after an OOM)
            assert k not in out, ('duplicate every pair', k)"""),
]
PIPELINE = [
    ('docstring', '"""v1.1 (2026-10-19): = run_abl_pipeline.py (sha 57c7eaa5...) for the EVERY arm only,',
     '"""v1.2 (2026-10-19): = run_abl_pipeline_v1_1.py running replay_abl_v1_2.py (every_pairs restricted to validated episodes), default\n'
     'tag v1_2_r1 (-> arms/every_v1_2_r1).\n--- v1.1 docstring ---\nv1.1 (2026-10-19): = run_abl_pipeline.py (sha 57c7eaa5...) for the EVERY arm only,'),
    ('local', "LOCAL = ('abl_common.py', 'replay_abl_v1_1.py', 'validate_abl_v1_1.py', 'run_abl_pipeline_v1_1.py',",
     "LOCAL = ('abl_common.py', 'replay_abl_v1_2.py', 'validate_abl_v1_1.py', 'run_abl_pipeline_v1_2.py',"),
    ('tag', "    ap.add_argument('--tag', default='v1_1_r1');", "    ap.add_argument('--tag', default='v1_2_r1');"),
    ('replay_script', "            cmd = [sys.executable, '-B', str(H / 'replay_abl_v1_1.py'),", "            cmd = [sys.executable, '-B', str(H / 'replay_abl_v1_2.py'),"),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    man = H / 'build' / 'build_manifest_readout_every_v1_2.json'; assert not man.exists(), 'already built'
    res = dict(built=time.time(), outputs={}, sources={}, patches={})
    for src, patches in (('replay_abl_v1_1.py', REPLAY), ('run_abl_pipeline_v1_1.py', PIPELINE)):
        h = sha(H / src); assert h.startswith(SRCS[src]), ('v1.1 file drifted', src); res['sources'][src] = h
        text = (H / src).read_text(); pl = []
        for name, old, new in patches:
            assert text.count(old) == 1, (src, name, text.count(old))
            text = text.replace(old, new)
            pl.append(dict(name=name, old_sha256=hashlib.sha256(old.encode()).hexdigest(), new_sha256=hashlib.sha256(new.encode()).hexdigest()))
        dst = H / src.replace('_v1_1.py', '_v1_2.py'); assert not dst.exists(), dst
        compile(text, dst.name, 'exec'); dst.write_text(text)
        res['outputs'][dst.name] = sha(dst); res['patches'][src] = pl
    res['builder_sha256'] = sha(__file__)
    man.write_text(json.dumps(res, indent=1)); print(json.dumps(res['outputs'], indent=1))


if __name__ == '__main__':
    main()
