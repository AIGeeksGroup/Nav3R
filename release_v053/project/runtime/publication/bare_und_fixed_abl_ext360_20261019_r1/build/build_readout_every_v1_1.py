"""Builds the EVERY-only read-out v1.1 (2026-10-19, lead decision after und_every_chunk0004_g7) from the FROZEN v1 read-out files of
bare_und_fixed_abl_ext360_20261019_r1 by string patches (each anchor asserted unique).  Writes only NEW files:
  replay_abl_v1_1.py   <- replay_abl.py (b45702e3...):   arm restricted to 'every'; every-branch native checks become the recorded
                          diagnostic every_natives_v1_1.diagnose (never an error); rows carry every_native_diag; the original natives
                          are still the ones fed to P1 and written to the rows (unchanged);
  validate_abl_v1_1.py <- validate_abl.py (e358693e...): every branch aggregates the diagnostics (counts) instead of max diffs;
  run_abl_pipeline_v1_1.py <- run_abl_pipeline.py (57c7eaa5...): --arm every only, replay_abl_v1_1 / validate_abl_v1_1, default tag
                          v1_1_r1 (-> arms/every_v1_1_r1), pins the v1.1 files;
  build/build_manifest_readout_every_v1_1.json.
every_natives_v1_1.py is a new hand-written module (copied in beforehand).  The frozen v1 files are read only; the offline / RAW arms
keep using them.  Usage: python3 build/build_readout_every_v1_1.py"""
import hashlib
import json
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]
SRCS = {'replay_abl.py': 'b45702e317b6bd56', 'validate_abl.py': 'e358693e8bff86ab', 'run_abl_pipeline.py': '57c7eaa538341941'}

REPLAY = [
    ('docstring', '"""EXT360 fixed-trajectory understanding ablations (2026-10-19): per-arm deployment replay.\n',
     '"""EXT360 fixed-trajectory understanding ablations - EVERY arm read-out v1.1 (2026-10-19): = replay_abl.py (sha b45702e3...) with the\n'
     'patches of build/build_readout_every_v1_1.py: only --arm every; the every-branch comparison of the re-capture natives with the\n'
     'original head cache is a recorded diagnostic (every_natives_v1_1.diagnose, row field every_native_diag), never an error (lead\n'
     'decision after und_every_chunk0004_g7: the read-out feeds the ORIGINAL natives to P1 and the rows, so native agreement is diagnostic\n'
     'only for EVERY).  Gating of the re-capture itself is validate_every_v1_1 (newest every_validation_*.json of each run).\n'
     '--- v1 docstring ---\n'
     'EXT360 fixed-trajectory understanding ablations (2026-10-19): per-arm deployment replay.\n'),
    ('import', "import abl_common as A  # noqa: E402\n", "import abl_common as A  # noqa: E402\nimport every_natives_v1_1 as EN  # noqa: E402  (v1.1)\n"),
    ('validators', """    out = {}; runs = {}
    for d in sorted(Path(x) for x in glob.glob(pattern)):
        vs = sorted(d.glob('every_validation_*.json'), key=lambda q: int(q.stem.split('_')[-1]))
        if not vs or json.loads(vs[-1].read_text()).get('validated') is not True:  # newest validation of the run decides
            continue""", """    out = {}; runs = {}; VALIDATORS.clear()
    for d in sorted(Path(x) for x in glob.glob(pattern)):
        vs = sorted(d.glob('every_validation_*.json'), key=lambda q: int(q.stem.split('_')[-1]))
        if not vs or json.loads(vs[-1].read_text()).get('validated') is not True:  # newest validation of the run decides
            continue
        VALIDATORS[str(d)] = dict(file=vs[-1].name, validator=(json.loads(vs[-1].read_text()).get('every') or {}).get('validator', 'every_v1'), sha256=A.sha(vs[-1]))"""),
    ('validators_global', "def every_pairs(pattern):\n", "VALIDATORS = {}  # v1.1: run dir -> validation record used\n\n\ndef every_pairs(pattern):\n"),
    ('arm_only_every', "    arm = args.arm; spec = A.ARMS[arm]; kind = spec['kind']\n",
     "    arm = args.arm; spec = A.ARMS[arm]; kind = spec['kind']\n    assert arm == 'every', 'replay_abl_v1_1 is the EVERY-arm read-out only (other arms: frozen replay_abl.py)'\n"),
    ('meta_validators', "        every, every_runs = every_pairs(args.every_runs); meta['every_pairs'] = len(every); meta['every_episodes'] = len(every_runs)\n",
     "        every, every_runs = every_pairs(args.every_runs); meta['every_pairs'] = len(every); meta['every_episodes'] = len(every_runs)\n"
     "        meta['every_validations'] = dict(VALIDATORS); meta['every_native_role'] = 'diagnostic (v1.1)'\n"),
    ('natives_diag', """        diff = {}
        for k in ('query_locs_mtu3d', 'real_obj_mask', 'baseline_ground_logits', 'baseline_decision_logits'):
            a_, b_ = np.asarray(z[k]), np.asarray(hc[k])
            if a_.shape != b_.shape or (k == 'real_obj_mask' and not np.array_equal(a_, b_)):
                raise mod.U.ReplayError(f'every re-capture candidate set differs at decision {dec} ({k})')
            if k != 'real_obj_mask':
                diff[k] = float(np.max(np.abs(a_.astype(np.float64) - b_.astype(np.float64)))) if a_.size else 0.0
                if diff[k] > EVERY_TOL[k]:
                    raise mod.U.ReplayError(f'every re-capture {k} differs by {diff[k]} > {EVERY_TOL[k]} at decision {dec}')
""", """        diff = EN.diagnose(z, hc)  # v1.1: recorded diagnostic, never an error
"""),
    ('row_field', "            rec['every_native_max_abs_diff'] = ndiff\n", "            rec['every_native_diag'] = ndiff\n"),
]

VALIDATE = [
    ('docstring', '"""Validation of one merged arm replay (2026-10-19) =', '"""v1.1 (2026-10-19, EVERY arm only): = validate_abl.py (sha e358693e...) with the every-branch native check replaced by\n'
     'aggregated diagnostics (row field every_native_diag from every_natives_v1_1).\n--- v1 docstring ---\nValidation of one merged arm replay (2026-10-19) ='),
    ('relax', """              'MTU3D natives of the re-capture are checked against the original head cache with tolerance EVERY_TOL per array (query locs '
              '1e-4 m, logits 1e-3; candidate set exact); the natives written to the rows (and fed to P1) are the original head cache, so '
              'the exact natives check holds'],""", """              'v1.1: MTU3D natives of the re-capture vs the original head cache are a recorded diagnostic (counts / max diffs), never an '
              'error; the natives written to the rows (and fed to P1) are the original head cache, so the exact natives check holds'],"""),
    ('every_branch', """        if kind == 'every':
            d = r.get('every_native_max_abs_diff'); assert isinstance(d, dict) and d
            every_diff = {kk: max(every_diff.get(kk, 0.0), float(v)) for kk, v in d.items()}""", """        if kind == 'every':
            d = r.get('every_native_diag'); assert isinstance(d, dict) and 'within_v1_tolerance' in d, k
            every_diff['decisions'] = every_diff.get('decisions', 0) + 1
            for flag in ('candidate_set_identical', 'within_v1_tolerance'):
                every_diff[f'decisions_not_{flag}'] = every_diff.get(f'decisions_not_{flag}', 0) + int(not d[flag])
            every_diff['decisions_baseline_answer_differs'] = every_diff.get('decisions_baseline_answer_differs', 0) + int(d['baseline_answer_identical'] is False)
            for kk, v in d['max_abs_diff'].items():
                if v is not None:
                    every_diff[f'max_abs_diff:{kk}'] = max(every_diff.get(f'max_abs_diff:{kk}', 0.0), float(v))"""),
]

PIPELINE = [
    ('docstring', '"""EXT360 fixed-trajectory understanding ablations (2026-10-19): one arm end to end, in a FRESH output directory per arm.\n',
     '"""v1.1 (2026-10-19): = run_abl_pipeline.py (sha 57c7eaa5...) for the EVERY arm only, with replay_abl_v1_1.py / validate_abl_v1_1.py\n'
     '(re-capture natives are a diagnostic), default tag v1_1_r1 (-> arms/every_v1_1_r1).  Other arms: frozen run_abl_pipeline.py.\n'
     '--- v1 docstring ---\n'
     'EXT360 fixed-trajectory understanding ablations (2026-10-19): one arm end to end, in a FRESH output directory per arm.\n'),
    ('validate_import', "import validate_abl as V  # noqa: E402\n", "import validate_abl_v1_1 as V  # noqa: E402  (v1.1)\n"),
    ('local', "LOCAL = ('abl_common.py', 'replay_abl.py', 'validate_abl.py', 'run_abl_pipeline.py', 'ext_common.py', 'score_actual.py')",
     "LOCAL = ('abl_common.py', 'replay_abl_v1_1.py', 'validate_abl_v1_1.py', 'run_abl_pipeline_v1_1.py', 'every_natives_v1_1.py', 'ext_common.py', 'score_actual.py')"),
    ('arm_choice', "ap.add_argument('--arm', required=True, choices=sorted(A.ARMS));", "ap.add_argument('--arm', required=True, choices=['every']);"),
    ('tag', "    ap.add_argument('--tag', default='r1');", "    ap.add_argument('--tag', default='v1_1_r1');"),
    ('replay_script', "            cmd = [sys.executable, '-B', str(H / 'replay_abl.py'),", "            cmd = [sys.executable, '-B', str(H / 'replay_abl_v1_1.py'),"),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    man = H / 'build' / 'build_manifest_readout_every_v1_1.json'; assert not man.exists(), 'already built'
    assert (H / 'every_natives_v1_1.py').exists()
    res = dict(built=time.time(), outputs={}, sources={}, patches={})
    for src, patches in (('replay_abl.py', REPLAY), ('validate_abl.py', VALIDATE), ('run_abl_pipeline.py', PIPELINE)):
        h = sha(H / src); assert h.startswith(SRCS[src]), ('frozen v1 file drifted', src); res['sources'][src] = h
        text = (H / src).read_text(); pl = []
        for name, old, new in patches:
            assert text.count(old) == 1, (src, name, text.count(old))
            text = text.replace(old, new)
            pl.append(dict(name=name, old_sha256=hashlib.sha256(old.encode()).hexdigest(), new_sha256=hashlib.sha256(new.encode()).hexdigest()))
        dst = H / src.replace('.py', '_v1_1.py'); assert not dst.exists(), dst
        compile(text, dst.name, 'exec'); dst.write_text(text)
        res['outputs'][dst.name] = sha(dst); res['patches'][src] = pl
    res['outputs']['every_natives_v1_1.py'] = sha(H / 'every_natives_v1_1.py'); res['builder_sha256'] = sha(__file__)
    man.write_text(json.dumps(res, indent=1)); print(json.dumps(res['outputs'], indent=1))


if __name__ == '__main__':
    main()
