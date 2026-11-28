"""build-m5 (redo 2026-10-07, PLAN_REDO_ZH.md section 2 row "M5t09"; recipe_select.md section A): shared, numpy-only code of
the TRAIN-only re-selection of the point-memory policy (12-policy grid of PREREG_MEMHORIZON_ZH.md, byte-unchanged).

* components.json: the ONE place where every learned component / data path / threshold of the evaluation is given
  (identity head + theta_D, P1 = S1 backbone + pointsem head + verifier + Platt + theta_q, GT v2 clouds + labels v2,
  capture).  Every file is sha256-pinned and verified at load; nulls are refused; a file marked use=code_test_only
  (the OLD placeholder pointing at the currently deployed components) is refused unless the caller explicitly allows it.
* code pins: the deployed / reference code this package imports (never copies): p1_proposals.py + f3_head_infer.py of the
  deployed depthspin package, mh_policy_patch.py (in-loop policy grid), mh_replay_v3.py (reference replay), p1v2_common.py
  (rollback-aware MapState, build-p1), p1_stream_rows_v2.py (deployed clustering, build-p1).
* policy grid = mh_policy_patch.POLICY_SPECS (asserted == mh_replay_v3.POLICIES == the literal grid of the prereg table).
* loaders for TA identities / S2 partition / labels v2, scene-clustered bootstrap (verbatim mh_eval_v1.boot).
"""
import collections, glob, hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True   # never write __pycache__ into other packages' directories

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
PKG = Path(__file__).resolve().parent

CODE_PINS = {
    'p1_proposals': (P / 'bare_depthspin_rerun_20261006_r1/p1_proposals.py', '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'),
    'f3_head_infer': (P / 'bare_depthspin_rerun_20261006_r1/f3_head_infer.py', '352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411'),
    'mh_policy_patch': (P / 'bare_memhorizon_20261001_r1/mh_policy_patch.py', '61a0593dd54d7ad310b6af94f7aed94d61a1b4622e553543155a6c0fadd6a15c'),
    'mh_replay_v3': (P / 'bare_memhorizon_20261001_r1/mh_replay_v3.py', '7897f5107e3f78eb5dbb26fa0c4229113ccb823dac1af83af496c14f36f126fc'),
    'mh_eval_v1': (P / 'bare_memhorizon_20261001_r1/mh_eval_v1.py', 'd7a777428f5857210418dec13c213111b35cd3ecd2c60f228ff8a6eac34efda7'),
    'prereg_v1': (P / 'bare_memhorizon_20261001_r1/PREREG_MEMHORIZON_ZH.md', '6cc7141373cd1bf58d2f526eca40bdece66ff5464509a6795853a9bff1aec2f5'),
    'p1v2_common': (P / 'bare_redo_p1_20261007_r1/p1v2_common.py', '7776b4a099712f1668774bb081311fb6166a349ded94b51dc9ad4a4ebd97b346'),
    'p1_stream_rows_v2': (P / 'bare_redo_p1_20261007_r1/p1_stream_rows_v2.py', 'e0d1bdc08dccf733f0f23e1251548e218c25f8f03be35f600ac88c753a2fc76e'),
}
DEPLOYED_PACKAGE_CONFIG = P / 'bare_depthspin_rerun_20261006_r1/package_config.json'   # where p3mh_M5t09 is configured

# ---- the preregistered grid (PREREG_MEMHORIZON_ZH.md table), literal; asserted equal to the in-loop patch + the v3 replay
GRID_LITERAL = {
    'M0': dict(kind='lru', cap=131072), 'M1a': dict(kind='lru', cap=262144), 'M1b': dict(kind='lru', cap=524288),
    'M2a': dict(kind='nearest', cap=131072), 'M2b': dict(kind='nearest', cap=262144),
    'M3k2': dict(kind='hybrid', cap=131072, kappa=2.0), 'M3k5': dict(kind='hybrid', cap=131072, kappa=5.0), 'M3k10': dict(kind='hybrid', cap=131072, kappa=10.0),
    'M4': dict(kind='twotier', cap=131072, coarse_cap=131072, coarse_voxel=0.06),
    'M5t07': dict(kind='protect', cap=131072, tau_keep=0.7, budget=16384), 'M5t09': dict(kind='protect', cap=131072, tau_keep=0.9, budget=16384),
    'M6': dict(kind='range', cap=131072, r_int=3.5),
}
# mh_eval_v1 constants (byte-unchanged rule): simplicity order for ties, PTv3 feasibility cap, merge-time factor, thresholds
SIMPLICITY = ['M0', 'M6', 'M1a', 'M2a', 'M1b', 'M2b', 'M3k2', 'M3k5', 'M3k10', 'M4', 'M5t07', 'M5t09']
CAP_PTV3 = 262144
MERGE_FACTOR = 3.0
OSG_PURITY = 0.5           # proposal correct iff GT goal-instance purity >= 0.5
TGT_IN_MIN_POINTS = 50     # target in PTv3 input iff >= 50 GT goal-instance points
NAV_PURITY = 0.3           # navigation proxy outcome label (deployed verifier definition)
CONF_MIN_GAIN_PP = 1.0     # confirmation: point estimate of OSG - M0 >= +1 pp
CONF_NAV_SLACK = 3         # confirmation: gated nav proxy net >= M0 - 3
MAX_GATE_TRIES = 3         # first passing policy among the top-3 of the selection ranking
BOOT_N = 10000; BOOT_SEED = 20261001
MIN_OBJECT_DECISION_INDEX = 4   # audit F1 (only for the REPORTED nav_gated_f1 variant)


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def load_pinned(name, check_only=False):
    """import a pinned module BY PATH after verifying its sha256; sys.path is restored afterwards (mh_replay_v3 prepends the
    old P3 package at import time, which must not shadow the deployed p1_proposals)."""
    path, sha = CODE_PINS[name]
    got = sha256_file(path)
    if got != sha:
        raise RuntimeError(f'pinned code changed: {path} sha {got[:12]} != {sha[:12]} (re-verify before use)')
    if check_only:
        return None
    if name in sys.modules and getattr(sys.modules[name], '__file__', None) == str(path):
        return sys.modules[name]
    saved_path = list(sys.path); saved_env = dict(os.environ)
    try:
        spec = importlib.util.spec_from_file_location(name, str(path)); mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod; spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
    changed = {k for k in set(os.environ) | set(saved_env) if os.environ.get(k) != saved_env.get(k)}
    if changed - {'NAV3R_PTV3_OVERCAP'} or os.environ.get('NAV3R_PTV3_OVERCAP', 'uniform') != 'uniform':
        raise RuntimeError(f'importing {name} changed the environment: {sorted(changed)}')
    return mod


def policy_grid():
    """the 12-policy grid: mh_policy_patch.POLICY_SPECS (what the closed-loop worker consumes) == prereg literal."""
    patch = load_pinned('mh_policy_patch')
    if patch.POLICY_SPECS != GRID_LITERAL:
        raise RuntimeError('mh_policy_patch.POLICY_SPECS differs from the preregistered grid')
    assert list(GRID_LITERAL) == ['M0', 'M1a', 'M1b', 'M2a', 'M2b', 'M3k2', 'M3k5', 'M3k10', 'M4', 'M5t07', 'M5t09', 'M6']
    assert sorted(SIMPLICITY) == sorted(GRID_LITERAL)
    return {k: dict(v) for k, v in patch.POLICY_SPECS.items()}


def adopted_policy_spec(name):
    """exact form consumed by the closed-loop worker: arm['memory_policy'] = dict(POLICY_SPECS[pol], name=pol)
    (mh_build_closedloop_v1.py; bare_depthspin_rerun_20261006_r1 package_config arms.p3mh_M5t09.memory_policy)."""
    if name is None:
        return None
    return dict(policy_grid()[name], name=name)


# ---------------------------------------------------------------------------------------------------------------- components
_FILE_FIELDS = [('head', 'checkpoint'), ('theta_D', 'source'), ('p1', 'backbone_state'), ('p1', 'pointsem_checkpoint'),
                ('p1', 'verifier_checkpoint'), ('p1', 'calibration_json'), ('p1', 'theta_q_source'), ('ta_identities', 'path'),
                ('split', 'path'), ('capture', 'selection_file')]


def load_components(path, allow_code_test=False):
    """read + verify components.json.  Returns the dict augmented with '_path', '_sha256'.  Refuses nulls, sha mismatches,
    and (unless allow_code_test) a file with use != 'selection'."""
    path = Path(path); comp = json.load(open(path))
    if comp.get('schema') != 'nav3r-m5select-components/v2':
        raise RuntimeError(f'unknown components schema {comp.get("schema")}')
    if comp.get('use') not in ('selection', 'code_test_only'):
        raise RuntimeError('components.use must be "selection" or "code_test_only"')
    if comp['use'] != 'selection' and not allow_code_test:
        raise RuntimeError(f'{path} is a {comp["use"]} components file (label {comp.get("label")}); refusing without --allow-code-test-components')
    missing = []

    def walk(x, pre):
        if isinstance(x, dict):
            for k, v in x.items():
                if k.startswith('_') or k in ('note', 'notes', 'comment'):
                    continue
                walk(v, f'{pre}.{k}' if pre else k)
        elif x is None:
            missing.append(pre)
    walk(comp, '')
    allowed_null = {'theta_D.value'} if comp.get('theta_D', {}).get('rule_d_disabled') is True else set()
    missing = [m for m in missing if m not in allowed_null]
    if missing:
        raise RuntimeError(f'components file has unfilled fields: {missing}')
    for sec, key in _FILE_FIELDS:
        f = comp[sec][key]; want = comp[sec][key + '_sha256']
        if not Path(f).is_file():
            raise RuntimeError(f'{sec}.{key}: no such file {f}')
        got = sha256_file(f)
        if got != want:
            raise RuntimeError(f'{sec}.{key}: sha {got[:12]} != pinned {str(want)[:12]} ({f})')
    for d in (comp['gt']['labels_root'], comp['gt']['gt_root']):
        if not Path(d).is_dir():
            raise RuntimeError(f'missing directory {d}')
    _check_value_sources(comp)
    p1 = comp['p1']
    assert (p1['tau'], p1['minpts'], p1['max_proposals']) == (0.5, 30, 16), 'P1 cluster constants are fixed a priori (deployed)'
    assert comp['head']['inputs'] == 'qfeat+logit' and int(comp['head']['hidden']) == 256, 'identity head family is fixed (s_q_mlp)'
    assert comp['nav']['success_key'] in ('success_010m', 'success_025m')
    comp['_path'] = str(path.resolve()); comp['_sha256'] = sha256_file(path)
    return comp


def _check_value_sources(comp):
    """theta_D and theta_q must equal what their sha-pinned source files say (build-head dec_override_calibration_v2.json /
    build-p1 theta_q.json for NEW components; the deployed package_config arm for the OLD placeholder)."""
    td = comp['theta_D']; src = json.load(open(td['source']))
    if 'rule_choice' in src:
        want = src['rule_choice']['theta']
        if src['inputs']['head_checkpoint_sha256'] != comp['head']['checkpoint_sha256']:
            raise RuntimeError('theta_D was calibrated for a different head checkpoint')
        if want is None:
            if not (td.get('rule_d_disabled') is True and td['value'] is None):
                raise RuntimeError('theta_D source has no rule choice: set theta_D.rule_d_disabled=true and value=null explicitly')
        elif td.get('rule_d_disabled') or td['value'] is None or float(td['value']) != float(want):
            raise RuntimeError(f'theta_D.value {td["value"]!r} != source rule choice {want!r}')
    elif td.get('arm'):   # deployed arms json (OLD placeholder)
        arm = src.get('arms', src)[td['arm']]
        if float(td['value']) != float(arm['decision_override_theta']) or arm['head_checkpoint'] != comp['head']['checkpoint']:
            raise RuntimeError('theta_D / head do not match the source arm')
    else:
        raise RuntimeError('unknown theta_D source format')
    p1 = comp['p1']; src = json.load(open(p1['theta_q_source']))
    if 'grids' in src and 'theta_q' in src:
        want = src['theta_q']; base = P / 'bare_redo_p1_20261007_r1'
        for k, sk in (('verifier', 'verifier_checkpoint_sha256'), ('calibration', 'calibration_json_sha256')):
            f = Path(src['args'][k]); f = f if f.is_absolute() else base / f
            if sha256_file(f) != p1[sk]:
                raise RuntimeError(f'theta_q was selected with a different {k} file ({f})')
    elif p1.get('theta_q_arm'):   # deployed arms json (OLD placeholder)
        arm_p1 = src.get('arms', src)[p1['theta_q_arm']]['p1']; want = arm_p1['theta_q']
        for k in ('pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json', 'backbone_state', 'tau', 'minpts', 'max_proposals'):
            if arm_p1[k] != p1[k]:
                raise RuntimeError(f'p1.{k} differs from the source arm')
    else:
        raise RuntimeError('unknown theta_q source format')
    if float(p1['theta_q']) != float(want):
        raise RuntimeError(f'p1.theta_q {p1["theta_q"]!r} != source {want!r}')


def proposer_spec(comp):
    """PointProposer spec (deployed key set of arms.p3mh_M5t09.p1) from components."""
    p1 = comp['p1']
    return dict(pointsem_checkpoint=p1['pointsem_checkpoint'], verifier_checkpoint=p1['verifier_checkpoint'], calibration_json=p1['calibration_json'],
                tau=p1['tau'], minpts=p1['minpts'], theta_q=p1['theta_q'], max_proposals=p1['max_proposals'], backbone_state=p1['backbone_state'])


def closed_loop_arm_fragment(comp, adopted):
    """the fields of the closed-loop P3(+mh) arm that this selection fixes (same keys as arms.p3mh_M5t09 of the deployed
    package); memory_policy None = no memory-policy patch (deployed LRU 131072)."""
    return dict(memory_policy=adopted_policy_spec(adopted), head_checkpoint=comp['head']['checkpoint'], head_inputs=comp['head']['inputs'],
                head_hidden=int(comp['head']['hidden']), decision_override_theta=comp['theta_D']['value'], p1=proposer_spec(comp),
                mh_policy_patch_sha256=CODE_PINS['mh_policy_patch'][1],
                component_sha256={'head': comp['head']['checkpoint_sha256'], 'backbone': comp['p1']['backbone_state_sha256'],
                                  'pointsem': comp['p1']['pointsem_checkpoint_sha256'], 'verifier': comp['p1']['verifier_checkpoint_sha256'],
                                  'calibration': comp['p1']['calibration_json_sha256']})


# --------------------------------------------------------------------------------------------------------------- data access
def ta_identities(comp):
    ids = json.load(open(comp['ta_identities']['path']))
    sel = {e['identity_sha256'] for e in json.load(open(comp['capture']['selection_file']))['episodes']}
    if not set(ids) <= sel:
        raise RuntimeError(f'{len(set(ids) - sel)} TA identities are not in the capture selection file')
    if len(ids) != int(comp['ta_identities']['n']) or len(set(ids)) != len(ids):
        raise RuntimeError('TA identity panel size mismatch')
    return set(ids)


def partition_map(comp):
    split = json.load(open(comp['split']['path']))
    return {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}


def scene_of(rec):
    return str(rec['scene_id']).split('/')[-1].split('.')[0]


def load_complete_records(run_glob):
    """identity -> (record, run_dir) for status=complete records of the matching run dirs; two complete records of one identity
    are a hard error (capture RISK 2; same rule as build-gt / build-p1)."""
    recs = {}
    for d in sorted(glob.glob(run_glob)):
        for rf in sorted(glob.glob(str(Path(d) / 'rollout/records_*.jsonl'))):
            for l in open(rf):
                if not (l.strip() and l.endswith('\n')):
                    continue
                x = json.loads(l)
                if x.get('status') != 'complete':
                    continue
                if x['identity_sha256'] in recs:
                    raise RuntimeError(f'identity {x["identity_sha256"][:12]} has two complete records ({recs[x["identity_sha256"]][1]}, {d})')
                recs[x['identity_sha256']] = (x, d)
    return recs


def decision_files(run_dir, ident, kind):
    out = {}
    for f in glob.glob(str(Path(run_dir) / f'clouds/{kind}_{ident}_*.npz')):
        out[int(os.path.basename(f)[:-4].rsplit('_', 1)[1])] = f
    return out


def load_labels(comp):
    """labels v2 (v1 labels_*.jsonl format) by 'identity:decision'; duplicate keys are a hard error."""
    labels = {}
    for f in sorted(glob.glob(str(Path(comp['gt']['labels_root']) / comp['gt']['labels_glob']))):
        for l in open(f):
            if not l.strip():
                continue
            x = json.loads(l); k = '%s:%d' % (x['identity'], int(x['decision_index']))
            if k in labels:
                raise RuntimeError(f'duplicate label row {k[:20]} ({f})')
            labels[k] = x
    return labels


def boot(pairs, n=BOOT_N, seed=BOOT_SEED):
    """verbatim mh_eval_v1.boot: scene-clustered paired bootstrap -> [estimate, 2.5 %, 97.5 %] in percent."""
    by = collections.defaultdict(list)
    for s, v in pairs:
        by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]
    est = float(np.concatenate(arrs).mean()); rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys)); out[i] = np.concatenate([arrs[j] for j in pick]).mean()
    return [round(100 * est, 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def require_test_out(comp, out):
    """outputs of code-test components must stay under <pkg>/tests."""
    if comp['use'] != 'selection' and not str(Path(out).resolve()).startswith(str((PKG / 'tests').resolve())):
        raise RuntimeError(f'code-test components may only write under {PKG / "tests"}')
