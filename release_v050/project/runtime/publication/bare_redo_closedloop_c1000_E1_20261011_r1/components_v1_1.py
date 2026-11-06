"""REDO closed loop (2026-10-07): the ONE place where every component of every arm is defined.
v1_1 (review MINOR-1, supersedes components_v1.py): a source pointer that resolves to null is an ERROR (it no longer skips the
cross-check), with exactly two explicit rules: M5 adopted_memory_policy null => the memory policy must be the M0 / LRU spec;
theta_D rule_choice.theta null => error (rule D off needs user approval).  PRODUCTION sources are pinned by name / pointer:
confirm rule = confirm_select.json choice.adopted mapped to {name, prm} with GRID / vname of cf_confirm_eval_v2_2.py (imported by
path, sha256 pinned in components.json, no bytecode written); stop flags = stop_params.json runner_stop_flags whose producer is
select_stop_params_v2_2.py (sha pinned) and whose confirm_rule equals the closed-loop rule; theta_D = dec_override
rule_choice.theta; theta_q = theta_q.json theta_q; memory policy = M5 adopted_memory_policy.

All arm components are read from a single components.json (schema nav3r-redo-closedloop-components/v1, filled by the lead
from the train-side selection artifacts; template: components_TEMPLATE.json).  Nothing in the scheduler / workers / runner
hard-codes a component path or value.  This module
  * load(path, deep):  validates the file (schema, status, every referenced file's sha256, P1 constants, confirm rule,
                       stop flags, memory policy against mh_policy_patch.POLICY_SPECS, Platt (a, b) == the calibration
                       json actually consumed, every "source" cross-check: the value equals the value stored in the
                       train-side selection artifact at `pointer`, whose sha256 is pinned); deep=True also opens the torch
                       checkpoints (head args, verifier format) -- needs torch;
  * derive_arms(comp): the three arm specs (E1, head_q_dec, p3mh) consumed by run_redo_closedloop_v1.py and the workers;
  * component_map(...): the per-arm provenance map exported as NAV3R_COMPONENT_SHAS (written by the runner into every record).
Rules fixed by the plan (PLAN_REDO_ZH.md sections 0/2/5): BFIX a+b in all arms; the confirmation rule is the SAME for all
3 arms; E1 has no M1/M2 / head / P1; P1 constants tau 0.5 / minpts 30 / top-16 are pre-fixed; the identity head is s_q_mlp
(qfeat+logit, hidden 256) and sees fp16-rounded query features (F4).
CLI: components_v1_1.py check <components.json> [--deep]"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = 'nav3r-redo-closedloop-components/v1'
STATUSES = ('PRODUCTION', 'PLACEHOLDER_OLD_DEPLOYED_NOT_FOR_PRODUCTION', 'TEMPLATE')
ARMS = ('E1', 'head_q_dec', 'p3mh')
CONFIRM_NAMES = ('C0', 'radius', 'box', 'overlap', 'halfdiag', 'memid')
P1_FIXED = dict(tau=0.5, minpts=30, max_proposals=16)
HEAD_FIXED = dict(inputs='qfeat+logit', hidden=256, qfeat_rounding='fp16')
PREPROCESS_FIXED = dict(memory_evict='lru', ptv3_conf_percentile='5.0', ptv3_overcap='uniform', recon_fix='aspect')
P1_FILES = ('backbone_state', 'pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json')
WORKERS = dict(E1='e1_worker_entry_redo_v1.py', head_q_dec='f3_worker_entry_redo_v1.py', p3mh='p1_worker_entry_redo_v1.py')


class ComponentError(AssertionError):
    pass


def _req(cond, msg):
    if not cond:
        raise ComponentError(msg)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _is_sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def _file(ref, what):
    _req(isinstance(ref, dict) and isinstance(ref.get('path'), str) and ref['path'].startswith('/'), f'{what}: absolute "path" required')
    _req(_is_sha(ref.get('sha256')), f'{what}: "sha256" (64 hex) required')
    _req(Path(ref['path']).is_file(), f'{what}: missing file {ref["path"]}')
    got = sha_file(ref['path'])
    _req(got == ref['sha256'], f'{what}: sha256 mismatch {ref["path"]}: file {got} != components {ref["sha256"]}')
    return ref['path'], got


def _pointer(obj, ptr):
    cur = obj
    for part in str(ptr).split('.'):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            _req(isinstance(cur, dict) and part in cur, f'pointer {ptr!r}: key {part!r} missing')
            cur = cur[part]
    return cur


def _source_value(src, what, allow_null=False):
    """value at src.pointer in the sha-pinned json; null is an error unless the caller handles an explicit null rule."""
    _req(isinstance(src, dict) and src.get('pointer'), f'{what}: source needs path / sha256 / pointer')
    path, _ = _file(src, f'{what} source')
    v = _pointer(json.loads(Path(path).read_text()), src['pointer'])
    _req(allow_null or v is not None, f'{what}: source {path} pointer {src["pointer"]!r} is null (no silent skip; v1_1)')
    return v


def _pin_production(src, what, basename, pointer):
    _req(Path(src['path']).name == basename and src['pointer'] == pointer,
         f'{what}: PRODUCTION source must be {basename} pointer {pointer!r}, got {src["path"]} / {src["pointer"]!r}')


def _load_module(ref, what, basename):
    """import a python file by path (sha256 pinned) without writing bytecode; returns the module."""
    import types
    path, _ = _file(ref, what)
    _req(Path(path).name == basename, f'{what}: module must be {basename}, got {path}')
    m = types.ModuleType(Path(path).stem); m.__file__ = path
    old = sys.dont_write_bytecode; sys.dont_write_bytecode = True
    try:
        exec(compile(Path(path).read_text(), path, 'exec'), m.__dict__)
    finally:
        sys.dont_write_bytecode = old
    return m


def confirm_from_adopted(adopted, grid_module):
    """confirm_select.json choice.adopted (a vname string) -> canonical {name, prm} via cf_confirm_eval_v2_2 GRID / vname."""
    names = {grid_module.vname(n, p): (n, p) for n, p in grid_module.GRID}
    _req(len(names) == len(grid_module.GRID), 'cf GRID vname collision')
    _req(adopted in names, f'adopted confirmation variant {adopted!r} not in cf GRID vnames {sorted(names)}')
    n, p = names[adopted]
    return canon_confirm({'name': n} if n in ('C0', 'memid') else {'name': n, 'prm': p})


def _canon_from_dict(sv):
    return canon_confirm({'name': sv.get('name'), **({'prm': sv.get('prm')} if sv.get('name') not in ('C0', 'memid') else {})})


def canon_confirm(rule):
    """canonical NAV3R_CONFIRM_RULE dict; same validity rules as redo_runner_entry_v1.py (CONF block)."""
    _req(isinstance(rule, dict) and rule.get('name') in CONFIRM_NAMES, f'confirm rule {rule!r}: name must be one of {CONFIRM_NAMES}')
    name = rule['name']
    if name in ('C0', 'memid'):
        _req(rule.get('prm') is None, f'confirm rule {name} takes no parameter')
        return {'name': name}
    _req('prm' in rule, f'confirm rule {name}: "prm" key required (null = unlimited radius)')
    prm = rule['prm']
    if name == 'radius':
        _req(prm is None or (isinstance(prm, (int, float)) and not isinstance(prm, bool) and float(prm) > 0 and math.isfinite(float(prm))), f'radius prm {prm!r}')
        return {'name': 'radius', 'prm': None if prm is None else float(prm)}
    _req(isinstance(prm, (int, float)) and not isinstance(prm, bool) and math.isfinite(float(prm)) and float(prm) >= 0, f'{name} prm {prm!r}')
    return {'name': name, 'prm': float(prm)}


def parse_stop_flags(flags):
    """-> expected record stop_rule_v1 subset; flags = runner CLI tokens (select_stop_params_v2_1 'runner_stop_flags' format)."""
    _req(isinstance(flags, list) and all(isinstance(t, str) for t in flags), 'stop flags must be a list of strings')
    if not flags:
        return dict(object_stop_rule='waypoint', object_stop_min_logit=None, object_confirmation_min_logit=None)
    _req(len(flags) % 2 == 0, f'stop flags {flags}: odd token count')
    kv = {}
    for i in range(0, len(flags), 2):
        _req(flags[i] in ('--object-stop-rule', '--object-stop-radius-m', '--object-stop-min-logit', '--object-confirmation-min-logit'), f'unexpected stop flag {flags[i]}')
        _req(flags[i] not in kv, f'duplicate stop flag {flags[i]}')
        kv[flags[i]] = flags[i + 1]
    _req(kv.get('--object-stop-rule') == 'geometric' and '--object-stop-radius-m' in kv, f'stop flags {flags}: need --object-stop-rule geometric + radius')
    out = dict(object_stop_rule='geometric', object_stop_radius_m=float(kv['--object-stop-radius-m']), object_stop_min_logit=None, object_confirmation_min_logit=None)
    for k, f in (('object_stop_min_logit', '--object-stop-min-logit'), ('object_confirmation_min_logit', '--object-confirmation-min-logit')):
        if f in kv:
            v = float(kv[f]); _req(math.isfinite(v), f'{f} must be finite'); out[k] = v
    _req(out['object_stop_radius_m'] > 0, 'stop radius must be > 0')
    return out


def _policy_specs():
    sys.path.insert(0, str(HERE))
    try:
        import mh_policy_patch  # byte-identical copy (sha pinned by the scheduler)
    finally:
        sys.path.pop(0)
    return mh_policy_patch.POLICY_SPECS


def canon_memory(mp):
    _req(isinstance(mp, dict) and isinstance(mp.get('name'), str), 'memory_policy.value needs a "name"')
    specs = _policy_specs()
    _req(mp['name'] in specs, f'memory policy {mp["name"]!r} not in the preregistered grid {sorted(specs)}')
    want = dict(specs[mp['name']], name=mp['name'])
    _req(mp == want, f'memory policy {mp} != preregistered spec {want}')
    return dict(want)


def _check_source(comp_entry, what, require, allow_null=False):
    """(present, value).  present=False only when no source is given (allowed for the OLD placeholder only)."""
    src = comp_entry.get('source')
    if src is None:
        _req(not require, f'{what}: a "source" (train-side selection artifact) is required for PRODUCTION components')
        return False, None
    return True, _source_value(src, what, allow_null=allow_null)


def load(path, deep=False):
    """validated components dict (+ '_file' / '_sha256').  Raises ComponentError on any problem."""
    raw = Path(path).read_bytes(); comp = json.loads(raw)
    _req(comp.get('schema') == SCHEMA, f'schema must be {SCHEMA}')
    st = comp.get('status'); _req(st in STATUSES[:2], f'status {st!r}: must be PRODUCTION or the OLD placeholder label (TEMPLATE is not loadable)')
    placeholder = bool(comp.get('placeholder'))
    _req(placeholder == (st != 'PRODUCTION'), 'placeholder flag must be true exactly for the placeholder status')
    require = not placeholder
    # confirmation rule (all arms)
    cr = comp.get('confirm_rule') or {}
    rule = canon_confirm(cr.get('value'))
    has, sv = _check_source(cr, 'confirm_rule', require)
    if has:
        if require:
            _pin_production(cr['source'], 'confirm_rule', 'confirm_select.json', 'choice.adopted')
        if isinstance(sv, str):   # confirm_select.json choice.adopted (vname) -> GRID / vname of the pinned cf_confirm_eval_v2_2
            gm = _load_module(cr['source'].get('grid_module'), 'confirm_rule.source.grid_module', 'cf_confirm_eval_v2_2.py')
            src_rule = confirm_from_adopted(sv, gm)
        else:                      # placeholder-only legacy form {name, prm}
            _req(not require and isinstance(sv, dict), f'confirm_rule source value {sv!r}')
            src_rule = _canon_from_dict(sv)
        _req(src_rule == rule, f'confirm_rule {rule} != source {src_rule} ({sv!r})')
    _req(comp.get('bfix') == 'a+b', 'bfix must be "a+b" (user decision 2026-10-07)')
    # head-arm stop flags (M1/M2)
    sf = comp.get('stop_flags_head_arms') or {}
    flags = sf.get('value'); stop_rule = parse_stop_flags(flags)
    has, sv = _check_source(sf, 'stop_flags_head_arms', require)
    if has:
        _req(isinstance(sv, list) and list(sv) == list(flags), f'stop flags {flags} != source {sv}')
        if require:
            _pin_production(sf['source'], 'stop_flags_head_arms', 'stop_params.json', 'runner_stop_flags')
            _file(sf['source'].get('producer'), 'stop_flags_head_arms.source.producer')
            _req(Path(sf['source']['producer']['path']).name == 'select_stop_params_v2_2.py', 'stop flags producer must be select_stop_params_v2_2.py')
            scr = _source_value(dict(sf['source'], pointer='confirm_rule'), 'stop_params.json confirm_rule')
            _req(isinstance(scr, dict) and _canon_from_dict(scr) == rule, f'stop flags were selected under confirm rule {scr} != closed-loop rule {rule}')
    # identity head
    hd = comp.get('identity_head') or {}
    hpath, hsha = _file(hd.get('checkpoint'), 'identity_head.checkpoint')
    for k, v in HEAD_FIXED.items():
        _req(hd.get(k) == v, f'identity_head.{k} must be {v!r} (pre-fixed family s_q_mlp / F4)')
    th = hd.get('theta_D') or {}
    _req(isinstance(th.get('value'), (int, float)) and not isinstance(th.get('value'), bool) and math.isfinite(float(th['value'])), 'identity_head.theta_D.value must be a finite number')
    has, sv = _check_source(th, 'identity_head.theta_D', require, allow_null=True)
    if has:
        if require:
            _pin_production(th['source'], 'identity_head.theta_D', 'dec_override_calibration_v2.json', 'rule_choice.theta')
        _req(sv is not None, 'theta_D: rule_choice.theta is null (the preregistered rule selected no theta) -> rule D off needs explicit USER approval; not loadable')
        _req(isinstance(sv, (int, float)) and not isinstance(sv, bool) and float(sv) == float(th['value']), f'theta_D {th["value"]!r} != source {sv!r}')
    if hd.get('checkpoint_source'):
        sv = _source_value(hd['checkpoint_source'], 'identity_head.checkpoint_source')  # null -> error (v1_1)
        _req(sv == hpath or sv == hsha, f'identity head checkpoint {hpath} / {hsha} not equal to source value {sv!r}')
    # P1
    p1 = comp.get('p1') or {}
    shas = {}
    for k in P1_FILES:
        _, shas[k] = _file(p1.get(k), f'p1.{k}')
    for k, v in P1_FIXED.items():
        _req(p1.get(k) == v, f'p1.{k} must be {v!r} (pre-fixed constant)')
    cal = json.loads(Path(p1['calibration_json']['path']).read_text())
    pl = p1.get('platt') or {}
    _req(float(cal['mtu3d_platt']['a']) == float(pl.get('a')) and float(cal['mtu3d_platt']['b']) == float(pl.get('b')),
         f'p1.platt {pl} != calibration json mtu3d_platt a/b ({cal["mtu3d_platt"]["a"]}, {cal["mtu3d_platt"]["b"]})')
    tq = p1.get('theta_q') or {}
    _req(isinstance(tq.get('value'), (int, float)) and not isinstance(tq.get('value'), bool) and 0.0 < float(tq['value']) < 1.0, 'p1.theta_q.value must be in (0, 1)')
    has, sv = _check_source(tq, 'p1.theta_q', require)
    if has:
        if require:
            _pin_production(tq['source'], 'p1.theta_q', 'theta_q.json', 'theta_q')
        _req(isinstance(sv, (int, float)) and not isinstance(sv, bool) and float(sv) == float(tq['value']), f'theta_q {tq["value"]!r} != source {sv!r}')
    # memory policy
    mpe = comp.get('memory_policy') or {}
    mp = canon_memory(mpe.get('value'))
    has, sv = _check_source(mpe, 'memory_policy', require, allow_null=True)
    if has:
        if require:
            _pin_production(mpe['source'], 'memory_policy', Path(mpe['source']['path']).name, 'adopted_memory_policy')
        if sv is None:   # explicit rule: M5 adopted nothing -> the closed loop runs M0 (LRU 131072)
            _req(mp == canon_memory({'name': 'M0', 'kind': 'lru', 'cap': 131072}), f'adopted_memory_policy is null -> memory policy must be M0/LRU, got {mp}')
        else:
            _req(isinstance(sv, dict) and sv == mp, f'memory policy {mp} != source {sv} (mh_eval adopted_memory_policy format)')
    pre = comp.get('point_preprocess') or {}
    _req(pre == PREPROCESS_FIXED, f'point_preprocess must be {PREPROCESS_FIXED} (deployed preprocessing)')
    if deep:
        _deep_checks(hpath, p1)
    out = dict(comp)
    out.update(_file=str(Path(path).resolve()), _sha256=hashlib.sha256(raw).hexdigest(), _confirm=rule, _stop_rule=stop_rule, _head_sha=hsha, _p1_shas=shas)
    return out


def _deep_checks(head_path, p1):
    import torch
    h = torch.load(head_path, map_location='cpu', weights_only=False)
    _req(h['args']['inputs'] == HEAD_FIXED['inputs'] and int(h['args']['hidden']) == HEAD_FIXED['hidden'], f'head checkpoint args {h["args"]}')
    _req('state' in h and 'qf.0.weight' in h['state'], 'head checkpoint lacks the qfeat projection')
    v = torch.load(p1['verifier_checkpoint']['path'], map_location='cpu', weights_only=False)
    _req(bool(v.get('use_pt')) and 'state' in v and 'mu' in v and 'sd' in v, 'verifier checkpoint format {state, use_pt, mu, sd}')
    if 'top_k' in v:
        _req(int(v['top_k']) == P1_FIXED['max_proposals'], f'verifier trained with top_k {v["top_k"]} != 16')
    if 'tau' in v:
        _req(float(v['tau']) == P1_FIXED['tau'], f'verifier tau {v["tau"]} != 0.5')
    for k in ('pointsem_checkpoint', 'backbone_state'):
        s = torch.load(p1[k]['path'], map_location='cpu', weights_only=False)
        _req(isinstance(s, dict) and 'state' in s, f'p1.{k}: payload must hold "state"')


def derive_arms(comp):
    """the three arm specs; every component value comes from comp (no defaults for components)."""
    hd, p1, mp, pre = comp['identity_head'], comp['p1'], canon_memory(comp['memory_policy']['value']), comp['point_preprocess']
    flags = list(comp['stop_flags_head_arms']['value'])
    base = dict(runs=True, point_control='none', v183=False, write_disabled=True)
    head = dict(head_checkpoint=hd['checkpoint']['path'], head_inputs=hd['inputs'], head_hidden=int(hd['hidden']),
                decision_override_theta=float(hd['theta_D']['value']), head_qfeat_rounding=hd['qfeat_rounding'])
    tag = f"components {Path(comp['_file']).name} sha {comp['_sha256'][:12]} ({comp['status']})"
    arms = {
        'E1': dict(base, policy='mtu3d_baseline', worker_entry=WORKERS['E1'], stop_flags=[], component_sha256={},
                   description=f'E1 bare MTU3D (no head / rule D / M1/M2 / P1) + confirmation rule {json.dumps(comp["_confirm"])} + BFIX a+b; fixed protocol; {tag}'),
        'head_q_dec': dict(base, policy='mtu3d_baseline', worker_entry=WORKERS['head_q_dec'], stop_flags=flags, **head,
                           component_sha256={'head_checkpoint': comp['_head_sha']},
                           description=f'identity head s_q_mlp (F4 fp16 qfeat) + rule D + M1/M2 + confirmation rule + BFIX a+b; fixed protocol; {tag}'),
        'p3mh': dict(base, policy='nav3r_zplusm_mtu3d', worker_entry=WORKERS['p3mh'], stop_flags=flags, **head, recon_fix=pre['recon_fix'],
                     p1=dict(backbone_state=p1['backbone_state']['path'], pointsem_checkpoint=p1['pointsem_checkpoint']['path'],
                             verifier_checkpoint=p1['verifier_checkpoint']['path'], calibration_json=p1['calibration_json']['path'],
                             tau=float(p1['tau']), minpts=int(p1['minpts']), theta_q=float(p1['theta_q']['value']), max_proposals=int(p1['max_proposals'])),
                     platt=dict(a=float(p1['platt']['a']), b=float(p1['platt']['b'])),
                     memory_evict=pre['memory_evict'], ptv3_conf_percentile=pre['ptv3_conf_percentile'], ptv3_overcap=pre['ptv3_overcap'], memory_policy=mp,
                     component_sha256=dict({'head_checkpoint': comp['_head_sha']}, **{f'p1:{k}': v for k, v in comp['_p1_shas'].items()}),
                     description=f'P3 (head_q_dec stack + P1 point proposals) + memory policy {mp["name"]} + confirmation rule + BFIX a+b; fixed protocol; {tag}'),
    }
    return arms


def component_map(comp, arm, spec, code_sha256):
    """str -> str provenance map for NAV3R_COMPONENT_SHAS (written into every record by the runner)."""
    m = {'components_file': Path(comp['_file']).name, 'components_sha256': comp['_sha256'], 'components_status': comp['status'],
         'components_placeholder': 'true' if comp.get('placeholder') else 'false', 'arm': arm,
         'arm_spec_sha256': hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
         'value:confirm_rule': json.dumps(comp['_confirm'], sort_keys=True), 'value:bfix': 'a+b', 'value:stop_flags': json.dumps(spec['stop_flags'])}
    for k, v in sorted(code_sha256.items()):
        m['code:' + k] = v
    for k, v in sorted(spec['component_sha256'].items()):
        m['component:' + k] = v
    if arm in ('head_q_dec', 'p3mh'):
        m['value:theta_D'] = repr(float(spec['decision_override_theta'])); m['value:head_qfeat_rounding'] = spec['head_qfeat_rounding']
        m['value:head'] = json.dumps(dict(inputs=spec['head_inputs'], hidden=spec['head_hidden']), sort_keys=True)
    if arm == 'p3mh':
        m['value:theta_q'] = repr(float(spec['p1']['theta_q'])); m['value:platt'] = json.dumps(spec['platt'], sort_keys=True)
        m['value:p1_constants'] = json.dumps(dict(tau=spec['p1']['tau'], minpts=spec['p1']['minpts'], max_proposals=spec['p1']['max_proposals']), sort_keys=True)
        m['value:memory_policy'] = json.dumps(spec['memory_policy'], sort_keys=True)
    return m


def summary(comp):
    a = derive_arms(comp)
    return dict(file=comp['_file'], sha256=comp['_sha256'], status=comp['status'], placeholder=bool(comp.get('placeholder')), confirm_rule=comp['_confirm'],
                stop_flags_head_arms=a['head_q_dec']['stop_flags'], expected_stop_rule=comp['_stop_rule'], theta_D=a['head_q_dec']['decision_override_theta'],
                head_checkpoint=a['head_q_dec']['head_checkpoint'], theta_q=a['p3mh']['p1']['theta_q'], platt=a['p3mh']['platt'],
                memory_policy=a['p3mh']['memory_policy'], p1_files={k: a['p3mh']['p1'][k] for k in P1_FILES})


if __name__ == '__main__':
    assert len(sys.argv) >= 3 and sys.argv[1] == 'check', __doc__
    sys.dont_write_bytecode = True
    c = load(sys.argv[2], deep='--deep' in sys.argv)
    print(json.dumps(summary(c), indent=1))
