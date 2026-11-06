"""E1+P1 closed loop (user decision 2026-10-08: PRIMARY navigation contrast = "E1 + P1" vs "E1"): the ONE components file of
arm e1p1 = bare MTU3D + confirmation rule C0 + BFIX a+b + P1 point proposals inserted into MTU3D + memory policy; NO identity
head, NO rule D, NO M1/M2 stop flags.  Minimal variant of components_v1_1.py (byte-identical copy in this package, sha pinned
by the scheduler; its helpers are reused, including the MINOR-1 rule "a source pointer that resolves to null is an error").
Sections (schema nav3r-redo-closedloop-e1p1-components/v1; template components_e1p1_TEMPLATE.json):
  confirm_rule     value must be {"name": "C0"} (user decision) AND equal the main closed loop's rule (source = the main
                   package components.json, pointer confirm_rule.value) so that e1p1 and the main E1 arm are paired exactly;
  bfix             "a+b";  stop_flags [] (asserted);
  p1               S1 backbone / pointsem / verifier / calibration (path + sha256), Platt (a, b) == calibration json,
                   theta_q_e1p1 (source: theta_q_e1p1.json, any non-null numeric pointer), persist (integer >= 1; source
                   required unless the value is 1 = PointProposer default as deployed in p3mh), persist_radius_m 1.0 (fixed),
                   tau 0.5 / minpts 30 / max_proposals 16 (fixed);
  memory_policy    a POLICY_SPECS entry + name; PRODUCTION source = M5 adoption json pointer adopted_memory_policy (null => M0);
  point_preprocess deployed (LRU, percentile 5, uniform over-cap, recon_fix aspect).
CLI: components_e1p1_v1.py check <file> [--deep]"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import components_v1_1 as B  # noqa: E402  (byte-identical copy of the main package's loader; helpers reused)

SCHEMA = 'nav3r-redo-closedloop-e1p1-components/v1'
STATUSES = ('PRODUCTION', 'PLACEHOLDER_NOT_FOR_PRODUCTION', 'TEMPLATE')
ARMS = ('e1p1',)
WORKER = 'e1p1_worker_entry_v1.py'
P1_FIXED = dict(B.P1_FIXED, persist_radius_m=1.0)
_req = B._req
ComponentError = B.ComponentError
sha_file = B.sha_file


def _check_selection_provenance(sel, shas, platt, require):
    """theta_q_e1p1.json was selected with THESE components and the E1+P1 semantics (rule D off, top-16, persist radius 1.0)."""
    prov = sel.get('provenance') or {}; sem = sel.get('semantics') or {}
    if require:
        _req('verifier_sha256' in prov and 'calibration_sha256' in prov, 'theta_q_e1p1.json provenance must record verifier_sha256 / calibration_sha256')
    if 'verifier_sha256' in prov:
        _req(prov['verifier_sha256'] == shas['verifier_checkpoint'], f'theta_q_e1p1 selected with verifier {prov["verifier_sha256"][:12]} != components {shas["verifier_checkpoint"][:12]}')
    if 'calibration_sha256' in prov:
        _req(prov['calibration_sha256'] == shas['calibration_json'], 'theta_q_e1p1 selected with another calibration json')
    if 'platt' in prov:
        _req(float(prov['platt']['a']) == float(platt['a']) and float(prov['platt']['b']) == float(platt['b']), 'theta_q_e1p1 selected with other Platt a/b')
    if 'p1_proposals_sha256' in prov:
        _req(prov['p1_proposals_sha256'] == sha_file(HERE / 'p1_proposals.py'), 'theta_q_e1p1 selected with another p1_proposals.py')
    if 'confirm_rule' in prov:
        _req(B._canon_from_dict(prov['confirm_rule']) == {'name': 'C0'}, f'theta_q_e1p1 selected under confirm rule {prov["confirm_rule"]}')
    if 'rule_d' in sem:
        _req(sem['rule_d'] is False, 'theta_q_e1p1 must be selected with rule D off')
    if 'top_k' in sem:
        _req(int(sem['top_k']) == P1_FIXED['max_proposals'], 'theta_q_e1p1 top_k != 16')
    if 'persist_radius_m' in sel:
        _req(float(sel['persist_radius_m']) == P1_FIXED['persist_radius_m'], 'theta_q_e1p1 persist_radius_m != 1.0')


def load(path, deep=False):
    raw = Path(path).read_bytes(); comp = json.loads(raw)
    _req(comp.get('schema') == SCHEMA, f'schema must be {SCHEMA}')
    st = comp.get('status'); _req(st in STATUSES[:2], f'status {st!r}: PRODUCTION or {STATUSES[1]} (TEMPLATE is not loadable)')
    placeholder = bool(comp.get('placeholder')); _req(placeholder == (st != 'PRODUCTION'), 'placeholder flag must be true exactly for the placeholder status')
    require = not placeholder
    # confirmation rule: C0 and == the main closed loop's rule (paired with its E1 arm); source required for both statuses
    cr = comp.get('confirm_rule') or {}
    rule = B.canon_confirm(cr.get('value'))
    _req(rule == {'name': 'C0'}, f'confirm rule must be C0 (user decision 2026-10-08), got {rule}')
    _req(cr.get('source') is not None, 'confirm_rule.source (main package components.json, pointer confirm_rule.value) is required')
    _req(Path(cr['source']['path']).name == 'components.json' and cr['source']['pointer'] == 'confirm_rule.value', 'confirm_rule.source must be the main components.json pointer confirm_rule.value')
    sv = B._source_value(cr['source'], 'confirm_rule')
    _req(B.canon_confirm(sv) == rule, f'confirm rule {rule} != main closed-loop rule {sv}')
    _req(comp.get('bfix') == 'a+b', 'bfix must be "a+b"')
    _req(comp.get('stop_flags') == [], 'stop_flags must be [] (E1: no M1/M2)')
    for k in ('identity_head', 'stop_flags_head_arms', 'theta_D'):
        _req(k not in comp, f'{k} must not appear in e1p1 components (no identity head / rule D / M1/M2)')
    # P1
    p1 = comp.get('p1') or {}
    shas = {}
    for k in B.P1_FILES:
        _, shas[k] = B._file(p1.get(k), f'p1.{k}')
    for k, v in P1_FIXED.items():
        _req(p1.get(k) == v, f'p1.{k} must be {v!r} (pre-fixed constant)')
    cal = json.loads(Path(p1['calibration_json']['path']).read_text())
    pl = p1.get('platt') or {}
    _req(float(cal['mtu3d_platt']['a']) == float(pl.get('a')) and float(cal['mtu3d_platt']['b']) == float(pl.get('b')),
         f'p1.platt {pl} != calibration json mtu3d_platt a/b ({cal["mtu3d_platt"]["a"]}, {cal["mtu3d_platt"]["b"]})')
    tq = p1.get('theta_q_e1p1') or {}
    _req(isinstance(tq.get('value'), (int, float)) and not isinstance(tq.get('value'), bool) and 0.0 < float(tq['value']) < 1.0, 'p1.theta_q_e1p1.value must be in (0, 1)')
    if tq.get('source') is None:
        _req(not require, 'p1.theta_q_e1p1.source (theta_q_e1p1.json) is required for PRODUCTION')
    else:
        if require:
            _req(Path(tq['source']['path']).name == 'theta_q_e1p1.json', 'p1.theta_q_e1p1.source must be theta_q_e1p1.json')
        sv = B._source_value(tq['source'], 'p1.theta_q_e1p1')
        _req(isinstance(sv, (int, float)) and not isinstance(sv, bool) and float(sv) == float(tq['value']), f'theta_q_e1p1 {tq["value"]!r} != source {sv!r}')
        _check_selection_provenance(json.loads(Path(tq['source']['path']).read_text()), shas, pl, require)
    ps = p1.get('persist') or {}
    _req(isinstance(ps.get('value'), int) and not isinstance(ps.get('value'), bool) and ps['value'] >= 1, 'p1.persist.value must be an integer >= 1')
    if ps.get('source') is None:
        _req(ps['value'] == 1 or not require, 'p1.persist.source is required unless persist == 1 (PointProposer default, as deployed)')
    else:
        if require:
            _req(Path(ps['source']['path']).name == 'theta_q_e1p1.json', 'p1.persist.source must be theta_q_e1p1.json')
        sv = B._source_value(ps['source'], 'p1.persist')
        _req(isinstance(sv, int) and not isinstance(sv, bool) and sv == ps['value'], f'persist {ps["value"]!r} != source {sv!r}')
    # memory policy (as p3mh)
    mpe = comp.get('memory_policy') or {}
    mp = B.canon_memory(mpe.get('value'))
    has, sv = B._check_source(mpe, 'memory_policy', require, allow_null=True)
    if has:
        if require:
            B._pin_production(mpe['source'], 'memory_policy', Path(mpe['source']['path']).name, 'adopted_memory_policy')
        if sv is None:
            _req(mp == B.canon_memory({'name': 'M0', 'kind': 'lru', 'cap': 131072}), f'adopted_memory_policy is null -> memory policy must be M0/LRU, got {mp}')
        else:
            _req(isinstance(sv, dict) and sv == mp, f'memory policy {mp} != source {sv}')
    pre = comp.get('point_preprocess') or {}
    _req(pre == B.PREPROCESS_FIXED, f'point_preprocess must be {B.PREPROCESS_FIXED} (deployed preprocessing)')
    if deep:
        _deep_checks(p1)
    out = dict(comp)
    out.update(_file=str(Path(path).resolve()), _sha256=hashlib.sha256(raw).hexdigest(), _confirm=rule, _p1_shas=shas)
    return out


def _deep_checks(p1):
    import torch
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
    p1, mp, pre = comp['p1'], B.canon_memory(comp['memory_policy']['value']), comp['point_preprocess']
    tag = f"components {Path(comp['_file']).name} sha {comp['_sha256'][:12]} ({comp['status']})"
    return {'e1p1': dict(runs=True, point_control='none', v183=False, write_disabled=True, policy='nav3r_zplusm_mtu3d', worker_entry=WORKER, stop_flags=[],
                         recon_fix=pre['recon_fix'],
                         p1=dict(backbone_state=p1['backbone_state']['path'], pointsem_checkpoint=p1['pointsem_checkpoint']['path'],
                                 verifier_checkpoint=p1['verifier_checkpoint']['path'], calibration_json=p1['calibration_json']['path'],
                                 tau=float(p1['tau']), minpts=int(p1['minpts']), theta_q=float(p1['theta_q_e1p1']['value']), max_proposals=int(p1['max_proposals']),
                                 persist=int(p1['persist']['value']), persist_radius_m=float(p1['persist_radius_m'])),
                         platt=dict(a=float(p1['platt']['a']), b=float(p1['platt']['b'])),
                         memory_evict=pre['memory_evict'], ptv3_conf_percentile=pre['ptv3_conf_percentile'], ptv3_overcap=pre['ptv3_overcap'], memory_policy=mp,
                         component_sha256={f'p1:{k}': v for k, v in comp['_p1_shas'].items()},
                         description=f'E1 + P1: bare MTU3D + C0 + BFIX a+b + P1 point proposals (no identity head / rule D / M1/M2) + memory policy {mp["name"]}; fixed protocol; {tag}')}


def component_map(comp, arm, spec, code_sha256):
    m = {'components_file': Path(comp['_file']).name, 'components_sha256': comp['_sha256'], 'components_status': comp['status'],
         'components_placeholder': 'true' if comp.get('placeholder') else 'false', 'arm': arm,
         'arm_spec_sha256': hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
         'value:confirm_rule': json.dumps(comp['_confirm'], sort_keys=True), 'value:bfix': 'a+b', 'value:stop_flags': json.dumps(spec['stop_flags']),
         'value:identity_head': 'none', 'value:rule_d': 'none',
         'value:theta_q': repr(float(spec['p1']['theta_q'])), 'value:platt': json.dumps(spec['platt'], sort_keys=True),
         'value:p1_constants': json.dumps(dict(tau=spec['p1']['tau'], minpts=spec['p1']['minpts'], max_proposals=spec['p1']['max_proposals'],
                                              persist=spec['p1']['persist'], persist_radius_m=spec['p1']['persist_radius_m']), sort_keys=True),
         'value:memory_policy': json.dumps(spec['memory_policy'], sort_keys=True)}
    for k, v in sorted(code_sha256.items()):
        m['code:' + k] = v
    for k, v in sorted(spec['component_sha256'].items()):
        m['component:' + k] = v
    return m


def summary(comp):
    a = derive_arms(comp)['e1p1']
    return dict(file=comp['_file'], sha256=comp['_sha256'], status=comp['status'], placeholder=bool(comp.get('placeholder')), confirm_rule=comp['_confirm'],
                stop_flags=[], theta_q_e1p1=a['p1']['theta_q'], persist=a['p1']['persist'], persist_radius_m=a['p1']['persist_radius_m'], platt=a['platt'],
                memory_policy=a['memory_policy'], p1_files={k: a['p1'][k] for k in B.P1_FILES})


if __name__ == '__main__':
    assert len(sys.argv) >= 3 and sys.argv[1] == 'check', __doc__
    sys.dont_write_bytecode = True
    c = load(sys.argv[2], deep='--deep' in sys.argv)
    print(json.dumps(summary(c), indent=1))
