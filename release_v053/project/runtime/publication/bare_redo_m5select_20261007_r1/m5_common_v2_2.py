"""build-m5 v2_2 additions to m5_common_v2.py (imported, unchanged): the bare episode OUTCOME of the navigation proxy comes from
the stage-C confirmation-rule selection (review RISK-4), not from the capture record (which is the C0 outcome).
* components.json gains two sha-pinned sections (the v2 loader ignores them; it only refuses nulls):
    confirm_rule  = {adopted: <variant label of confirm_select.json choice.adopted, e.g. 'C0', 'radius(2.0)', 'memid'>,
                     source: confirm_select.json, source_sha256}
    bare_outcomes = {path: bare_outcomes_C.json, path_sha256}
* load_components_v2_2: v2 checks + both shas + confirm_select.json ok and choice.adopted == confirm_rule.adopted.
* load_bare_outcomes: schema 'nav3r-redo-bare-outcomes-C/v1'; its confirm_rule {name, prm, adopted} must equal the
  components' rule (adopted label and vname(name, prm)); its confirm_select_sha256 must equal the pinned confirm_select;
  it must cover EVERY identity of selection_train600.json (missing identity -> hard error).
"""
import json, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402

OUTCOMES_SCHEMA = 'nav3r-redo-bare-outcomes-C/v1'
# nav-proxy success key (components.nav.success_key) -> bare_outcomes_C episode field
OUTCOME_FIELD = {'success_010m': 'success_010m', 'success_025m': 'stop025'}
OUTCOME_KEYS = ('stop', 'dtg', 'path', 'cf_step', 'success_010m', 'stop025', 'spl_010m', 'mtu3d025')


def vname(name, prm):
    """verbatim cf_confirm_eval_v2_1.vname (bare_redo_confirm_select_20261007_r1): variant label of (name, prm)."""
    return name if prm is None and name in ('C0', 'memid') else f'{name}({"inf" if prm is None else prm})'


def load_components_v2_2(path, allow_code_test=False):
    comp = M.load_components(path, allow_code_test=allow_code_test)
    for sec, key in (('confirm_rule', 'source'), ('bare_outcomes', 'path')):
        if sec not in comp or key not in comp[sec]:
            raise RuntimeError(f'components lack {sec}.{key} (v2_2 format required)')
        f = comp[sec][key]; want = comp[sec][key + '_sha256']
        if not Path(f).is_file() or M.sha256_file(f) != want:
            raise RuntimeError(f'{sec}.{key}: missing or sha mismatch ({f})')
    cs = json.load(open(comp['confirm_rule']['source']))
    if cs.get('ok') is not True or 'choice' not in cs:
        raise RuntimeError('confirm_select.json is not a completed selection (ok/choice missing)')
    if cs['choice']['adopted'] != comp['confirm_rule']['adopted']:
        raise RuntimeError(f'confirm_rule.adopted {comp["confirm_rule"]["adopted"]!r} != confirm_select choice {cs["choice"]["adopted"]!r}')
    return comp


def load_bare_outcomes(comp, outcomes_path=None, confirm_select_path=None):
    """episodes {identity: outcome} of the adopted confirmation rule; all checks of RISK-4 (see module docstring).
    outcomes_path / confirm_select_path: TEST override (code-test components only), checked the same way."""
    if (outcomes_path or confirm_select_path) and comp['use'] == 'selection':
        raise RuntimeError('outcome overrides are refused with selection components')
    op = outcomes_path or comp['bare_outcomes']['path']; cp = confirm_select_path or comp['confirm_rule']['source']
    adopted = json.load(open(cp))['choice']['adopted'] if confirm_select_path else comp['confirm_rule']['adopted']
    o = json.load(open(op))
    if o.get('schema') != OUTCOMES_SCHEMA:
        raise RuntimeError(f'bare outcomes schema {o.get("schema")!r}')
    r = o['confirm_rule']
    if r.get('adopted') != adopted or vname(r['name'], r.get('prm')) != adopted:
        raise RuntimeError(f'bare outcomes rule {r} != components rule {adopted!r}')
    if o.get('confirm_select_sha256') != M.sha256_file(cp):
        raise RuntimeError('bare outcomes were produced from another confirm_select.json')
    sel = [e['identity_sha256'] for e in json.load(open(comp['capture']['selection_file']))['episodes']]
    missing = [i for i in sel if i not in o['episodes']]
    if missing:
        raise RuntimeError(f'{len(missing)} train600 identities missing from bare outcomes (e.g. {missing[0][:12]})')
    for i in sel:
        bad = [k for k in OUTCOME_KEYS if k not in o['episodes'][i]]
        if bad:
            raise RuntimeError(f'outcome of {i[:12]} lacks {bad}')
    return dict(episodes=o['episodes'], adopted=adopted, path=str(Path(op).resolve()), sha256=M.sha256_file(op),
                confirm_select=str(Path(cp).resolve()), confirm_select_sha256=M.sha256_file(cp), test_override=bool(outcomes_path or confirm_select_path))
