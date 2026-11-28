"""MINOR-1 tests of components_v1_1 (no torch, deep=False): synthetic PRODUCTION components whose component FILES are the real
OLD placeholder files (sha-checked) and whose SOURCE artifacts are synthetic jsons in a /dev/shm temp dir (removed at the end).
Cases: happy path; every null source -> error (confirm choice.adopted, stop flags, theta_q, checkpoint_source); theta_D
rule_choice.theta null -> error (rule D off needs approval); adopted_memory_policy null -> passes only with the M0/LRU spec;
wrong confirm mapping / producer name / stop_params confirm_rule / pointer -> error.  The grid module is a stand-in named
cf_confirm_eval_v2_2.py with the GRID / vname of cf_confirm_eval_v2_1 (the real v2_2 is pinned by sha in production).
Usage: tests/test_components_null_v1_1.py   (exit 0 = all cases behave as expected)"""
import copy, hashlib, json, os, shutil, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
T = Path(__file__).resolve().parent; P = T.parent
sys.path.insert(0, str(P))
import components_v1_1 as CV  # noqa: E402

GRID_SRC = '''GRID = ([('C0', None)] + [('radius', r) for r in (1.5, 2.0, 3.0, 4.0, None)] + [('box', d) for d in (0.0, 0.25, 0.5)]
        + [('overlap', d) for d in (0.0, 0.25, 0.5)] + [('halfdiag', k) for k in (1.0, 1.5, 2.0, 3.0)] + [('memid', None)])


def vname(name, prm):
    return name if prm is None and name in ('C0', 'memid') else f'{name}({"inf" if prm is None else prm})'
'''


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    old = json.loads((P / 'components_OLDPLACEHOLDER.json').read_text())
    d = Path(tempfile.mkdtemp(prefix='nav3r_redo_cl_nulltest_', dir='/dev/shm'))
    res = {}
    try:
        def wj(name, obj):
            p = d / name; p.write_text(json.dumps(obj)); return dict(path=str(p), sha256=sha(p))
        (d / 'cf_confirm_eval_v2_2.py').write_text(GRID_SRC); gm = dict(path=str(d / 'cf_confirm_eval_v2_2.py'), sha256=sha(d / 'cf_confirm_eval_v2_2.py'))
        (d / 'select_stop_params_v2_2.py').write_text('# stand-in producer\n'); prod = dict(path=str(d / 'select_stop_params_v2_2.py'), sha256=sha(d / 'select_stop_params_v2_2.py'))
        flags = old['stop_flags_head_arms']['value']

        def base(adopted='radius(2.0)', rule=None, stop_rule=None, flags_src=flags, theta=-54.21, tq=0.8, mem_src='M5t09', mem_val=None, ckpt_src='ok'):
            c = copy.deepcopy(old); c['status'] = 'PRODUCTION'; c['placeholder'] = False
            c['confirm_rule'] = dict(value=rule or {'name': 'radius', 'prm': 2.0}, source=dict(wj('confirm_select.json', {'choice': {'adopted': adopted}}), pointer='choice.adopted', grid_module=gm))
            c['stop_flags_head_arms']['source'] = dict(wj('stop_params.json', {'runner_stop_flags': flags_src, 'confirm_rule': stop_rule or {'name': 'radius', 'prm': 2.0, 'adopted': 'radius(2.0)'}}),
                                                       pointer='runner_stop_flags', producer=prod)
            c['identity_head']['theta_D'] = dict(value=-54.21, source=dict(wj('dec_override_calibration_v2.json', {'rule_choice': {'theta': theta}}), pointer='rule_choice.theta'))
            hp = c['identity_head']['checkpoint']['path']
            c['identity_head']['checkpoint_source'] = dict(wj('strict_median_runs_v2_detail.json', {'checkpoint': hp if ckpt_src == 'ok' else None}), pointer='checkpoint')
            c['p1']['theta_q'] = dict(value=0.8, source=dict(wj('theta_q.json', {'theta_q': tq}), pointer='theta_q'))
            mspec = None if mem_src is None else dict(CV._policy_specs()[mem_src], name=mem_src)
            c['memory_policy'] = dict(value=mem_val or dict(CV._policy_specs()['M5t09'], name='M5t09'), source=dict(wj('mh_eval_v2_1.json', {'adopted_memory_policy': mspec}), pointer='adopted_memory_policy'))
            return c

        def case(name, comp, expect_ok, needle=None):
            p = d / f'components_{name}.json'; p.write_text(json.dumps(comp))
            try:
                CV.load(p, deep=False); ok, msg = True, ''
            except CV.ComponentError as e:
                ok, msg = False, str(e)
            good = (ok == expect_ok) and (needle is None or needle in msg)
            res[name] = dict(loaded=ok, expected=expect_ok, pass_=good, msg=msg[:200])

        case('happy_path', base(), True)
        case('confirm_adopted_null', base(adopted=None), False, 'is null')
        case('confirm_adopted_mismatch', base(adopted='box(0.25)'), False, 'confirm_rule')
        case('confirm_adopted_C0', base(adopted='C0', rule={'name': 'C0'}, stop_rule={'name': 'C0', 'prm': None, 'adopted': 'C0'}), True)
        case('confirm_adopted_radius_inf', base(adopted='radius(inf)', rule={'name': 'radius', 'prm': None}, stop_rule={'name': 'radius', 'prm': None, 'adopted': 'radius(inf)'}), True)
        case('stop_flags_null', base(flags_src=None), False, 'is null')
        case('stop_params_rule_mismatch', base(stop_rule={'name': 'C0', 'prm': None, 'adopted': 'C0'}), False, 'selected under confirm rule')
        case('theta_D_null', base(theta=None), False, 'rule D off')
        case('theta_q_null', base(tq=None), False, 'is null')
        case('checkpoint_source_null', base(ckpt_src=None), False, 'is null')
        case('memory_null_with_M5t09', base(mem_src=None), False, 'M0/LRU')
        case('memory_null_with_M0', base(mem_src=None, mem_val=dict(CV._policy_specs()['M0'], name='M0')), True)
        c = base(); c['stop_flags_head_arms']['source']['producer'] = gm
        case('producer_wrong_name', c, False, 'producer')
        c = base(); c['p1']['theta_q']['source'] = dict(wj('theta_q.json', {'theta_q': 0.8, 'theta_q_alt': 0.8}), pointer='theta_q_alt')
        case('theta_q_wrong_pointer', c, False, 'PRODUCTION source must be')
    finally:
        shutil.rmtree(d, ignore_errors=True)
    allok = all(v['pass_'] for v in res.values())
    print(json.dumps(dict(ok=allok, cases=res), indent=1))
    (T / 'components_null_result_v1_1.json').write_text(json.dumps(dict(ok=allok, cases=res), indent=1))
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
