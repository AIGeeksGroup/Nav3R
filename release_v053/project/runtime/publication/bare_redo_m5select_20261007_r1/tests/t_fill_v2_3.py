"""build-m5 TEST (CPU) of m5_fill_components_v2_3.py with the OLD placeholder components and STUB build-head / build-p1 v2_1 /
stage-C files in tests/fill_v2_3/ (code path only; nothing here is a real component).  One positive fill (code_test_only
template) + three negative fills that must be refused without leaving a file: rule-D-off sensitivity theta_q file, theta_q
selected under another confirmation rule, rule-D flags from another head.  Usage: t_fill_v2_3.py"""
import json, subprocess, sys
from pathlib import Path
import torch
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_common_v2 as M  # noqa: E402
T = M.PKG / 'tests/fill_v2_3'; T.mkdir(parents=True, exist_ok=False); S = M.PKG / 'tests/v2_2'
old = json.load(open(M.PKG / 'components_OLD_PLACEHOLDER_v2_2.json')); head = old['head']['checkpoint']; hsha = old['head']['checkpoint_sha256']
(T / 'median_detail_STUB.json').write_text(json.dumps(dict(checkpoint=head, checkpoint_sha256=hsha, median_run='OLD_s_q_mlp_s42_STUB')))
(T / 'dec_override_STUB.json').write_text(json.dumps(dict(rule_choice=dict(theta=-54.21), inputs=dict(head_checkpoint_sha256=hsha))))
rows_dir = str(T / 'rows_m5t09_v2_1_STUB')
v = torch.load(old['p1']['verifier_checkpoint'], map_location='cpu', weights_only=False); v['rows_dir'] = rows_dir; torch.save(v, T / 'verifier_STUB.pt')


def flags(name, hs):
    f = T / name; f.write_text(json.dumps(dict(provenance=dict(schema='nav3r-p1v2_1-rule-d-flags/v1', head_checkpoint_sha256=hs, theta_d=-54.21, rule_d_disabled=False))) + '\n'); return f


fl = flags('rule_d_flags_STUB.jsonl', hsha); fl_bad = flags('rule_d_flags_otherhead_STUB.jsonl', '0' * 64)
oc = S / 'stub_bare_outcomes_C0.json'


def tq(name, theta=0.8, rule='C0', fl_=fl, sens=False):
    d = dict(theta_q=theta, grids={}, args=dict(verifier=str(T / 'verifier_STUB.pt'), calibration=old['p1']['calibration_json'], expected_confirm_rule=rule, success_key='success_010m'),
             outcomes=dict(path=str(oc), sha256=M.sha256_file(oc), confirm_rule=dict(name='C0', prm=None, adopted=rule)),
             rule_d=dict(path=str(fl_), sha256=M.sha256_file(fl_), provenance=json.loads(open(fl_).readline())['provenance'], used=not sens))
    if sens:
        d['sensitivity_rule_d_off'] = dict(theta=0.8)
    (T / name).write_text(json.dumps(d)); return T / name


def template(name, tqf, flf):
    c = json.load(open(M.PKG / 'components_NEW_TEMPLATE_v2_3.json')); c['use'] = 'code_test_only'; c['label'] = 'TEST_TEMPLATE_v2_3 (stubs)'
    c['theta_D']['source'] = str(T / 'dec_override_STUB.json')
    c['p1'].update(backbone_state=old['p1']['backbone_state'], pointsem_checkpoint=old['p1']['pointsem_checkpoint'], verifier_checkpoint=str(T / 'verifier_STUB.pt'),
                   calibration_json=old['p1']['calibration_json'], theta_q_source=str(tqf))
    c['p1_v2_1'].update(rule_d_flags=str(flf), rows_dir=rows_dir)
    c['confirm_rule']['source'] = old['confirm_rule']['source']; c['bare_outcomes']['path'] = str(oc); c['gt'] = old['gt']
    (T / name).write_text(json.dumps(c, indent=1)); return T / name


cases = dict(ok=template('tmpl_ok.json', tq('theta_q_ok.json'), fl),
             sensitivity=template('tmpl_sens.json', tq('theta_q_sens.json', theta=None, sens=True), fl),
             other_rule=template('tmpl_rule.json', tq('theta_q_rule.json', rule='radius(2.0)'), fl),
             other_head=template('tmpl_head.json', tq('theta_q_head.json', fl_=fl_bad), fl_bad))
res = {}
for k, t in cases.items():
    out = T / f'components_{k}.json'
    p = subprocess.run([sys.executable, str(M.PKG / 'm5_fill_components_v2_3.py'), '--template', str(t), '--out', str(out), '--median-detail', str(T / 'median_detail_STUB.json')],
                       capture_output=True, text=True)
    res[k] = dict(exit=p.returncode, written=out.exists(), last=(p.stderr.strip().splitlines() or p.stdout.strip().splitlines() or [''])[-1][:200])
ok = res['ok']['exit'] == 0 and res['ok']['written'] and all(res[k]['exit'] != 0 and not res[k]['written'] for k in ('sensitivity', 'other_rule', 'other_head'))
res['PASS'] = ok
json.dump(res, open(M.PKG / 'tests/t_fill_v2_3.json', 'w'), indent=1); print(json.dumps(res, indent=1))
