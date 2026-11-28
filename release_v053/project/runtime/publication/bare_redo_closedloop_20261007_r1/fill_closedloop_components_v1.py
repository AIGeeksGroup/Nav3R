"""Lead: fill the closed-loop components.json (PRODUCTION) from the finished train-side artifacts (2026-10-07).
Every value is READ from its source file (no hand-typed numbers) and every file is sha256-pinned.
Usage: python fill_closedloop_components_v1.py <out components.json>"""
import hashlib, json, sys, time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
CL = PUB / 'bare_redo_closedloop_20261007_r1'; CS = PUB / 'bare_redo_confirm_select_20261007_r1'; HD = PUB / 'bare_redo_head_20261007_r1'
P1 = PUB / 'bare_redo_p1_20261007_r1'; M5 = PUB / 'bare_redo_m5select_20261007_r1'; V = P1 / 'runs/verifier_v2_1_purity30'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ptr(obj, pointer):
    for k in pointer.split('.'):
        obj = obj[k]
    return obj


def main():
    out = Path(sys.argv[1]); assert not out.exists(), out
    t = json.loads((CL / 'components_TEMPLATE_v1_1.json').read_text())
    cs = json.loads((CS / 'confirm_select.json').read_text()); sp = json.loads((CS / 'stop_params.json').read_text())
    assert cs['ok'] and cs['choice']['adopted'] == 'C0' and sp['confirm_rule']['adopted'] == 'C0'
    t['status'] = 'PRODUCTION'; t['placeholder'] = False; t['filled_by'] = 'lead (fill_closedloop_components_v1.py)'
    t['filled_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    t['notes'] = 'redo 2026-10-07: C0 kept (stage C CI gate failed), M1/M2 train-selected, head s777, theta_D p60, S1 v2 gate passed, verifier v2_1 (rule-D theta_q), M5t09 re-adopted on train TA'
    t['confirm_rule'] = dict(value={'name': 'C0'}, source=dict(path=str(CS / 'confirm_select.json'), sha256=sha(CS / 'confirm_select.json'), pointer='choice.adopted',
                                                           grid_module=dict(path=str(CS / 'cf_confirm_eval_v2_2.py'), sha256=sha(CS / 'cf_confirm_eval_v2_2.py'))))
    t['stop_flags_head_arms'] = dict(value=list(sp['runner_stop_flags']),
                                     source=dict(path=str(CS / 'stop_params.json'), sha256=sha(CS / 'stop_params.json'), pointer='runner_stop_flags',
                                                 producer=dict(path=str(CS / 'select_stop_params_v2_2.py'), sha256=sha(CS / 'select_stop_params_v2_2.py'))))
    med = json.loads((HD / 'strict_median_runs_v2_detail.json').read_text())
    ck = Path(ptr(med, 'checkpoint')); assert ck.name == 'best_head.pt' and 's_q_mlp_s777' in str(ck)
    dec = json.loads((HD / 'dec_override/dec_override_calibration_v2.json').read_text()); th = ptr(dec, 'rule_choice.theta'); assert th is not None
    ih = t['identity_head']
    ih['checkpoint'] = dict(path=str(ck), sha256=sha(ck))
    ih['checkpoint_source'] = dict(path=str(HD / 'strict_median_runs_v2_detail.json'), sha256=sha(HD / 'strict_median_runs_v2_detail.json'), pointer='checkpoint')
    ih['theta_D'] = dict(value=float(th), source=dict(path=str(HD / 'dec_override/dec_override_calibration_v2.json'),
                                                     sha256=sha(HD / 'dec_override/dec_override_calibration_v2.json'), pointer='rule_choice.theta'))
    cal = json.loads((V / 'calibration.json').read_text()); tq = json.loads((V / 'theta_q.json').read_text())
    mp = cal.get('mtu3d_platt') or cal
    p = t['p1']
    for k, f in (('backbone_state', P1 / 'runs/s1_ft_v2/best_backbone.pt'), ('pointsem_checkpoint', P1 / 'runs/s1_ft_v2/best_pointsem.pt'),
                 ('verifier_checkpoint', V / 'verifier_mlp_hand_ptv3.pt'), ('calibration_json', V / 'calibration.json')):
        p[k] = dict(path=str(f), sha256=sha(f))
    p['platt'] = dict(a=mp['a'], b=mp['b'])
    p['theta_q'] = dict(value=float(tq['theta_q']), source=dict(path=str(V / 'theta_q.json'), sha256=sha(V / 'theta_q.json'), pointer='theta_q'))
    ev = json.loads((M5 / 'runs/mh_eval_v2_3.json').read_text()); amp = ev['adopted_memory_policy']; assert amp and amp['name'] == 'M5t09'
    t['memory_policy'] = dict(value=dict(amp), source=dict(path=str(M5 / 'runs/mh_eval_v2_3.json'), sha256=sha(M5 / 'runs/mh_eval_v2_3.json'), pointer='adopted_memory_policy'))
    out.write_text(json.dumps(t, indent=1))
    print(json.dumps(dict(confirm=t['confirm_rule']['value'], flags=t['stop_flags_head_arms']['value'], head=str(ck), theta_D=th,
                          platt=p['platt'], theta_q=p['theta_q']['value'], memory=amp, sha=sha(out)), indent=1))


if __name__ == '__main__':
    main()
