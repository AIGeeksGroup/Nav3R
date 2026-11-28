"""Lead: fill the UND read-out components.json (status FINAL) from the finished redo artifacts (2026-10-07); values are
READ from their sources and every file is sha256-pinned; asserts no <FILL> remains.  The closed-loop components.json
(bare_redo_closedloop_20261007_r1) is used as the cross-check of identical values.
Usage: python fill_readout_components_v1_1.py <out components.json>"""
import hashlib, json, sys
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
D = PUB / 'bare_redo_und_readout_20261007_r1'; HD = PUB / 'bare_redo_head_20261007_r1'; P1 = PUB / 'bare_redo_p1_20261007_r1'
V = P1 / 'runs/verifier_v2_1_purity30'; M5 = PUB / 'bare_redo_m5select_20261007_r1'; CL = PUB / 'bare_redo_closedloop_20261007_r1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fp(p):
    return dict(path=str(p), sha256=sha(p))


def main():
    out = Path(sys.argv[1]); assert not out.exists(), out
    t = json.loads((D / 'components_TEMPLATE.json').read_text())
    cl = json.loads((CL / 'components.json').read_text()); assert cl['status'] == 'PRODUCTION'
    med = json.loads((HD / 'strict_median_runs_v2_detail.json').read_text()); ck = Path(med['checkpoint'])
    dec = json.loads((HD / 'dec_override/dec_override_calibration_v2.json').read_text()); th = float(dec['rule_choice']['theta'])
    cal = json.loads((V / 'calibration.json').read_text())['mtu3d_platt']; tq = float(json.loads((V / 'theta_q.json').read_text())['theta_q'])
    ev = json.loads((M5 / 'runs/mh_eval_v2_3.json').read_text()); amp = ev['adopted_memory_policy']
    # cross-check against the closed loop (same components everywhere)
    assert cl['identity_head']['checkpoint']['sha256'] == sha(ck) and cl['identity_head']['theta_D']['value'] == th
    assert cl['p1']['platt'] == dict(a=cal['a'], b=cal['b']) and cl['p1']['theta_q']['value'] == tq and cl['memory_policy']['value'] == amp
    t['status'] = 'FINAL'
    t['note'] = ('Redo components (PLAN_REDO_ZH.md s.2) FILLED 2026-10-07 by the lead (fill_readout_components_v1_1.py) from the redo packages; '
                 'every path is re-hashed by und_readout_common.load_components; fixed deployed constants unchanged; values identical to the '
                 'closed-loop components.json ' + sha(CL / 'components.json'))
    ih = t['identity_head']; ih['checkpoint'] = fp(ck); ih['theta_D'] = th; ih['theta_D_source'] = fp(HD / 'dec_override/dec_override_calibration_v2.json')
    p = t['p1']
    p['backbone_state'] = fp(P1 / 'runs/s1_ft_v2/best_backbone.pt'); p['pointsem_checkpoint'] = fp(P1 / 'runs/s1_ft_v2/best_pointsem.pt')
    p['verifier_checkpoint'] = fp(V / 'verifier_mlp_hand_ptv3.pt'); p['calibration_json'] = fp(V / 'calibration.json')
    p['platt'] = dict(a=cal['a'], b=cal['b']); p['theta_q'] = tq; p['theta_q_source'] = fp(V / 'theta_q.json')
    t['memory']['adopted'] = dict(amp); t['memory']['adopted_source'] = fp(M5 / 'runs/mh_eval_v2_3.json')
    s = json.dumps(t, indent=1); assert '<FILL' not in s, [l for l in s.splitlines() if '<FILL' in l][:5]
    out.write_text(s); print('written', out, sha(out))


if __name__ == '__main__':
    main()
