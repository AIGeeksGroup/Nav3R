"""build-m5 v2_3 of m5_fill_components_v2_2.py: the P1 artifacts come from build-p1 v2_1 (run_p1v2_chain_v2_1.sh outputs,
README_P1V2_v2_1_ZH.md): runs/verifier_v2_1_purity30/{verifier_mlp_hand_ptv3.pt, calibration.json {mtu3d_platt}, theta_q.json
{theta_q, args, outcomes, rule_d}} and runs/rule_d_flags_v2_1.jsonl; S1 stays runs/s1_ft_v2/best_{backbone,pointsem}.pt.
Fills components_NEW_TEMPLATE_v2_3.json -> components_NEW.json (refuses to overwrite) and checks, beyond m5_common_v2 /
m5_common_v2_2 validation (theta_q / Platt / verifier consistency, confirm rule, bare outcomes, 600 identities):
  theta_q.json is the production selection (theta_q not null; not the rule-D-off sensitivity file; rule_d.used);
  its rule-D flags file == components.p1_v2_1.rule_d_flags (path + sha) and were computed with THIS head (sha) and THIS theta_D;
  its bare outcomes == components.bare_outcomes (sha) and its confirm rule == components.confirm_rule.adopted;
  its success key == components.nav.success_key; the verifier was trained on components.p1_v2_1.rows_dir.
A code_test_only template (tests) is filled the same way and validated with allow_code_test.  numpy + torch (verifier read).
Usage: m5_fill_components_v2_3.py [--template T] [--out F] [--median-detail F] [--allow-rule-d-off]
"""
import argparse, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402
import m5_common_v2_2 as M2  # noqa: E402

HEAD_PKG = M.P / 'bare_redo_head_20261007_r1'


def same_file(a, b):
    return Path(a).resolve() == Path(b).resolve()


def check_p1_v2_1(c):
    tq = json.load(open(c['p1']['theta_q_source'])); p = c['p1_v2_1']; errs = []
    if tq.get('theta_q') is None or 'sensitivity_rule_d_off' in tq:
        errs.append('theta_q source is not the production selection (theta_q null / rule-D-off sensitivity)')
    rd = tq.get('rule_d') or {}
    if not rd.get('used') or not rd.get('path') or not same_file(rd['path'], p['rule_d_flags']) or rd.get('sha256') != p['rule_d_flags_sha256']:
        errs.append('theta_q was not selected with the pinned rule-D flags file')
    rp = rd.get('provenance') or {}
    if rp.get('head_checkpoint_sha256') != c['head']['checkpoint_sha256']:
        errs.append('rule-D flags were computed with another head checkpoint')
    td = c['theta_D']
    if bool(rp.get('rule_d_disabled')) != bool(td.get('rule_d_disabled')) or (not td.get('rule_d_disabled') and float(rp.get('theta_d')) != float(td['value'])):
        errs.append(f'rule-D flags theta_d {rp.get("theta_d")!r} != components theta_D {td["value"]!r}')
    oc = tq.get('outcomes') or {}
    if oc.get('sha256') != c['bare_outcomes']['path_sha256'] or (oc.get('confirm_rule') or {}).get('adopted') != c['confirm_rule']['adopted']:
        errs.append('theta_q was selected with other bare outcomes / another confirmation rule')
    if tq['args'].get('expected_confirm_rule') != c['confirm_rule']['adopted'] or tq['args'].get('success_key') != c['nav']['success_key']:
        errs.append('theta_q expected_confirm_rule / success_key differ from components')
    import torch
    v = torch.load(c['p1']['verifier_checkpoint'], map_location='cpu', weights_only=False)
    if not v.get('rows_dir') or not same_file(v['rows_dir'], p['rows_dir']):
        errs.append(f'verifier was trained on {v.get("rows_dir")!r}, not {p["rows_dir"]}')
    if errs:
        raise RuntimeError('; '.join(errs))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--template', default=str(M.PKG / 'components_NEW_TEMPLATE_v2_3.json'))
    ap.add_argument('--out', default=str(M.PKG / 'components_NEW.json')); ap.add_argument('--median-detail', default=str(HEAD_PKG / 'strict_median_runs_v2_detail.json'))
    ap.add_argument('--allow-rule-d-off', action='store_true')
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    c = json.load(open(a.template)); test = c['use'] == 'code_test_only'; assert c['use'] in ('selection', 'code_test_only')
    if test:
        M.require_test_out(c, out)
    med = json.load(open(a.median_detail)); ck = med['checkpoint']
    if M.sha256_file(ck) != med['checkpoint_sha256']:
        raise SystemExit('median-seed checkpoint changed since median_seed_v2')
    c['head']['checkpoint'] = ck; c['head']['checkpoint_sha256'] = med['checkpoint_sha256']; c['head']['source'] = a.median_detail
    c['head']['source_median_run'] = str(med.get('median_run') or 'n/a')
    td = c['theta_D']; src = json.load(open(td['source'])); td['source_sha256'] = M.sha256_file(td['source'])
    theta = src['rule_choice']['theta']
    if theta is None:
        if not a.allow_rule_d_off:
            raise SystemExit('dec_override rule selected no theta_D on selection; rule D off needs user approval (--allow-rule-d-off)')
        td['value'] = None; td['rule_d_disabled'] = True
    else:
        td['value'] = float(theta); td['rule_d_disabled'] = False
    p1 = c['p1']
    for k in ('backbone_state', 'pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json', 'theta_q_source'):
        p1[k + '_sha256'] = M.sha256_file(p1[k])
    tqj = json.load(open(p1['theta_q_source']))
    if tqj.get('theta_q') is None or 'sensitivity_rule_d_off' in tqj:
        raise SystemExit('theta_q source is the rule-D-off sensitivity output / has theta_q null: not selectable')
    p1['theta_q'] = float(tqj['theta_q'])
    c['p1_v2_1']['rule_d_flags_sha256'] = M.sha256_file(c['p1_v2_1']['rule_d_flags'])
    cr = c['confirm_rule']; cs = json.load(open(cr['source']))
    if cs.get('ok') is not True:
        raise SystemExit('confirm_select.json is not a completed selection')
    cr['adopted'] = cs['choice']['adopted']; cr['source_sha256'] = M.sha256_file(cr['source'])
    c['bare_outcomes']['path_sha256'] = M.sha256_file(c['bare_outcomes']['path'])
    out.write_text(json.dumps(c, indent=1) + '\n')
    try:
        comp = M2.load_components_v2_2(out, allow_code_test=test); M2.load_bare_outcomes(comp); check_p1_v2_1(comp)
    except BaseException:
        out.unlink(); raise
    print(json.dumps(dict(written=str(out), sha256=comp['_sha256'], use=comp['use'], head=ck, theta_D=td['value'], theta_q=p1['theta_q'], confirm_rule=cr['adopted']), indent=1))


if __name__ == '__main__':
    main()
