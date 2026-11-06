"""v2_2 of m5_fill_components_v1.py (review RISK-4): additionally fills confirm_rule (stage-C confirm_select.json choice.adopted +
sha) and bare_outcomes (bare_outcomes_C.json sha) and validates with m5_common_v2_2 (rule equality, all 600 identities).
--- v1 docstring ---
build-m5: fill components_NEW_TEMPLATE.json from the FINISHED new components -> components_NEW.json (refuses to overwrite).
  head      build-head strict_median_runs_v2_detail.json: median-seed checkpoint (+ its recorded sha, re-verified)
  theta_D   build-head dec_override/dec_override_calibration_v2.json rule_choice.theta (full float, no rounding); if the
            preregistered rule selects nothing, --allow-rule-d-off writes rule_d_disabled=true / value=null (else refuse)
  P1        build-p1 runs/s1_ft_v2/best_{backbone,pointsem}.pt, runs/verifier_v2_purity30/{verifier_mlp_hand_ptv3.pt,
            calibration.json, theta_q.json}; theta_q = theta_q.json 'theta_q'
  GT        build-gt gt_clouds/train + out (paths only; must exist)
Every path / value / sha is then re-checked by m5_common_v2.load_components (also: theta_D calibrated for this head, theta_q
selected with this verifier + calibration).  numpy env.
Usage: m5_fill_components_v2_2.py [--template T] [--out components_NEW.json] [--median-detail F] [--allow-rule-d-off]
"""
import argparse, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402
import m5_common_v2_2 as M2  # noqa: E402

HEAD_PKG = M.P / 'bare_redo_head_20261007_r1'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--template', default=str(M.PKG / 'components_NEW_TEMPLATE_v2_2.json'))
    ap.add_argument('--out', default=str(M.PKG / 'components_NEW.json')); ap.add_argument('--median-detail', default=str(HEAD_PKG / 'strict_median_runs_v2_detail.json'))
    ap.add_argument('--allow-rule-d-off', action='store_true')
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    c = json.load(open(a.template)); assert c['use'] == 'selection'
    med = json.load(open(a.median_detail)); ck = med['checkpoint']
    if M.sha256_file(ck) != med['checkpoint_sha256']:
        raise SystemExit('median-seed checkpoint changed since median_seed_v2')
    c['head']['checkpoint'] = ck; c['head']['checkpoint_sha256'] = med['checkpoint_sha256']; c['head']['source'] = a.median_detail
    c['head']['source_median_run'] = str(med.get('median_run') or 'n/a')
    td = c['theta_D']; src = json.load(open(td['source'])); td['source_sha256'] = M.sha256_file(td['source'])
    theta = src['rule_choice']['theta']
    if theta is None:
        if not a.allow_rule_d_off:
            raise SystemExit('dec_override rule selected no theta_D on selection; pass --allow-rule-d-off to run with rule D disabled (recorded)')
        td['value'] = None; td['rule_d_disabled'] = True
    else:
        td['value'] = float(theta); td['rule_d_disabled'] = False
    p1 = c['p1']
    for k in ('backbone_state', 'pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json', 'theta_q_source'):
        p1[k + '_sha256'] = M.sha256_file(p1[k])
    p1['theta_q'] = float(json.load(open(p1['theta_q_source']))['theta_q'])
    cr = c['confirm_rule']; cs = json.load(open(cr['source']))
    if cs.get('ok') is not True:
        raise SystemExit('confirm_select.json is not a completed selection')
    cr['adopted'] = cs['choice']['adopted']; cr['source_sha256'] = M.sha256_file(cr['source'])
    c['bare_outcomes']['path_sha256'] = M.sha256_file(c['bare_outcomes']['path'])
    out.write_text(json.dumps(c, indent=1) + '\n')
    try:
        comp = M2.load_components_v2_2(out); M2.load_bare_outcomes(comp)
    except Exception:
        out.unlink(); raise
    print(json.dumps(dict(written=str(out), sha256=comp['_sha256'], head=ck, theta_D=td['value'], theta_q=p1['theta_q'], confirm_rule=cr['adopted']), indent=1))


if __name__ == '__main__':
    main()
