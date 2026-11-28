"""REDO (ADDENDUM_4, review-redo RISK-4): per-episode bare (E1) outcome under the ADOPTED confirmation rule C, offline-exact
via cf_confirm_eval_v2_2.replay on the train600 capture records.  Consumers (P1 theta_q counterfactual, M5 nav-proxy gate)
read this file instead of the records' success_010m (= C0 outcome), so their rescued/broken counts refer to the bare
trajectory that the deployed rule would actually produce.  No selection happens here.
Output schema 'nav3r-redo-bare-outcomes-C/v1': {confirm_rule:{name,prm,adopted}, confirm_select_sha256, load, n,
episodes:{identity:{stop, dtg, path, cf_step, success_010m, stop025, spl_010m, mtu3d025}}} for ALL 600 train600 episodes.
Usage: export_outcomes_C_v1.py <confirm_select.json> <out.json> [--partial]  (--partial: code tests only)"""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_confirm_eval_v2_2 as cf  # noqa: E402


def main():
    cs_path, out_path = sys.argv[1], sys.argv[2]
    cs = json.loads(Path(cs_path).read_text())
    assert cs.get('ok') and cs['mode'] == 'select', 'confirm_select.json must be a successful select run'
    names = {cf.vname(n, p): (n, p) for n, p in cf.GRID}
    adopted = cs['choice']['adopted']; name, prm = names[adopted]
    partial = '--partial' in sys.argv
    recs, load_info = cf.load_records('runs/cap_train_chunk*', partial=partial)
    assert partial or load_info == cs['load'], ('record set differs from the confirm-select run', load_info, cs['load'])
    g, mf = cf.make_rule(name, prm)
    eps = {}
    for k, r in sorted(recs.items()):
        o, e, _ = cf.replay(r, g, mf, identity=False)
        assert not e, (k[:12], e)
        m = cf.metrics(o, float(r['initial_dtg_m']))
        if o['cf_step'] is None:  # unchanged episode: must equal the recorded C0 outcome exactly
            assert m['std'] == float(r['success_010m']) and abs(m['spl'] - float(r['spl_010m'])) < 1e-6, k[:12]
        eps[k] = dict(stop=o['stop'], dtg=o['dtg'], path=o['path'], cf_step=o['cf_step'], success_010m=m['std'], stop025=m['stop025'],
                      spl_010m=m['spl'], mtu3d025=m['mtu3d025'])
    assert partial or len(eps) == 600
    out = dict(schema='nav3r-redo-bare-outcomes-C/v1', confirm_rule=dict(name=name, prm=prm, adopted=adopted),
               confirm_select_sha256=hashlib.sha256(Path(cs_path).read_bytes()).hexdigest(), load=load_info, n=len(eps),
               changed_vs_C0=sum(v['cf_step'] is not None for v in eps.values()), episodes=eps)
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'episodes'}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
