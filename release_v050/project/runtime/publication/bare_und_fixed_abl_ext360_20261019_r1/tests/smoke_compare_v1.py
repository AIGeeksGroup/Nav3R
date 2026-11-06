"""Engineering smoke comparison (never analysed): for every arms/smoke_<arm>_r1, the deployment rows vs the published replay and vs
the smoke nav3r_repro rows of the same decisions -> shows that each control acts.  Usage: smoke_compare_v1.py OUT_JSON"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
PUBR = H.parent / 'bare_understanding_actual_clusters_ext360_20261011_r1/replay_full_r1/merged/deployment.jsonl'


def rows(p):
    return {(r['identity'], r['decision']): r for r in (json.loads(l) for l in open(p) if l.strip())}


def win(r):
    w = r.get('winner')
    return None if w is None else (int(w['n']), round(float(w['q']), 4), [round(float(x), 3) for x in w['center_habitat']])


def main():
    out = Path(sys.argv[1]).resolve(); assert H in out.parents and not out.exists()
    pub = rows(PUBR); rep = None; res = {}
    arms = sorted(p for p in (H / 'arms').glob('smoke_*_r1') if (p / 'status.json').exists())
    for d in arms:
        if 'nav3r_repro' in d.name:
            rep = rows(d / 'replay/merged/deployment.jsonl')
    for d in arms:
        st = json.loads((d / 'status.json').read_text()); arm = st['arm']
        if st['stage'] != 'complete':
            res[arm] = dict(stage=st['stage'], error=(st.get('error') or '')[-400:]); continue
        r = rows(d / 'replay/merged/deployment.jsonl'); keys = sorted(r)
        e = dict(stage='complete', decisions=len(keys), reasons=dict(collections.Counter(x['audit'].get('reason') for x in r.values())),
                 point_selected=sum(x['point_selected'] for x in r.values()), winners=sum(x['winner'] is not None for x in r.values()))
        e['winner_equal_published'] = sum(win(r[k]) == win(pub[k]) for k in keys); e['point_selected_equal_published'] = sum(r[k]['point_selected'] == pub[k]['point_selected'] for k in keys)
        e['audit_equal_published'] = sum(r[k]['audit'] == pub[k]['audit'] for k in keys)
        if rep is not None:
            e['winner_equal_repro'] = sum(win(r[k]) == win(rep[k]) for k in keys)
            e['p_max_mean_arm_vs_repro'] = [float(np.mean([r[k]['audit'].get('p_max', np.nan) for k in keys])), float(np.mean([rep[k]['audit'].get('p_max', np.nan) for k in keys]))]
            e['n_proposals_arm_vs_repro'] = [int(sum(r[k]['audit'].get('n_proposals', 0) for k in keys)), int(sum(rep[k]['audit'].get('n_proposals', 0) for k in keys))]
        ai = [x['arm_info'] for x in r.values()]
        if arm.startswith('ws'):
            e['donors'] = sorted({(a['ws_donor']['donor_scene'], a['ws_donor']['donor_identity'][:10]) for a in ai})
            e['encode_decision_differs_from_decision'] = sum(x['arm_info']['encode_decision'] != x['decision'] for x in r.values())
        if arm == 'coord':
            e['coord_changed_fraction_min'] = min(a['coord_control']['coordinate_changed_fraction'] for a in ai); e['nn_dmax_max'] = max(a['nn_dmax'] for a in ai)
        if arm == 'raw':
            e['raw_points'] = [a['raw_points'] for a in ai]; e['raw_stats_last'] = ai[-1]['raw_stats']; e['raw_protected'] = [a['raw_protected'] for a in ai]
            e['raw_encode_decision'] = [a['raw_encode_decision'] for a in ai]
        if arm in ('ptv3z', 'fshuf'):
            e['p1_control'] = ai[0].get('p1_control')
        sc = d / 'scores/summary.json'
        if sc.exists():
            s = json.loads(sc.read_text()); c = s['radii']['0.1']['category']['overlap']
            e['smoke_score'] = dict(states=s['states'], visible=s['visible'], point_selected=s['point_selected'], baseline=c['baseline'], point=c['point'])
        res[arm] = e
    out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
