"""verifier v3: print markdown tables from a v3_crossfit results.json (report helper, read-only).  Usage: v3_tables.py RESULTS_JSON"""
import json, sys

r = json.load(open(sys.argv[1]))


def f(x, nd=3):
    return '-' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


print('## header'); print(json.dumps(r['header']))
print('\n| arm | AUROC | AUROC idx>=4 | P@R0.5 | P@R0.8 | top1 pure | FA q>=0.6 | plain cell | plain resc/brok/net | plain prec | nested resc/brok/net | nested prec | nested sing50 prec |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for grp in ('arms', 'refs'):
    for name, a in r[grp].items():
        c = a['cluster']; e = a['episode']; p = e['plain_all']; n = e['nested_all']
        print(f"| {name} | {f(c['auroc_all'])} | {f(c['auroc_idx4'])} | {f(c['prec_at_r50'])} | {f(c['prec_at_r80'])} | {f(c['decision_top1_pure_rate'])} | {f(c['decision_false_alarm_q06'])} | "
              f"{e['plain_cell'][0]}/{e['plain_cell'][1]} | {p['rescued']}/{p['broken']}/{p['net']:+d} | {f(p['first_trigger_precision'])} | {n['rescued']}/{n['broken']}/{n['net']:+d} | {f(n['first_trigger_precision'])} | {f(n.get('first_trigger_sing50_precision'))} |")
print('\n## gate'); print(json.dumps(r['gate'], indent=1)); print(json.dumps(r['gap_to_perfect']))
print('\n## paired descriptive'); [print(k, json.dumps(v)) for k, v in r['paired_descriptive'].items()]
print('\n## nested cells'); [print(k, a['episode']['nested_cells']) for k, a in r['arms'].items()]
print('\n## plain choice bootstrap'); [print(k, json.dumps(a['episode']['plain_choice_bootstrap_freq'])) for k, a in list(r['arms'].items())[:4]]
print('\n## by category (nested) B0 vs V3G')
print('| cat | eps | fail | B0 trig/ok | B0 resc/brok/net | V3G trig/ok | V3G resc/brok/net | AUROC B0 | AUROC V3G |'); print('|---|---|---|---|---|---|---|---|---|')
for c in r['arms']['B0']['episode']['by_category']:
    b = r['arms']['B0']['episode']['by_category'][c]; g = r['arms']['V3G']['episode']['by_category'][c]
    print(f"| {c} | {b['episodes']} | {b['failures']} | {b['nested_triggered']}/{b['nested_trigger_correct']} | {b['nested_rescued']}/{b['nested_broken']}/{b['nested_net']:+d} | {g['nested_triggered']}/{g['nested_trigger_correct']} | "
          f"{g['nested_rescued']}/{g['nested_broken']}/{g['nested_net']:+d} | {f(r['arms']['B0']['cluster']['auroc_by_cat'][c])} | {f(r['arms']['V3G']['cluster']['auroc_by_cat'][c])} |")
print('\n## size bands (idx>=4): pure q median / impure q median')
for k in ('B0', 'V3G', 'V3M'):
    print(k, {b: (v['pure_n'], f(v['pure_q_med']), v['impure_n'], f(v['impure_q_med'])) for b, v in r['arms'][k]['cluster']['q_median_by_size_idx4'].items()})
print('\n## PT zeroed', {k: f(r['arms'][k]['cluster'].get('auroc_all_pt_zeroed')) for k in ('B0', 'V3M')})
print('## vs sing50', {k: f(a['cluster'].get('auroc_all_vs_sing50')) for k, a in r['arms'].items()})
pf = r['refs']['PERFECT']; print('\n## perfect', json.dumps({k: pf[k] for k in pf if k.startswith('bound')}))
d = r['refs']['DEPLOYED_v2_1']; print('## deployed 0.6|2', json.dumps({k: d[k] for k in d if k.startswith('deployed_cell')}))
print('\n## plain by fold group B0 / V3G'); [print(k, json.dumps(r['arms'][k]['episode']['plain_by_foldgroup'])) for k in ('B0', 'V3G')]
print('\n## grid V3G'); [print(k, v['net'], v['triggered'], f(v['first_trigger_precision'])) for k, v in r['arms']['V3G']['episode']['grid_all'].items()]
print('\n## grid B0'); [print(k, v['net'], v['triggered'], f(v['first_trigger_precision'])) for k, v in r['arms']['B0']['episode']['grid_all'].items()]
