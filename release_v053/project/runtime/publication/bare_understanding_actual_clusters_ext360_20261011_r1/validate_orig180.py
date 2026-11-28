"""EXT360 validation on the ORIGINAL 180-episode data (read-only; 2026-10-11).

Inputs (all read-only): bare_redo_und_route_20261007_r1 (route), bare_understanding_actual_clusters_20261011_r1
({panel.json -> frozen 1010-state panel, replay_full_r1/deployment.jsonl, scores_actual_r1/{summary.json,state_scores.jsonl}}).
Run AFTER, inside this package:
  make_panel.py --route orig180 --out validation_orig180/panel_orig180_rebuilt.json --compare-original <orig panel.json>
  score_actual.py --route orig180 --panel <orig panel.json> --replay <orig replay_full_r1> --out validation_orig180/scores_r1 --skip-point-sets
This script compares (1) every summary metric of the patched scorer with the original summary.json (exact float equality),
(2) every per-state metric / field with the original state_scores.jsonl, (3) the rebuilt-panel comparison, and writes
validation_orig180/validation.json.  CPU only."""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
PUB = H.parent
ORIG = PUB / 'bare_understanding_actual_clusters_20261011_r1'
V = H / 'validation_orig180'


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def main():
    out = V / 'validation.json'; assert not out.exists()
    o_sum = json.loads((ORIG / 'scores_actual_r1/summary.json').read_text()); n_sum = json.loads((V / 'scores_r1/summary.json').read_text())
    radii_equal = o_sum['radii'] == n_sum['radii']
    diffs = []
    for rad, sc in o_sum['radii'].items():
        for scope, ms in sc.items():
            for m, d in ms.items():
                if d != n_sum['radii'][rad][scope][m]:
                    diffs.append((rad, scope, m, d, n_sum['radii'][rad][scope][m]))
    same_keys = ['states', 'visible', 'scenes', 'episodes', 'point_selected', 'per_category', 'no_visible_target']
    other_equal = {k: o_sum[k] == n_sum[k] for k in same_keys}
    o_st = {(r['identity'], r['decision']): r for r in rows(ORIG / 'scores_actual_r1/state_scores.jsonl')}
    n_st = {(r['identity'], r['decision']): r for r in rows(V / 'scores_r1/state_scores.jsonl')}
    skip = {'point_sets_path', 'point_sets_sha256', 'old_selection_equal', 'old_map_equal', 'old_package_equal', 'native_source', 'map_sha', 'package_sha'}
    field_diff = {}
    for k in set(o_st) | set(n_st):
        if k not in o_st or k not in n_st:
            field_diff['missing_state'] = field_diff.get('missing_state', 0) + 1; continue
        for f in (set(o_st[k]) | set(n_st[k])) - skip:
            if o_st[k].get(f) != n_st[k].get(f):
                field_diff[f] = field_diff.get(f, 0) + 1
    pm = json.loads((V / 'panel_orig180_rebuilt_meta.json').read_text())['compare_original']
    prim_o = o_sum['radii']['0.1']['category']['overlap']; prim_n = n_sum['radii']['0.1']['category']['overlap']
    res = dict(schema='nav3r-und-ext360-validation-orig180/v1',
               primary_original=dict(baseline=prim_o['baseline'], point=prim_o['point'], difference=prim_o['difference'], ci95=prim_o['ci95']),
               primary_patched=dict(baseline=prim_n['baseline'], point=prim_n['point'], difference=prim_n['difference'], ci95=prim_n['ci95']),
               primary_rounded_pp=dict(baseline=round(100 * prim_n['baseline'], 2), point=round(100 * prim_n['point'], 2), difference=round(100 * prim_n['difference'], 2),
                                       ci95=[round(100 * x, 2) for x in prim_n['ci95']]),
               all_radii_metrics_bit_identical=radii_equal, radii_differences=diffs, other_summary_fields_equal=other_equal,
               state_rows=len(n_st), state_field_differences=field_diff, native_from_head_cache=n_sum['native_from_head_cache'],
               rebuilt_panel=pm)
    res['passed'] = bool(radii_equal and all(other_equal.values()) and not field_diff and pm['identical_json'] and n_sum['native_from_head_cache'] == 0)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
