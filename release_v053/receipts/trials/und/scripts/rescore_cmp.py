"""Full re-score of the frozen replay from the restored tree vs the frozen scores_actual_r2.  Runs inside sbx.sh."""
import hashlib, json, os
from pathlib import Path
W = os.environ['W']; O = os.environ['HOME'] + '/_orig'
PK = 'runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1'
t = Path(W) / PK / 'trialund_rescore_full_r1'; f = Path(O) / PK / 'scores_actual_r2'


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


rt, rf = rows(t / 'state_scores.jsonl'), rows(f / 'state_scores.jsonl')
skip = ('point_sets_path', 'point_sets_sha256')
same = sum({k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip} for a, b in zip(rt, rf))
print('rows', len(rt), len(rf), 'identical apart from point_sets fields', same, 'order equal', [(r['identity'], r['decision']) for r in rt] == [(r['identity'], r['decision']) for r in rf])
st, sf = json.loads((t / 'summary.json').read_text()), json.loads((f / 'summary.json').read_text())
print('summary identical', st == sf, 'differing keys', [k for k in set(st) | set(sf) if st.get(k) != sf.get(k)])
p = st['radii']['0.1']['category']['overlap']; q = sf['radii']['0.1']['category']['overlap']
print('primary trial ', p['baseline'], p['point'], p['difference'], p['ci95'])
print('primary frozen', q['baseline'], q['point'], q['difference'], q['ci95'])
print('states', st['states'], 'visible', st['visible'], 'episodes', st['episodes'], 'point_selected', st['point_selected'])
