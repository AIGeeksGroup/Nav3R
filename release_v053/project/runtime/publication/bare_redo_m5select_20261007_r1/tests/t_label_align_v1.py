"""build-m5 TEST (CPU): labels v2 (build-gt smoke output) align with the TA-row builder output of the same smoke episodes
(label row present, len(candidates) == real-candidate count, same step, same candidate indices), i.e. the mh_eval_v2
alignment rule accepts real v2 labels.  Usage: t_label_align_v1.py COMPONENTS TA_ROWS OUT"""
import collections, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_common_v2 as M  # noqa: E402
comp = M.load_components(sys.argv[1], allow_code_test=True); tr = json.load(open(sys.argv[2])); labels = M.load_labels(comp); c = collections.Counter()
for k, r in tr['rows'].items():
    lab = labels.get(k); c['rows'] += 1
    if lab is None: c['no_label'] += 1; continue
    c['count_equal'] += int(len(lab['candidates']) == len(r['real_idx'])); c['step_equal'] += int(int(lab['step']) == int(r['step']))
    ci = [int(x[0]) if isinstance(x, (list, tuple)) else int(x) for x in lab['candidates']]
    c['candidate_index_equal'] += int(ci == [int(i) for i in r['real_idx']])
    c['observed'] += int(bool(lab.get('observed_so_far'))); c['with_positives'] += int(bool(lab[comp['gt']['positives_key']]))
    c['positives_subset_of_real'] += int(set(int(i) for i in lab[comp['gt']['positives_key']]) <= set(r['real_idx']))
json.dump(dict(c), open(sys.argv[3], 'w'), indent=1); print(json.dumps(dict(c)))
