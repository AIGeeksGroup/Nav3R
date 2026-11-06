"""Print the decision-level and score-level tables from the compare_*.json files of the trial."""
import glob, json, os
from pathlib import Path
T = Path(os.environ.get('T') or (Path(os.environ['HOME']) / 'trial/active'))
for f in sorted(T.glob('compare_*_trial_active_*.json')):
    d = json.loads(f.read_text())
    print('=====', d['arm'], d['tag'])
    for k, e in d['episodes'].items():
        s = e['scalars']
        print(' idx', e['index'], e['scene'], e['category'], 'frozen run', e['frozen_run'], '| actions same', e['action_sequence_identical'], e['actions_n'][0], '| all scalars same', all(v['same'] for v in s.values()),
              '| success_010m', s['success_010m']['reproduced'], 'spl_010m', s['spl_010m']['reproduced'], 'final_dtg', s['final_dtg_m']['reproduced'])
        print('   frames', e['frames']['frozen'], 'key same', e['frames']['key_same'], 'file sha same', e['frames']['file_sha_same'], '| decisions', len(e['decisions']), 'points sha same', sum(bool(x.get('points_sha_same')) for x in e['decisions']))
        for x in e['decisions']:
            if not x.get('points_sha_same'): print('   DIFF decision', x['decision'], 'selected_n frozen/repro', x['selected_n'], 'native_n', x['native_n'], 'point_selected', x['point_selected'])
        print('   max|native_ground|', max(x['native_ground_max_abs_diff'] for x in e['decisions']))
        print('   scores leaves', e['scores_deep']['leaves'], 'differing', e['scores_deep']['differing'], 'max', e['scores_deep']['max_abs_diff'], 'states', e['scored_states']['reproduced'])
        for t in e['scores_table']:
            if t['last']:
                print('   last decision', t['decision'], 'deployed cat overlap', t['deployed_cat_overlap_010'], 'prec', t['deployed_cat_precision_010'], 'rec', t['deployed_cat_recall_010'], 'inst', t['deployed_inst_overlap_010'], 'native', t['native_cat_overlap_010'], 'orig f1', t['orig_f1_010'], 'orig succ', t['orig_success_010'])
        pat = [p for p in e['record_deep']['diff_patterns'] if isinstance(p[2], (int, float)) and p[2] >= 1e-3]
        print('   record diffs >=1e-3:', [(p[0], p[1], round(p[2], 5)) for p in pat][:10])
        print('   record non-numeric diffs:', [(p[0], p[1], p[2]) for p in e['record_deep']['diff_patterns'] if not isinstance(p[2], (int, float))][:6])
        pat = [p for p in e['audit_deep']['diff_patterns'] if not str(p[0]).split('.', 1)[-1].startswith('write_observation')]
        print('   audit diffs (excluding write_observation counters):', [(p[0], p[1], p[2]) for p in pat][:6])
