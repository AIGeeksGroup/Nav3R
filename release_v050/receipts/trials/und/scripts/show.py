import json,sys
for f in sys.argv[1:]:
    j=json.load(open(f)); d=j['deployment']
    print(j['label'], {k:d[k] for k in ['trial_rows','frozen_rows','same_keys','rows_identical','rows_compared','field_max_diff']})
    for x in d['per_decision']:
        print(' ',x['identity'],x['decision'],'map',x['map_sha_equal'],'pkg',x['package_sha_equal'],'sel',x['point_selected_equal'],'nat',all(x[k] for k in x if k.startswith('native_')),'win',x['winner_equal'],'n',x['winner_trial_n'],x['winner_frozen_n'],'reason',x['reason_trial'],x['reason_frozen'],'maxd %.3g'%x['row_max_abs_numeric_diff'],'nonnum',x['row_nonnumeric_diffs'][:2], {k:x[k] for k in x if k.startswith('cluster')})
