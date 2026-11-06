#!/bin/bash
. $HOME/trial/und/scripts/env.sh
OF=$ORIG/runtime/publication/bare_und_fixed_abl_ext360_20261019_r1
python3 - <<PY
import json
t=json.load(open("$FX/trialund_analysis_full/analysis.json")); f=json.load(open("$OF/analysis_r1/analysis.json"))
print('analysis.json top keys equal', sorted(t)==sorted(f))
print('byte-equal after json round trip', json.dumps(t,sort_keys=True)==json.dumps(f,sort_keys=True))
for arm in f['arms']:
    a,b=t['arms'][arm],f['arms'][arm]
    print(arm,'identical' if a==b else 'DIFF','%+.6f %s'%(b['nav3r_minus_x']['difference'],[round(x,6) for x in b['nav3r_minus_x']['ci95']]),'p',b['nav3r_minus_x']['signflip_p'], b.get('agreement'))
print('holm equal',t.get('holm')==f.get('holm'))
print('self_test',t['self_test']['passed'],t['self_test']['recomputed']['difference'],t['self_test']['recomputed']['ci95'])
c=json.load(open("$FX/build/trialund_cpu_tests.json")); print('cpu tests',c['passed'],c['tests']['encode_decision_rule_capture']['detail'])
PY
