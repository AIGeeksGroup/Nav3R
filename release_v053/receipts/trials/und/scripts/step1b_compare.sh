#!/bin/bash
. $HOME/trial/und/scripts/env.sh
OP=$ORIG/runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1
echo "panel sha trial : $(sha256sum $PK/trialund_panel.json | cut -c1-64)"
echo "panel sha frozen: $(sha256sum $OP/panel.json | cut -c1-64)"
cmp $PK/trialund_panel.json $OP/panel.json && echo PANEL_BYTE_IDENTICAL
python3 - <<PY
import json
t=json.load(open("$PK/trialund_panel_meta.json")); f=json.load(open("$OP/panel_meta.json"))
d={k:(t.get(k),f.get(k)) for k in set(t)|set(f) if t.get(k)!=f.get(k) and k not in ('seconds',)}
print('panel_meta differing keys:',list(d))
ts=json.load(open("$PK/trialund_freeze.json")); fs=json.load(open("$OP/freeze.json"))
print('freeze smoke ids equal', ts['smoke_ids']==fs['smoke_ids'], 'panel_sha equal', ts['panel_sha']==fs['panel_sha'])
bad={p:(h,ts['pins'].get(p)) for p,h in fs['pins'].items() if ts['pins'].get(p)!=h}
print('frozen pins differing in restored tree:',{k.split('/')[-1]:v for k,v in bad.items()}); print('new pins',[k.split('/')[-1] for k in set(ts['pins'])-set(fs['pins'])])
sv_t=json.load(open("$PK/trialund_smoke_validation.json")); sv_f=json.load(open("$OP/smoke_validation.json"))
print({k:(sv_t.get(k),sv_f.get(k)) for k in sv_t if k not in('route','merge') and sv_t.get(k)!=sv_f.get(k)})
PY
$MPY -B $TIN/scripts/cmp_und.py --label pipeline_smoke_vs_frozen_smoke --trial-dep $PK/trialund_replay_smoke_r1/merged/deployment.jsonl --frozen-dep $OP/replay_smoke_r1/merged/deployment.jsonl --out $TIN/cmp_smoke_vs_frozen_smoke.json
$MPY -B $TIN/scripts/cmp_und.py --label pipeline_smoke_vs_frozen_full --trial-dep $PK/trialund_replay_smoke_r1/merged/deployment.jsonl --frozen-dep $OP/replay_full_r1/merged/deployment.jsonl --out $TIN/cmp_smoke_vs_frozen_full.json
$MPY -B $TIN/scripts/cmp_und.py --label frozen_smoke_vs_frozen_full --trial-dep $OP/replay_smoke_r1/merged/deployment.jsonl --frozen-dep $OP/replay_full_r1/merged/deployment.jsonl
