from pathlib import Path
import json, importlib.util, math
HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'ranked_candidates.json').read_text())
cases=json.loads((HERE/'showcase_manifest.json').read_text())['cases']
chosen=[]
for case in cases:
    ranked=[r for r in data['ranked'] if r['case']==case['folder']]
    diverse=[]
    for r in ranked:
        if all(math.dist(r['candidate_world'],x['candidate_world'])>.45 for x in diverse):diverse.append(r)
        if len(diverse)==2:break
    chosen+=diverse
    selected=next((r for r in ranked if r['selected_action_candidate']),None)
    if selected and not any(r['step']==selected['step'] and r['candidate']==selected['candidate'] for r in diverse):chosen.append(selected)
    informed=next((r for r in ranked if r['point_branch_accepted']),None)
    if informed and not any(r['case']==informed['case'] and r['step']==informed['step'] and r['candidate']==informed['candidate'] for r in chosen):chosen.append(informed)
for i,r in enumerate(chosen):r['shortlist_index']=i+1
(HERE/'shortlist.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8')
spec=importlib.util.spec_from_file_location('remote',HERE.parent/'v025_reconstruction_full_outputs_003/remote_job.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
c=m.connect();s=c.open_sftp()
try:
    for r in chosen:
        case=next(x for x in cases if x['folder']==r['case']);base=case['media']['source_replay_directory']
        dest=HERE/'source'/r['case']
        for name in [r['snapshot'],f"observations/{r['step']:04d}.npz"]:
            p=dest/name;p.parent.mkdir(exist_ok=True)
            if not p.exists():s.get(base+'/'+name,str(p))
        print('Fetched',r['shortlist_index'],r['case'],r['step'],r['candidate'],r['raw_cumulative_counts'][0],flush=True)
finally:s.close();c.close()
