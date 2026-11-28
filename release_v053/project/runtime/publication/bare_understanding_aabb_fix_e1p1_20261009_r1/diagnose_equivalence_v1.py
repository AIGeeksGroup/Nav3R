"""Preserve all cross-process mismatches; never relax the original audit."""
import collections
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'bare_understanding_iou_e1p1_20261009_r1'
def rows(f):return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]

def main():
    out=HERE/'equivalence_diagnosis_v1';out.mkdir(exist_ok=False)
    old={(r['identity'],r['decision']):r for r in rows(OLD/'replay_full_r1/deployment_shard00.jsonl')}
    new=rows(HERE/'replay_full_r1/deployment_shard00.jsonl')
    fields=['scene','category','native_query_locs_mtu3d','native_real_obj_mask','native_ground_logits','native_decision_logits',
            'package_sha256','map_sha256','readout_point_selected','runner_min_index_eligible']
    mismatches={k:[] for k in fields};pd=[];gd=[];first={}
    for r in new:
        o=old[(r['identity'],r['decision'])];ident=r['identity'];dec=r['decision']
        for f in fields:
            if r[f]!=o[f]:mismatches[f].append(dict(identity=ident,decision=dec))
        a=r['deployment_audit'];b=o['deployment_audit']
        for f in ['reason','winner','n_points','n_proposals','persist_streak']:
            if a.get(f)!=b.get(f):gd.append(dict(identity=ident,decision=dec,field=f,old=b.get(f),new=a.get(f)))
        changed=False
        for k,(p,op) in enumerate(zip(a['proposals'],b['proposals'])):
            dc=max(abs(x-y) for x,y in zip(p['center_habitat'],op['center_habitat']))
            ds=max(abs(x-y) for x,y in zip(p['size_habitat'],op['size_habitat']))
            dq=abs(p['q']-op['q'])
            if p['n']!=op['n'] or dc>1e-5 or ds>1e-5 or dq>=.001:
                changed=True
                pd.append(dict(identity=ident,decision=dec,rank=k,old_n=op['n'],new_n=p['n'],center_delta=dc,size_delta=ds,
                               old_q=op['q'],new_q=p['q'],selected=r['readout_point_selected'],is_winner=a['winner']==k))
        if changed and ident not in first:
            first[ident]=dict(decision=dec,map_same=r['map_sha256']==o['map_sha256'],package_same=r['package_sha256']==o['package_sha256'])
    summary=dict(deployment_rows=len(new),exact_mismatch_counts={k:len(v) for k,v in mismatches.items()},
                 gate_mismatch_fields=dict(collections.Counter(g['field'] for g in gd)),
                 proposal_mismatch_pairs=len(pd),first_proposal_divergence_by_episode=first,
                 first_map_divergences=[v for v in mismatches['map_sha256'] if not any(w['identity']==v['identity'] and w['decision']<v['decision'] for w in mismatches['map_sha256'])],
                 note='Cross-process correspondence failed; no scores produced. Rank-paired changes are not necessarily same cluster. Numerical threshold amplification is a hypothesis pending same-input test.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'mismatches.json').write_text(json.dumps(dict(fields=mismatches,gate=gd,proposals=pd),indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
