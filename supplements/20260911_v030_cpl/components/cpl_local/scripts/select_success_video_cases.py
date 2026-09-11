"""Outcome-selected illustrations only: never alter aggregate experimental data."""
import argparse
import json
from pathlib import Path


def main(a):
    candidates=[];seen=set();ordinal=-1
    for p in sorted((a.source/'correct').rglob('records_nav3r_zplusm_mtu3d_*.jsonl')):
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if r.get('status')!='complete':continue
            ordinal+=1
            identity=r['identity_sha256']
            if identity in seen:continue
            seen.add(identity)
            if not (r.get('stop_called') and r['final_dtg_m']<.1 and r.get('success_010m')==1):continue
            updates=[(x.get('scan_update') or x.get('navigation_point_update') or {}).get('zplusm_runtime') or {} for x in r['action_trace']]
            points=max([x.get('cumulative_points',0) for x in updates])
            if points<20000:continue
            accepted=sum(x.get('zplusm_update_accepted') is True for x in updates)
            rejected=sum(x.get('zplusm_update_accepted') is False for x in updates)
            candidates.append({'identity_sha256':identity,'ordinal':ordinal,'scene_id':r['scene_id'],
                'episode_id':r['episode_id'],'category':r['object_category'],'steps':r['steps'],
                'final_dtg_m':r['final_dtg_m'],'spl_010m':r['spl_010m'],'collisions':r['collisions'],
                'maximum_points':points,'acceptance_rate':accepted/max(accepted+rejected,1),
                'record_file':str(p),'video':r['video']})
    # Diverse scenes/categories first, then less collision, healthy reconstruction,
    # moderate video length. Explicitly outcome-selected showcase, not evaluation.
    ordered=[];scenes=set();categories=set()
    while candidates:
        candidates.sort(key=lambda x:(x['scene_id'] in scenes,x['category'] in categories,
            x['steps']>350,-x['acceptance_rate'],x['collisions']/max(x['steps'],1),-x['spl_010m'],x['identity_sha256']))
        x=candidates.pop(0);ordered.append(x);scenes.add(x['scene_id']);categories.add(x['category'])
    result={'purpose':'Five explicitly selected successful illustrative cases, not aggregate evidence',
        'success_definition':'STOP and final geodesic DTG < 0.10m and recorded success_010m=1',
        'source':str(a.source),'complete_unique_cases_scanned':len(seen),'ranked_candidates':ordered,
        'initial_five':[x['identity_sha256'] for x in ordered[:5]],
        'replacement_rule':'Retain failed replay audits; proceed in ranked order, prefer unused scenes, never change original results.'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
