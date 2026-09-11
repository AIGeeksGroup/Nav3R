"""Package only five audited showcase video quartets; no raw data or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main(a):
    selection=json.loads((a.root/'selection.json').read_text())
    ranks={x['identity_sha256']:i for i,x in enumerate(selection['ranked_candidates'])}
    eligible=[];failures=[]
    for p in sorted((a.root/'cases').iterdir()):
        manifest=p/'videos/manifest.json'
        if not manifest.exists():
            audit=p/'replay/capture_audit.json'
            q=json.loads(audit.read_text()) if audit.exists() else {}
            evidence=p/'replay/three_video_consistency_audit.json'
            e=json.loads(evidence.read_text()) if evidence.exists() else {}
            reason=('single_floor_bev_not_applicable' if e.get('vertical_span_m',0)>=.5
                else 'capture_evidence_mismatch' if q.get('trajectory_audit_passed') is False
                else 'incomplete_or_other_audit_failure')
            failures.append({'case':p.name,'capture_passed':q.get('trajectory_audit_passed'),
                'rgb_mae_max':q.get('rgb_unannotated_mae_max'),'displacement_error_m':q.get('displacement_max_abs_error_m'),
                'reason':reason,'available_evidence':e,
                'diagnostics_directory':str(p)})
            continue
        m=json.loads(manifest.read_text());q=json.loads((p/'replay/three_video_consistency_audit.json').read_text())
        assert m['all_checks_passed'] and q['available_evidence_consistency_passed']
        s=selection['ranked_candidates'][ranks[m['identity_sha256']]]
        eligible.append((s,p,m,q))
    eligible.sort(key=lambda x:ranks[x[0]['identity_sha256']])
    assert len(eligible)>=5,f'Only {len(eligible)} audited complete examples'
    selected=eligible[:5]
    assert len({s['scene_id'] for s,_,_,_ in selected})==5
    result={'purpose':'Outcome-selected success illustrations, not unbiased quantitative evaluation',
        'success_definition':selection['success_definition'],'case_count':5,'video_count':20,'cases':[],
        'excluded_attempts':failures,'source_root':str(a.root)}
    bundle=a.root/'five_success_cases_20_clean_videos.zip'
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_STORED) as z:
        for i,(s,p,m,q) in enumerate(selected,1):
            folder=f"case_{i:02d}_{s['category']}_{s['scene_id']}"
            item={'folder':folder,'selection':s,'consistency':q,'media':m}
            for v in m['videos']:
                file=p/'videos'/v['filename']
                assert hashlib.sha256(file.read_bytes()).hexdigest()==v['sha256']
                z.write(file,arcname=f"{folder}/{v['filename']}")
            result['cases'].append(item)
    result['zip_sha256']=hashlib.sha256(bundle.read_bytes()).hexdigest()
    result['zip_bytes']=bundle.stat().st_size
    (a.root/'showcase_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'cases':[{'folder':x['folder'],'seconds':x['media']['duration_seconds']} for x in result['cases']],
        'zip_bytes':result['zip_bytes'],'zip_sha256':result['zip_sha256']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args())
