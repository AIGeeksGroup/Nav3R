"""Build new immutable derivative; no old results overwritten, no inference."""
import ast,gzip,hashlib,json,shutil,time
from pathlib import Path
R=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
N=R/'publication/physbench_understanding_long_history_v2_20260915_r1'
OLD=R/'publication/physbench_active_semantic36_200a_20260914'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(p,j):
    with p.open('x') as f:json.dump(j,f,ensure_ascii=False,indent=2)
def once(text,a,b):
    assert text.count(a)==1,(a[:150],text.count(a))
    return text.replace(a,b)
def emit(p,s):
    with p.open('x') as f:f.write(s)

def main():
    out=N/'overlay';out.mkdir()
    for name in ['semantic_support_export.py']:
        shutil.copyfile(OLD/'overlay_formal'/name,out/name)
    support=(OLD/'overlay_formal/paired_support.py').read_text()
    support=once(support,"active_endpoint=endpoint)","long_history=endpoint)")
    support=once(support,"pair['cache_path'] = str(dest)","from long_history_support import point_summary\n    pair['point_evidence_summary'] = point_summary(local_memory,batch)\n    pair['cache_path'] = str(dest)")
    emit(out/'paired_support.py',support)
    worker=(OLD/'overlay_formal/mtu3d_objectnav_worker.py').read_text()
    anchor='''                else:
                    local_memory = system.prepare_local_memory(
                        fused_batch, point_cache, gate_mode="public"
                    )
                    if args.shared_counterfactual_audit_v152:'''
    worker=once(worker,anchor,'''                    from interface_audit import run_once
                    run_once(system=system,batch=fused_batch,point_cache=point_cache,
                        local_memory=local_memory,baseline=baseline,local_output=output,
                        control_fn=apply_candidate_local_control)
'''+anchor)
    emit(out/'mtu3d_objectnav_worker.py',worker)
    driver=(OLD/'overlay_formal/run_mtu3d_objectnav_ab.py').read_text()
    driver=driver.replace('args.active_semantic_200','args.long_history_v2')
    driver=once(driver,"os.environ.get('NAV3R_ACTIVE_SEMANTIC_PROTOCOL') == '200-actions-v1'","os.environ.get('NAV3R_ACTIVE_SEMANTIC_PROTOCOL') == 'long-history-v2'")
    driver=once(driver,"args.max_steps != 200","args.max_steps != (64 if os.environ.get('NAV3R_LONG_HISTORY_RUN_KIND') == 'smoke' else 500)")
    driver=driver.replace('active semantic protocol requires ObjectNav sensors and 200 total actions including 12 scan turns','long-history protocol requires ObjectNav, authorized budget, and 12 scan turns')
    driver=once(driver,'''                from paired_support import write_evaluation_row
                eval_details = target_decision['details']
                write_evaluation_row(out=args.output_root, selected=selected,
                    decision_index=decision_index, details=eval_details,
                    teacher=None, distances=None)''','''                from long_history_support import write_row
                write_row(out=args.output_root,selected=selected,decision_index=decision_index,
                    details=target_decision['details'],action_count=len(action_trace),
                    actions=action_trace,pose=history_pose[-1])''')
    start=driver.index('        active_endpoint = None\n')
    end=driver.index('        final_position = np.asarray',start)
    driver=driver[:start]+'        active_endpoint = None  # No additional decision after natural termination.\n'+driver[end:]
    emit(out/'run_mtu3d_objectnav_ab.py',driver)
    launcher=(OLD/'overlay_formal/run.sh').read_text().replace(str(OLD/'overlay_formal'),str(out))
    launcher=once(launcher,f'export PYTHONPATH="{out}:',f'export PYTHONPATH="{N}/source:{out}:')
    emit(out/'run.sh',launcher)
    evaluator=(OLD/'source/evaluate_semantic_grounding.py').read_text()
    evaluator=once(evaluator,"rows=[r for r in all_rows if (r.get('active_endpoint') or {}).get('valid_endpoint')]","from long_history_support import select_rows\n    rows=select_rows(all_rows)")
    evaluator=once(evaluator,"assert len({r['pair']['episode_identity_sha256'] for r in rows}) == len(rows)","assert len({(r['pair']['episode_identity_sha256'],r['pair']['decision_index']) for r in rows}) == len(rows)")
    evaluator=once(evaluator,"active_endpoint=row['active_endpoint'],","long_history=row['long_history'],")
    emit(N/'source/evaluate_long_history.py',evaluator)
    assets=(OLD/'source/prepare_and_probe_semantics.py').read_text().replace(OLD.name,N.name)
    emit(N/'source/prepare_and_probe_semantics.py',assets)
    from prepare_and_probe_semantics import prepare,S
    prepare()
    old_selection=json.loads((OLD/'overlay_formal/selection36.json').read_text())
    exclusions=set();exclusion_sources=[]
    for root in (R/'publication').iterdir():
        if root==N or not any(x in root.name for x in ['understanding','active_semantic']):continue
        for p in root.glob('overlay*/selection*.json'):
            j=json.loads(p.read_text());rows=j.get('episodes',[])
            if not isinstance(rows,list):continue
            exclusions.update(e['identity_sha256'] for e in rows if isinstance(e,dict) and 'identity_sha256' in e)
            exclusion_sources.append(dict(path=str(p),sha256=sha(p)))
    scenes=sorted({x['scene_id'] for x in old_selection['episodes']},key=lambda s:hashlib.sha256(('20260915:'+s).encode()).hexdigest())
    selected=[];sources=[]
    for scene in scenes:
        path=R/f'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/val/content/{scene}.json.gz'
        source=json.loads(gzip.open(path,'rt').read())['episodes'];choices=[]
        for i,ep in enumerate(source):
            fields=dict(dataset='HM3D ObjectNav-v2',split='val',scene_id=scene,episode_index=i,episode_id=str(ep.get('episode_id',i)),object_category=ep['object_category'])
            ident=canonical(fields)
            choices.append(dict(identity_sha256=ident,scene_id=scene,episode_index=i,episode_id=fields['episode_id'],object_category=ep['object_category'],content_path=str(path)))
        fresh=[x for x in choices if x['identity_sha256'] not in exclusions]
        pick=min(fresh or choices,key=lambda x:hashlib.sha256(('20260915:'+x['identity_sha256']).encode()).hexdigest())
        pick['reused_previous_understanding_identity']=not bool(fresh);selected.append(pick)
        assert len(list(S.glob(f'*-{scene}/{scene}.semantic.glb')))==1,scene
        sources.append(dict(path=str(path),sha256=sha(path)))
    assert len(selected)==36 and len({x['scene_id'] for x in selected})==36
    selection=dict(episodes=selected,scene_order='sha256(20260915:scene_id)',episode_order='sha256(20260915:canonical_identity)',uses_outcomes=False,source_files=sources,exclusions=exclusion_sources)
    selection['selection_sha256']=canonical(selection);save(out/'selection36.json',selection)
    pre=json.loads((OLD/'overlay_formal/preregistration.json').read_text())
    for path,d in pre['model_hashes'].items():assert sha(Path(path))==d
    for folder in [N/'source',out]:
        for p in folder.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    protocol=dict(schema='long-history-v2-first4/preregistered-v1',created_unix=time.time(),
        authorized_gpu=[0,1],authorized_scene_indices=[0,1,2,3],authorized_routes=8,
        full36_manifest_only_not_authorized_to_launch=True,selection_sha256=selection['selection_sha256'],
        model_hashes=pre['model_hashes'],no_training=True,formal_budget=500,smoke_budget=64,
        smoke_indices=[0,1],smoke_routes=4,smoke_excluded_from_primary=True,
        first4_included_in_eventual_full36=True,primary='Late OSG-Acc same-state deployed vs baseline',
        sampling='first natural decision per fixed action slot; natural STOP retained; no terminal extra forward',
        slots=[[12,50],[50,100],[100,150],[150,200],[200,250],[250,300],[300,350],[350,400],[400,450],[450,500]],
        bootstrap_seed=20260915,bootstrap_reps=10000,
        capture_scope_amendment='first4 retains every natural decision cache for verification; only prespecified slots scored; no extra policy forwards except first-state implementation audit',
        source_sha256={str(p.relative_to(N)):sha(p) for folder in [N/'source',out] for p in folder.iterdir() if p.suffix in ['.py','.sh']},
        old_experiment_unchanged=True,semantic_assets_available36=True)
    save(N/'preregistration.json',protocol)
    print(json.dumps(dict(passed=True,first4=selected[:4],model_hashes_match=True,selection_sha256=selection['selection_sha256'])),flush=True)
if __name__=='__main__':main()
