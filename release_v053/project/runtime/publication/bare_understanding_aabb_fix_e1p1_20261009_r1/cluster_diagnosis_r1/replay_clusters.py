"""Same-input exact proposer instrument: saved cluster members, no inference edits."""
import ast,copy,hashlib,importlib.util,json,os,sys,types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SOURCE=BASE.parent/'bare_redo_und_readout_20261007_r1/r4_proposal_replay_v1_1.py'
PIN='8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79'
PPIN='0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'

def instrument(obj,module):
    raw=Path(module.__file__).read_bytes();assert hashlib.sha256(raw).hexdigest()==PPIN
    tree=ast.parse(raw);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PointProposer')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='propose')
    method.body.insert(0,ast.parse('self._clusters_export = []').body[0]);n=0
    for node in ast.walk(method):
        if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='idx':
            assert ast.unparse(node.body[-1]).startswith('meta.append(')
            node.body.append(ast.parse('self._clusters_export.append((idx.copy(), pts.copy()))').body[0]);n+=1
    assert n==1;method.name='_instrumented_propose'
    ns=dict(module.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'<cluster-export>','exec'),ns)
    obj.propose=types.MethodType(ns['_instrumented_propose'],obj)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==PIN
    manifest=json.loads((BASE/'visualization_r1/cases_manifest.json').read_text());targets={(r['identity'],r['decision']):r for r in manifest['cases']}
    sys.dont_write_bytecode=True;sys.path.insert(0,str(SOURCE.parent))
    spec=importlib.util.spec_from_file_location('original_r4',SOURCE);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ctx={};oinit=mod.Runtime.__init__;oidx=mod.U.route_index;oslots=mod.U.slot_decisions;ocommit=mod.U.commit_inflow;oprotect=mod.protect_update
    log=(HERE/'cluster_audit.jsonl').open('x')
    def init(rt,*a,**k):
        oinit(rt,*a,**k);ctx['rt']=rt
        for name in ['shadow','reference']:
            obj=copy.copy(rt.proposer);obj.theta_q=.6;obj.persist=2;obj.persist_radius=1.;obj._streak=None;ctx[name]=obj
        instrument(ctx['shadow'],rt.PP)
    def index(*a,**k):
        v=oidx(*a,**k);ctx['identities']={id(e):i for i,e in v.items()};return v
    def slots(e,*a,**k):
        ctx.update(identity=ctx['identities'][id(e)],scene=e['scene'],category=e['category'])
        ctx['shadow']._streak=None;ctx['reference']._streak=None;return oslots(e,*a,**k)
    def commit(states,name,z,*a,**k):ctx['z']=z;return ocommit(states,name,z,*a,**k)
    def protect(st,enc,prob):
        rt=ctx['rt'];z=ctx['z'];dec=int(z['decision_index']);ident=ctx['identity'];pose=np.asarray(z['reference_pose_c2w_opengl'],np.float32)
        ql=np.asarray(z['query_locs_mtu3d'],np.float32);real=np.asarray(z['real_obj_mask'],bool);raw=np.asarray(z['baseline_ground_logits'],np.float32)
        args=(dict(highres_backbone_features=enc['feats'],highres_point_locs=enc['locs_t']),pose,ctx['category'],dict(query_locs=mod.torch.tensor(ql)[None],real_obj_pad_masks=mod.torch.tensor(real)[None]),raw.tolist(),False)
        kw=dict(episode_identity=ident,decision_index=dec)
        w,a=ctx['shadow'].propose(*args,**kw);rw,ra=ctx['reference'].propose(*args,**kw)
        assert w==rw and a==ra, (ident,dec,'same input exporter changes output')
        result=dict(identity=ident,decision=dec,same_input_equal=True,map_sha=st.sha(),package_sha=enc['package_sha'],target=(ident,dec) in targets)
        if result['target']:
            case=targets[(ident,dec)];exports=ctx['shadow']._clusters_export;assert len(exports)==len(a['proposals'])
            world=rt.PP.agent_to_world(enc['locs'],pose)
            fields=dict(world=world,prob=prob,pose=pose,native_query_locs_mtu3d=ql,native_real_obj_mask=real,native_ground_logits=raw,winner_index=np.array(-1 if a['winner'] is None else a['winner']))
            for rank,(idx,pts) in enumerate(exports):
                assert len(idx)==a['proposals'][rank]['n'];assert np.array_equal(world[idx],pts)
                fields[f'cluster_{rank}_indices']=idx
            dest=HERE/f'{ident}_{dec:04d}_clusters.npz';assert not dest.exists();np.savez_compressed(dest,**fields)
            result.update(proposals=a['proposals'],winner=w,audit=a,file=str(dest),source_case=case)
        log.write(json.dumps(result)+'\n');log.flush()
        return oprotect(st,enc,prob)
    mod.Runtime.__init__=init;mod.U.route_index=index;mod.U.slot_decisions=slots;mod.U.commit_inflow=commit;mod.protect_update=protect
    try:mod.main()
    finally:log.close()
    rows=[json.loads(s) for s in (HERE/'replay/rows_shard00.jsonl').read_text().splitlines()];eps=[r for r in rows if r.get('kind')=='episode']
    assert len(eps)==3 and all(e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'] for e in eps)
    audit=[json.loads(s) for s in (HERE/'cluster_audit.jsonl').read_text().splitlines()];assert sum(r['target'] for r in audit)==3
    (HERE/'status.json').write_text(json.dumps(dict(stage='cluster_replay_complete',episodes=3,decisions=len(audit),same_input_equal=all(r['same_input_equal'] for r in audit),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':main()
