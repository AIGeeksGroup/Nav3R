"""Same frozen replay/memory, parallel legacy and candidate-split readouts."""
import argparse,copy,hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
from candidate_proposer import CandidateGuidedProposer

HERE=Path(__file__).resolve().parent
PUB=HERE.parent;SOURCE=PUB/'bare_redo_und_readout_20261007_r1/r4_proposal_replay_v1_1.py'
PIN='8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79'
AABB=PUB/'bare_understanding_aabb_fix_e1p1_20261009_r1'

def main():
    ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--out',required=True);args,_=ap.parse_known_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==PIN
    sys.dont_write_bytecode=True;sys.path.insert(0,str(SOURCE.parent));sys.path.insert(0,str(AABB))
    from aabb_instrument import instrument
    spec=importlib.util.spec_from_file_location('original_r4',SOURCE);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    out=Path(args.out);assert not out.exists();out.mkdir(parents=True)
    side=(out/'deployment_shard00.jsonl').open('x');ctx={}
    oi=mod.Runtime.__init__;oidx=mod.U.route_index;osl=mod.U.slot_decisions;oc=mod.U.commit_inflow;op=mod.protect_update
    def init(rt,*a,**kw):
        oi(rt,*a,**kw);ctx['rt']=rt
        for name in ['legacy','legacy_reference']:
            o=copy.copy(rt.proposer);o.theta_q=.6;o.persist=2;o.persist_radius=1.;o._streak=None;ctx[name]=o
        instrument(ctx['legacy'],rt.PP)
        ctx['new']=CandidateGuidedProposer(rt.proposer,rt.PP)
    def idx(*a,**kw):
        v=oidx(*a,**kw);ctx['identities']={id(e):i for i,e in v.items()};return v
    def slots(e,*a,**kw):
        ctx.update(identity=ctx['identities'][id(e)],scene=e['scene'],category=e['category'])
        for name in ['legacy','legacy_reference','new']:ctx[name]._streak=None
        return osl(e,*a,**kw)
    def commit(states,name,z,*a,**kw):ctx['z']=z;return oc(states,name,z,*a,**kw)
    def protect(st,enc,prob):
        rt=ctx['rt'];z=ctx['z'];dec=int(z['decision_index']);ident=ctx['identity'];pose=np.asarray(z['reference_pose_c2w_opengl'],np.float32)
        ql=np.asarray(z['query_locs_mtu3d'],np.float32);real=np.asarray(z['real_obj_mask'],bool);raw=np.asarray(z['baseline_ground_logits'],np.float32)
        original_sha=st.sha()
        argv=(dict(highres_backbone_features=enc['feats'],highres_point_locs=enc['locs_t']),pose,ctx['category'],
              dict(query_locs=mod.torch.tensor(ql)[None],real_obj_pad_masks=mod.torch.tensor(real)[None]),raw.tolist(),False)
        kw=dict(episode_identity=ident,decision_index=dec)
        legacy,a=ctx['legacy'].propose(*argv,**kw);ref,ra=ctx['legacy_reference'].propose(*argv,**kw)
        assert legacy==ref and a==ra,'same-input legacy exporter changed output'
        exports=ctx['legacy']._bbox_export;assert len(exports)==len(a['proposals'])
        oldbox=None if a['winner'] is None else exports[a['winner']]
        winner,newaudit=ctx['new'].propose(enc,pose,ctx['category'],ql,real,raw,prob,ident,dec)
        assert st.sha()==original_sha,'readout mutated memory'
        assert all(p['retained_fraction']>=.95 and p['n']>=30 and p['confidence_recomputed'] for p in newaudit['proposals'])
        row=dict(identity=ident,decision=dec,scene=ctx['scene'],category=ctx['category'],
                 native_query_locs_mtu3d=ql.tolist(),native_real_obj_mask=real.tolist(),native_ground_logits=raw.tolist(),native_decision_logits=z['baseline_decision_logits'].tolist(),
                 package_sha256=enc['package_sha'],map_sha256=original_sha,same_input_legacy_equal=True,
                 winner=winner,bbox_winner=winner,bbox_proposals=newaudit['proposals'],readout_point_selected=winner is not None and dec>=4,runner_min_index_eligible=dec>=4,
                 deployment_audit=newaudit,legacy_winner=legacy,legacy_bbox_winner=oldbox,legacy_audit=a,legacy_readout_point_selected=legacy is not None and dec>=4)
        side.write(json.dumps(row,allow_nan=False)+'\n');side.flush()
        return op(st,enc,prob)
    mod.Runtime.__init__=init;mod.U.route_index=idx;mod.U.slot_decisions=slots;mod.U.commit_inflow=commit;mod.protect_update=protect
    try:mod.main()
    finally:side.close()

if __name__=='__main__':main()
