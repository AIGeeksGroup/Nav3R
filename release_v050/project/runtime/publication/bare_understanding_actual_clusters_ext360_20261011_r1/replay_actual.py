"""EXT360 copy (2026-10-11) of the original 2026-10-11 actual-clusters package file replay_actual.py; string patches listed in build/build_manifest_clusters.json.
Route / selection via ext_common.use_route (--route), panel via --panel, shardable (--shard/--nshards pass through to R4,
one --out per shard).  SHA-pinned original deployment with cluster membership export only."""
import argparse,copy,hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent
sys.path.insert(0,str(H));import ext_common as EXT
SRC=P/'bare_redo_und_readout_20261007_r1/r4_proposal_replay_v1_1.py'
INST=P/'bare_understanding_aabb_fix_e1p1_20261009_r1/cluster_diagnosis_r1/replay_clusters.py'
PIN='8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--out',required=True);ap.add_argument('--route',required=True,choices=sorted(EXT.ROUTES));ap.add_argument('--panel',required=True);args,rest=ap.parse_known_args()
    route=EXT.use_route(args.route);assert '--runs' not in rest and '--out' not in rest;sys.argv=[sys.argv[0],'--out',args.out,'--runs',route['runs']]+rest
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5' and sha(SRC)==PIN
    out=Path(args.out).resolve();assert H in out.parents,'outputs only inside this package';assert not out.exists();out.mkdir(parents=True);(out/'clusters').mkdir()
    sys.dont_write_bytecode=True;sys.path.insert(0,str(SRC.parent))
    spec=importlib.util.spec_from_file_location('cluster_instrument',INST);instrument_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(instrument_module)
    spec=importlib.util.spec_from_file_location('original_r4',SRC);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    panel=json.loads(Path(args.panel).read_text());wanted={(p['identity'],p['decision']) for p in panel};ctx={}
    oi=mod.Runtime.__init__;oidx=mod.U.route_index;osl=mod.U.slot_decisions;oc=mod.U.commit_inflow;op=mod.protect_update
    log=(out/'deployment.jsonl').open('x')
    def init(rt,*a,**kw):
        oi(rt,*a,**kw);ctx['rt']=rt
        for name in ['shadow','reference']:
            obj=copy.copy(rt.proposer);obj.theta_q=.6;obj.persist=2;obj.persist_radius=1.;obj._streak=None;ctx[name]=obj
        instrument_module.instrument(ctx['shadow'],rt.PP)
    def index(*a,**kw):
        v=oidx(*a,**kw);ctx['identities']={id(e):i for i,e in v.items()};return v
    def slots(e,*a,**kw):
        ctx.update(identity=ctx['identities'][id(e)],scene=e['scene'],category=e['category'])
        ctx['shadow']._streak=None;ctx['reference']._streak=None;return osl(e,*a,**kw)
    def commit(states,name,z,*a,**kw):ctx['z']=z;return oc(states,name,z,*a,**kw)
    def protect(st,enc,prob):
        rt=ctx['rt'];z=ctx['z'];dec=int(z['decision_index']);ident=ctx['identity'];pose=np.asarray(z['reference_pose_c2w_opengl'],np.float32)
        ql=np.asarray(z['query_locs_mtu3d'],np.float32);real=np.asarray(z['real_obj_mask'],bool);raw=np.asarray(z['baseline_ground_logits'],np.float32)
        argv=(dict(highres_backbone_features=enc['feats'],highres_point_locs=enc['locs_t']),pose,ctx['category'],dict(query_locs=mod.torch.tensor(ql)[None],real_obj_pad_masks=mod.torch.tensor(real)[None]),raw.tolist(),False)
        kw=dict(episode_identity=ident,decision_index=dec)
        w,a=ctx['shadow'].propose(*argv,**kw);rw,ra=ctx['reference'].propose(*argv,**kw)
        assert w==rw and a==ra,'instrument changes original selection'
        rec=dict(identity=ident,decision=dec,same_input_equal=True,map_sha=st.sha(),package_sha=enc['package_sha'],native_query_locs_mtu3d=ql.tolist(),native_real_obj_mask=real.tolist(),native_ground_logits=raw.tolist(),native_decision_logits=z['baseline_decision_logits'].tolist(),winner=w,point_selected=w is not None and dec>=4,audit=a)
        if (ident,dec) in wanted and rec['point_selected']:
            export=ctx['shadow']._clusters_export;assert len(export)==len(a['proposals'])
            rank=a['winner'];idx,points=export[rank];world=rt.PP.agent_to_world(enc['locs'],pose)
            assert len(idx)==w['n'] and np.array_equal(world[idx],points)
            dest=out/'clusters'/f'{ident}_{dec:04d}.npz';assert not dest.exists()
            np.savez_compressed(dest,selected_world=points,selected_indices=idx,encoded_world=world)
            rec.update(cluster_path=str(dest),cluster_sha256=sha(dest),n_selected=len(points))
        log.write(json.dumps(rec,allow_nan=False)+'\n');log.flush();return op(st,enc,prob)
    mod.Runtime.__init__=init;mod.U.route_index=index;mod.U.slot_decisions=slots;mod.U.commit_inflow=commit;mod.protect_update=protect
    try:mod.main()
    finally:log.close()
if __name__=='__main__':main()
