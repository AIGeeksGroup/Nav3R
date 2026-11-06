"""Fixed original M0/M5 replay + read-only, exact E1+P1 deployment readout.

Shadow proposer shares frozen heads but independent persist=2 state. Runs on
every encoded M5 decision BEFORE original protection update. No map/PTv3 edit.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path
import numpy as np
from aabb_instrument import instrument

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'bare_redo_und_readout_20261007_r1/r4_proposal_replay_v1_1.py'
PIN='8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79'


def main():
    ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--out',required=True);ap.add_argument('--shard',type=int,default=0)
    a,_=ap.parse_known_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==PIN
    gate=json.loads((HERE/'gt_glb_status_v3.json').read_text())
    assert gate['stage']=='gt_glb_complete_ready_evaluator', 'complete target/coordinate GT gate required'
    assert json.loads((HERE/'smoke_replay_audit.json').read_text())['passed']
    sys.dont_write_bytecode=True;sys.path.insert(0,str(SOURCE.parent))
    spec=importlib.util.spec_from_file_location('original_r4_full',SOURCE);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    sidecar=open(out/f'deployment_shard{a.shard:02d}.jsonl','a')
    ctx={}
    orig_init=mod.Runtime.__init__;orig_idx=mod.U.route_index;orig_slots=mod.U.slot_decisions
    orig_commit=mod.U.commit_inflow;orig_protect=mod.protect_update

    def init(rt,*args,**kw):
        orig_init(rt,*args,**kw);ctx['rt']=rt
        shadow=copy.copy(rt.proposer);shadow.theta_q=.6;shadow.persist=2;shadow.persist_radius=1.;shadow._streak=None
        instrument(shadow, rt.PP)
        ctx['shadow']=shadow
        reference=copy.copy(rt.proposer); reference.theta_q=.6; reference.persist=2; reference.persist_radius=1.; reference._streak=None
        ctx['reference']=reference

    def index(*args,**kw):
        result=orig_idx(*args,**kw);ctx['identities']={id(v):k for k,v in result.items()};return result

    def slots(e,*args,**kw):
        ctx.update(identity=ctx['identities'][id(e)],scene=e['scene'],category=e['category'],sidecar_attempt=uuid.uuid4().hex)
        ctx['shadow']._streak=None
        ctx['reference']._streak=None
        return orig_slots(e,*args,**kw)

    def commit(states,name,z,*args,**kw):
        ctx['z']=z
        return orig_commit(states,name,z,*args,**kw)

    def protect(st,enc,prob):
        rt=ctx['rt'];z=ctx['z'];dec=int(z['decision_index']);pose=np.asarray(z['reference_pose_c2w_opengl'],np.float32)
        ql=np.asarray(z['query_locs_mtu3d'],np.float32);real=np.asarray(z['real_obj_mask'],bool);raw=np.asarray(z['baseline_ground_logits'],np.float32)
        assert ql.ndim==2 and ql.shape[1]==6 and real.ndim==1 and raw.ndim==1 and len(ql)==len(real)==len(raw)
        winner,audit=ctx['shadow'].propose(dict(highres_backbone_features=enc['feats'],highres_point_locs=enc['locs_t']),pose,ctx['category'],
                    dict(query_locs=mod.torch.tensor(ql)[None],real_obj_pad_masks=mod.torch.tensor(real)[None]),raw.tolist(),False,
                    episode_identity=ctx['identity'],decision_index=dec)
        reference_winner,reference_audit=ctx['reference'].propose(dict(highres_backbone_features=enc['feats'],highres_point_locs=enc['locs_t']),pose,ctx['category'],
                    dict(query_locs=mod.torch.tensor(ql)[None],real_obj_pad_masks=mod.torch.tensor(real)[None]),raw.tolist(),False,
                    episode_identity=ctx['identity'],decision_index=dec)
        same_input_equal=(winner==reference_winner and audit==reference_audit)
        exports=ctx['shadow']._bbox_export
        assert len(exports)==len(audit['proposals'])
        k=audit['winner']
        bbox_winner=None if k is None else exports[k]
        row=dict(same_input_equal=same_input_equal, reference_winner=reference_winner, reference_audit=reference_audit, bbox_winner=bbox_winner, bbox_proposals=exports, identity=ctx['identity'],decision=dec,scene=ctx['scene'],category=ctx['category'],sidecar_attempt=ctx['sidecar_attempt'],
                 native_query_locs_mtu3d=ql.tolist(),native_real_obj_mask=real.tolist(),native_ground_logits=raw.tolist(),
                 native_decision_logits=z['baseline_decision_logits'].tolist(),package_sha256=enc['package_sha'],map_sha256=st.sha(),
                 deployment_audit=audit,winner=winner,runner_min_index_eligible=dec>=4,
                 readout_point_selected=winner is not None and dec>=4)
        sidecar.write(json.dumps(row,allow_nan=False)+'\n');sidecar.flush()
        # Readout must not modify any map/protection input.
        return orig_protect(st,enc,prob)

    mod.Runtime.__init__=init;mod.U.route_index=index;mod.U.slot_decisions=slots;mod.U.commit_inflow=commit;mod.protect_update=protect
    try:mod.main()
    finally:sidecar.close()


if __name__=='__main__':main()
