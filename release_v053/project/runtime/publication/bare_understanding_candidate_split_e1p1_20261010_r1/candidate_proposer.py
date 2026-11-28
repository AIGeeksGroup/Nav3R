"""Frozen P1 heads, recomputed child inputs/q, separate persistence state."""
import numpy as np
import torch
from scipy import ndimage
from geometry_split import RULES,split_parent

class CandidateGuidedProposer:
    def __init__(self,reference,module):
        self.ref=reference;self.PP=module;self._streak=None
        self.theta_q=.6;self.persist=2;self.persist_radius=1.

    @torch.no_grad()
    def propose(self,enc,pose,goal,ql,real,raw,prob,identity,decision):
        world=self.PP.agent_to_world(enc['locs'],pose);ref=self.ref
        assert len(world)==len(prob)==len(enc['feats'])
        assert np.isfinite(world).all() and np.isfinite(prob).all()
        audit=dict(reason=None,n_points=len(world),n_parent_clusters=0,n_children=0,proposals=[],winner=None,q_semantics='frozen verifier probability of category purity >= .30; NOT box IoU probability')
        m=np.flatnonzero(prob>ref.tau)
        if len(m)<ref.minpts:audit['reason']='no_points_above_tau';return None,audit
        v=np.floor(world[m]/self.PP.VOX).astype(np.int64);v-=v.min(0);shape=tuple(v.max(0)+1)
        if np.prod(shape,dtype=float)>60_000_000:audit['reason']='grid_too_large';return None,audit
        grid=np.zeros(shape,bool);grid[tuple(v.T)]=True;labels,n=ndimage.label(grid,structure=np.ones((3,3,3)));ids=labels[tuple(v.T)]
        parents=[m[ids==i] for i in range(1,n+1) if (ids==i).sum()>=ref.minpts]
        parents=sorted(parents,key=lambda ix:-float(prob[ix].mean()))[:ref.max_proposals]
        audit['n_parent_clusters']=len(parents)
        native=ql[real][:,[0,2,1,3,5,4]];nlogits=raw[real]
        children=[]
        audit['parent_point_count']=sum(len(p) for p in parents)
        for parent_rank,parent in enumerate(parents):
            for ch in split_parent(parent,world,native,nlogits):
                ch['parent_rank']=parent_rank;children.append(ch)
        audit['n_children_before_cap']=len(children)
        audit['connected_child_point_count']=sum(c['untrimmed_n'] for c in children)
        audit['small_fragment_points']=audit['parent_point_count']-audit['connected_child_point_count']
        audit['trimmed_points']=sum(c['untrimmed_n']-len(c['indices']) for c in children)
        all_children_points=sum(len(c['indices']) for c in children)
        children=sorted(children,key=lambda c:(-float(prob[c['indices']].mean()),c['parent_rank'],tuple(c['center'])))[:ref.max_proposals]
        audit['cap_dropped_children']=audit['n_children_before_cap']-len(children)
        audit['cap_dropped_points']=all_children_points-sum(len(c['indices']) for c in children)
        if not children:audit['reason']='no_child_cluster';return None,audit
        hand=[];pfeat=[];meta=[];cam=pose[:3,3];floor_y=float(cam[1])-1.31
        cand_c=native[:,:3];cand_h=native[:,3:]/2+.15
        for ch in children:
            ix=ch['indices'];pts=world[ix];pp=prob[ix];ctr=pts.mean(0);ext=ch['size'];quant=np.quantile(pp,[.1,.5,.9])
            inside=np.all(np.abs(cand_c-ctr)<=cand_h,axis=1) if len(native) else np.zeros(0,bool)
            dmin=float(np.linalg.norm(cand_c-ctr,axis=1).min()) if len(native) else -1.
            hand.append(self.PP.hand_features(float(pp.mean()),float(pp.max()),*[float(x) for x in quant],len(ix),int((pp>.9).sum()),ext,
                    float(pts[:,1].min()-floor_y),float(pts[:,1].max()-floor_y),float(ctr[1]-floor_y),float(np.hypot(ctr[0]-cam[0],ctr[2]-cam[2])),bool(inside.any()),dmin,goal))
            pfeat.append(enc['feats'][torch.as_tensor(ix,device=ref.device)].float().mean(0))
            meta.append(dict(n=len(ix),untrimmed_n=ch['untrimmed_n'],mean_p=float(pp.mean()),max_p=float(pp.max()),
                 center_habitat=[float(x) for x in ch['center']],size_habitat=[float(x) for x in ext],waypoint_habitat=ctr.tolist(),
                 parent_rank=ch['parent_rank'],seed_native_index=ch['seed_native_index'],retained_fraction=ch['retained_fraction'],trim_k=ch['trim_k'],
                 overlaps_candidate=bool(inside.any()),dist_nearest_candidate=dmin,confidence_recomputed=True))
        xh=torch.tensor((np.asarray(hand,np.float32)-ref.mu)/ref.sd,dtype=torch.float32,device=ref.device)
        xp=torch.stack(pfeat) if ref.use_pt else None
        q=torch.sigmoid(ref.verifier(xh,xp)).cpu().numpy()
        assert len(q)==len(meta) and np.isfinite(q).all()
        for k,mt in enumerate(meta):mt['q']=float(q[k])
        best=int(np.argmax(q));bestq=float(q[best]);rawmax=float(raw[real].max()) if real.any() else None
        p_raw=ref.p_raw(rawmax) if rawmax is not None else 0.
        audit.update(n_children=len(meta),proposals=meta,best_q=bestq,p_raw_best=p_raw,
                     verifier_input_standardized_max_abs=float(xh.abs().max()),new_child_q_forward=True)
        if bestq<self.theta_q:audit['reason']='below_theta_q';return None,audit
        if bestq<=p_raw:audit['reason']='mtu3d_more_confident';return None,audit
        ctr=np.asarray(meta[best]['waypoint_habitat'],np.float32);s=self._streak
        if s is not None and s[0]==identity and s[1]==decision-1 and np.linalg.norm(ctr-s[3])<=self.persist_radius:
            self._streak=(identity,decision,s[2]+1,ctr)
        else:self._streak=(identity,decision,1,ctr)
        audit['persist_streak']=self._streak[2]
        if self._streak[2]<self.persist:audit['reason']='persistence_pending';return None,audit
        audit.update(reason='proposal_wins',winner=best)
        return meta[best],audit
