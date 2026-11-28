import copy
import importlib.util
from pathlib import Path
import numpy as np
import torch
from aabb_instrument import instrument, tests

R = Path(__file__).resolve().parent.parent
source = R/'bare_depthspin_rerun_20261006_r1/p1_proposals.py'
spec = importlib.util.spec_from_file_location('pinned_proposer_test', source)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class Head(torch.nn.Module):
    def forward(self, x):
        p = torch.full((len(x), 7), -10.); p[:,0] = 10.; return p

class Verify(torch.nn.Module):
    def forward(self, x, xp=None): return torch.full((len(x),), 4.)

tests()
original = object.__new__(m.PointProposer)
original.device='cpu'; original.head=Head(); original.verifier=Verify(); original.use_pt=False
original.mu=np.zeros(22); original.sd=np.ones(22); original.minpts=30; original.tau=.5
original.max_proposals=16; original.theta_q=.6; original.persist=2; original.persist_radius=1.
original.platt_a=.3573775190704389; original.platt_b=-1.1643000513971726
original._streak=None; original.calls=0
shadow=copy.copy(original); instrument(shadow,m)
world=np.concatenate([np.zeros((40,3)),np.tile([.1,.1,.1],(10,1))]).astype(np.float32)
locs=world[:,[0,2,1]]; locs[:,1]*=-1
cache=dict(highres_backbone_features=torch.zeros(50,1088),highres_point_locs=torch.tensor(locs))
batch=dict(query_locs=torch.tensor([[[10.,10.,10.,1.,1.,1.]]]),real_obj_pad_masks=torch.tensor([[True]]))
for decision in [4,5]:
    args=(cache,np.eye(4,dtype=np.float32),'bed',batch,[-10.],False)
    a=original.propose(*args,episode_identity='test',decision_index=decision)
    b=shadow.propose(*args,episode_identity='test',decision_index=decision)
    assert a==b, 'instrumentation changed original return'
    assert len(shadow._bbox_export)==len(b[1]['proposals'])==1
    assert np.allclose(shadow._bbox_export[0]['center_habitat'],[.05,.05,.05])
    assert (a[0] is not None)==(decision==5)
assert np.array_equal(original._streak[3],shadow._streak[3])
print('PASS: bbox tests + CPU original/instrumented output, persistence and score equivalence')
