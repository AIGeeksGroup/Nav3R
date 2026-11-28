"""TA (train-side navigation-aligned understanding read-out), step 1 (PREREG_DIRECTIONS_ZH.md): identity-head outputs on
the S2 SELECTION and CONFIRMATION decisions of the packed bare train600 caches (bare_f3_input_fusion_20260919_r1/packed),
from the cached frozen stage-2 features (runs_head/frozen_features.pt: logit + 768-d query feature per decision; bit-exact
with the frozen model, see its G0 record) -- no MTU3D forward needed.  Heads (all qfeat+logit, strict identity labels):
s_q_mlp_s42 (deployed), s_q_mlp_s123, s_q_mlp_s777, s_q_lin_s42, s_q_lin_s123, s_q_lin_s777.  Fused logit = logit + head
delta on REAL candidates (exactly f3_head_infer.F3Head.apply).  Writes ta_heads_v1.pt.  Read-only elsewhere.  mtu3d env, CPU.
"""
import sys
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
F3 = P / 'bare_f3_input_fusion_20260919_r1'
P3H = P / 'bare_p3_memfix_closedloop_half0_20260921_r1'
U = P / 'bare_und_improve_20261001_r1'
sys.path.insert(0, str(P3H))
from f3_head_infer import Head, CATS, GEOM_DIM  # noqa: E402

HEADS = {'s_q_mlp_s42': 256, 's_q_mlp_s123': 256, 's_q_mlp_s777': 256, 's_q_lin_s42': 0, 's_q_lin_s123': 0, 's_q_lin_s777': 0}


def main():
    torch.set_num_threads(8)
    feats = torch.load(F3 / 'runs_head/frozen_features.pt', weights_only=False); g0 = feats.pop('_g0', None)
    print('frozen feature cache', g0, flush=True)
    heads = {}
    for name, hid in HEADS.items():
        payload = torch.load(F3 / 'runs_strict' / name / 'best_head.pt', map_location='cpu', weights_only=False)
        assert payload['args']['inputs'] == 'qfeat+logit' and int(payload['args']['hidden']) == hid, (name, payload['args'])
        h = Head(['qfeat', 'logit'], hidden=hid); h.load_state_dict(payload['state']); h.eval(); heads[name] = h
    out = {}
    for f in sorted((F3 / 'packed').glob('pack_*.pt')):
        for r in torch.load(f, map_location='cpu', weights_only=False):
            if r['partition'] not in ('selection', 'confirmation'):
                continue
            fe = feats[r['decision_row']]
            real = r['batch']['real_obj_pad_masks'][0].bool(); n = int(real.numel())
            idx = torch.nonzero(real).squeeze(-1)
            logit = fe['logit'].float(); qfeat = fe['qfeat'].float()
            assert float((logit - r['baseline_ground_logits'][0].float()).abs().max()) < 1e-3
            geom = torch.full((n, GEOM_DIM), float('nan')); ptv3 = torch.zeros((n, 1088)); pvalid = torch.zeros(n, dtype=torch.bool)
            cat = torch.tensor(CATS.index(str(r['category']).strip().lower()))
            fused = {}
            with torch.no_grad():
                for name, h in heads.items():
                    delta = h(geom, ptv3, pvalid, qfeat, logit, cat) * real.float()
                    fused[name] = (logit + delta)[idx].numpy().astype(np.float32)
            key = '%s:%d' % (r['episode'], int(r['decision_index']))
            out[key] = dict(partition=r['partition'], scene=r['scene'], category=r['category'], real_idx=idx.numpy().astype(np.int32),
                            raw=logit[idx].numpy().astype(np.float32), fused=fused, decision_logits=fe['decision'].numpy().astype(np.float32))
    torch.save(dict(heads=list(HEADS), rows=out), U / 'runs/ta_heads_v1.pt')
    print('decisions', len(out), {p: sum(1 for v in out.values() if v['partition'] == p) for p in ('selection', 'confirmation')})


if __name__ == '__main__':
    main()
