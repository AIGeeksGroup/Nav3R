"""G0' check helper (REDO identity head v2, 2026-10-07): the FROZEN MTU3D stage-2 ground head (and, informationally, the
Decision head) of the checkpoint used by the redo train capture, applied to the cached query features.

Why: the slim capture cache stores qfeat (fp16) next to the live baseline logits instead of the full stage-2 input batch,
so the v1 check G0 (re-run the frozen forward on the cached batch, compare logits; was exactly 0) is impossible.  G0'
replaces it: ground_head(qfeat) must reproduce baseline_ground_logits over the REAL candidates within fp16 tolerance.
This proves, per row, that qfeat is the query representation that produced the cached logits (alignment of rows /
candidates / checkpoint).

Module classes come from the capture's code root (staging/memory_fix_20260921/code/third_party/MTU3D), built exactly as
Query3DVLE builds them (build_module_by_name(cfg.model.<head>) with configs/embodied-pq3d-final/embodied_vle.yaml); the
weights are the 'ground_head.*' / 'decision_head.*' tensors of mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin
(sha256 asserted == the mtu3d_stage2_checkpoint_sha256 written into every capture record), loaded strict.  Eval mode
(dropout off), fp32, no gradient.  Read-only w.r.t. everything outside this package; never writes bytecode.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/memory_fix_20260921/code'          # capture code_root (package_config.json of the capture)
MTU3D = CODE / 'third_party/MTU3D'
CFG_YAML = MTU3D / 'configs/embodied-pq3d-final/embodied_vle.yaml'
CKPT = R / 'mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin'
CKPT_SHA256 = 'cf3dd7762e3078407eea4a544cbac9d3df09b2bc60c8770b0eee320df2a03254'  # records: mtu3d_stage2_checkpoint_sha256
SOURCE_FILES = ('modules/heads/grounding_head.py', 'modules/heads/decision_head.py', 'modules/utils.py', 'modules/build.py',
                'configs/embodied-pq3d-final/embodied_vle.yaml')


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


class FrozenStage2Heads:
    def __init__(self, device='cpu'):
        os.environ.setdefault('MTU3D_QUERY_ONLY', '1')
        assert os.environ['MTU3D_QUERY_ONLY'] == '1'
        for p in (str(MTU3D), str(CODE)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from omegaconf import OmegaConf
        from modules.build import build_module_by_name
        self.ckpt_sha256 = sha256_file(CKPT)
        assert self.ckpt_sha256 == CKPT_SHA256, (self.ckpt_sha256, CKPT_SHA256)
        cfg = OmegaConf.load(CFG_YAML)
        assert cfg.model.ground_head.name == 'GroundHead' and cfg.model.decision_head.name == 'DecisionHead', (cfg.model.ground_head, cfg.model.decision_head)
        self.ground = build_module_by_name(cfg.model.ground_head)
        self.decision = build_module_by_name(cfg.model.decision_head)
        sd = torch.load(CKPT, map_location='cpu', weights_only=False)
        self.loaded = {}
        for name, mod in (('ground_head', self.ground), ('decision_head', self.decision)):
            sub = {k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + '.')}
            mod.load_state_dict(sub, strict=True)
            mod.eval().to(device)
            for p in mod.parameters():
                p.requires_grad_(False)
            self.loaded[name] = sorted(sub)
        del sd
        self.device = device
        self.source_sha256 = {f: sha256_file(MTU3D / f) for f in SOURCE_FILES}
        self.provenance = dict(code_root=str(CODE), config=str(CFG_YAML), checkpoint=str(CKPT), checkpoint_sha256=self.ckpt_sha256,
                               ground_head=str(cfg.model.ground_head), decision_head=str(cfg.model.decision_head),
                               loaded_tensors=self.loaded, source_sha256=self.source_sha256, device=str(device),
                               dtype='fp32 on fp16-stored qfeat (cast .float())', query_pad_masks='all valid (batch size 1; asserted by finite cached logits)')

    @torch.no_grad()
    def __call__(self, qfeat_fp16):
        """qfeat_fp16: np.ndarray (N, 768) float16 -> (ground_logits (N,) fp32 np, decision_logits (2,) fp32 np)."""
        q = torch.from_numpy(np.ascontiguousarray(qfeat_fp16)).to(self.device).float().unsqueeze(0)
        mask = torch.ones(q.shape[:2], dtype=torch.bool, device=self.device)
        g = self.ground(q, mask)[0].float().cpu().numpy()
        d = self.decision(q, mask)[0].float().cpu().numpy()
        return g, d
