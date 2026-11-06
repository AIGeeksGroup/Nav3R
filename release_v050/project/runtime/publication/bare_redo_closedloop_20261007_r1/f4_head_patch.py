"""F4 (PLAN_REDO_ZH.md section 2, identity head): the deployed identity head must see the MTU3D query features rounded
exactly as in training.  The trainer (f3_head_fusion_train_v1c.py, unchanged) caches the frozen stage-2 output
`mtu3d_query_features` as float16 (`.half()`; the redo head cache stores qfeat fp16 as well) and feeds `qfeat.float()` to the
head; the deployed inference (f3_head_infer.py) fed the native fp32 features.  This module loads the BYTE-IDENTICAL deployed
f3_head_infer.py (sha256 asserted) and applies anchored runtime patches (each anchor asserted to occur exactly once):
  (F4)   qfeat = native.half().float()                                         -> identical to the trainer-side input;
  (DIAG) the same head is ALSO evaluated on the native fp32 features (output unused) and the audit gets
         f4 = {qfeat_rounding, qfeat_native_dtype, fp32_fused_max_abs_diff_real, fp32_argmax_real, fp32_argmax_same,
               fp32_override, fp32_override_same} so every closed-loop decision documents what F4 changed.
Nothing else in the head / rule D logic changes.  load_f3_head_module(path, sha) -> module object exposing F3Head, Head, CATS."""
import hashlib
import types
from pathlib import Path

ANCHOR_Q = "        qfeat = baseline['mtu3d_query_features'][0].float().to(self.device)\n"
NEW_Q = ("        _nav3r_qnative = baseline['mtu3d_query_features'][0]\n"
         "        qfeat = _nav3r_qnative.half().float().to(self.device)  # NAV3R F4: fp16 rounding exactly as the training cache (trainer: qfeat.half() -> head(qfeat.float()))\n")
ANCHOR_AUDIT = "        audit = dict(schema='nav3r-f3-head-fusion-audit/v1', checkpoint=self.checkpoint, inputs=self.inputs, hidden=self.hidden, category=cat,\n"
DIAG = '''        # NAV3R F4 diagnostic (does not affect the output): the same head on the NATIVE (unrounded) query features
        _nav3r_d32 = self.head(geom, ptv3, pvalid, _nav3r_qnative.float().to(self.device), logit, torch.tensor(CATS.index(cat), device=self.device)) * real.float()
        _nav3r_f32 = logit + _nav3r_d32
        _nav3r_arg32 = int(torch.argmax(torch.where(real, _nav3r_f32, torch.full_like(logit, -1e9))))
        _nav3r_ovr32 = bool(self.decision_override_theta is not None and bool(real.any()) and float(_nav3r_f32[_nav3r_arg32]) >= self.decision_override_theta)
        _nav3r_f4 = dict(qfeat_rounding='fp16', qfeat_native_dtype=str(_nav3r_qnative.dtype),
                         fp32_fused_max_abs_diff_real=(float((fused.float() - _nav3r_f32)[real].abs().max()) if bool(real.any()) else 0.0),
                         fp32_argmax_real=_nav3r_arg32, fp32_argmax_same=bool(_nav3r_arg32 == new_arg),
                         fp32_override=_nav3r_ovr32, fp32_override_same=bool(_nav3r_ovr32 == overridden))
'''
ANCHOR_END = "                     decision_logits_exact_baseline=not overridden, uses_goal_coordinates=False, uses_semantic_labels=False)\n"
NEW_END = "                     decision_logits_exact_baseline=not overridden, uses_goal_coordinates=False, uses_semantic_labels=False, f4=_nav3r_f4)\n"
PATCHES = ((ANCHOR_Q, NEW_Q, 'replace'), (ANCHOR_AUDIT, DIAG, 'before'), (ANCHOR_END, NEW_END, 'replace'))


def patched_text(src_text):
    text = src_text
    for anchor, new, how in PATCHES:
        n = text.count(anchor)
        assert n == 1, ('F4 anchor must occur exactly once', n, anchor[:90])
        text = text.replace(anchor, new if how == 'replace' else new + anchor)
    assert text.count('.half().float()') >= 2 and text.count('_nav3r_f4') == 2, 'F4 patch incomplete'
    return text


def load_f3_head_module(path, expected_sha256, name='f3_head_infer_f4'):
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    assert got == expected_sha256, ('f3_head_infer.py sha256', got, expected_sha256)
    text = patched_text(raw.decode('utf-8'))
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(text, str(path) + ' [NAV3R F4 runtime patch]', 'exec'), mod.__dict__)
    mod.NAV3R_F4_PATCHED = True
    mod.NAV3R_F4_SOURCE_SHA256 = got
    mod.NAV3R_F4_PATCHED_SHA256 = hashlib.sha256(text.encode('utf-8')).hexdigest()
    return mod
