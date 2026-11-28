"""F4 evidence on CPU (no simulator, CUDA hidden): real fp32 MTU3D query features -> identity head, three ways.
Data: decision rows WITH the stage-2 input batch from the old F3 pack (bare_f3_input_fusion_20260919_r1/packed/pack_00.pt,
read-only; any protocol is fine for a numeric-precision test).  For each row the frozen MTU3D stage 2 (deployed code root
staging/memory_fix_20260921/code, same checkpoint as the closed loop) is run on CPU -> native fp32 mtu3d_query_features and
ground logits (G0 vs the cached baseline logits reported as a sanity check).  Then, per head checkpoint:
  OLD  = deployed f3_head_infer.F3Head (unpatched)                      -> head on fp32 qfeat (what the closed loop did);
  F4   = f4_head_patch F3Head (this package)                            -> head on qfeat.half().float();
  TRAIN= trainer f3_head_fusion_train_v1c.Head (byte-identical, unchanged) exactly as its fused(): logit + head(geom, ptv3,
         ptv3_valid, qfeat_fp16, logit, cat) * real, with qfeat cached as .half() like the trainer's frozen_features.
Claims tested: TRAIN == F4 bit-exactly on every real candidate; |OLD - F4| <= ~0.02; F4 audit diagnostic fp32 diff == |OLD-F4|;
argmax / rule-D flips counted.  Head checkpoints: the OLD placeholder head (components) + optional extra paths (--head).
Usage (habitat python, CUDA_VISIBLE_DEVICES=): tests/test_f4_cpu_v1.py --rows N [--head PATH:THETA ...] --json OUT"""
import hashlib, json, os, sys, time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
T = Path(__file__).resolve().parent; P = T.parent; R = P.parents[1]
sys.path.insert(0, str(P))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import f4_head_patch as F4  # noqa: E402

CODE = R / 'staging/memory_fix_20260921/code'
MTU3D = CODE / 'third_party/MTU3D'
CKPT = R / 'mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin'
OLDF3 = R / 'publication/bare_f3_input_fusion_20260919_r1'
PACK = OLDF3 / 'packed/pack_00.pt'
TRAINER = OLDF3 / 'f3_head_fusion_train_v1c.py'
TRAINER_SHA = '41be8421'


def module_from(path, name):
    import types
    m = types.ModuleType(name); m.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), 'exec'), m.__dict__)
    return m


def build_frozen_model():
    """= f3_head_fusion_train_v1c.build_frozen_model with the DEPLOYED code root, on CPU."""
    os.environ['MTU3D_QUERY_ONLY'] = '1'; os.environ['MTU3D_OFFLINE_CHECKPOINT_INIT'] = '1'
    sys.path[:0] = [str(CODE), str(MTU3D)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS, load_original_mtu3d_checkpoint
    cfg = OmegaConf.load(MTU3D / 'configs/embodied-pq3d-final/embodied_vle.yaml')
    model = build_model(cfg)
    load_original_mtu3d_checkpoint(model, CKPT, allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model


def main():
    n_rows = int(sys.argv[sys.argv.index('--rows') + 1]) if '--rows' in sys.argv else 200
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '16')))
    c = json.loads((P / 'package_config.json').read_text())
    heads = [(c['arms']['head_q_dec']['head_checkpoint'], c['arms']['head_q_dec']['decision_override_theta'], 'components (package_config)')]
    for i, a in enumerate(sys.argv):
        if a == '--head':
            pth, th = sys.argv[i + 1].rsplit(':', 1); heads.append((pth, None if th == 'none' else float(th), 'extra'))
    assert hashlib.sha256(TRAINER.read_bytes()).hexdigest().startswith(TRAINER_SHA)
    trainer = module_from(TRAINER, 'f3_trainer_v1c')
    old_mod = module_from(P / 'f3_head_infer.py', 'f3_head_infer_old')
    f4_mod = F4.load_f3_head_module(P / 'f3_head_infer.py', c['code_sha256']['f3_head_infer.py'])
    t0 = time.time(); rows = torch.load(PACK, map_location='cpu', weights_only=False)[:n_rows]; t_load = time.time() - t0
    model = build_frozen_model()
    res = dict(pack=str(PACK), rows=len(rows), load_s=round(t_load, 1), torch=torch.__version__, device='cpu', heads=[], g0=[], native_dtype=set())
    per_head = []
    for hp, th, label in heads:
        payload = torch.load(hp, map_location='cpu', weights_only=False)
        th_head = trainer.Head(payload['args']['inputs'].split('+'), hidden=int(payload['args']['hidden'])); th_head.load_state_dict(payload['state']); th_head.eval()
        per_head.append(dict(path=hp, sha256=hashlib.sha256(Path(hp).read_bytes()).hexdigest(), theta=th, label=label, inputs=payload['args']['inputs'],
                             old=old_mod.F3Head(hp, payload['args']['inputs'], int(payload['args']['hidden']), torch.device('cpu'), decision_override_theta=th),
                             f4=f4_mod.F3Head(hp, payload['args']['inputs'], int(payload['args']['hidden']), torch.device('cpu'), decision_override_theta=th),
                             trainer=th_head, diffs=[], train_vs_f4=[], diag_vs_measured=[], argmax_flips=0, override_flips=0, overrides_f4=0, n_real=0, n_rows=0))
    t1 = time.time()
    with torch.no_grad():
        for r in rows:
            b = r['batch']
            d = model(b)
            qn = d['mtu3d_query_features'][0]; lg = d['ground_logits'][0].float()
            res['native_dtype'].add(str(qn.dtype))
            res['g0'].append(float((lg - r['baseline_ground_logits'][0].float()).abs().max()))
            real = b['real_obj_pad_masks'][0].bool(); cat = str(r['category']).strip().lower()
            if not real.any(): continue
            for h in per_head:
                o_new, o_aud = h['old'].apply(d, d, b, None, cat)
                f_new, f_aud = h['f4'].apply(d, d, b, None, cat)
                fo = o_new['ground_logits'][0].float(); ff = f_new['ground_logits'][0].float()
                qf16 = qn.half()  # trainer cache: d['mtu3d_query_features'][0].half()
                ft = lg + h['trainer'](r['geom'], r['ptv3'], r['ptv3_valid'], qf16, lg, torch.tensor(trainer.CATS.index(cat))) * real.float()
                h['diffs'].append(float((fo - ff)[real].abs().max())); h['train_vs_f4'].append(float((ft - ff)[real].abs().max()))
                h['diag_vs_measured'].append(abs(f_aud['f4']['fp32_fused_max_abs_diff_real'] - h['diffs'][-1]))
                h['argmax_flips'] += int(o_aud['fused_argmax_real'] != f_aud['fused_argmax_real'])
                h['override_flips'] += int(o_aud['decision_overridden'] != f_aud['decision_overridden']); h['overrides_f4'] += int(f_aud['decision_overridden'])
                assert f_aud['f4']['fp32_argmax_same'] == (o_aud['fused_argmax_real'] == f_aud['fused_argmax_real'])
                assert f_aud['f4']['fp32_override_same'] == (o_aud['decision_overridden'] == f_aud['decision_overridden'])
                h['n_real'] += int(real.sum()); h['n_rows'] += 1
    res['forward_s'] = round(time.time() - t1, 1)
    g0 = np.asarray(res['g0']); res['g0'] = dict(max=float(g0.max()), median=float(np.median(g0)), note='frozen CPU forward (deployed code root) vs logits cached by the old GPU capture')
    res['native_dtype'] = sorted(res['native_dtype'])
    ok = True
    for h in per_head:
        dd = np.asarray(h['diffs']); tv = np.asarray(h['train_vs_f4']); dv = np.asarray(h['diag_vs_measured'])
        s = dict(path=h['path'], sha256=h['sha256'], label=h['label'], inputs=h['inputs'], theta_D=h['theta'], rows=h['n_rows'], real_candidates=h['n_real'],
                 old_minus_f4_max_abs=float(dd.max()), old_minus_f4_p99=float(np.percentile(dd, 99)), old_minus_f4_median=float(np.median(dd)),
                 train_minus_f4_max_abs=float(tv.max()), f4_diag_minus_measured_max=float(dv.max()),
                 argmax_flips=h['argmax_flips'], rule_d_override_flips=h['override_flips'], rule_d_overrides_f4=h['overrides_f4'],
                 pass_train_equals_f4=bool(tv.max() == 0.0), pass_change_le_0p02=bool(dd.max() <= 0.02), pass_diag_exact=bool(dv.max() == 0.0))
        ok &= s['pass_train_equals_f4'] and s['pass_diag_exact'] and s['pass_change_le_0p02']
        res['heads'].append(s)
    res['ok'] = bool(ok)
    print(json.dumps(res, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
