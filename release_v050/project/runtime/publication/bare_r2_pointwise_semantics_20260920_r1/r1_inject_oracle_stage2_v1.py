"""R1 design probe (offline, frozen MTU3D stage-2): can an INJECTED object query be grounded by the frozen stage-2 when
MTU3D's own candidate set misses the goal?  For every cached decision (fixed-geometry train captures) where the goal
instance is visible in the accumulated GT cloud (>= 50 points) but no true goal candidate exists, we append one extra
real-object query whose box is the ORACLE box of the goal instance (GT points seen so far), and, as a control, one
whose box is a random other object instance, and re-run the frozen stage-2 forward.  Segment features for the
injected query: (A) zeros, (B) mean of the existing real-object features, (C) features of the nearest existing
candidate.  Read-outs: rank of the injected query among object candidates by ground logit, P(object) of the decision
head, oracle vs control.  The baseline forward is first checked to reproduce the cached logits.
mtu3d env.  Usage: python r1_inject_oracle_stage2_v1.py --caches-glob 'GLOB' --gt-root DIR --labels DIR --gt-index DIR --out DIR [--partition confirmation] [--limit N]
"""
import argparse, glob, json, os, sys, random, collections
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/bare_frame_20260918/code'; MTU3D = CODE / 'third_party/MTU3D'
CKPT = R / 'mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin'
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
VARIANTS = ['zeros', 'mean', 'nearest']


def load_stage2(device):
    os.environ['MTU3D_QUERY_ONLY'] = '1'; os.environ['MTU3D_OFFLINE_CHECKPOINT_INIT'] = '1'
    sys.path[:0] = [str(CODE), str(MTU3D)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS, load_original_mtu3d_checkpoint
    cfg = OmegaConf.load(MTU3D / 'configs/embodied-pq3d-final/embodied_vle.yaml'); model = build_model(cfg)
    report = load_original_mtu3d_checkpoint(model, CKPT, allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS)
    for p in model.parameters(): p.requires_grad_(False)
    return model.eval().to(device), report


def to_dev(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def box_from_points(P):
    lo = np.percentile(P, 3, axis=0); hi = np.percentile(P, 97, axis=0); c = (lo + hi) / 2; s = np.maximum(hi - lo, 0.2)
    return c.astype(np.float32), s.astype(np.float32)


def inject(batch, center_h, size_h, variant, n_real):
    """append one real-object query (MTU3D coords = habitat (x, z, y)) right after the existing real objects."""
    b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items() if not k.startswith('ptv3_') and k != 'nav3r_reconstruction_quality'}
    loc = torch.tensor([center_h[0], center_h[2], center_h[1], size_h[0], size_h[2], size_h[1]], dtype=torch.float32).view(1, 1, 6)
    real = b['real_obj_pad_masks'][0]; m = int(n_real)
    def ins(t, row, pos):
        return torch.cat([t[:, :pos], row.to(t.dtype), t[:, pos:]], dim=1)
    b['query_locs'] = ins(b['query_locs'], loc, m); b['query_pad_masks'] = ins(b['query_pad_masks'], torch.ones(1, 1, dtype=torch.bool), m)
    b['real_obj_pad_masks'] = ins(b['real_obj_pad_masks'], torch.ones(1, 1, dtype=torch.bool), m); b['query_scores'] = ins(b['query_scores'], torch.ones(1, 1), m)
    b['obj_labels'] = ins(b['obj_labels'], torch.zeros(1, 1, dtype=torch.long), m)
    # segments: real objects are the first m segments (seg_center == object boxes)
    ms = b['mv_seg_fts'][0, :m]; vs = b['vocab_seg_fts'][0, :m]
    if variant == 'zeros': mf = torch.zeros(1, 1, ms.shape[-1]); vf = torch.zeros(1, 1, vs.shape[-1])
    elif variant == 'mean': mf = ms.mean(0, keepdim=True)[None]; vf = vs.mean(0, keepdim=True)[None]
    else:
        d = torch.linalg.norm(b['seg_center'][0, :m, :3] - loc[0, 0, :3], dim=-1); j = int(torch.argmin(d)); mf = ms[j][None, None]; vf = vs[j][None, None]
    b['seg_center'] = ins(b['seg_center'], loc, m); b['seg_pad_masks'] = ins(b['seg_pad_masks'], torch.ones(1, 1, dtype=torch.bool), m)
    b['mv_seg_fts'] = ins(b['mv_seg_fts'], mf, m); b['mv_seg_pad_masks'] = ins(b['mv_seg_pad_masks'], torch.ones(1, 1, dtype=torch.bool), m)
    b['vocab_seg_fts'] = ins(b['vocab_seg_fts'], vf, m); b['vocab_seg_pad_masks'] = ins(b['vocab_seg_pad_masks'], torch.ones(1, 1, dtype=torch.bool), m)
    return b, m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--caches-glob', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--gt-index', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--partition', default='confirmation'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = random.Random(a.seed)
    device = torch.device('cuda'); model, report = load_stage2(device)
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = {}
    for f in glob.glob(a.gt_index + '/index_*.jsonl'):
        for l in open(f):
            r = json.loads(l); ident_scene[r['identity']] = r['scene']
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r
    files = sorted(glob.glob(a.caches_glob)); rows = []; skipped = collections.Counter(); n_base_ok = 0; n_base_bad = 0
    for f in files:
        base = os.path.basename(f)[:-3]; ident, dec = base.rsplit('_', 1); dec = int(dec)
        if a.partition != 'all' and part.get(ident_scene.get(ident)) != a.partition: skipped['partition'] += 1; continue
        lab = labels.get(f'{ident}:{dec}')
        if lab is None: skipped['no_label'] += 1; continue
        gtp = Path(a.gt_root) / f'{ident}_{dec:04d}.npz'
        if not gtp.exists(): skipped['no_gt'] += 1; continue
        g = np.load(gtp); xyz = g['xyz_rel_fp16'].astype(np.float32) + g['origin']; inst = g['instance']; targets = set(int(t) for t in g['targets'])
        tmask = np.isin(inst, list(targets))
        if tmask.sum() < 50: skipped['target_unseen'] += 1; continue
        has_true = bool(lab['positives'])
        d = torch.load(f, map_location='cpu', weights_only=False); batch = d['batch']; base_logits = d['baseline_ground_logits'][0].float()
        n_real = int(batch['real_obj_pad_masks'][0].sum()); n_q = int(batch['query_pad_masks'].shape[1])
        if n_real == 0: skipped['no_real'] += 1; continue
        with torch.no_grad():
            o = model(to_dev({k: v for k, v in batch.items() if not k.startswith('ptv3_') and k != 'nav3r_reconstruction_quality'}, device))
        rep = o['ground_logits'][0].float().cpu(); ok = torch.allclose(rep, base_logits, atol=1e-3); n_base_ok += int(ok); n_base_bad += int(not ok)
        # oracle box (goal instance points seen so far) and a control box (random other instance with >= 200 points)
        oc, osz = box_from_points(xyz[tmask])
        others = [i for i, n in collections.Counter(inst[~tmask & (inst >= 0)].tolist()).items() if n >= 200]
        ctrl = None
        if others:
            oi = rng.choice(others); cm = inst == oi; ctrl = box_from_points(xyz[cm])
        base_dec = torch.softmax(d['baseline_decision_logits'][0].float(), -1).tolist()
        row = dict(key=f'{ident}:{dec}', identity=ident, decision=dec, goal=str(d['goal_category']), has_true_candidate=has_true, n_real=n_real, n_queries=n_q, baseline_reproduced=bool(ok),
                   base_top_object_logit=float(base_logits[:n_real].max()), base_p_object=float(base_dec[1]) if len(base_dec) > 1 else None, variants={})
        for kind, box in (('oracle', (oc, osz)), ('control', ctrl)):
            if box is None: continue
            for var in VARIANTS:
                b, pos = inject(batch, box[0], box[1], var, n_real)
                with torch.no_grad(): o2 = model(to_dev(b, device))
                lg = o2['ground_logits'][0].float().cpu(); objs = lg[:n_real + 1]; inj = float(lg[pos]); others_max = float(torch.cat([objs[:pos], objs[pos + 1:]]).max())
                rank = int((objs > inj).sum()) + 1; pdec = torch.softmax(o2['decision_logits'][0].float(), -1).cpu().tolist()
                row['variants'][f'{kind}_{var}'] = dict(injected_logit=inj, others_max=others_max, rank=rank, top1=rank == 1, p_object=float(pdec[1]) if len(pdec) > 1 else None,
                                                        others_shift_max_abs=float((torch.cat([objs[:pos], objs[pos + 1:]]) - base_logits[:n_real]).abs().max()))
        rows.append(row)
        if a.limit and len(rows) >= a.limit: break
    # aggregate
    def agg(rs, key):
        v = [r['variants'][key] for r in rs if key in r['variants']]
        if not v: return None
        return dict(n=len(v), top1_rate=float(np.mean([x['top1'] for x in v])), median_rank=float(np.median([x['rank'] for x in v])), mean_logit=float(np.mean([x['injected_logit'] for x in v])),
                    mean_others_max=float(np.mean([x['others_max'] for x in v])), mean_p_object=float(np.mean([x['p_object'] for x in v if x['p_object'] is not None])) if any(x['p_object'] is not None for x in v) else None,
                    mean_others_shift=float(np.mean([x['others_shift_max_abs'] for x in v])))
    summary = dict(args=vars(a), checkpoint_report={k: (v if isinstance(v, (int, float, str, bool)) else str(v)[:200]) for k, v in (report or {}).items()} if isinstance(report, dict) else str(report)[:300],
                   n_decisions=len(rows), baseline_reproduced=dict(ok=n_base_ok, bad=n_base_bad), skipped=dict(skipped), by_group={})
    for gname, rs in (('no_true_candidate', [r for r in rows if not r['has_true_candidate']]), ('with_true_candidate', [r for r in rows if r['has_true_candidate']]), ('all', rows)):
        summary['by_group'][gname] = dict(n=len(rs), base_mean_p_object=float(np.mean([r['base_p_object'] for r in rs if r['base_p_object'] is not None])) if rs else None,
                                          **{f'{kind}_{var}': agg(rs, f'{kind}_{var}') for kind in ('oracle', 'control') for var in VARIANTS})
    json.dump(dict(summary=summary, rows=rows), open(out / 'inject_oracle.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(n=len(rows), baseline_reproduced=summary['baseline_reproduced'], skipped=dict(skipped))))
    for gname, s in summary['by_group'].items():
        print('===', gname, 'n', s['n'], 'base P(object)', None if s['base_mean_p_object'] is None else round(s['base_mean_p_object'], 3))
        for k, v in s.items():
            if isinstance(v, dict): print('  ', k, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in v.items()})


if __name__ == '__main__':
    main()
