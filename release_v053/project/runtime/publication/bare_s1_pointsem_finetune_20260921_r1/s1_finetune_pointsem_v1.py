"""S1: semantic fine-tuning of the Nav3R point encoder (Sonata/PTv3 backbone) for point-wise goal-category segmentation
on FIXED-geometry reconstruction clouds (method change, explicitly flagged: the paper's point encoder is frozen).

Data: prepared clouds from s1_prepare_clouds_v1 (exact worker preprocessing; labels in input order).  Split: S2 scene
partition (training scenes train; selection scenes pick the checkpoint by goal mIoU; confirmation + val36 report only).
Model: PTV3TokenEncoder.from_sonata_pretrained (worker construction) with the backbone UNFROZEN + the point head
(LayerNorm-MLP 1088->256->256->7) warm-started from the frozen-feature head (R2 v2b).  Features = hierarchy-restored
Sonata features exactly as the worker's high-res cache (input order here; Morton order online - per-point head, so
order does not matter).  Loss: class-weighted CE (inverse sqrt of full-data class counts), labelled points only.
Augmentation: random rotation about the agent-frame vertical axis (coord / agent_coord / normals; grid recomputed).
Optimiser: AdamW (backbone lr 2e-5, head lr 3e-4, wd 0.05), cosine with warm-up, grad accumulation 4, bf16 autocast,
backbone kept in eval mode (no drop-path), grad clip 1.0.
mtu3d env.  Usage: python s1_finetune_pointsem_v1.py --prepared-train DIR --prepared-val36 DIR --gt-index DIR --head-init PT --out DIR [--epochs 2]
"""
import argparse, glob, json, math, os, random, sys, time, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/recon_fix_20260920/code'
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7
sys.path[:0] = [str(R / 'ptv3/sonata'), str(CODE)]


class PointHead(nn.Module):
    def __init__(self, d=1088, h=256, nc=NC):
        super().__init__(); self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, nc))

    def forward(self, x): return self.net(x)


def build_encoder(device, sonata):
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder
    enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=str(sonata), download_root=str(Path(sonata).parent), hidden_size=768, num_tokens=64, freeze_backbone=True, enable_flash=False, patch_size=128, shuffle_orders=False,
                                                  deterministic_inference_seed=20260805, initial_fusion_scale=0.01, retain_high_resolution_cache=True).to(device)
    return enc


def load_prepared(f, rotate=None):
    z = np.load(f); d = {k: z[k] for k in ('coord', 'grid_coord', 'feat', 'batch', 'offset', 'confidence', 'confidence_feature', 'agent_coord')}
    if rotate is not None:
        c, s = math.cos(rotate), math.sin(rotate); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
        coord = d['coord'] @ Rz.T; d['coord'] = coord.astype(np.float32); d['agent_coord'] = (d['agent_coord'] @ Rz.T).astype(np.float32)
        feat = d['feat'].copy(); feat[:, :3] = coord; feat[:, 6:9] = feat[:, 6:9] @ Rz.T; d['feat'] = feat.astype(np.float32)
        d['grid_coord'] = np.floor((coord - coord.min(0)) / 0.02).astype(np.int32)
    return d, z['label'].astype(np.int64), str(z['goal_category']), str(z['scene'])


def forward_features(enc, point, use_amp=True):
    from nav3r.integration.ptv3_token_encoder import numpy_ptv3_to_torch
    pt = numpy_ptv3_to_torch(point, device=next(enc.backbone.parameters()).device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
        encoded = enc.backbone(pt)
        feats, batch, levels = enc._restore_sonata_hierarchy(encoded, enc.hierarchy_merge_levels)
    return feats.float()


def metrics(conf):
    o = {}
    for k in range(NC):
        tp = conf[k, k]; fp = conf[:, k].sum() - tp; fn = conf[k, :].sum() - tp
        o[(GOAL_CATS + ['other'])[k]] = dict(iou=float(tp / max(tp + fp + fn, 1)), precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)), support=int(conf[k, :].sum()))
    o['goal_mIoU'] = float(np.mean([o[c]['iou'] for c in GOAL_CATS])); return o


@torch.no_grad()
def evaluate(enc, head, files, limit=None):
    enc.backbone.eval(); head.eval(); conf = np.zeros((NC, NC), np.int64)
    for f in (files if limit is None else files[:limit]):
        d, y, _, _ = load_prepared(f); feats = forward_features(enc, d); pred = head(feats).argmax(-1).cpu().numpy(); m = y >= 0
        np.add.at(conf, (y[m], pred[m]), 1)
    return metrics(conf)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prepared-train', required=True); ap.add_argument('--prepared-val36', required=True); ap.add_argument('--gt-index', required=True); ap.add_argument('--head-init', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sonata', default=str(R / 'ptv3/checkpoints/sonata.pth')); ap.add_argument('--epochs', type=float, default=2.0); ap.add_argument('--lr-backbone', type=float, default=2e-5); ap.add_argument('--lr-head', type=float, default=3e-4)
    ap.add_argument('--accum', type=int, default=4); ap.add_argument('--eval-every', type=int, default=800); ap.add_argument('--sel-limit', type=int, default=160); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--no-amp', action='store_true'); ap.add_argument('--backbone-init', default='', help='continue from a fine-tuned backbone state')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed); device = torch.device('cuda')
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = {}
    for f in glob.glob(a.gt_index + '/index_*.jsonl'):
        for l in open(f):
            r = json.loads(l); ident_scene[r['identity']] = r['scene']
    files = sorted(glob.glob(a.prepared_train + '/*.npz')); by = collections.defaultdict(list)
    for f in files:
        ident = os.path.basename(f)[:-4].rsplit('_', 1)[0]; by[part.get(ident_scene.get(ident), 'none')].append(f)
    val36 = sorted(glob.glob(a.prepared_val36 + '/*.npz'))
    train_files = by['training'][:a.limit] if a.limit else by['training']
    rng = random.Random(a.seed); sel_files = list(by['selection']); rng.shuffle(sel_files); sel_files = sel_files[:a.sel_limit]
    print(json.dumps(dict(clouds={k: len(v) for k, v in by.items()}, val36=len(val36), train_used=len(train_files), sel_eval=len(sel_files))), flush=True)
    # class weights from full-data label counts (subsample of training files)
    cnt = np.zeros(NC)
    for f in train_files[::max(1, len(train_files) // 300)]:
        y = np.load(f)['label']; cnt += np.bincount(y[y >= 0].astype(int), minlength=NC)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean(); wt = torch.tensor(w, dtype=torch.float32, device=device); print('class counts', cnt.astype(int).tolist(), 'weights', np.round(w, 3).tolist(), flush=True)
    enc = build_encoder(device, a.sonata); backbone = enc.backbone
    if a.backbone_init: backbone.load_state_dict(torch.load(a.backbone_init, map_location='cpu', weights_only=False)['state']); print('continuing from', a.backbone_init, flush=True)
    for p in backbone.parameters(): p.requires_grad_(True)
    backbone.eval()  # no drop-path / stochastic depth during fine-tuning; grads still flow
    head = PointHead().to(device); head.load_state_dict(torch.load(a.head_init, map_location='cpu', weights_only=False)['state'])
    n_bb = sum(p.numel() for p in backbone.parameters()); print('backbone params', n_bb, flush=True)
    opt = torch.optim.AdamW([{'params': backbone.parameters(), 'lr': a.lr_backbone}, {'params': head.parameters(), 'lr': a.lr_head}], weight_decay=0.05)
    total_steps = int(a.epochs * len(train_files) / a.accum); warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total_steps, 1)))))
    # baseline (frozen backbone + init head) on selection
    base_sel = evaluate(enc, head, sel_files); print(json.dumps(dict(step=0, selection_goal_mIoU=base_sel['goal_mIoU'], per_class={c: round(base_sel[c]['iou'], 3) for c in GOAL_CATS})), flush=True)
    best = (base_sel['goal_mIoU'], 0); torch.save(dict(state=backbone.state_dict()), out / 'best_backbone.pt'); torch.save(dict(state=head.state_dict()), out / 'best_pointsem.pt')
    hist = [dict(step=0, sel=base_sel['goal_mIoU'])]; step = 0; micro = 0; t0 = time.time(); run_loss = 0.0; n_loss = 0
    order = []
    for ep in range(math.ceil(a.epochs)):
        fl = list(train_files); rng.shuffle(fl); order += fl
    order = order[:int(a.epochs * len(train_files))]
    head.train()
    for k, f in enumerate(order):
        d, y, _, _ = load_prepared(f, rotate=rng.uniform(0, 2 * math.pi))
        yt = torch.from_numpy(y).to(device); m = yt >= 0
        if int(m.sum()) < 64: continue
        feats = forward_features(enc, d, use_amp=not a.no_amp)
        logits = head(feats)
        loss = F.cross_entropy(logits[m], yt[m], weight=wt) / a.accum; loss.backward(); run_loss += float(loss) * a.accum; n_loss += 1; micro += 1
        if micro % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % 50 == 0: print(json.dumps(dict(step=step, of=total_steps, loss=round(run_loss / max(n_loss, 1), 4), lr=sched.get_last_lr()[0], s_per_cloud=round((time.time() - t0) / max(k + 1, 1), 3))), flush=True); run_loss = 0.0; n_loss = 0
            if step % a.eval_every == 0:
                m_sel = evaluate(enc, head, sel_files); head.train(); hist.append(dict(step=step, sel=m_sel['goal_mIoU']))
                print(json.dumps(dict(step=step, selection_goal_mIoU=m_sel['goal_mIoU'], per_class={c: round(m_sel[c]['iou'], 3) for c in GOAL_CATS}, best=best[0])), flush=True)
                if m_sel['goal_mIoU'] > best[0]:
                    best = (m_sel['goal_mIoU'], step); torch.save(dict(state=backbone.state_dict()), out / 'best_backbone.pt'); torch.save(dict(state=head.state_dict()), out / 'best_pointsem.pt')
    m_sel = evaluate(enc, head, sel_files); hist.append(dict(step=step, sel=m_sel['goal_mIoU']))
    if m_sel['goal_mIoU'] > best[0]:
        best = (m_sel['goal_mIoU'], step); torch.save(dict(state=backbone.state_dict()), out / 'best_backbone.pt'); torch.save(dict(state=head.state_dict()), out / 'best_pointsem.pt')
    print(json.dumps(dict(final_step=step, selection_goal_mIoU=m_sel['goal_mIoU'], best=best)), flush=True)
    # final read-outs with the best checkpoint: confirmation (full) and val36 (full)
    backbone.load_state_dict(torch.load(out / 'best_backbone.pt', map_location='cpu', weights_only=False)['state']); head.load_state_dict(torch.load(out / 'best_pointsem.pt', map_location='cpu', weights_only=False)['state'])
    res = dict(args=vars(a), best=dict(selection_goal_mIoU=best[0], step=best[1]), history=hist, selection_baseline=base_sel)
    for name, fl in (('confirmation', by['confirmation']), ('val36', val36)):
        mm = evaluate(enc, head, fl); res[name] = mm
        print(name, 'goal mIoU', round(mm['goal_mIoU'], 4), {c: (round(mm[c]['iou'], 3), round(mm[c]['recall'], 3), round(mm[c]['precision'], 3)) for c in GOAL_CATS}, flush=True)
    json.dump(res, open(out / 'result.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
