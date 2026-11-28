"""F3' (amendment): head-level fusion of candidate-local point-cloud information into frozen MTU3D stage 2.

The frozen model runs once per decision; its ground logit and its final prompt-conditioned query feature
(``mtu3d_query_features``, 768-d) are cached.  A small trainable head adds, for REAL OBJECT candidates only,
    logit_i' = logit_i + h([geometry_i, Linear(PTv3 pooled_i), Linear(query_feature_i), logit_i, category one-hot])
(last layer zero-initialised -> exact baseline at step 0).  Frontier logits, Decision head and all MTU3D weights are
untouched.  Same splits / objective / gates as README_F3_PREREG.md (amendment section).  Controls: --inputs qfeat+logit
(no point cloud: does a better head on MTU3D's own features explain the gain?), geom+ptv3+logit (no qfeat), logit.
"""
import argparse, json, os, random, sys, time, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/bare_frame_20260918/code'
MTU3D = CODE / 'third_party/MTU3D'
CKPT = R / 'mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin'
CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
GEOM_DIM = 22


def build_frozen_model(device):
    os.environ['MTU3D_QUERY_ONLY'] = '1'; os.environ['MTU3D_OFFLINE_CHECKPOINT_INIT'] = '1'
    sys.path[:0] = [str(CODE), str(MTU3D)]
    from omegaconf import OmegaConf
    from model.build import build_model
    from nav3r.integration.mtu3d_ptv3_bridge import MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS, load_original_mtu3d_checkpoint
    cfg = OmegaConf.load(MTU3D / 'configs/embodied-pq3d-final/embodied_vle.yaml')
    model = build_model(cfg)
    load_original_mtu3d_checkpoint(model, CKPT, allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS)
    model.eval().to(device)
    for p in model.parameters(): p.requires_grad_(False)
    return model


class Head(nn.Module):
    def __init__(self, inputs, hidden=256):
        super().__init__(); self.inputs = inputs; d = len(CATS)
        if 'geom' in inputs: d += 2 * GEOM_DIM
        if 'ptv3' in inputs: self.ptv3 = nn.Sequential(nn.Linear(1088, 64), nn.LayerNorm(64)); d += 64
        if 'qfeat' in inputs: self.qf = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128)); d += 128
        if 'logit' in inputs: d += 1
        # hidden <= 0 -> a single linear layer (matched-capacity control against the F1 per-category logistic re-ranker)
        self.mlp = nn.Sequential(nn.Linear(d, 1)) if hidden <= 0 else nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer('geom_mu', torch.zeros(GEOM_DIM)); self.register_buffer('geom_sd', torch.ones(GEOM_DIM))
        self.register_buffer('logit_mu', torch.zeros(1)); self.register_buffer('logit_sd', torch.ones(1))

    def forward(self, geom, ptv3, ptv3_valid, qfeat, logit, cat_idx):
        parts = [F.one_hot(cat_idx, len(CATS)).float().expand(geom.shape[0], -1)]
        if 'geom' in self.inputs:
            miss = torch.isnan(geom); g = torch.where(miss, self.geom_mu.expand_as(geom), geom); parts += [((g - self.geom_mu) / self.geom_sd).clamp(-6, 6), miss.float()]
        if 'ptv3' in self.inputs: parts.append(self.ptv3(torch.nan_to_num(ptv3.float(), nan=0.0)) * ptv3_valid.float().unsqueeze(-1))
        if 'qfeat' in self.inputs: parts.append(self.qf(qfeat.float()))
        if 'logit' in self.inputs: parts.append(((logit - self.logit_mu) / self.logit_sd).unsqueeze(-1))
        return self.mlp(torch.cat(parts, -1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', required=True); ap.add_argument('--out', required=True); ap.add_argument('--inputs', default='geom+ptv3+qfeat+logit')
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=256); ap.add_argument('--wd', type=float, default=1e-3); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--feature-cache', default=None, help='path to cache frozen forward outputs (logits + query features)')
    ap.add_argument('--positives-json', default=None, help="override teacher positives with {'episode:decision_index': [indices]} (e.g. strict 'candidate is the goal instance' labels)")
    ap.add_argument('--eval-positives-json', default=None, help='optional second label set reported alongside (read-out only)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    for f in sorted(Path(a.packed).glob('pack_*.pt')): rows += torch.load(f, weights_only=False)
    if a.limit: rows = rows[:a.limit]
    if a.positives_json:
        override = json.load(open(a.positives_json)); missing = 0
        for r in rows:
            key = f"{r['episode']}:{r['decision_index']}"
            if key in override:
                r['teacher_positives'] = list(r['positives']); r['positives'] = [int(i) for i in override[key]]; r['object_row'] = bool(r['positives'])
            else:
                missing += 1
        print('positives overridden from', a.positives_json, 'missing keys', missing, 'object rows now', sum(1 for r in rows if r['object_row']), flush=True)
    # pass 1: frozen forward once per row (cached across seeds / input variants)
    cache_path = Path(a.feature_cache) if a.feature_cache else out / 'frozen_features.pt'
    if cache_path.exists():
        feats = torch.load(cache_path, weights_only=False); g0 = feats.pop('_g0')
    else:
        model = build_frozen_model(device); feats = {}; diffs = []; t0 = time.time()
        with torch.no_grad():
            for r in rows:
                b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in r['batch'].items()}
                d = model(b); lg = d['ground_logits'][0].float().cpu(); qf = d['mtu3d_query_features'][0].half().cpu()
                diffs.append(float((lg - r['baseline_ground_logits'][0]).abs().max()))
                feats[r['decision_row']] = dict(logit=lg, qfeat=qf, decision=d['decision_logits'][0].float().cpu())
        g0 = dict(max_abs_diff_frozen_vs_cached=max(diffs), rows=len(rows), seconds=time.time() - t0)
        feats['_g0'] = g0; torch.save(feats, cache_path); feats.pop('_g0')
        del model; torch.cuda.empty_cache()
    print('G0', g0, flush=True)
    part = collections.defaultdict(list)
    for r in rows: part[r['partition']].append(r)
    train = [r for r in part['training'] if r['object_row']]
    head = Head(a.inputs.split('+'), hidden=a.hidden).to(device)
    G = torch.cat([r['geom'][r['batch']['real_obj_pad_masks'][0]] for r in train]); mu = torch.nanmedian(G, 0).values; sd = torch.tensor([float(np.nanstd(G[:, j].numpy())) for j in range(G.shape[1])]) + 1e-6
    head.geom_mu.copy_(mu.to(device)); head.geom_sd.copy_(sd.to(device))
    L = torch.cat([feats[r['decision_row']]['logit'][r['batch']['real_obj_pad_masks'][0]] for r in train]); head.logit_mu.fill_(float(L.mean())); head.logit_sd.fill_(float(L.std()) + 1e-6)
    # move per-row tensors to device once
    data = {}
    for r in rows:
        f = feats[r['decision_row']]
        data[r['decision_row']] = dict(real=r['batch']['real_obj_pad_masks'][0].to(device), geom=r['geom'].to(device), ptv3=r['ptv3'].to(device), ptv3_valid=r['ptv3_valid'].to(device),
                                       qfeat=f['qfeat'].to(device), logit=f['logit'].to(device), cat=torch.tensor(CATS.index(r['category']), device=device), pos=set(r['positives']))

    def fused(r):
        x = data[r['decision_row']]
        return x['logit'] + head(x['geom'], x['ptv3'], x['ptv3_valid'], x['qfeat'], x['logit'], x['cat']) * x['real'].float(), x

    def evaluate(rs):
        head.eval(); n = 0; cb_n = 0; cn_n = 0; resc = 0; brok = 0; hi = 0; hif = 0; by_scene = collections.defaultdict(list); by_cat = collections.defaultdict(lambda: [0, 0, 0]); per = []
        with torch.no_grad():
            for r in rs:
                if not r['object_row']: continue
                lg, x = fused(r); base = x['logit']; real = x['real']; pos = x['pos']
                jb = int(torch.argmax(torch.where(real, base, torch.full_like(base, -1e9)))); jn = int(torch.argmax(torch.where(real, lg, torch.full_like(lg, -1e9))))
                cb, cn = jb in pos, jn in pos; n += 1; cb_n += cb; cn_n += cn; resc += (cn and not cb); brok += (cb and not cn)
                if not cb and float(base[jb]) >= -3.1944684982299805: hi += 1; hif += int(cn)
                by_scene[r['scene']].append(int(cn) - int(cb)); c = by_cat[r['category']]; c[0] += 1; c[1] += cb; c[2] += cn
                per.append(dict(row=r['decision_row'], base=cb, new=cn, pick_base=jb, pick_new=jn))
        head.train()
        rng = np.random.default_rng(20260919); keys = sorted(by_scene); arrs = [np.asarray(by_scene[k]) for k in keys]
        boots = np.array([np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).sum() for _ in range(5000)]) if keys else np.zeros(1)
        return dict(n=n, pick_correct_base=cb_n / max(n, 1), pick_correct_new=cn_n / max(n, 1), rescued=resc, broken=brok, net_rescue=cn_n - cb_n,
                    net_rescue_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], high_logit_wrong=hi, high_logit_wrong_fixed=hif,
                    by_category={k: dict(n=v[0], base=v[1] / v[0], new=v[2] / v[0]) for k, v in by_cat.items()}), per

    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    history = []; best = None; t0 = time.time()
    for ep in range(a.epochs):
        random.shuffle(train); tot = 0.0
        for i in range(0, len(train), 32):
            loss = 0.0
            for r in train[i:i + 32]:
                lg, x = fused(r); lr_ = lg[x['real']]; idx = torch.nonzero(x['real']).squeeze(-1).tolist(); pm = torch.tensor([j in x['pos'] for j in idx], device=device)
                loss = loss + (torch.logsumexp(lr_, 0) - torch.logsumexp(lr_[pm], 0))
            loss = loss / len(train[i:i + 32]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tot += float(loss) * len(train[i:i + 32])
        sel, _ = evaluate(part['selection']); rec = dict(epoch=ep, train_loss=tot / len(train), selection=sel, seconds=time.time() - t0); history.append(rec)
        print(json.dumps(dict(epoch=ep, loss=round(rec['train_loss'], 4), sel_pick=round(sel['pick_correct_new'], 4), sel_base=round(sel['pick_correct_base'], 4), sel_net=sel['net_rescue'], t=round(rec['seconds']))), flush=True)
        key = (sel['pick_correct_new'], -rec['train_loss'])
        if best is None or key > best[0]:
            best = (key, ep); torch.save(dict(state=head.state_dict(), args=vars(a), epoch=ep, selection=sel), out / 'best_head.pt')
    head.load_state_dict(torch.load(out / 'best_head.pt', weights_only=False)['state'])
    conf, per = evaluate(part['confirmation']); sel, _ = evaluate(part['selection'])
    result = dict(args=vars(a), g0=g0, best_epoch=best[1], history=history, selection=sel, confirmation=conf, per_decision_confirmation=per)
    json.dump(result, open(out / 'result.json', 'w'), indent=1, default=float)
    print('CONFIRMATION', json.dumps({k: v for k, v in conf.items() if k != 'by_category'}), 'by_cat', conf['by_category'], flush=True)


if __name__ == '__main__':
    main()
