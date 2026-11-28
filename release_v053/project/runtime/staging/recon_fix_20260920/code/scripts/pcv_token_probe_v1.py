#!/usr/bin/env python3
"""pcv_token_probe_v1 -- learned attention pooling over the 64 frozen PTv3 tokens.

The r1 probes pooled each candidate's 64 PTv3 tokens with a masked mean || masked max, which
throws away every bit of within-candidate structure (which token, at what radius, with what
confidence).  The r1 report listed a learned attention pooler as "the single most obvious
unfinished piece of Exp 1", and it matters: against a properly calibrated reference the mean||max
reader buys nothing measurable over a no-point-evidence prior, so the open question is whether
that is a property of the point cloud or of the reader.

This script answers it with the smallest honest experiment:

  `tokens`  re-reads every v26 cache once and stores, per candidate, T=16 REPRESENTATIVE tokens
            (per-shell quota, top confidence inside each shell) with their 1088-D features, a
            small per-token descriptor and a validity mask.  No MTU3D forward is needed.
  `probe`   trains three readers over exactly the same inputs and compares them:
              attn     learned multi-head attention pooling over the T tokens
              uniform  IDENTICAL architecture with the attention logits forced to zero, i.e.
                       masked mean pooling of the same projected tokens -- this is the control
                       that isolates the learned attention from the extra projection capacity
              maxonly  projection + masked max only
            plus the two references that matter: `geom_only` (no point evidence at all) and the
            frozen r1 `ptv3` arm (mean||max over all 64 raw tokens).
            Evaluated with the same scene-disjoint 5-fold CV over all 145 S2 scenes as
            pcv_controls_v2.py, and on the r1 confirmation scenes.

EXPLORATORY / POST-HOC throughout: this was added after the r1 preregistered evaluation.  It runs
no policy and touches nothing confirmatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

R = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
         "physbench_nav3r_objectnav_20260814/runtime")
CODE = R / "staging/bare_frame_20260918/code"
MTU3D_ROOT = CODE / "third_party/MTU3D"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

OUT = R / "ptv3/pcv_probes_20260919_r1"
TOKENS = 16                 # representative tokens kept per candidate
SHELL_QUOTA = (6, 6, 4)     # budget per PTv3 shell (0-0.5 m, 0.5-1.5 m, 1.5-3.0 m)
TOKEN_DIM = 1088
TOKEN_SCALARS = 8


# --------------------------------------------------------------------------- #
# stage 1: token extraction
# --------------------------------------------------------------------------- #
def select_tokens(local, torch, device):
    """[N,T,1088] fp16 tokens, [N,T,8] descriptors, [N,T] mask -- deterministic selection.

    Per candidate: inside each PTv3 shell take the highest-confidence tokens up to that shell's
    quota; then fill any unused budget with the highest-confidence tokens left over.  Ties break
    on the token's own index, so the choice does not depend on sort stability of equal keys.
    """
    tokens = local["local_backbone_features"][0].to(device=device, dtype=torch.float16)  # [N,64,1088]
    mask = local["local_point_mask"][0].bool().to(device)                                # [N,64]
    n, k = mask.shape
    conf = local["local_confidence"][0].to(device=device, dtype=torch.float32).squeeze(-1)
    dist = local["local_point_distance"][0].to(device=device, dtype=torch.float32)
    obs = local["local_observation_count"][0].to(device=device, dtype=torch.float32)
    age = local["local_age"][0].to(device=device, dtype=torch.float32)
    shell = local["local_shell_index"][0].to(device=device, dtype=torch.long).clamp(0, 2)
    near = local["local_semantic_nearest_segment_distance_m"][0].to(device=device, dtype=torch.float32)

    idx = torch.arange(k, device=device, dtype=torch.float32).unsqueeze(0).expand(n, k)
    key = conf - 1e-6 * idx                     # confidence, deterministic tie-break on index
    key = key.masked_fill(~mask, float("-inf"))
    for s, quota in enumerate(SHELL_QUOTA):
        member = mask & (shell == s)
        local_key = key.masked_fill(~member, float("-inf"))
        order = torch.argsort(local_key, dim=1, descending=True)
        position = torch.empty_like(order)
        position.scatter_(1, order, torch.arange(k, device=device).unsqueeze(0).expand(n, k))
        quota_hit = member & (position < quota)
        key = torch.where(quota_hit, key + 1e4, key)      # promote everything inside its quota
    order = torch.argsort(key, dim=1, descending=True)[:, :TOKENS]
    chosen_mask = torch.gather(mask, 1, order)
    gather = order.unsqueeze(-1).expand(n, TOKENS, TOKEN_DIM)
    chosen = torch.gather(tokens, 1, gather)
    chosen = torch.where(chosen_mask.unsqueeze(-1), chosen, torch.zeros_like(chosen))
    descriptor = torch.stack([
        torch.gather(dist, 1, order),
        torch.gather(conf, 1, order),
        torch.gather(obs, 1, order) / 16.0,
        torch.gather(age, 1, order) / 64.0,
        (torch.gather(shell, 1, order) == 0).float(),
        (torch.gather(shell, 1, order) == 1).float(),
        (torch.gather(shell, 1, order) == 2).float(),
        torch.gather(near, 1, order),
    ], dim=-1)
    descriptor = torch.nan_to_num(descriptor, nan=0.0, posinf=0.0, neginf=0.0)
    descriptor = torch.where(chosen_mask.unsqueeze(-1), descriptor, torch.zeros_like(descriptor))
    return chosen, descriptor.to(torch.float16), chosen_mask


def command_tokens(args) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path[:0] = [str(CODE), str(MTU3D_ROOT)]
    from scripts import train_online_candidate_local_ptv3_mtu3d_v26 as v26
    import torch

    device = torch.device(args.device)
    label_path = (R / "objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918/"
                      "teacher_labels_complete600.jsonl")
    rows = v26.read_labels([label_path])
    scenes = sorted({str(r["scene_id"]) for r in rows})
    mine = {s for i, s in enumerate(scenes) if i % args.shards == args.shard}
    rows = [r for r in rows if str(r["scene_id"]) in mine]
    print(f"[tok {args.shard}/{args.shards}] {len(rows)} rows over {len(mine)} scenes", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, desc, msk, meta, offsets = [], [], [], [], [0]
    started = time.time()
    with torch.no_grad():
        for position, row in enumerate(rows):
            batch, local, _, _ = v26.load_decision(row, device)
            chosen, descriptor, chosen_mask = select_tokens(local, torch, device)
            n = int(batch["query_pad_masks"].shape[1])
            if chosen.shape[0] != n:
                raise RuntimeError(f"token rows {chosen.shape[0]} != candidates {n}")
            tok.append(chosen.cpu())
            desc.append(descriptor.cpu())
            msk.append(chosen_mask.cpu())
            offsets.append(offsets[-1] + n)
            meta.append({"scene_id": str(row["scene_id"]),
                         "identity": str(row["episode_identity_sha256"]),
                         "decision_index": int(row["decision_index"]),
                         "candidate_count": n})
            del batch, local, chosen, descriptor, chosen_mask
            if (position + 1) % 200 == 0:
                rate = (time.time() - started) / (position + 1)
                print(f"[tok {args.shard}] {position+1}/{len(rows)} {rate:.3f}s/row "
                      f"eta {(len(rows)-position-1)*rate/60:.1f} min", flush=True)
    payload = {
        "schema": "nav3r-pcv-token-shard/v1", "shard": args.shard, "shards": args.shards,
        "tokens_per_candidate": TOKENS, "shell_quota": list(SHELL_QUOTA),
        "token_dim": TOKEN_DIM, "descriptor_dim": TOKEN_SCALARS,
        "descriptor_fields": ["distance_m", "confidence", "observation_count/16", "age/64",
                              "shell==0", "shell==1", "shell==2", "nearest_segment_distance_m"],
        "offsets": torch.tensor(offsets, dtype=torch.long), "meta": meta,
        "tok": torch.cat(tok), "desc": torch.cat(desc), "mask": torch.cat(msk),
    }
    path = out_dir / f"tokens_{args.shard:02d}.pt"
    torch.save(payload, path)
    print(f"[tok {args.shard}] wrote {path} ({path.stat().st_size/1e9:.2f} GB), "
          f"{len(meta)} decisions, {offsets[-1]} candidates", flush=True)


# --------------------------------------------------------------------------- #
# stage 2: attention probe
# --------------------------------------------------------------------------- #
def load_tokens(token_dir: Path, data, view, torch, device):
    """Gather the token tensors for exactly the rows of `view.src`, in that order."""
    want = {(m["identity"], int(m["decision_index"])): g for g, m in enumerate(data.meta)}
    src = view.src.cpu().numpy()
    group_of = data.group_of_row.cpu().numpy()
    start_of = data.row_start.cpu().numpy()
    target = np.full(int(data.features.shape[0]), -1, dtype=np.int64)
    target[src] = np.arange(src.size)
    total = int(src.size)
    tok = torch.zeros((total, TOKENS, TOKEN_DIM), dtype=torch.float16, device=device)
    desc = torch.zeros((total, TOKENS, TOKEN_SCALARS), dtype=torch.float16, device=device)
    mask = torch.zeros((total, TOKENS), dtype=torch.bool, device=device)
    filled = 0
    for path in sorted(Path(token_dir).glob("tokens_*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("schema") != "nav3r-pcv-token-shard/v1":
            raise ValueError(f"unexpected token shard schema in {path}")
        if int(blob["tokens_per_candidate"]) != TOKENS:
            raise ValueError(f"{path} has T={blob['tokens_per_candidate']}, expected {TOKENS}")
        offsets = blob["offsets"].tolist()
        take_src, take_dst = [], []
        for index, item in enumerate(blob["meta"]):
            key = (str(item["identity"]), int(item["decision_index"]))
            group = want.get(key)
            if group is None:                     # decision dropped by the per-scene cap
                continue
            length = offsets[index + 1] - offsets[index]
            if length != int(data.row_len[group]):
                raise RuntimeError(f"candidate count mismatch for {key}")
            base = int(start_of[group])
            for offset in range(length):
                destination = int(target[base + offset])
                if destination >= 0:
                    take_src.append(offsets[index] + offset)
                    take_dst.append(destination)
        if not take_src:
            del blob
            continue
        s = torch.tensor(take_src, dtype=torch.long)
        d = torch.tensor(take_dst, dtype=torch.long, device=device)
        tok.index_copy_(0, d, blob["tok"].index_select(0, s).to(device))
        desc.index_copy_(0, d, blob["desc"].index_select(0, s).to(device))
        mask.index_copy_(0, d, blob["mask"].index_select(0, s).to(device))
        filled += len(take_src)
        del blob, s, d
    if filled != total:
        raise RuntimeError(f"token gather filled {filled}/{total} rows")
    # sanity: the shard's own token count must agree with the pooled ptv3_geom count feature
    expected = (data.block("ptv3_geom", view.src)[:, 0].float() * 64.0).round().clamp(max=TOKENS)
    got = mask.sum(-1).float()
    if float((expected - got).abs().max()) > 0.51:
        raise RuntimeError("token mask disagrees with the r1 ptv3_geom token count")
    return tok, desc, mask


class TokenReader:
    """proj -> (learned attention | uniform | max) pooling -> MLP head over the dense context."""

    def __init__(self, mode: str, context_dim: int, torch, *, proj: int = 256, heads: int = 4,
                 hidden: int = 256, device=None):
        import torch.nn as nn
        self.mode = mode
        self.torch = torch
        self.proj = nn.Linear(TOKEN_DIM, proj)
        self.norm = nn.LayerNorm(proj)
        self.score = nn.Linear(proj + TOKEN_SCALARS, heads)
        pooled = proj * heads + proj if mode.startswith("attn") else (
            proj + proj if mode == "uniform" else proj)
        self.head = nn.Sequential(nn.Linear(pooled + context_dim, hidden), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, 1))
        self.heads = heads
        self.modules = nn.ModuleList([self.proj, self.norm, self.score, self.head])
        if device is not None:
            self.modules.to(device)

    def parameters(self):
        return self.modules.parameters()

    def state_dict(self):
        return self.modules.state_dict()

    def load_state_dict(self, state):
        self.modules.load_state_dict(state)

    def train(self):
        self.modules.train()

    def eval(self):
        self.modules.eval()

    def __call__(self, tok, desc, mask, context):
        torch = self.torch
        projected = self.norm(self.proj(tok.float()))                       # [B,T,P]
        valid = mask.unsqueeze(-1).float()
        count = valid.sum(1).clamp_min(1.0)
        neg = torch.finfo(torch.float32).min / 4
        pooled_max = torch.where(mask.unsqueeze(-1), projected,
                                 torch.full_like(projected, neg)).amax(1)
        pooled_max = torch.where(mask.any(1, keepdim=True), pooled_max,
                                 torch.zeros_like(pooled_max))
        if self.mode == "maxonly":
            pooled = pooled_max
        else:
            if self.mode.startswith("attn"):
                logits = self.score(torch.cat([projected, desc.float()], dim=-1))     # [B,T,H]
                logits = logits.masked_fill(~mask.unsqueeze(-1), neg)
                weight = torch.softmax(logits, dim=1)
                weight = torch.where(mask.any(1, keepdim=True).unsqueeze(-1), weight,
                                     torch.zeros_like(weight))
                attended = torch.einsum("bth,btp->bhp", weight, projected)
                pooled = torch.cat([attended.reshape(attended.shape[0], -1), pooled_max], dim=-1)
            else:                                                            # uniform control
                mean = (projected * valid).sum(1) / count
                pooled = torch.cat([mean, pooled_max], dim=-1)
        return self.head(torch.cat([pooled, context], dim=-1)).squeeze(-1)


def fit_token_probe(reader_mode, tok, desc, mask, context, view, train_groups, val_groups, *,
                    lr, wd, epochs, patience, batch_groups, seed, torch, device, heads=4):
    train_t = torch.tensor(train_groups, device=device, dtype=torch.long)
    val_t = torch.tensor(val_groups, device=device, dtype=torch.long)
    from scripts import pcv_probes_v1 as P
    train_rows, _, _, _ = P.rows_for_groups(view, train_t, torch)
    mean, std = P.norm_stats(context, train_rows, torch)
    torch.manual_seed(seed)
    reader = TokenReader(reader_mode, context.shape[1], torch, heads=heads, device=device)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=lr, weight_decay=wd)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best = {"top1": -1.0, "epoch": -1, "state": None}

    def scores_for(rows):
        ctx = context.index_select(0, rows).float().sub_(mean).div_(std)
        return reader(tok.index_select(0, rows), desc.index_select(0, rows),
                      mask.index_select(0, rows), ctx)

    def evaluate(groups_t):
        reader.eval()
        rows, gpos, offset, lengths = P.rows_for_groups(view, groups_t, torch)
        pieces = []
        with torch.no_grad():
            for start in range(0, rows.numel(), 8192):
                pieces.append(scores_for(rows[start:start + 8192]))
        values = torch.cat(pieces) if pieces else torch.zeros(0, device=device)
        size = int(lengths.max())
        dense = P.dense_pack(values, gpos, offset, groups_t.numel(), size, torch, float("-inf"))
        ydense = P.dense_pack(view.y.index_select(0, rows).float(), gpos, offset,
                              groups_t.numel(), size, torch, 0.0)
        top = dense.argmax(dim=1)
        return float((ydense.gather(1, top.unsqueeze(1)).squeeze(1) > 0.5).float().mean()), values

    for epoch in range(epochs):
        reader.train()
        perm = torch.randperm(train_t.numel(), generator=generator).to(device)
        for start in range(0, train_t.numel(), batch_groups):
            selected = train_t.index_select(0, perm[start:start + batch_groups])
            rows, gpos, offset, lengths = P.rows_for_groups(view, selected, torch)
            values = scores_for(rows)
            size = int(lengths.max())
            dense = P.dense_pack(values, gpos, offset, selected.numel(), size, torch, float("-inf"))
            ydense = P.dense_pack(view.y.index_select(0, rows).float(), gpos, offset,
                                  selected.numel(), size, torch, 0.0) > 0.5
            loss = (torch.logsumexp(dense, dim=1) - torch.logsumexp(
                torch.where(ydense, dense, torch.full_like(dense, float("-inf"))), dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 5.0)
            optimizer.step()
        top1, _ = evaluate(val_t)
        if top1 > best["top1"]:
            best = {"top1": top1, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in reader.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break
    reader.load_state_dict(best["state"])
    reader.eval()
    return reader, mean, std, best


TOKEN_GRID = [
    {"lr": 1e-3, "wd": 1e-4},
    {"lr": 3e-3, "wd": 1e-4},
    {"lr": 1e-3, "wd": 1e-2},
]
TOKEN_ARMS = ["attn", "attn1", "uniform", "maxonly"]
TOKEN_HEADS = {"attn": 4, "attn1": 1, "uniform": 1, "maxonly": 1}


def command_probe(args) -> None:
    import torch
    from scripts import pcv_probes_v1 as P
    from scripts import pcv_controls_v2 as C

    device = torch.device(args.device)
    started = time.time()
    data = P.ProbeData(OUT / "features", cap=args.cap, device=device, torch=torch)
    view = P.TaskView(data, args.task, torch)
    split = P.load_split()
    scenes_all = sorted(set(split["training"]) | set(split["selection"]) | set(split["confirmation"]))
    folds = C.scene_folds(scenes_all, args.folds, args.fold_seed)

    tok, desc, mask = load_tokens(Path(args.tokens), data, view, torch, device)
    print(f"[{args.task}] tokens {tuple(tok.shape)} ({tok.numel()*2/1e9:.1f} GB), "
          f"valid tokens/candidate {float(mask.sum(-1).float().mean()):.2f}", flush=True)
    # the dense context the token reader sees in addition to the tokens
    context = torch.cat([data.block("ptv3_geom", view.src), data.block("cand_geom", view.src),
                         data.goal.index_select(0, torch.tensor(view.groups, device=device,
                                                                dtype=torch.long)
                                                .index_select(0, view.grp))], dim=1)
    print(f"[{args.task}] context dim {context.shape[1]}", flush=True)

    order_positions, fold_train, fold_inner, fold_test = [], [], [], []
    for index, fold in enumerate(folds):
        positions = view.subset(set(fold))
        order_positions.append(positions)
        test_scenes = set(fold)
        rest = [s for s in scenes_all if s not in test_scenes]
        rng = np.random.default_rng(args.fold_seed + 1000 + index)
        inner = set(rng.choice(rest, size=max(2, len(rest) // 5), replace=False).tolist())
        fold_train.append(np.asarray([g for g in range(view.n_groups)
                                      if view.scene[g] not in test_scenes and view.scene[g] not in inner]))
        fold_inner.append(np.asarray([g for g in range(view.n_groups) if view.scene[g] in inner]))
        fold_test.append(torch.tensor(positions, device=device, dtype=torch.long))
    positions_all = np.concatenate(order_positions)
    scenes = view.scene[positions_all]

    per_arm: dict[str, dict[str, np.ndarray]] = {}
    arm_info: dict[str, Any] = {}

    # reference arms scored from the r1 feature shards, same folds, same protocol
    within = P.derangement_rows(data, torch, seed=args.seed + 101)
    for name in ("geom_only", "ptv3", "ptv3_perm"):
        spec = C.feature_sets()[name]
        X = P.build_matrix(data, view, spec, within, torch)
        pieces, picks = {m: [] for m in C.METRICS}, []
        for index in range(len(folds)):
            best = None
            for config in P.GRID:
                model, mean, std, info = P.fit_probe(
                    X, view, fold_train[index], fold_inner[index], kind=config["kind"],
                    lr=config["lr"], wd=config["wd"], epochs=args.epochs, patience=args.patience,
                    batch_groups=256, seed=args.seed, torch=torch)
                if best is None or info["top1"] > best["inner_top1"]:
                    best = {**config, "inner_top1": info["top1"], "state": info["state"],
                            "mean": mean, "std": std, "best_epoch": info["epoch"]}
                del model
            model = P.make_model(best["kind"], X.shape[1], torch).to(device)
            model.load_state_dict(best["state"])
            model.eval()
            rows, _, _, _ = P.rows_for_groups(view, fold_test[index], torch)
            with torch.no_grad():
                values = P.score_rows(model, X, rows, best["mean"], best["std"], torch)
            metrics = P.full_metrics(values, view, fold_test[index], torch)
            for m in C.METRICS:
                pieces[m].append(metrics[m])
            picks.append({k: best[k] for k in ("kind", "lr", "wd", "inner_top1", "best_epoch")})
            del model
            torch.cuda.empty_cache()
        per_arm[name] = {m: np.concatenate(pieces[m]) for m in C.METRICS}
        arm_info[name] = {"doc": spec["doc"], "dim": int(X.shape[1]), "config_per_fold": picks,
                          "source": "r1 feature shards, refit per fold"}
        print(f"[{args.task}] ref {name:12s} top1={100*float(np.mean(per_arm[name]['top1'])):.2f} "
              f"({time.time()-started:.0f}s)", flush=True)
        del X
        torch.cuda.empty_cache()

    for mode in TOKEN_ARMS:
        pieces, picks = {m: [] for m in C.METRICS}, []
        for index in range(len(folds)):
            best = None
            for config in TOKEN_GRID:
                reader, mean, std, info = fit_token_probe(
                    mode, tok, desc, mask, context, view, fold_train[index], fold_inner[index],
                    lr=config["lr"], wd=config["wd"], epochs=args.epochs, patience=args.patience,
                    batch_groups=args.token_batch_groups, seed=args.seed, torch=torch,
                    device=device, heads=TOKEN_HEADS[mode])
                if best is None or info["top1"] > best["inner_top1"]:
                    best = {**config, "inner_top1": info["top1"], "reader": reader,
                            "mean": mean, "std": std, "best_epoch": info["epoch"]}
            reader = best["reader"]
            rows, _, _, _ = P.rows_for_groups(view, fold_test[index], torch)
            chunks = []
            with torch.no_grad():
                for start in range(0, rows.numel(), 8192):
                    piece = rows[start:start + 8192]
                    ctx = context.index_select(0, piece).float().sub_(best["mean"]).div_(best["std"])
                    chunks.append(reader(tok.index_select(0, piece), desc.index_select(0, piece),
                                         mask.index_select(0, piece), ctx))
            values = torch.cat(chunks)
            metrics = P.full_metrics(values, view, fold_test[index], torch)
            for m in C.METRICS:
                pieces[m].append(metrics[m])
            picks.append({k: best[k] for k in ("lr", "wd", "inner_top1", "best_epoch")})
            torch.cuda.empty_cache()
        name = f"ptv3_token_{mode}"
        per_arm[name] = {m: np.concatenate(pieces[m]) for m in C.METRICS}
        arm_info[name] = {
            "doc": {"attn": "learned multi-head attention pooling (4 heads) over the T representative "
                            "PTv3 tokens, conditioned on each token's distance/confidence/observations/"
                            "age/shell, concatenated with a masked max over the same projected tokens",
                    "attn1": "learned SINGLE-head attention pooling over the same tokens; its pooled "
                             "width and head parameter count are IDENTICAL to the `uniform` control, so "
                             "attn1 - uniform isolates the learned attention with nothing else changed",
                    "uniform": "CONTROL: identical architecture and identical inputs with the attention "
                               "logits forced to zero (masked mean of the same projected tokens), which "
                               "isolates the learned attention from the extra projection capacity",
                    "maxonly": "CONTROL: projection + masked max only"}[mode],
            "tokens_per_candidate": TOKENS, "shell_quota": list(SHELL_QUOTA),
            "attention_heads": TOKEN_HEADS[mode],
            "context_dim": int(context.shape[1]), "config_per_fold": picks}
        print(f"[{args.task}] {name:20s} top1={100*float(np.mean(per_arm[name]['top1'])):.2f} "
              f"({time.time()-started:.0f}s)", flush=True)

    pairs = [
        ("ATT_attn1_vs_uniform", "ptv3_token_attn1", "ptv3_token_uniform",
         "THE CLEAN ATTENTION TEST: identical architecture, identical inputs, identical pooled width "
         "and head parameter count; the only difference is whether the pooling weights are learned"),
        ("ATT_attn1_vs_geom_only", "ptv3_token_attn1", "geom_only", "descriptive"),
        ("ATT_attn1_vs_ptv3_meanmax", "ptv3_token_attn1", "ptv3", "descriptive"),
        ("ATT_attn_vs_geom_only", "ptv3_token_attn", "geom_only",
         "does a BETTER point reader beat a no-point-evidence prior where mean||max did not?"),
        ("ATT_attn_vs_ptv3_meanmax", "ptv3_token_attn", "ptv3",
         "learned attention over 16 representative tokens vs the r1 mean||max over all 64"),
        ("ATT_attn_vs_uniform", "ptv3_token_attn", "ptv3_token_uniform",
         "the learned attention itself, holding architecture and inputs fixed"),
        ("ATT_attn_vs_maxonly", "ptv3_token_attn", "ptv3_token_maxonly", "descriptive"),
        ("ATT_uniform_vs_geom_only", "ptv3_token_uniform", "geom_only", "descriptive"),
        ("ATT_uniform_vs_ptv3_meanmax", "ptv3_token_uniform", "ptv3", "descriptive"),
        ("ATT_attn_vs_ptv3_perm", "ptv3_token_attn", "ptv3_perm",
         "for comparison with the r1 C1 number only; ptv3_perm is NOT a calibrated reference"),
    ]
    deltas = {}
    for label, a, b, note in pairs:
        deltas[label] = {"a": a, "b": b, "note": note}
        for metric in C.METRICS:
            deltas[label][metric] = P.paired_delta(per_arm[a][metric], per_arm[b][metric], scenes,
                                                   replicates=args.bootstrap, seed=args.seed + 7)
        deltas[label]["significant_top1"] = bool(deltas[label]["top1"]["ci95_low"] > 0
                                                 or deltas[label]["top1"]["ci95_high"] < 0)
    report = {
        "schema": "nav3r-pcv-token-attention/v1", "exploratory": True, "post_hoc": True,
        "banner": ("EXPLORATORY, POST-HOC. Added after the r1 preregistered evaluation to close the "
                   "one spec item r1 left open (a learned attention pooler over the 64 PTv3 tokens). "
                   "Same scene-disjoint 5-fold CV over all 145 S2 scenes as pcv_controls_v2.py. "
                   "No policy was run or changed."),
        "task": args.task, "task_doc": P.TASKS[args.task]["doc"],
        "tokens_per_candidate": TOKENS, "shell_quota": list(SHELL_QUOTA),
        "token_selection": ("per candidate, inside each PTv3 shell take the highest-confidence "
                            "tokens up to that shell's quota (6/6/4), then fill any unused budget "
                            "with the highest-confidence tokens left over; ties break on token index"),
        "folds": {"k": args.folds, "fold_seed": args.fold_seed,
                  "scenes_per_fold": [len(f) for f in folds]},
        "decisions": int(len(positions_all)), "scenes": int(len(set(scenes.tolist()))),
        "cap_decisions_per_scene": args.cap, "seed": args.seed,
        "bootstrap_replicates": args.bootstrap,
        "mean_valid_tokens_per_candidate": float(mask.sum(-1).float().mean()),
        "arms": arm_info,
        "results": {name: {metric: C.boot(metrics[metric], scenes, args.seed + 7, args.bootstrap)
                           for metric in C.METRICS} for name, metrics in per_arm.items()},
        "paired_deltas": deltas,
        "seconds": round(time.time() - started, 1),
    }
    path = OUT / f"token_attention_{args.task}.json"
    if path.exists() and not args.force:
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {path}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    node = sub.add_parser("tokens")
    node.add_argument("--out", required=True)
    node.add_argument("--shard", type=int, default=0)
    node.add_argument("--shards", type=int, default=1)
    node.add_argument("--device", default="cuda:0")
    node.set_defaults(func=command_tokens)
    node = sub.add_parser("probe")
    node.add_argument("--tokens", required=True)
    node.add_argument("--task", required=True)
    node.add_argument("--device", default="cuda:0")
    node.add_argument("--cap", type=int, default=96)
    node.add_argument("--seed", type=int, default=20260919)
    node.add_argument("--epochs", type=int, default=30)
    node.add_argument("--patience", type=int, default=6)
    node.add_argument("--batch-groups", type=int, default=256)
    node.add_argument("--token-batch-groups", type=int, default=64)
    node.add_argument("--bootstrap", type=int, default=10000)
    node.add_argument("--folds", type=int, default=5)
    node.add_argument("--fold-seed", type=int, default=20260919)
    node.add_argument("--force", action="store_true")
    node.set_defaults(func=command_probe)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
