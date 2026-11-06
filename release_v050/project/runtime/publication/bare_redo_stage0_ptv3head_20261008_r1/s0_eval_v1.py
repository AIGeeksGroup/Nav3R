"""Stage 0 step 4: evaluation exactly per PREREG_STAGE0_PTV3HEAD_ZH.md (sections 4-7).

Heads: Q = deployed qfeat+logit heads bare_redo_head_20261007_r1/runs_strict/s_q_mlp_s{42,123,777} (read-only);
P = runs/p_<enc>_s{42,123,777} (qfeat+logit+ptv3); SH-T = runs/p_<enc>_shuf_s<P median seed>; SH-E = P median head
evaluated on the shuffled pack.  enc = sonata (primary) | s1 (secondary, exploratory).
Per head and partition (selection, confirmation): fused = logit + head * real (deployed f3_head_infer.Head, sha asserted)
  M1 strict pick-correct over strict object rows (argmax over real candidates in the strict positives) - the trainer's metric
  M2 AUROC of the fused logit over ALL real candidates of ALL rows of the partition (label = strict positive)
  M3 rule D: theta from the head's OWN selection decisions with the dec_override_calibration_v2 rule (grid = selection
     percentiles (50..95) of the per-decision max real fused logit; precision >= 90% and no-goal false rate <= 3%, exact
     integer test; max strict-row coverage; ties -> lowest theta); confirmation precision / coverage / false rate at it.
Gates: G5 every head evaluated on its own pack reproduces its result.json (selection pick count, confirmation
per-decision picks) exactly; Q s777 selection rule-D table == dec_override_calibration_v2.json exactly (theta + counts).
Paired scene-cluster bootstrap over the 24 confirmation scenes: 10,000 draws, seed 20261008, one shared draw matrix,
percentile 95% CI.  Verdict rule section 7.  Usage: python s0_eval_v1.py --out results/stage0_eval_v1.json [--md ...]
"""
import sys
sys.dont_write_bytecode = True
import argparse, collections, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata

PKG = Path(__file__).resolve().parent
HEAD = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_head_20261007_r1')
STRICT = HEAD / 'strict_labels/strict_positives.json'; STRICT_SHA = '714473e86fe551ec39ed361bf704185c1bfa2bb6abbaa365c08a49a099385769'
CALIB_V2 = HEAD / 'dec_override/dec_override_calibration_v2.json'
INFER_SHA = '352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411'
PREREG_SHA = 'c1ff173f78e530fef2b3d61cc40ac35f9ae575fa9186acc1df40d5ebcda567f4'
GRID_Q = (50, 60, 70, 75, 80, 85, 90, 95)
SEEDS = (42, 123, 777)
BOOT_N = 10000; BOOT_SEED = 20261008
PARTS = ('selection', 'confirmation')


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


assert sha256_file(PKG / 'f3_head_infer.py') == INFER_SHA
assert sha256_file(PKG / 'PREREG_STAGE0_PTV3HEAD_ZH.md') == PREREG_SHA
sys.path.insert(0, str(PKG))
from f3_head_infer import Head, CATS  # noqa: E402


def auroc(scores, labels):
    labels = np.asarray(labels, bool); npos = int(labels.sum()); nneg = len(labels) - npos
    if npos == 0 or nneg == 0: return None
    r = rankdata(scores); return float((r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


class Evaluator:
    def __init__(self, ti, device):
        self.device = device; self.ti = Path(ti)
        F = torch.load(self.ti / 'frozen_features.pt', weights_only=False); self.g0 = F.pop('_g0')
        self.strict = json.load(open(STRICT)); self.packs = {}; self.base = None; self.F = {}
        self._F = F

    def pack(self, variant):
        if variant not in self.packs:
            rows = torch.load(self.ti / f'packed_{variant}/pack_00.pt', weights_only=False)
            keep = [r for r in rows if r['partition'] in PARTS]
            if self.base is None:
                self.base = []
                for r in keep:
                    k = r['decision_row']; f = self._F[k]; key = f"{r['episode']}:{r['decision_index']}"
                    assert key in self.strict, key
                    self.base.append(dict(row=k, partition=r['partition'], scene=r['scene'], category=r['category'], pos=set(int(i) for i in self.strict[key]),
                                          real=r['batch']['real_obj_pad_masks'][0].to(self.device), geom=r['geom'].to(self.device), logit=f['logit'].to(self.device),
                                          qfeat=f['qfeat'].to(self.device), dec_obj=int(torch.argmax(f['decision'])) == 1, cat=torch.tensor(CATS.index(r['category']), device=self.device)))
            else:
                assert [r['decision_row'] for r in keep] == [b['row'] for b in self.base]
            self.packs[variant] = [(r['ptv3'].to(self.device), r['ptv3_valid'].to(self.device)) for r in keep]
            del rows
        return self.packs[variant]

    @torch.no_grad()
    def score(self, ckpt, variant):
        payload = torch.load(ckpt, map_location='cpu', weights_only=False); a = payload['args']
        h = Head(a['inputs'].split('+'), hidden=int(a['hidden'])); h.load_state_dict(payload['state']); h.eval().to(self.device)
        P = self.pack(variant); out = []
        for b, (pt, pv) in zip(self.base, P):
            real = b['real']; lg = b['logit'] + h(b['geom'], pt, pv, b['qfeat'], b['logit'], b['cat']) * real.float()
            fr = torch.where(real, lg, torch.full_like(lg, -1e9)); j = int(torch.argmax(fr))
            jb = int(torch.argmax(torch.where(real, b['logit'], torch.full_like(lg, -1e9))))
            ridx = torch.nonzero(real).squeeze(-1).tolist()
            out.append(dict(row=b['row'], partition=b['partition'], scene=b['scene'], category=b['category'], has_pos=bool(b['pos']), arg_pos=j in b['pos'], pick=j,
                            base_arg_pos=jb in b['pos'], max=float(fr[j]), dec_obj=b['dec_obj'], cand_scores=lg[real].double().cpu().numpy(),
                            cand_labels=np.array([i in b['pos'] for i in ridx], bool)))
        return out, payload


def m1(recs, part):
    rs = [r for r in recs if r['partition'] == part and r['has_pos']]
    return dict(n=len(rs), correct=sum(r['arg_pos'] for r in rs), pick_correct=sum(r['arg_pos'] for r in rs) / max(len(rs), 1),
                base=sum(r['base_arg_pos'] for r in rs) / max(len(rs), 1))


def m2(recs, part):
    rs = [r for r in recs if r['partition'] == part]
    return auroc(np.concatenate([r['cand_scores'] for r in rs]), np.concatenate([r['cand_labels'] for r in rs]))


def rule_d(recs):
    sel = [r for r in recs if r['partition'] == 'selection']; conf = [r for r in recs if r['partition'] == 'confirmation']
    vals = np.array([r['max'] for r in sel]); grid = [float(np.percentile(vals, q)) for q in GRID_Q]
    n_goal = sum(r['has_pos'] for r in sel); n_nogoal = len(sel) - n_goal; table = []
    for q, th in zip(GRID_Q, grid):
        ov = [r for r in sel if r['max'] >= th]; n_ov_pos = sum(r['arg_pos'] for r in ov)
        n_cov = sum(1 for r in sel if r['has_pos'] and r['max'] >= th); n_false = sum(1 for r in sel if (not r['has_pos']) and r['max'] >= th)
        t = dict(percentile=q, theta=th, n_override=len(ov), n_override_pos=n_ov_pos, n_goal_rows=n_goal, n_goal_rows_covered=n_cov, n_no_goal_rows=n_nogoal, n_false_object=n_false)
        t['rule_precision_ok'] = bool(len(ov) > 0 and 10 * n_ov_pos >= 9 * len(ov)); t['rule_false_ok'] = bool(n_nogoal > 0 and 100 * n_false <= 3 * n_nogoal)
        table.append(t)
    ok = [t for t in table if t['rule_precision_ok'] and t['rule_false_ok'] and t['n_goal_rows'] > 0]
    choice = max(ok, key=lambda t: t['n_goal_rows_covered']) if ok else None
    res = dict(selection_table=table, theta=None if choice is None else choice['theta'], percentile=None if choice is None else choice['percentile'])
    if choice is not None:
        th = choice['theta']; ov = [r for r in conf if r['max'] >= th]; cg = sum(r['has_pos'] for r in conf); cn = len(conf) - cg
        res['selection'] = dict(precision=choice['n_override_pos'] / choice['n_override'], coverage=choice['n_goal_rows_covered'] / n_goal, false_rate=choice['n_false_object'] / n_nogoal)
        res['confirmation'] = dict(n_override=len(ov), n_override_pos=sum(r['arg_pos'] for r in ov), precision=(sum(r['arg_pos'] for r in ov) / len(ov)) if ov else None,
                                   n_goal_rows=cg, n_covered=sum(1 for r in conf if r['has_pos'] and r['max'] >= th), coverage=sum(1 for r in conf if r['has_pos'] and r['max'] >= th) / cg,
                                   n_no_goal_rows=cn, n_false=sum(1 for r in conf if (not r['has_pos']) and r['max'] >= th), false_rate=sum(1 for r in conf if (not r['has_pos']) and r['max'] >= th) / cn)
    return res


class Boot:
    def __init__(self, conf_recs):
        self.scenes = sorted({r['scene'] for r in conf_recs}); self.si = {s: i for i, s in enumerate(self.scenes)}; S = len(self.scenes)
        rng = np.random.default_rng(BOOT_SEED); self.draws = rng.integers(0, S, size=(BOOT_N, S))
        self.C = np.stack([np.bincount(d, minlength=S) for d in self.draws]).astype(np.float64)   # (B,S) multiplicities

    def ci(self, v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def ratio(self, num_by_row, den_by_row, scenes):
        S = len(self.scenes); num = np.zeros(S); den = np.zeros(S)
        for x, d, s in zip(num_by_row, den_by_row, scenes): num[self.si[s]] += x; den[self.si[s]] += d
        with np.errstate(invalid='ignore', divide='ignore'):
            return (self.C @ num) / (self.C @ den), float(num.sum() / den.sum())

    def auroc_diff(self, recsA, recsB):
        """paired AUROC(A) - AUROC(B) over confirmation real candidates; same rows/labels in both."""
        S = len(self.scenes); per = [[[], [], []] for _ in range(S)]
        for ra, rb in zip(recsA, recsB):
            assert ra['row'] == rb['row'] and np.array_equal(ra['cand_labels'], rb['cand_labels'])
            p = per[self.si[ra['scene']]]; p[0].append(ra['cand_scores']); p[1].append(rb['cand_scores']); p[2].append(ra['cand_labels'])
        per = [(np.concatenate(a) if a else np.zeros(0), np.concatenate(b) if b else np.zeros(0), np.concatenate(l) if l else np.zeros(0, bool)) for a, b, l in per]
        out = []
        for d in self.draws:
            A = np.concatenate([per[i][0] for i in d]); B_ = np.concatenate([per[i][1] for i in d]); L = np.concatenate([per[i][2] for i in d])
            x, y = auroc(A, L), auroc(B_, L)
            out.append(np.nan if x is None or y is None else x - y)
        return np.array(out)


def paired_pick(boot, recsA, recsB):
    """confirmation strict rows: Delta pick-correct (A - B); recs lists may be single runs or lists of runs (seed means)."""
    A = [recsA] if isinstance(recsA[0], dict) else recsA; B = [recsB] if isinstance(recsB[0], dict) else recsB
    rowsA = [[r for r in x if r['partition'] == 'confirmation' and r['has_pos']] for x in A]; rowsB = [[r for r in x if r['partition'] == 'confirmation' and r['has_pos']] for x in B]
    for x in rowsA + rowsB: assert [r['row'] for r in x] == [r['row'] for r in rowsA[0]]
    d = [np.mean([x[i]['arg_pos'] for x in rowsA]) - np.mean([x[i]['arg_pos'] for x in rowsB]) for i in range(len(rowsA[0]))]
    sc = [r['scene'] for r in rowsA[0]]
    vals, point = boot.ratio(d, [1.0] * len(d), sc)
    return dict(delta=point, ci95=boot.ci(vals), n_rows=len(d), n_scenes=len(set(sc)), p_le0=float(np.mean(vals <= 0)), rescued=int(sum(1 for x in d if x > 0)) if len(A) == 1 and len(B) == 1 else None,
                broken=int(sum(1 for x in d if x < 0)) if len(A) == 1 and len(B) == 1 else None)


def paired_rule_d(boot, recsA, thA, recsB, thB):
    cA = [r for r in recsA if r['partition'] == 'confirmation']; cB = [r for r in recsB if r['partition'] == 'confirmation']
    assert [r['row'] for r in cA] == [r['row'] for r in cB]
    g = [i for i, r in enumerate(cA) if r['has_pos']]
    dcov = [float(cA[i]['max'] >= thA) - float(cB[i]['max'] >= thB) for i in g]
    vals, point = boot.ratio(dcov, [1.0] * len(g), [cA[i]['scene'] for i in g])
    res = dict(coverage_delta=point, coverage_delta_ci95=boot.ci(vals))
    for name, c, th in (('A', cA, thA), ('B', cB, thB)):
        num = [float(r['max'] >= th and r['arg_pos']) for r in c]; den = [float(r['max'] >= th) for r in c]
        v, p = boot.ratio(num, den, [r['scene'] for r in c]); res[f'precision_{name}'] = p; res[f'precision_{name}_ci95'] = boot.ci(v)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--md', default=None); ap.add_argument('--ti', default=str(PKG / 'trainer_inputs'))
    ap.add_argument('--encoders', default='sonata,s1'); ap.add_argument('--runs-root', default=str(PKG / 'runs'), help='TESTS ONLY may change this')
    a = ap.parse_args(); t0 = time.time(); out = Path(a.out)
    if out.exists(): raise SystemExit(f'refusing to overwrite {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    assert sha256_file(STRICT) == STRICT_SHA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    E = Evaluator(a.ti, device); res = dict(schema='nav3r-stage0-eval/v1', prereg_sha256=PREREG_SHA, gates={}, heads={}, contrasts={}, verdict={})
    encs = a.encoders.split(',')
    scored = {}

    def run(name, ckpt, variant, own=True):
        recs, payload = E.score(ckpt, variant); scored[name] = recs
        h = dict(checkpoint=str(ckpt), checkpoint_sha256=sha256_file(ckpt), inputs=payload['args']['inputs'], seed=payload['args']['seed'], epoch=payload.get('epoch'), eval_pack=variant,
                 M1={p: m1(recs, p) for p in PARTS}, M2={p: m2(recs, p) for p in PARTS}, M3=rule_d(recs))
        cats = collections.defaultdict(lambda: [0, 0])
        for r in recs:
            if r['partition'] == 'confirmation' and r['has_pos']: cats[r['category']][0] += 1; cats[r['category']][1] += r['arg_pos']
        h['confirmation_by_category'] = {c: dict(n=v[0], pick_correct=v[1] / v[0]) for c, v in sorted(cats.items())}
        if own:   # G5 identity with the trainer's result.json
            rj = json.load(open(Path(ckpt).parent / 'result.json'))
            sel_ok = h['M1']['selection']['correct'] == round(rj['selection']['pick_correct_new'] * rj['selection']['n']) and h['M1']['selection']['n'] == rj['selection']['n']
            conf_rows = [r for r in recs if r['partition'] == 'confirmation' and r['has_pos']]
            per_ok = [(d['row'], d['pick_new']) for d in rj['per_decision_confirmation']] == [(r['row'], r['pick']) for r in conf_rows]
            h['G5'] = dict(selection_pick_equal=bool(sel_ok), confirmation_per_decision_equal=bool(per_ok), trainer_sel_pick=rj['selection']['pick_correct_new'], trainer_conf_pick=rj['confirmation']['pick_correct_new'])
            res['gates'][f'G5_{name}'] = bool(sel_ok and per_ok)
        res['heads'][name] = h
        print(name, json.dumps(dict(sel=h['M1']['selection']['pick_correct'], conf=h['M1']['confirmation']['pick_correct'], auroc_conf=h['M2']['confirmation'], theta=h['M3']['theta'], G5=h.get('G5'))), flush=True)
        return h

    first_variant = encs[0]
    for s in SEEDS:
        run(f'Q_s{s}', HEAD / f'runs_strict/s_q_mlp_s{s}/best_head.pt', first_variant)
    # G5b: Q s777 selection rule-D table == deployed calibration
    cal = json.load(open(CALIB_V2)); mine = res['heads']['Q_s777']['M3']
    keys = ('percentile', 'n_override', 'n_override_pos', 'n_goal_rows', 'n_goal_rows_covered', 'n_no_goal_rows', 'n_false_object')
    th_diff = max(abs(t['theta'] - u['theta']) for t, u in zip(cal['selection']['table'], mine['selection_table']))
    res['gates']['G5b_Q_s777_rule_d_table_equal'] = bool([tuple(t[k] for k in keys) for t in cal['selection']['table']] == [tuple(t[k] for k in keys) for t in mine['selection_table']]
                                                          and th_diff <= 1e-4 and abs(cal['rule_choice']['theta'] - mine['theta']) <= 1e-4)
    res['G5b_detail'] = dict(theta_grid_max_abs_diff=th_diff, theta_exact_equal=cal['rule_choice']['theta'] == mine['theta'], theta_deployed=cal['rule_choice']['theta'], theta_mine=mine['theta'])
    qsel = sorted([(res['heads'][f'Q_s{s}']['M1']['selection']['pick_correct'], f's_q_mlp_s{s}') for s in SEEDS]); q_med = int(qsel[1][1].rsplit('_s', 1)[1])
    res['Q_median_seed'] = q_med; assert q_med == 777, qsel
    boot = Boot([r for r in scored['Q_s777'] if r['partition'] == 'confirmation'])
    for enc in encs:
        C = {}
        pr = {s: Path(a.runs_root) / f'p_{enc}_s{s}/best_head.pt' for s in SEEDS}
        if not all(p.exists() for p in pr.values()):
            res['contrasts'][enc] = 'missing P runs'; continue
        for s in SEEDS: run(f'P_{enc}_s{s}', pr[s], enc)
        psel = sorted([(res['heads'][f'P_{enc}_s{s}']['M1']['selection']['pick_correct'], f'p_{enc}_s{s}') for s in SEEDS]); med = int(psel[1][1].rsplit('_s', 1)[1])
        C['median_seed'] = med; C['median_rule_sorted'] = psel
        P = scored[f'P_{enc}_s{med}']; Qm = scored[f'Q_s{q_med}']
        C['primary_pick'] = paired_pick(boot, P, Qm)
        C['auroc'] = dict(P=res['heads'][f'P_{enc}_s{med}']['M2']['confirmation'], Q=res['heads'][f'Q_s{q_med}']['M2']['confirmation'])
        C['auroc']['delta'] = C['auroc']['P'] - C['auroc']['Q']; v = boot.auroc_diff([r for r in P if r['partition'] == 'confirmation'], [r for r in Qm if r['partition'] == 'confirmation']); C['auroc']['ci95'] = boot.ci(v)
        thP = res['heads'][f'P_{enc}_s{med}']['M3']['theta']; thQ = res['heads'][f'Q_s{q_med}']['M3']['theta']
        C['rule_d'] = paired_rule_d(boot, P, thP, Qm, thQ) if (thP is not None and thQ is not None) else 'theta not calibratable'
        C['rule_d_theta'] = dict(P=thP, Q=thQ)
        C['three_seed_mean_pick'] = paired_pick(boot, [scored[f'P_{enc}_s{s}'] for s in SEEDS], [scored[f'Q_s{s}'] for s in SEEDS])
        # SH-E: median P head on the shuffled pack (no retraining)
        if (E.ti / f'packed_{enc}_shuf/pack_00.pt').exists():
            run(f'P_{enc}_s{med}_SHE', pr[med], f'{enc}_shuf', own=False)
            C['SH_E_pick'] = paired_pick(boot, scored[f'P_{enc}_s{med}_SHE'], P)
            shp = Path(a.runs_root) / f'p_{enc}_shuf_s{med}/best_head.pt'
            if shp.exists():
                run(f'P_{enc}_shuf_s{med}', shp, f'{enc}_shuf')
                C['SH_T_pick'] = paired_pick(boot, scored[f'P_{enc}_shuf_s{med}'], P)
            else:
                C['SH_T_pick'] = 'missing SH-T run'
        else:
            C['SH_E_pick'] = C['SH_T_pick'] = 'missing shuffled pack'
        # verdict (prereg section 7)
        pp = C['primary_pick']; a_ok = pp['delta'] > 0 and pp['ci95'][0] > 0
        b_ok = isinstance(C['SH_E_pick'], dict) and C['SH_E_pick']['ci95'][1] < 0
        c_ok = isinstance(C['SH_T_pick'], dict) and C['SH_T_pick']['delta'] < 0
        if a_ok and b_ok and c_ok: v = 'POSITIVE: points add information'
        elif a_ok: v = 'gain not attributable to point information (a holds, b or c fails)'
        elif pp['delta'] > 0: v = 'NOT DEMONSTRATED (positive trend, CI includes 0)'
        else: v = 'NO GAIN (delta <= 0)'
        rd = C['rule_d'] if isinstance(C['rule_d'], dict) else {}
        C['support'] = dict(auroc_ci_gt0=C['auroc']['ci95'][0] > 0,
                            rule_d_P_conf_precision_ge_090=(res['heads'][f'P_{enc}_s{med}']['M3'].get('confirmation') or {}).get('precision') is not None and res['heads'][f'P_{enc}_s{med}']['M3']['confirmation']['precision'] >= 0.90,
                            rule_d_coverage_ci_gt0=bool(rd) and rd['coverage_delta_ci95'][0] > 0,
                            three_seed_mean_delta=C['three_seed_mean_pick']['delta'])
        C['criteria'] = dict(a=a_ok, b=b_ok, c=c_ok)
        res['verdict'][enc] = dict(verdict=v, role='PRIMARY' if enc == 'sonata' else 'secondary (exploratory)')
        res['contrasts'][enc] = C
    res['gates']['all_G5'] = all(v for k, v in res['gates'].items() if k.startswith('G5'))
    res['meta'] = dict(feature_cache_g0=E.g0, ti=str(E.ti), runs_root=str(a.runs_root), strict_sha256=STRICT_SHA, boot=dict(n=BOOT_N, seed=BOOT_SEED, scenes=len(boot.scenes)), seconds=time.time() - t0,
                       script_sha256=sha256_file(Path(__file__).resolve()), created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(res, open(out, 'w'), indent=1, default=float)
    print(json.dumps(dict(gates=res['gates'], verdict=res['verdict']), indent=1))
    if a.md:
        L = ['# Stage 0 evaluation (auto-generated by s0_eval_v1.py)', '', f"prereg sha {PREREG_SHA}", '', '| head | sel M1 | conf M1 | conf AUROC | theta_D | conf rule-D prec | conf rule-D cov | G5 |', '|---|---|---|---|---|---|---|---|']
        for n, h in res['heads'].items():
            c = h['M3'].get('confirmation') or {}
            L.append(f"| {n} | {h['M1']['selection']['pick_correct']:.4f} | {h['M1']['confirmation']['pick_correct']:.4f} | {h['M2']['confirmation']:.4f} | {h['M3']['theta']} | {c.get('precision')} | {c.get('coverage')} | {h.get('G5')} |")
        L += ['', '## Contrasts (confirmation, paired scene bootstrap)', '', '```', json.dumps(res['contrasts'], indent=1, default=float), '```', '', '## Verdict', '', '```', json.dumps(res['verdict'], indent=1), json.dumps(res['gates'], indent=1), '```']
        Path(a.md).write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
