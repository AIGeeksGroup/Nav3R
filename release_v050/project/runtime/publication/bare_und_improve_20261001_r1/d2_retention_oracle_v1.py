"""D2 follow-up 3: how much of the understanding gap would a memory that RETAINS seen targets recover?  Diagnosis only,
nothing fitted, read-only elsewhere (train = design evidence; val-36 / E7X = feasibility only, user rule "val is test").
Finding so far (d2_absent_anatomy_v1/v2): the deployed point memory (0.03 m voxels, 131,072-voxel cap, LRU) is full at
almost every decision and keeps only the last ~8 steps; for class A2 'lost' states the target was in the memory at an
earlier decision of the same episode and has since been evicted although it is ~3-5 m away.
Retention oracle for A2 states: take the EARLIER decision e* whose encoded cloud held the most target points; its
proposals (r1 analysis rows of that decision, deployed purity30 verifier q, tau 0.5) stand in for what a retaining memory
would still offer at the current decision t.  Count, on observed states with a wrong deployed identity choice:
  recoverable      e* had a proposal with goal-instance purity >= 0.5
  accepted_oracle  that best correct proposal would pass the deployed acceptance chain at t (q >= 0.8, q > P_raw(t),
                   rule D not fired at t)  -> an upper-bound rescue in the aligned read-out
  best_q_correct   the best-q proposal at e* is a correct one (ranking also fine)
and the implied aligned-OSG gain (rescues / observed states), next to the deployed P1 increment.
Writes runs/d2_retention_oracle_v1.json.  mtu3d env, CPU.
"""
import collections, glob, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
D = P / 'bare_r2_pointwise_semantics_20260920_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
T = P / 'bare_paper_metrics_20260929_r1'
sys.path.insert(0, str(D))
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402

SETS = {'train': dict(encoded=P / 'bare_memfix_capture_train600_20260921_r1/encoded_ft_e2', analysis=P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'),
        'val36': dict(encoded=P / 'bare_memfix_capture_val36_20260921_r1/encoded_ft_e2', analysis=P / 'bare_memfix_capture_val36_20260921_r1/runs_r1'),
        'e7x': dict(encoded=T / 'e7x_readout/encoded_lru_e7x', analysis=T / 'e7x_readout/r1_lru_e7x')}
THETA = 0.8


def main():
    a1 = json.load(open(U / 'runs/d2_absent_anatomy_v1.json'))['rows']; fun = json.load(open(U / 'runs/d2_recall_funnel_v1.json'))['rows']
    v = torch.load(S / 'runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
    vm = MLP(len(v['hand']), bool(v['use_pt'])); vm.load_state_dict(v['state']); vm.eval()
    res = {}; allrows = {}
    for name, cfg in SETS.items():
        rows_all = [json.loads(l) for l in open(cfg['analysis'] / 'proposal_rows.jsonl')]; feats_all = np.load(cfg['analysis'] / 'cluster_feats.npz')['feat']
        dec = {d['key']: d for d in json.load(open(cfg['analysis'] / 'r1_proposals.json'))['decision_rows']}
        sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - 0.5) < 1e-9 and r['key'] in dec]
        Xh = (np.array([hand_features(rows_all[i], dec[rows_all[i]['key']]['goal']) for i in sel], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
        with torch.no_grad():
            q = torch.sigmoid(vm(torch.tensor(Xh), torch.tensor(feats_all[sel].astype(np.float32)))).numpy()
        props = collections.defaultdict(list)
        for j, i in enumerate(sel):
            props[rows_all[i]['key']].append((float(q[j]), float(rows_all[i]['purity_target'] or 0.0)))
        avail = collections.defaultdict(list)
        for f in glob.glob(str(cfg['encoded'] / 'encoded_*.npz')):
            ident, d = os.path.basename(f)[len('encoded_'):-4].rsplit('_', 1); avail[ident].append(int(d))
        cnt = {}

        def rec_tgt(ident, d):
            if (ident, d) not in cnt:
                cnt[(ident, d)] = int(np.load(cfg['encoded'] / ('encoded_%s_%04d.npz' % (ident, d)))['is_target_instance'].sum())
            return cnt[(ident, d)]
        frow = {r['key']: r for r in fun[name]}
        out = []
        for x in a1[name]:
            if x.get('a_cls') != 'A2_lost':
                continue
            ident, d = x['key'].rsplit(':', 1); d = int(d); fr = frow[x['key']]
            earlier = [e for e in avail[ident] if e < d]
            e_star = max(earlier, key=lambda e: (rec_tgt(ident, e), e))
            ek = '%s:%d' % (ident, e_star); pp = props.get(ek, [])
            corr = [p for p in pp if p[1] >= 0.5]; best_c = max(corr, key=lambda p: p[0]) if corr else None
            bq = max(pp, key=lambda p: p[0]) if pp else None
            y = dict(key=x['key'], earlier=ek, gap_decisions=d - e_star, category=x['category'], idhead_wrong=x['idhead_wrong'], recoverable=best_c is not None,
                     best_q_correct=bool(bq is not None and bq[1] >= 0.5), earlier_in_analysis=ek in dec)
            y['accepted_oracle'] = bool(best_c is not None and best_c[0] >= THETA and best_c[0] > fr['p_raw'] and not fr['rule_d'])
            y['accepted_oracle_bestq'] = bool(y['best_q_correct'] and bq[0] >= THETA and bq[0] > fr['p_raw'] and not fr['rule_d'])
            out.append(y)
        n_obs = len(fun[name]); wrong = [y for y in out if y['idhead_wrong']]
        s = dict(n_observed=n_obs, n_A2=len(out), n_A2_idhead_wrong=len(wrong), earlier_in_analysis=sum(y['earlier_in_analysis'] for y in out),
                 recoverable=sum(y['recoverable'] for y in wrong), best_q_correct=sum(y['best_q_correct'] for y in wrong),
                 accepted_oracle=sum(y['accepted_oracle'] for y in wrong), accepted_oracle_bestq=sum(y['accepted_oracle_bestq'] for y in wrong),
                 rule_d_blocks=sum(y['recoverable'] and frow[y['key']]['rule_d'] for y in wrong),
                 oracle_gain_pp=round(100 * sum(y['accepted_oracle_bestq'] for y in wrong) / max(n_obs, 1), 2),
                 oracle_gain_pp_any_correct=round(100 * sum(y['accepted_oracle'] for y in wrong) / max(n_obs, 1), 2),
                 median_gap_decisions=float(np.median([y['gap_decisions'] for y in out])) if out else None,
                 by_category=dict(collections.Counter(y['category'] for y in wrong if y['accepted_oracle_bestq'])))
        res[name] = s; allrows[name] = out
        print('== %s: %d observed; A2 lost %d (idhead wrong %d; earlier decision in analysis %d) | recoverable %d, best-q correct %d, accepted (best-q) %d, accepted (any correct) %d, blocked by rule D %d | oracle aligned gain +%.2f pp (any-correct +%.2f) | median gap %s decisions | %s' % (
            name, n_obs, len(out), len(wrong), s['earlier_in_analysis'], s['recoverable'], s['best_q_correct'], s['accepted_oracle_bestq'], s['accepted_oracle'], s['rule_d_blocks'],
            s['oracle_gain_pp'], s['oracle_gain_pp_any_correct'], s['median_gap_decisions'], s['by_category']), flush=True)
    json.dump(dict(summary=res, rows=allrows), open(U / 'runs/d2_retention_oracle_v1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
