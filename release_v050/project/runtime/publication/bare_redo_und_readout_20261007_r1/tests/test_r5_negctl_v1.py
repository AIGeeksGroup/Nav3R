"""R5 negative controls (build-readout 2026-10-07): every state-match assertion family must FIRE on a tampered copy of a real
smoke state and stay silent on the untouched state.  CPU.  Usage: python test_r5_negctl_v1.py <components> <r4 dir> <smoke run dir> <out json>"""
import copy, json, sys
from pathlib import Path
import numpy as np
import torch

PKG = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import und_readout_common as U  # noqa: E402
import r5_aligned_readout_v1 as R5  # noqa: E402

comp_path, r4_dir, run_dir, out_json = sys.argv[1:5]
comp = U.load_components(comp_path)
h = comp['identity_head']
F3 = U.load_pinned_module('f3_head_infer', h['infer_code']['path'], h['infer_code']['sha256'])
CF = U.load_pinned_module('objectnav_shared_counterfactual_v152', comp['code']['pins']['objectnav_shared_counterfactual_v152']['path'],
                          comp['code']['pins']['objectnav_shared_counterfactual_v152']['sha256'])
head_model = F3.F3Head(h['checkpoint']['path'], h['inputs'], int(h['hidden']), torch.device('cpu'), decision_override_theta=float(h['theta_D']))


def cand_sha(valid, real, ql):
    return CF.candidate_snapshot_sha256(dict(query_pad_masks=torch.from_numpy(valid).to(R5.MASK_DTYPE)[None], real_obj_pad_masks=torch.from_numpy(real).to(R5.MASK_DTYPE)[None],
                                             query_locs=torch.from_numpy(ql)[None]))


adopted = U.policy_spec(comp, 'adopted')['name']
eps4, slot4, _, _ = U.load_r4(r4_dir)
selection, _ = U.load_selection()
idx = U.route_index([run_dir], selection)
results = []
for ident, e in idx.items():
    for dec in U.slot_decisions(e):
        lab = e['labels'][dec]; prow = e['pairs'][dec]; aud = e['audit'][dec]
        hp = prow['pair']['cache_path']; hsha = U.sha256_file(hp); head = dict(np.load(hp))
        r4rows = {pol: slot4.get((ident, dec, pol)) for pol in ('M0', adopted)}

        def run(e_=e, lab_=lab, prow_=prow, aud_=aud, head_=head, hsha_=hsha, r4_=r4rows):
            lg = torch.from_numpy(np.asarray(head_['baseline_ground_logits'], np.float32))[None]
            dl = torch.from_numpy(np.asarray(head_['baseline_decision_logits'], np.float32))[None]
            real_t = torch.from_numpy(np.asarray(head_['real_obj_mask'], bool))[None]
            _, f3a = head_model.apply(dict(ground_logits=lg.clone(), og3d_logits=lg.clone(), decision_logits=dl.clone()),
                                      dict(ground_logits=lg.clone(), decision_logits=dl.clone(), mtu3d_query_features=torch.from_numpy(head_['qfeat']).half().float()[None]),
                                      dict(real_obj_pad_masks=real_t), None, e_['category'])
            return R5.check_state(e_, dec, lab_, prow_, aud_, head_, hsha_, r4_, comp, cand_sha, adopted, f3_audit=f3a)[0]

        base = run()
        cases = {}
        l2 = copy.deepcopy(lab); l2['source_pair_sha256'] = '0' * 64; cases['A1 label->pair sha'] = (run(lab_=l2), 'A1')
        p2 = copy.deepcopy(prow); p2['pair']['raw_bare']['ground_logits'][0] = (p2['pair']['raw_bare']['ground_logits'][0] or 0.0) + 1e-3; cases['A2/A4 raw_bare logit +1e-3'] = (run(prow_=p2), 'A2')
        h2 = dict(head); h2['baseline_ground_logits'] = head['baseline_ground_logits'].copy(); h2['baseline_ground_logits'][0] += np.float32(1e-3); cases['A4 head logit +1e-3'] = (run(head_=h2), 'A4')
        h3 = dict(head); h3['query_locs_mtu3d'] = head['query_locs_mtu3d'].copy(); h3['query_locs_mtu3d'][0, 0] += np.float32(1e-3); cases['A5 query_locs +1e-3'] = (run(head_=h3), 'A5')
        h4 = dict(head); h4['baseline_ground_logits'] = head['baseline_ground_logits'].copy(); real = np.asarray(head['real_obj_mask'], bool)
        j = int(np.flatnonzero(real)[np.argmin(head['baseline_ground_logits'][real])]); h4['baseline_ground_logits'][j] = np.float32(1e3); cases['A6 argmax moved'] = (run(head_=h4), 'A6')
        a2 = dict(aud); a2['cache_sha256'] = '1' * 64; cases['A3 und_audit sha'] = (run(aud_=a2), 'A3')
        e2 = copy.deepcopy(e); e2['record']['decision_trace'][dec]['step'] = int(e2['record']['decision_trace'][dec]['step']) + 1; cases['A7 record step'] = (run(e_=e2), 'A7')
        if r4rows['M0'] is not None and r4rows['M0'].get('inflow'):
            r2 = copy.deepcopy(r4rows); r2['M0']['inflow_sha256'] = '2' * 64; cases['A8 R4 inflow sha'] = (run(r4_=r2), 'A8')
            r3 = copy.deepcopy(r4rows); r3['M0']['inflow_logits_sha256'] = '3' * 64; cases['A8 R4 candidates/logits sha'] = (run(r4_=r3), 'A8')
            if r4rows['M0']['proposals']:
                r5 = copy.deepcopy(r4rows); r5['M0']['p_raw_best'] = r5['M0']['p_raw_best'] + 1e-9; cases['A9 P_raw'] = (run(r4_=r5), 'A9')
                r6 = copy.deepcopy(r4rows); r6['M0']['reason'] = 'proposal_wins' if r6['M0']['reason'] != 'proposal_wins' else 'below_theta_q'; cases['A9 reason'] = (run(r4_=r6), 'A9')
            r7 = copy.deepcopy(r4rows); r7['M0'] = None; cases['A8 R4 row missing'] = (run(r4_=r7), 'A8')
        res = dict(identity=ident[:12], decision=dec, untouched_failures=base,
                   cases={k: dict(fired=any(f.startswith(code) for f in fl), failures=fl[:4]) for k, (fl, code) in cases.items()})
        res['ok'] = not base and all(c['fired'] for c in res['cases'].values())
        results.append(res)
rep = dict(states=len(results), all_ok=bool(results) and all(r['ok'] for r in results), results=results)
Path(out_json).write_text(json.dumps(rep, indent=1))
print(json.dumps(dict(states=rep['states'], all_ok=rep['all_ok'], cases=sorted({k for r in results for k in r['cases']}))))
sys.exit(0 if rep['all_ok'] else 1)
