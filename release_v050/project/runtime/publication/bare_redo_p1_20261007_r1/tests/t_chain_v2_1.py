"""build-p1 TEST (v2_1 consumers; synthetic labels / test outcomes / test theta_D ONLY - nothing here may be kept as a result).
Given v2_1 stream rows of a few episodes (--rows), runs: stub label-v2 rows -> p1_train_verifier_v2_1 -> p1_calibrate_v2_1 ->
p1_rule_d_flags_v2_1 (old deployed head s_q_mlp_s42 + theta_D -54.21 in --test-theta-d mode) -> TEST outcomes file in the
nav3r-redo-bare-outcomes-C/v1 schema (C0 values from the records for ALL complete episodes; one episode artificially
truncated with cf_step = step of its decision 3) -> p1_theta_q_v2_1 (production mode) and the negative cases that must FAIL:
wrong expected confirm rule, identity missing from outcomes, rule-D row missing, both / neither rule-D flags; sensitivity mode
must give theta_q = null.  Also checks that calibration refuses a positive that is not a real candidate.
Usage: tests/t_chain_v2_1.py --rows DIR --out-json FILE"""
import argparse, glob, json, subprocess, sys
from pathlib import Path
PKG = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PKG))
import p1v2_common as C  # noqa: E402
import p1v2_1_rows as RW  # noqa: E402
OLD_HEAD = C.P / 'bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt'


def run(args):
    p = subprocess.run([sys.executable] + [str(x) for x in args], capture_output=True, text=True, cwd=str(PKG)); return p.returncode, (p.stdout + p.stderr)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out-json', required=True)
    a = ap.parse_args(); T = PKG / 'tests' / 'chain_v2_1'; T.mkdir(parents=True, exist_ok=True); R = {}
    dec, eps, cl, _ = RW.load_rows(a.rows); recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
    # stub labels (v1 labels_*.jsonl format) for every cloud decision
    (T / 'labels/shard_00').mkdir(parents=True, exist_ok=True)
    with open(T / 'labels/shard_00/labels_00.jsonl', 'w') as fh:
        for k, d in dec.items():
            if not d.get('has_cloud') or 'real_idx' not in d: continue
            pos = [d['real_idx'][max(range(len(d['real_logits'])), key=lambda i: d['real_logits'][i])]] if (d['decision'] % 2 == 0 and d['real_idx']) else []
            fh.write(json.dumps(dict(identity=d['identity'], decision_index=d['decision'], step=recs[d['identity']]['decision_trace'][d['decision']]['step'], positives=pos)) + '\n')
    V = T / 'verifier'
    rc, log = run(['p1_train_verifier_v2_1.py', '--rows', a.rows, '--out', V]); R['verifier'] = dict(rc=rc, tail=log.strip().splitlines()[-1][:160] if log.strip() else '')
    rc, log = run(['p1_calibrate_v2_1.py', '--rows', a.rows, '--labels', T / 'labels', '--out', V / 'calibration.json']); R['calibrate'] = dict(rc=rc, tail=log.strip().splitlines()[-1][:200])
    # negative: a positive that is not a real candidate must be fatal
    (T / 'labels_bad/shard_00').mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(T / 'labels/shard_00/labels_00.jsonl')]
    tr_rows = [r for r in rows if eps[r['identity']]['partition'] == 'training']
    if tr_rows: tr_rows[0]['positives'] = [999]
    open(T / 'labels_bad/shard_00/labels_00.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
    rc, log = run(['p1_calibrate_v2_1.py', '--rows', a.rows, '--labels', T / 'labels_bad', '--out', T / 'cal_bad.json']); R['calibrate_bad_positive_must_fail'] = dict(rc=rc, ok=rc != 0 and 'positive_not_real' in log)
    # rule-D flags (test theta_D, old deployed head)
    RD = T / 'rule_d.jsonl'
    if RD.exists(): RD.unlink()
    rc, log = run(['p1_rule_d_flags_v2_1.py', '--head-checkpoint', OLD_HEAD, '--test-theta-d', '-54.21', '--out', RD, '--episodes', ','.join(sorted(eps))]); R['rule_d'] = dict(rc=rc, tail=log.strip().splitlines()[-1][:300])
    # TEST outcomes file (schema of export_outcomes_C_v1.py; C0 values from records; one artificial truncation)
    allrecs = recs; trunc = [i for i in sorted(eps) if eps[i]['partition'] in ('selection', 'confirmation')][0]; epsd = {}
    for i, r in allrecs.items():
        stop = bool(r['stop_called']); dtg = float(r['final_dtg_m'])
        epsd[i] = dict(stop=stop, dtg=dtg, path=float(r['path_length_m']), cf_step=None, success_010m=float(r['success_010m']), stop025=float(stop and dtg <= 0.25), spl_010m=float(r['spl_010m']), mtu3d025=float(dtg <= 0.25))
    tr = allrecs[trunc]['decision_trace']
    if len(tr) > 4: epsd[trunc] = dict(epsd[trunc], cf_step=int(tr[3]['step']), success_010m=1.0, stop025=1.0)
    OC = dict(schema='nav3r-redo-bare-outcomes-C/v1', confirm_rule=dict(name='C0', prm={}, adopted='C0'), confirm_select_sha256='TEST', n=len(epsd), episodes=epsd)
    json.dump(OC, open(T / 'outcomes_TEST.json', 'w'))
    base = ['p1_theta_q_v2_1.py', '--rows', a.rows, '--verifier', V / 'verifier_mlp_hand_ptv3.pt', '--calibration', V / 'calibration.json', '--outcomes', T / 'outcomes_TEST.json']
    rc, log = run(base + ['--rule-d', RD, '--expected-confirm-rule', 'C0', '--out', T / 'theta_q.json']); R['theta_q_production'] = dict(rc=rc, tail=log.strip().splitlines()[-2:])
    if rc == 0:
        tq = json.load(open(T / 'theta_q.json')); g = tq['grids']['deployed|success_010m']
        R['theta_q_production'].update(theta_q=tq['theta_q'], coverage_exclusions={p: v['n_excluded'] for p, v in tq['coverage_exclusions'].items()},
                                       vetoed_rule_d_at_0_3=g['selection_grid']['0.3']['vetoed_rule_d'] + g['confirmation_grid']['0.3']['vetoed_rule_d'],
                                       truncated_by_C=g['selection_grid']['0.3']['truncated_by_C'] + g['confirmation_grid']['0.3']['truncated_by_C'], truncated_identity_partition=eps[trunc]['partition'])
    neg = {}
    rc, log = run(base + ['--rule-d', RD, '--expected-confirm-rule', 'R_other', '--out', T / 'x1.json']); neg['wrong_confirm_rule'] = rc != 0 and 'components rule' in log
    oc2 = dict(OC, episodes={k: v for k, v in epsd.items() if k != sorted(eps)[-1]}); json.dump(oc2, open(T / 'outcomes_missing.json', 'w'))
    rc, log = run(['p1_theta_q_v2_1.py', '--rows', a.rows, '--verifier', V / 'verifier_mlp_hand_ptv3.pt', '--calibration', V / 'calibration.json', '--outcomes', T / 'outcomes_missing.json', '--rule-d', RD, '--expected-confirm-rule', 'C0', '--out', T / 'x2.json'])
    neg['identity_missing_from_outcomes'] = rc != 0 and 'missing from' in log
    lines = open(RD).read().splitlines(); keep = [lines[0]] + [l for l in lines[1:] if not (json.loads(l)['identity'] in {i for i in eps if eps[i]['partition'] in ('selection', 'confirmation')} and json.loads(l)['decision'] == 0)]
    open(T / 'rule_d_missing.jsonl', 'w').write('\n'.join(keep) + '\n')
    rc, log = run(base + ['--rule-d', T / 'rule_d_missing.jsonl', '--expected-confirm-rule', 'C0', '--out', T / 'x3.json']); neg['rule_d_row_missing'] = rc != 0 and 'rule-D flag missing' in log
    rc, log = run(base + ['--expected-confirm-rule', 'C0', '--out', T / 'x4.json']); neg['neither_rule_d_flag'] = rc != 0
    rc, log = run(base + ['--rule-d', RD, '--rule-d-off-sensitivity', '--expected-confirm-rule', 'C0', '--out', T / 'x5.json']); neg['both_rule_d_flags'] = rc != 0
    rc, log = run(base + ['--rule-d-off-sensitivity', '--expected-confirm-rule', 'C0', '--out', T / 'theta_q_sens.json'])
    neg['sensitivity_theta_null'] = rc == 0 and json.load(open(T / 'theta_q_sens.json'))['theta_q'] is None
    R['negative_cases_ok'] = neg
    R['PASS'] = bool(R['verifier']['rc'] == 0 and R['calibrate']['rc'] == 0 and R['calibrate_bad_positive_must_fail']['ok'] and R['rule_d']['rc'] == 0 and R['theta_q_production']['rc'] == 0 and all(neg.values()))
    json.dump(R, open(a.out_json, 'w'), indent=1, default=str); print(json.dumps(R, indent=1, default=str))


if __name__ == '__main__':
    main()
