import json, sys


def load(p):
    L = open(p).read().splitlines()
    return json.loads(L[0])['provenance'], {(r['identity'], r['decision']): r for r in map(json.loads, L[1:])}


pm, m = load(sys.argv[1]); pf, f = load(sys.argv[2]); K = ('step', 'partition', 'n_real', 'best_fused', 'rule_d_fired')
bad = [k for k, v in m.items() if {a: v[a] for a in K} != {a: f[k][a] for a in K}]
print(json.dumps(dict(rows_trial=len(m), rows_frozen=len(f), identical_rows=len(m) - len(bad), mismatches=len(bad), theta_equal=pm['theta_d'] == pf['theta_d'], head_sha_equal=pm['head_checkpoint_sha256'] == pf['head_checkpoint_sha256'], n_fired_trial=pm['n_fired'], n_fired_frozen=pf['n_fired'], complete=(set(m) == set(f)))))
sys.exit(1 if bad else 0)
