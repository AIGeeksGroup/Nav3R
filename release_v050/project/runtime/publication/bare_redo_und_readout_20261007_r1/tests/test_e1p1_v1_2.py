"""CPU tests of the v1.2 no-head acceptance rule (build-readout 2026-10-08).  Usage: test_e1p1_v1_2.py <out json>
E1 the persistence block of the deployed p1_proposals.PointProposer.propose is present verbatim (text check) and a direct
   transcription of it, driven decision by decision over random episodes (qualify / centre / point-cache sequences), gives the
   same accept set as und_readout_common_v1_2.e1_accept (+ index >= 4 at the inserting decision) for persist 1 and 2
E2 overlay loader: TEST overlay loads (theta 0.6 / persist 2 equal to the selection json); TEMPLATE rejected; wrong theta rejected
"""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import und_readout_common_v1_2 as U  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
rep = {}
comp = U.load_components(PKG / 'components.json')
PP_PATH = comp['p1']['proposer_code']['path']
BLOCK = """        if self.persist > 1:
            # temporal persistence: the qualifying proposal must recur at consecutive decisions within persist_radius
            ctr = np.asarray(meta[best]['center_habitat'], np.float32); s = self._streak
            if s is not None and s[0] == episode_identity and decision_index is not None and s[1] == int(decision_index) - 1 and float(np.linalg.norm(ctr - s[3])) <= self.persist_radius:
                self._streak = (episode_identity, int(decision_index), s[2] + 1, ctr)
            else:
                self._streak = (episode_identity, int(decision_index) if decision_index is not None else -1, 1, ctr)
            audit['persist_streak'] = int(self._streak[2])
            if self._streak[2] < self.persist: audit['reason'] = 'persistence_pending'; return None, audit"""
src = Path(PP_PATH).read_text()
rep['E1_block_verbatim'] = BLOCK in src


class Streak:   # transcription of the block above (state of one PointProposer)
    def __init__(self, persist, radius=1.0):
        self.persist = persist; self.persist_radius = radius; self._streak = None

    def step(self, ident, d, qualifies, ctr):
        """propose() at decision d: returns True iff it would insert (gates passed and streak >= persist); the streak is only
        touched when the gates (q >= theta, no rule D, q > P_raw) pass, exactly as in propose()."""
        if not qualifies:
            return False
        ctr = np.asarray(ctr, np.float32); s = self._streak
        if s is not None and s[0] == ident and s[1] == int(d) - 1 and float(np.linalg.norm(ctr - s[3])) <= self.persist_radius:
            self._streak = (ident, int(d), s[2] + 1, ctr)
        else:
            self._streak = (ident, int(d), 1, ctr)
        return self._streak[2] >= self.persist


rng = np.random.default_rng(7); n_cmp = n_acc = mism = 0
for persist in (1, 2):
    e1 = dict(theta_q=0.6, persist=persist, radius=1.0, min_index=4)
    for ep in range(3000):
        n = int(rng.integers(3, 14)); has_cloud = rng.random(n) < 0.85
        q = rng.random(n); praw = rng.random(n) * 0.7
        base = rng.normal(0, 2, 3); ctrs = [base + rng.normal(0, 0.7, 3) for _ in range(n)]
        sp = Streak(persist); ident = f'e{ep}'
        for d in range(n):
            best = dict(q=float(q[d]), center=np.asarray(ctrs[d], np.float32).astype(np.float64), p_raw=float(praw[d])) if has_cloud[d] else None
            prev = (dict(q=float(q[d - 1]), center=np.asarray(ctrs[d - 1], np.float32).astype(np.float64), p_raw=float(praw[d - 1])) if d >= 1 and has_cloud[d - 1] else None)
            deployed_insert = sp.step(ident, d, bool(best is not None and best['q'] >= 0.6 and best['q'] > best['p_raw']), ctrs[d]) if has_cloud[d] else False
            deployed_effective = deployed_insert and d >= 4
            mine = U.e1_accept(d, best, prev, e1)['took']
            n_cmp += 1; n_acc += int(mine); mism += int(mine != deployed_effective)
rep['E1_streak_equivalence'] = dict(decisions=n_cmp, accepted=n_acc, mismatches=mism)
# E2 overlay loader
rep['E2_test_overlay'] = U.load_e1p1(PKG / 'components_e1p1_TEST_PLACEHOLDER.json', comp)
for name in ('components_e1p1_TEMPLATE.json',):
    try:
        U.load_e1p1(PKG / name, comp); rep['E2_template_rejected'] = False
    except RuntimeError:
        rep['E2_template_rejected'] = True
bad = json.loads((PKG / 'components_e1p1_TEST_PLACEHOLDER.json').read_text()); bad['p1_e1']['theta_q'] = 0.9
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
(out.parent / 'e1p1_wrong_theta.json').write_text(json.dumps(bad))
try:
    U.load_e1p1(out.parent / 'e1p1_wrong_theta.json', comp); rep['E2_wrong_theta_rejected'] = False
except AssertionError:
    rep['E2_wrong_theta_rejected'] = True
rep['all_ok'] = bool(rep['E1_block_verbatim'] and mism == 0 and n_acc > 0 and rep['E2_test_overlay']['theta_q'] == 0.6 and rep['E2_test_overlay']['persist'] == 2
                     and rep['E2_template_rejected'] and rep['E2_wrong_theta_rejected'])
out.write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, default=str))
sys.exit(0 if rep['all_ok'] else 1)
