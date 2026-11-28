"""und_readout_common v1.2 (build-readout, 2026-10-08; user decision: paper primary = raw MTU3D + P1 vs raw MTU3D): = v1.1
(re-exported unchanged) + the e1p1 overlay and the acceptance rule of the no-head arm.

e1p1 overlay (components_e1p1*.json, schema nav3r-und-readout-components-e1p1/v1): pins the BASE components file by sha256
(the one R4 v1.1 ran with; its identity-head / P1 / memory / code entries stay authoritative) and adds
    p1_e1 = {theta_q, persist (1|2), persist_radius_m (1.0 = PointProposer default), min_decision_index (4), rule_d: false,
             source: {path, sha256} -> bare_redo_p1_20261007_r1/runs/verifier_v2_1_purity30/theta_q_e1p1.json}
theta_q / persist must equal the source json (selected on TRAIN by build-p1); status FINAL for an endpoint run.

Acceptance of raw MTU3D + P1 at slot state d (PointProposer.propose semantics, no identity head, no rule D):
    accepted(d) = d >= min_decision_index  AND  qualifies(d)  AND  (persist == 1  OR  [qualifies(d-1) AND
                  |centre_best(d) - centre_best(d-1)| <= persist_radius_m])
    qualifies(k) = point cache at k AND >= 1 proposal AND q_best(k) >= theta_q AND q_best(k) > P_raw(best raw real logit at k)
  (best = first argmax of verifier q over the deployed top-16; the deployed streak is only updated when the gates pass, it
   needs the previous decision index d-1 of the same episode, and decisions < 4 still count for the streak.)
"""
import json
import math
from pathlib import Path

import numpy as np

from und_readout_common_v1_1 import *  # noqa: F401,F403
import und_readout_common as _V1

E1_SCHEMA = 'nav3r-und-readout-components-e1p1/v1'
E1_STATUS_FINAL = 'FINAL'
E1_STATUS_TEST = 'PLACEHOLDER_CODE_TEST_ONLY'


def load_e1p1(path, comp, allowed_status=(E1_STATUS_FINAL, E1_STATUS_TEST)):
    path = Path(path)
    o = json.loads(path.read_text(encoding='utf-8'))
    if o.get('schema') != E1_SCHEMA:
        raise RuntimeError(f'e1p1 overlay schema {o.get("schema")} != {E1_SCHEMA}')
    if o.get('status') not in allowed_status:
        raise RuntimeError(f'e1p1 overlay status {o.get("status")} not in {allowed_status}')
    ph = list(_V1._placeholders(o))
    if ph:
        raise RuntimeError(f'e1p1 overlay still has placeholders: {ph}')
    for key, pin in _V1._pins(o):
        got = _V1.sha256_file(pin['path'])
        if got != pin['sha256']:
            raise RuntimeError(f'e1p1 overlay pin {key} drifted: {pin["path"]} {got} != {pin["sha256"]}')
    if o['base_components']['sha256'] != comp['_sha256'] or Path(o['base_components']['path']).resolve() != Path(comp['_path']).resolve():
        raise RuntimeError('e1p1 overlay pins another base components file than the one loaded')
    e = o['p1_e1']
    src = json.loads(Path(e['source']['path']).read_text())
    assert e['rule_d'] is False and int(e['min_decision_index']) == 4, e
    assert int(e['persist']) in (1, 2), 'persist must be 1 or 2 (the previous-decision add-on covers one step)'
    assert float(src['theta_q']) == float(e['theta_q']) and int(src['persist']) == int(e['persist']), ('overlay != selection json', e, {k: src.get(k) for k in ('theta_q', 'persist')})
    if 'persist_radius_m' in src:
        assert float(src['persist_radius_m']) == float(e['persist_radius_m'])
    sem = src.get('semantics') or {}
    assert sem.get('rule_d') is False and int(sem.get('min_object_decision_index', -1)) == int(e['min_decision_index']), ('selection semantics differ', sem)
    assert int(sem.get('top_k', 16)) == 16 and sem.get('p_raw', True) is True, ('selection semantics differ', sem)
    assert float(e['persist_radius_m']) == 1.0, 'PointProposer default persist_radius_m is 1.0'
    return dict(theta_q=float(e['theta_q']), persist=int(e['persist']), radius=float(e['persist_radius_m']), min_index=int(e['min_decision_index']),
                status=o['status'], path=str(path), sha256=_V1.sha256_file(path), source=e['source'])


def best_of(row):
    """(q, centre, p_raw) of the first-argmax-q proposal of an R4 slot / prev row, or None when P1 had nothing to score."""
    if row is None or not row.get('has_cloud') or not row.get('proposals'):
        return None
    qs = [p['q'] for p in row['proposals']]; b = int(np.argmax(qs))
    return dict(q=float(qs[b]), center=np.asarray(row['proposals'][b]['center'], np.float64), p_raw=row.get('p_raw_best'), rank=b)


def qualifies(best, theta_q):
    return best is not None and best['p_raw'] is not None and best['q'] >= theta_q and best['q'] > best['p_raw']


def e1_accept(dec, cur_best, prev_best, e1):
    """returns dict(took, qualifies, index_ok, persist_ok, prev_qualifies, dist) for slot decision dec."""
    q_now = qualifies(cur_best, e1['theta_q']); index_ok = dec >= e1['min_index']
    out = dict(qualifies=q_now, index_ok=index_ok, persist_ok=None, prev_qualifies=None, dist=None)
    if e1['persist'] == 1:
        out['persist_ok'] = True
    elif q_now and index_ok:
        pq = qualifies(prev_best, e1['theta_q']); out['prev_qualifies'] = pq
        if pq:
            out['dist'] = float(np.linalg.norm(cur_best['center'] - prev_best['center']))
        out['persist_ok'] = bool(pq and out['dist'] <= e1['radius'])
    out['took'] = bool(q_now and index_ok and out['persist_ok'])
    return out
