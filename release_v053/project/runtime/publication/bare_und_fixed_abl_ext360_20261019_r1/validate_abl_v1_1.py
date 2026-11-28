"""v1.1 (2026-10-19, EVERY arm only): = validate_abl.py (sha e358693e...) with the every-branch native check replaced by
aggregated diagnostics (row field every_native_diag from every_natives_v1_1).
--- v1 docstring ---
Validation of one merged arm replay (2026-10-19) = ext_common.validate_replay (published, sha 28df0f2d...) with the per-arm
relaxations / additions listed in RELAXATIONS (each one is a check an arm legitimately breaks or a check that only exists for it).
Unchanged checks (all arms): R4 episode markers clean (m0_ok, no error / policy-invalid / GT problem / high-res mismatch); M0
sha / step / count at every replayed decision; instrumented == reference proposer on the same input; point_selected <=>
winner and decision >= 4; deployment natives == head cache of the ORIGINAL capture (exact); deployment rows only at M0-checked
decisions; cluster files sha / size; every panel state has a deployment row."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402
import abl_common as A  # noqa: E402

RELAXATIONS = {
    'nav3r_repro': [],
    'nogate': ['gate reasons below_theta_q / mtu3d_more_confident / persistence_pending must never occur (no-gate proposer)'],
    'ptv3z': ['M5 protection via the nav nearest-neighbour realignment (exact here, dmax == 0 asserted in the replay) instead of R4 protect_update'],
    'fshuf': ['M5 protection via the nav nearest-neighbour realignment (exact here, dmax == 0 asserted in the replay) instead of R4 protect_update'],
    'coord': ['R4 exact Morton realignment assert (r4:134-137) NOT applicable: coordinates are scrambled before PTv3; the nav NN '
              'realignment (mh_policy_patch.protect_hook_code) is used and its max distance recorded',
              'cache-reuse rule check: inflow reference pose == pose of the encode decision e(d) (asserted in the replay)'],
    'ws1': ['no M5 protection update (nav skips it for wrong_scene); donor recorded per row', 'cache-reuse rule check as coord'],
    'ws2': ['no M5 protection update (nav skips it for wrong_scene); donor recorded per row', 'cache-reuse rule check as coord'],
    'ws3': ['no M5 protection update (nav skips it for wrong_scene); donor recorded per row', 'cache-reuse rule check as coord'],
    'raw': ['no recorded raw-map sha exists (the nav raw map was never captured): replaced by (i) rawframes sha256(pose+depth) == '
            'manifest key for every frame (rawframes package), (ii) per decision the ZPlusM-accepted attempts applied == the '
            'inflow committed merges (poses bitwise, asserted in the replay), (iii) every attempt consumed by the last slot',
            'M5 protection on the raw map (mh_protect_update, NN realignment exact)'],
    'every': ['inflow / tx / M0 sha are the every_observation re-capture\'s own (R4 checks them unchanged against that capture)',
              'v1.1: MTU3D natives of the re-capture vs the original head cache are a recorded diagnostic (counts / max diffs), never an '
              'error; the natives written to the rows (and fed to P1) are the original head cache, so the exact natives check holds'],
}


def validate(merged, panel, ids, arm):
    merged = Path(merged); ids = set(ids); kind = A.ARMS[arm]['kind']
    rr = EXT.rows(merged / 'rows.jsonl')
    ee = [r for r in rr if r.get('kind') == 'episode']
    assert len(ee) == len(ids) and {e['identity'] for e in ee} == ids, ('episode markers', len(ee), len(ids))
    att = {}
    for e in ee:
        assert e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'], (e['identity'][:12], e.get('error'), e.get('gt_problems'))
        att[e['identity']] = e['attempt']
    m0 = set()
    for r in rr:
        if r.get('kind') in ('decision', 'slot') and r.get('inflow') and att.get(r['identity']) == r['attempt']:
            assert r.get('m0_sha_ok') is True and r.get('m0_step_ok') is True and r.get('m0_count_ok') is True, ('M0 sha/step/count', r['identity'][:12], r['decision'])
            m0.add((r['identity'], r['decision']))
    info, sel, payload, idx = EXT.route_index('ext360')
    side = EXT.rows(merged / 'deployment.jsonl'); by = {(r['identity'], r['decision']): r for r in side}
    assert len(by) == len(side), 'duplicate deployment rows'
    reasons = {}; every_diff = {}; enc_fail = 0; nn_dmax = 0.0
    for k, r in by.items():
        assert k[0] in ids and r['arm'] == arm, k
        assert r['same_input_equal'] is True, k
        assert r['point_selected'] == (r['winner'] is not None and int(r['decision']) >= A.MIN_SELECT_DECISION), k
        hc = EXT.head_natives(idx[k[0]]['pairs'][k[1]]['pair'], k[1])
        assert EXT.natives_equal(r, hc), ('deployed native arrays != head cache', k)
        assert k in m0, ('deployment row at a decision without an M0-checked inflow', k)
        rs = r['audit'].get('reason'); reasons[rs] = reasons.get(rs, 0) + 1
        enc_fail += int(rs == 'arm_encode_failed')
        if kind == 'nogate':
            assert rs not in ('below_theta_q', 'mtu3d_more_confident', 'persistence_pending'), (k, rs)
        if kind == 'every':
            d = r.get('every_native_diag'); assert isinstance(d, dict) and 'within_v1_tolerance' in d, k
            every_diff['decisions'] = every_diff.get('decisions', 0) + 1
            for flag in ('candidate_set_identical', 'within_v1_tolerance'):
                every_diff[f'decisions_not_{flag}'] = every_diff.get(f'decisions_not_{flag}', 0) + int(not d[flag])
            every_diff['decisions_baseline_answer_differs'] = every_diff.get('decisions_baseline_answer_differs', 0) + int(d['baseline_answer_identical'] is False)
            for kk, v in d['max_abs_diff'].items():
                if v is not None:
                    every_diff[f'max_abs_diff:{kk}'] = max(every_diff.get(f'max_abs_diff:{kk}', 0.0), float(v))
        if kind == 'coord':
            nn_dmax = max(nn_dmax, float(r['arm_info'].get('nn_dmax', 0.0)))
        if kind in ('ws', 'coord'):
            assert 'encode_decision' in r['arm_info'], k
    states = [p for p in panel if p['identity'] in ids]
    no_row = sel_n = 0
    for p in states:
        k = (p['identity'], p['decision'])
        if k not in by:
            no_row += 1; continue
        r = by[k]
        if r['point_selected']:
            cp = Path(r['cluster_path'])
            assert H in cp.resolve().parents and cp.exists() and EXT.sha(cp) == r['cluster_sha256'], ('cluster file', k)
            with np.load(cp) as z:
                assert len(z['selected_world']) == int(r['n_selected']) == int(r['winner']['n']), ('cluster size', k)
            sel_n += 1
    assert no_row == 0, ('panel states without a deployment row', no_row)
    extra = {}
    if kind == 'raw':
        ep = [x for x in EXT.rows(merged.parent / 'arm_episodes_merged.jsonl') if x['identity'] in ids]
        assert {x['identity'] for x in ep} == ids and len(ep) == len(ids), 'raw episode summaries'
        for x in ep:
            assert x['raw_attempts_applied'] == x['raw_attempts_expected'], ('raw attempts not all consumed', x['identity'][:12])
        extra.update(raw_episode_summaries=len(ep), raw_attempts=int(sum(x['raw_attempts_applied'] for x in ep)),
                     raw_accepted=int(sum(x['raw_stats'].get('accepted', 0) for x in ep)), raw_rolled_back=int(sum(x['raw_stats'].get('rolled_back', 0) for x in ep)))
    return dict(passed=True, arm=arm, kind=kind, relaxations=RELAXATIONS[arm], route=info, episodes=len(ee), states=len(states), decisions=len(side),
                m0_checked_decisions=len(m0), same_input_exact=True, native_equals_head_cache=True, panel_states_without_deployment_row=no_row,
                point_selected_states=sel_n, arm_encode_failed_rows=enc_fail, p1_reasons=reasons,
                every_native_max_abs_diff=(every_diff if kind == 'every' else None), coord_nn_dmax=(nn_dmax if kind == 'coord' else None),
                rolled_back_merges=int(sum(e['rolled_back_merges'] for e in ee)), policy_dependent=int(sum(len(e['policy_dependent']) for e in ee)), **extra)


def merge_arm_episodes(base, nshards):
    out = Path(base) / 'arm_episodes_merged.jsonl'; rows = []
    for k in range(nshards):
        rows += EXT.rows(Path(base) / f'shard{k:02d}' / 'arm_episodes.jsonl')
    out.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows))
    return dict(rows=len(rows), sha256=EXT.sha(out))
