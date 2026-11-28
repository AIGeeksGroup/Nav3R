"""Freeze all existing stage states, full GT provenance and observation IDs."""
import hashlib
import json
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
SOURCE = P.parent/'bare_redo_und_readout_20261007_r1'


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    rows = read(SOURCE/'runs/r5_v1_2/readout_rows.jsonl')
    old = []
    for f in sorted((SOURCE/'runs/r4_v1_1').glob('rows_shard*.jsonl')):
        old.extend(read(f))
    markers = {}
    for x in old:
        if x.get('kind') == 'episode':
            assert x['identity'] not in markers, 'ambiguous completed attempt'
            markers[x['identity']] = x
    slots = {(x['identity'], x['decision'], x['policy']): x for x in old if x.get('kind') == 'slot' and x['attempt'] == markers[x['identity']]['attempt']}
    panel = []
    for r in rows:
        e = markers[r['identity']]
        assert e['completion']['file'] == r['completion_file']
        assert e['m0_ok'] and not e['highres_mismatch'] and not e['invalid'] and not e['error'] and not e['gt_problems']
        s = slots[(r['identity'],r['decision'],'M0')]
        gp = Path(e['gt_dir'])/f"{r['identity']}_{r['decision']:04d}.npz"
        digest = hashlib.sha256(gp.read_bytes()).hexdigest()
        assert digest == s['gt']['sha256']
        with np.load(gp) as g:
            assert int(g['decision_index']) == r['decision']
            targets = sorted(int(x) for x in g['targets'])
            seen = sorted(set(int(x) for x in np.unique(g['instance'])))
            step = int(g['step'])
        panel.append(dict(identity=r['identity'], decision=r['decision'], scene=r['scene'], category=r['category'], subset=r['subset'], stage=r['stage'],
                          gt_path=str(gp), gt_sha256=digest, step=step, target_ids=targets, seen_ids=seen, visible_target_ids=sorted(set(targets)&set(seen)),
                          source_observed_target=r['observed_target'], source_completion=e['completion']))
    assert len(panel)==1010 and len({(r['identity'],r['decision']) for r in panel})==1010
    assert len({r['scene'] for r in panel})==36
    (P/'panel.json').write_text(json.dumps(panel,indent=1))
    # Numerical replay audit: preserve exact differences, do not substitute scores.
    new = read(P/'replay_smoke/rows_shard00.jsonl')
    ep = [r for r in new if r.get('kind')=='episode']
    assert len(ep)==1
    ep=ep[0]
    assert ep['m0_ok'] and not ep['highres_mismatch'] and not ep['invalid'] and not ep['error'] and not ep['gt_problems']
    comparisons=[]
    for a in new:
        if a.get('kind')!='slot': continue
        b=slots[(a['identity'],a['decision'],a['policy'])]
        assert a.get('map_sha256')==b.get('map_sha256')
        assert len(a['proposals'])==len(b['proposals'])
        diffs=[]
        for pa,pb in zip(a['proposals'],b['proposals']):
            assert pa['center']==pb['center'] and pa['n']==pb['n']
            diffs.append(abs(pa['q']-pb['q']))
        # Check gate threshold and native confidence comparison, not merely close logits.
        qa=max([x['q'] for x in a['proposals']]+[-1]); qb=max([x['q'] for x in b['proposals']]+[-1])
        gate_a=qa>=.6 and qa>float(a.get('p_raw_best') or 0)
        gate_b=qb>=.6 and qb>float(b.get('p_raw_best') or 0)
        assert gate_a==gate_b
        comparisons.append(dict(decision=a['decision'],policy=a['policy'],max_q_delta=max(diffs+[0]),threshold_gate_same=True))
    (P/'smoke_replay_audit.json').write_text(json.dumps(dict(episode=ep,comparisons=comparisons,passed=True),indent=2))
    print(json.dumps(dict(panel=len(panel),scenes=36,smoke_replay_passed=True)),flush=True)


if __name__=='__main__': main()
