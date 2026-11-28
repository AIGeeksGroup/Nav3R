"""PREREG_MEMHORIZON_CLOSEDLOOP_ZH.md: closed-loop comparison of P3 + memory policy vs the deployed P3 on the same half,
paired by episode, metrics exactly as the paper tables (std_metrics_table_v1: StopSR@0.25 / SPL@0.25, Habitat standard
SR / SPL / SoftSPL, MTU3D metric), scene-clustered bootstrap (same function / seed).  Also the invariance check required by
the addendum: episodes in which NEITHER arm ever inserted a P1 proposal (from the per-decision audits) should have the
same outcome (memory only reaches the policy through P1).  Decision rule printed for half1 / half0.
Usage: mh_closedloop_compare_v1.py <new package> <new arm> <half1|half0>.  Writes <new package>/closedloop_compare_v1.json.
"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

R = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime'
P = R + '/publication'
sys.path.insert(0, P + '/bare_paper_metrics_20260929_r1')
from std_metrics_table_v1 import records, metrics, boot, SEL  # noqa: E402

BASE = {'half1': P + '/bare_p3_memfix_closedloop_20260921_r1/runs/p3_q_dec_chunk*', 'half0': P + '/bare_p3_memfix_closedloop_half0_20260921_r1/runs/p3_q_dec_chunk*'}


def insertions(pattern):
    n = collections.Counter(); seen = set()
    for f in glob.glob(pattern + '/actual_execution_audit.jsonl'):
        for l in open(f):
            if l.endswith('\n'):
                x = json.loads(l); seen.add(x['identity_sha256']); n[x['identity_sha256']] += int(bool(x.get('p1_proposal_inserted')))
    return n, seen


def main():
    pkg, arm, half = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    new_pat = str(pkg / 'runs' / (arm + '_chunk*')); base_pat = BASE[half]
    sel = {e['identity_sha256']: e for e in json.load(open(SEL))['episodes']}
    rn, rb = records([new_pat]), records([base_pat])
    common = sorted(set(rn) & set(rb))
    Mn = {i: metrics(rn[i]) for i in common}; Mb = {i: metrics(rb[i]) for i in common}
    scene = lambda i: sel[i]['scene_id']
    out = dict(n_new=len(rn), n_base=len(rb), n_common=len(common), half=half, arm=arm, metrics={})
    for k in ('SR_ours', 'SPL_ours', 'SR_std', 'SPL_std', 'SoftSPL_std', 'SR_mtu3d', 'SPL_mtu3d'):
        d = boot([(scene(i), Mn[i][k] - Mb[i][k]) for i in common])
        out['metrics'][k] = dict(new=float(np.mean([Mn[i][k] for i in common])), base=float(np.mean([Mb[i][k] for i in common])), delta_pp=[100 * d[0], 100 * d[1], 100 * d[2]], n=d[3], scenes=d[4])
    insn, seenn = insertions(str(pkg / 'runs' / (arm + '_chunk*'))); insb, seenb = insertions(base_pat)
    noins = [i for i in common if i in seenn and i in seenb and insn[i] == 0 and insb[i] == 0]
    same = sum(1 for i in noins if Mn[i]['SR_ours'] == Mb[i]['SR_ours'] and abs(Mn[i]['DTG'] - Mb[i]['DTG']) < 1e-3)
    out['invariance'] = dict(episodes_without_any_insertion=len(noins), identical_outcome=same, rate=(same / len(noins)) if noins else None)
    out['insertion_episodes'] = dict(new=sum(1 for i in common if insn[i] > 0), base=sum(1 for i in common if insb[i] > 0))
    m = out['metrics']
    if half == 'half1':
        out['decision'] = dict(rule='proceed to half0 iff dStopSR@0.25 >= +1.0 pp and dSR_std >= 0 (point estimates)',
                               proceed=bool(m['SR_ours']['delta_pp'][0] >= 1.0 and m['SR_std']['delta_pp'][0] >= 0.0))
    else:
        out['decision'] = dict(rule='adopt iff [CI_lo(dStopSR@0.25) > 0, or (dStopSR@0.25 > 0 and CI_lo > -2 and val understanding gain > 0)] and CI_lo(dSR_std) > -2',
                               stop_sr_ci_lo_pos=bool(m['SR_ours']['delta_pp'][1] > 0), stop_sr_noninferior=bool(m['SR_ours']['delta_pp'][0] > 0 and m['SR_ours']['delta_pp'][1] > -2),
                               std_ok=bool(m['SR_std']['delta_pp'][1] > -2))
    json.dump(out, open(pkg / 'closedloop_compare_v1.json', 'w'), indent=1)
    print('%s %s: new %d, base %d, common %d' % (half, arm, len(rn), len(rb), len(common)))
    for k, v in m.items():
        print('  %-11s new %.4f base %.4f  delta %+.2f pp [%+.2f, %+.2f]' % (k, v['new'], v['base'], *v['delta_pp']))
    print('  invariance (no insertion in either arm): %s | episodes with insertions new %d / base %d' % (out['invariance'], out['insertion_episodes']['new'], out['insertion_episodes']['base']))
    print('  decision:', out['decision'])


if __name__ == '__main__':
    main()
