"""Why does the M5t09 understanding gain (+5 pp TA) give only +0.6 pp navigation on half1?  Dev-half diagnosis (no fitting).
Per paired episode: StopSR@0.25 of both arms, P1 insertions per arm (count, first decision), whether the two arms' insertion
sequences differ, and the outcome transition.  Also: among base FAILURES, the share with no insertion in either arm (the
memory cannot act there) and the share whose new-arm insertions were added/removed/moved."""
import collections, glob, json, sys
import numpy as np
P = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
sys.path.insert(0, P + '/bare_paper_metrics_20260929_r1')
from std_metrics_table_v1 import records, metrics  # noqa: E402
NEW = P + '/bare_p3mh_M5t09_half1_20261001_r1/runs/p3mh_M5t09_chunk*'; BASE = P + '/bare_p3_memfix_closedloop_20260921_r1/runs/p3_q_dec_chunk*'


def audits(pat):
    out = collections.defaultdict(list)
    for f in glob.glob(pat + '/actual_execution_audit.jsonl'):
        for l in open(f):
            if l.endswith('\n'):
                x = json.loads(l); out[x['identity_sha256']].append((int(x['decision_index']), bool(x.get('p1_proposal_inserted')), x.get('p1_reason'), x.get('p1_best_q')))
    return {k: sorted(v) for k, v in out.items()}


rn, rb = records([NEW]), records([BASE]); an, ab = audits(NEW), audits(BASE)
ids = sorted(set(rn) & set(rb)); T = collections.Counter(); rows = []
for i in ids:
    sn, sb = metrics(rn[i])['SR_ours'], metrics(rb[i])['SR_ours']
    insn = [d for d, ins, _, _ in an.get(i, []) if ins]; insb = [d for d, ins, _, _ in ab.get(i, []) if ins]
    kind = 'none' if not insn and not insb else ('same_first' if insn and insb and insn[0] == insb[0] else ('new_only' if insn and not insb else ('base_only' if insb and not insn else 'different_first')))
    T[(kind, int(sb), int(sn))] += 1; rows.append(dict(id=i, sb=sb, sn=sn, kind=kind, insn=insn[:3], insb=insb[:3]))
print('transitions (insertion pattern, base success, new success): count')
for k in sorted(T):
    print('  ', k, T[k])
fail = [r for r in rows if r['sb'] == 0]
print('base failures %d: no insertion in either arm %d (%.1f%%); insertion pattern changed %d' % (len(fail), sum(r['kind'] == 'none' for r in fail), 100 * np.mean([r['kind'] == 'none' for r in fail]), sum(r['kind'] in ('new_only', 'base_only', 'different_first') for r in fail)))
gain = [r for r in rows if r['sb'] == 0 and r['sn'] == 1]; loss = [r for r in rows if r['sb'] == 1 and r['sn'] == 0]
print('gains %d %s' % (len(gain), collections.Counter(r['kind'] for r in gain)))
print('losses %d %s' % (len(loss), collections.Counter(r['kind'] for r in loss)))
reasons = collections.Counter(rr for i in ids for _, ins, rr, _ in an.get(i, []) if not ins and rr)
print('new-arm non-insertion reasons over all decisions:', reasons.most_common(6))
