"""D2 follow-up (root cause of funnel class A 'target not in cloud'): diagnosis only, read-only elsewhere.
In the encoded clouds the target flag comes from the GT semantic label of the PIXEL each reconstructed point was
unprojected from (prepared 'is_target'), so class A (< 50 target points) means: no / too few target pixels survived into
the point memory at that decision.  For every class-A observed state of d2_recall_funnel_v1 (train held-out, val-36,
E7X) this script measures
  gt_tgt      target points in the GT replay cloud of that decision (GT depth, stride-4 unprojection of every frame seen
              so far) -> how much of the target was actually visible
  rec_tgt     target points in the reconstruction memory (deployed LRU-131k memfix capture) at that decision
  prior_max   max rec_tgt over the EARLIER decisions of the same episode that have an encoded cloud
  n_points    memory size at that decision (cap 131,072)
and splits A into
  A1 weak sighting   gt_tgt < 50 (the target was barely visible even in GT depth)
  A2 lost            gt_tgt >= 50 and an earlier decision held >= 50 target points (evicted / thinned since)
  A3 never kept      gt_tgt >= 50 and no earlier decision held >= 50 (visible, but never entered the memory)
Writes runs/d2_absent_anatomy_v1.json.  mtu3d env, CPU.
"""
import collections, glob, json, os
from pathlib import Path
import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
T = P / 'bare_paper_metrics_20260929_r1'
L = P / 'bare_train_semantic_labels_20260920_r1'
SETS = {'train': dict(encoded=P / 'bare_memfix_capture_train600_20260921_r1/encoded_ft_e2', gt=L / 'gt_clouds/train'),
        'val36': dict(encoded=P / 'bare_memfix_capture_val36_20260921_r1/encoded_ft_e2', gt=L / 'gt_clouds/val'),
        'e7x': dict(encoded=T / 'e7x_readout/encoded_lru_e7x', gt=T / 'e7x_gt_clouds_val')}
CAP = 131072


def main():
    fun = json.load(open(U / 'runs/d2_recall_funnel_v1.json'))['rows']
    labels = {}
    for f in (L / 'out').glob('*/labels_*.jsonl'):
        for l in open(f):
            x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
    res = {}; allrows = {}
    for name, cfg in SETS.items():
        avail = collections.defaultdict(list)
        for f in glob.glob(str(cfg['encoded'] / 'encoded_*.npz')):
            ident, d = os.path.basename(f)[len('encoded_'):-4].rsplit('_', 1); avail[ident].append(int(d))
        cache = {}

        def rec_tgt(ident, d):
            k = (ident, d)
            if k not in cache:
                z = np.load(cfg['encoded'] / ('encoded_%s_%04d.npz' % (ident, d)))
                cache[k] = (int(z['is_target_instance'].sum()), int(len(z['is_target_instance'])))
            return cache[k]
        rows = []; skipped = collections.Counter()
        for r in fun[name]:
            ident, d = r['key'].rsplit(':', 1); d = int(d)
            nt, npts = rec_tgt(ident, d)
            x = dict(key=r['key'], category=r['category'], cls=r['cls'], idhead_wrong=not r['idhead'], rec_tgt=nt, n_points=npts, at_cap=npts >= CAP - 16)
            gp = cfg['gt'] / ('%s_%04d.npz' % (ident, d))
            if gp.exists():
                g = np.load(gp); x['gt_tgt'] = int(np.isin(g['instance'], g['targets']).sum()); x['gt_points'] = int(len(g['instance']))
            else:
                skipped['no_gt_cloud'] += 1
            earlier = sorted(e for e in avail[ident] if e < d)
            x['n_earlier'] = len(earlier); x['prior_max'] = max([rec_tgt(ident, e)[0] for e in earlier], default=None)
            lab = labels.get(r['key'])
            if lab is not None:
                x['max_target_px_so_far'] = lab.get('max_target_px_so_far'); x['step'] = lab.get('step')
            if r['cls'] == 'A_not_in_cloud':
                if x.get('gt_tgt') is None:
                    x['a_cls'] = 'A?_no_gt'
                elif x['gt_tgt'] < 50:
                    x['a_cls'] = 'A1_weak_sighting'
                elif x['prior_max'] is not None and x['prior_max'] >= 50:
                    x['a_cls'] = 'A2_lost'
                else:
                    x['a_cls'] = 'A3_never_kept'
            rows.append(x)
        A = [x for x in rows if x['cls'] == 'A_not_in_cloud']
        def split(rs):
            c = collections.Counter(x['a_cls'] for x in rs); n = len(rs)
            return dict(n=n, counts=dict(sorted(c.items())), frac={k: round(v / max(n, 1), 3) for k, v in sorted(c.items())})
        s = dict(skipped=dict(skipped), n_states=len(rows), n_A=len(A), A_all_observed=split(A), A_idhead_wrong=split([x for x in A if x['idhead_wrong']]),
                 earlier_available_frac=round(float(np.mean([x['n_earlier'] > 0 for x in rows])), 3) if rows else None,
                 at_cap_frac_A=round(float(np.mean([x['at_cap'] for x in A])), 3) if A else None, at_cap_frac_nonA=round(float(np.mean([x['at_cap'] for x in rows if x['cls'] != 'A_not_in_cloud'])), 3),
                 median_n_points_A=float(np.median([x['n_points'] for x in A])) if A else None, median_n_points_nonA=float(np.median([x['n_points'] for x in rows if x['cls'] != 'A_not_in_cloud'])))
        for k in ('A1_weak_sighting', 'A2_lost', 'A3_never_kept'):
            sub = [x for x in A if x['a_cls'] == k]
            if sub:
                s[k] = dict(n=len(sub), median_gt_tgt=float(np.median([x['gt_tgt'] for x in sub])), median_rec_tgt=float(np.median([x['rec_tgt'] for x in sub])),
                            median_prior_max=float(np.median([x['prior_max'] for x in sub if x['prior_max'] is not None])) if any(x['prior_max'] is not None for x in sub) else None,
                            at_cap=round(float(np.mean([x['at_cap'] for x in sub])), 3), by_category=dict(collections.Counter(x['category'] for x in sub)),
                            median_max_px=float(np.median([x['max_target_px_so_far'] for x in sub if x.get('max_target_px_so_far') is not None])) if any(x.get('max_target_px_so_far') is not None for x in sub) else None)
        # descriptive: per-state ratio of reconstruction target points to GT target points on states WITH the target in the cloud
        ok = [x for x in rows if x['cls'] != 'A_not_in_cloud' and x.get('gt_tgt')]
        if ok:
            s['nonA_median_rec_over_gt'] = round(float(np.median([x['rec_tgt'] / x['gt_tgt'] for x in ok])), 3)
        AA = [x for x in A if x.get('gt_tgt')]
        if AA:
            s['A_median_rec_over_gt'] = round(float(np.median([x['rec_tgt'] / x['gt_tgt'] for x in AA])), 4)
        res[name] = s; allrows[name] = rows
        print('\n== %s: %d observed states, class A %d (skipped %s); earlier decision encoded for %.0f%% of states' % (name, len(rows), len(A), dict(skipped), 100 * (s['earlier_available_frac'] or 0)), flush=True)
        print('  A split (all observed):', s['A_all_observed']['frac'], s['A_all_observed']['counts'])
        print('  A split (idhead wrong):', s['A_idhead_wrong']['frac'], s['A_idhead_wrong']['counts'])
        print('  memory at cap: A %.3f vs non-A %.3f | median memory size A %.0f vs non-A %.0f | rec/gt target ratio: A %s vs non-A %s' % (
            s['at_cap_frac_A'] or 0, s['at_cap_frac_nonA'], s['median_n_points_A'] or 0, s['median_n_points_nonA'], s.get('A_median_rec_over_gt'), s.get('nonA_median_rec_over_gt')))
        for k in ('A1_weak_sighting', 'A2_lost', 'A3_never_kept'):
            if k in s:
                print('  %-17s %s' % (k, json.dumps(s[k])))
    json.dump(dict(summary=res, rows=allrows), open(U / 'runs/d2_absent_anatomy_v1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
