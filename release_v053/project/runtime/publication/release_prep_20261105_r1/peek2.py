"""Read-only look at the sources of the three earlier read-outs."""
import glob, json, os
PUB = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
X = PUB + '/bare_active_osg_ext360_20261011_r1'
s = json.load(open(X + '/summary_r1/summary.json'))
print('osg keys', list(s.keys()))
print('r0.1 success', s['radii']['0.1']['success'])
rows = [json.loads(l) for l in open(X + '/summary_r1/all_state_scores.jsonl') if l.strip()]
print('rows', len(rows), 'keys', sorted(rows[0].keys()))
print('metric keys', list(rows[0]['metrics'].keys()), list(rows[0]['metrics']['0.1'].keys()), sorted(rows[0]['metrics']['0.1']['native'].keys()))
print('has arm', 'arm' in rows[0], {k: rows[0][k] for k in rows[0] if k != 'metrics' and k != 'observed_instances'})
pe = json.load(open(X + '/object_choice_review_r2/per_episode.json'))
print('per_episode', len(pe), sorted(pe[0].keys()), list(pe[0]['radii'].keys()), list(pe[0]['radii']['0.1'].keys()), sorted(pe[0]['radii']['0.1']['deployed'].keys())[:8])
R = PUB + '/bare_redo_und_readout_20261007_r1/runs'
print(os.listdir(R + '/r6_v1_2')[:12])
print(os.listdir(R + '/r5_v1_2')[:12])
for f in glob.glob(R + '/r6_v1_2/*.json')[:3]:
    d = json.load(open(f))
    print(os.path.basename(f), list(d.keys())[:14])
    for k in ('primary', 'PRIMARY', 'E7X', 'primary_contrast'):
        if k in d:
            print(k, json.dumps(d[k])[:400])
# fixed dev panel
D = PUB + '/bare_understanding_actual_clusters_20261011_r1/scores_actual_r1'
print(os.listdir(D))
j = json.load(open(D + '/summary.json'))
print(list(j.keys())[:10], j['radii']['0.1']['category']['overlap'])
