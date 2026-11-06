"""Assign every file of the Nav3R project on H100-1 to a save tier, and cross-check every known dependency against the tiers.

Inputs : all_files.tsv.gz (full server inventory), trace_files.json.gz (files opened by a real episode),
         ../file_closure/outputs/{closure_files,bulk_dirs,external_paths}.tsv
Outputs: outputs/save_list_summary.json, outputs/save_list_by_package.tsv, outputs/uncovered_dependencies.tsv
Paths are relative to the project root workspace/physbench_nav3r_objectnav_20260814.
"""
import collections
import csv
import gzip
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'inputs'
OUT = HERE / 'outputs'
OUT.mkdir(exist_ok=True)
CL = HERE.parent / 'file_closure' / 'outputs'
HOME = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/'
PROJ = HOME + 'workspace/physbench_nav3r_objectnav_20260814/'
P = 'runtime/publication/'
G = 2 ** 30
TEXT = re.compile(r'\.(py|sh|json|yaml|yml|md|txt|csv|tsv|toml|cfg|ini|patch|diff|sha256|log|jsonl|tex|bib|cpp|cu|h|hpp|c|cc|cuh|pyx|ipynb|orig_cpl)$', re.I)
SKIP = re.compile(r'(__pycache__/|\.pyc$|\.mp4$|\.gif$|/\.pytest_cache/)')

WEIGHTS = [
    P + 'bare_redo_p1_20261007_r1',                       # S1, verifier, calibration, theta, rows
    P + 'bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim',
    P + 'bare_s1_pointsem_finetune_20260921_r1/runs/s1_ft_e2',
    'runtime/ptv3/bare_v182b_R0S2_L0_seed777_20260919',
    'runtime/ptv3/bare_v182b_provenance_exploratory_seed777_20260919_r2',
]
TIER1_DIRS = WEIGHTS + [
    'code', 'runtime/staging',
    P + 'icra2027_v011_new_experiments_20260831',
    P + 'physbench_binary5_reproduction_20260912',
    P + 'teaser_recon_compare_20260919_002',
    P + 'und_ext_report_20261012',
]
TIER2 = [P + x for x in (
    'bare_redo_train_capture_20261007_r1', 'bare_redo_train_capture_sup_20261007_r1', 'bare_redo_gt_train_20261007_r1',
    'paper_ws_bank_20261012', 'bare_redo_head_20261007_r1', 'bare_redo_m5select_20261007_r1', 'bare_redo_confirm_select_20261007_r1')]
TIER3 = [P + x for x in (
    'bare_redo_closedloop_20261007_r1', 'bare_redo_closedloop_e1p1_20261008_r1', 'bare_redo_closedloop_c1000_e1p1_20261011_r1',
    'bare_redo_closedloop_c1000_E1_20261011_r1', 'bare_paper_ablations_20261012_r2', 'bare_und_route_ext360_20261011_r1',
    'bare_understanding_actual_clusters_ext360_20261011_r1', 'bare_redo_und_route_20261007_r1', 'bare_understanding_actual_clusters_20261011_r1',
    'bare_redo_und_readout_20261007_r1', 'bare_und_fixed_abl_ext360_20261019_r1', 'bare_und_route_ext360_every_20261019_r1',
    'bare_und_ext360_rawframes_20261019_r1', 'bare_active_osg_conf360_20261012_r1', 'bare_active_osg_ext360_20261011_r1',
    'bare_active_osg_e1p1_20261011_r1', 'active_redesign_20261012', 'bare_active_und_abl_conf360_20261019_r1',
    'bare_understanding_iou_e1p1_20261009_r1', 'paper_tables_20261012', 'c1000_build_20261011')]
TIER4 = ['runtime/physbench_envs/envs/physbench-objectnav-mtu3d', 'runtime/physbench_envs/envs/physbench-objectnav-habitat39',
         'runtime/physbench_envs/envs/physbench-nav3r-reconstruction', 'runtime/physbench_envs/archives', 'runtime/physbench_envs/sources']
TIER5 = ['runtime/datasets', P + 'physbench_understanding_semantic36_4h_20260914', P + 'physbench_understanding_long_history_v2_20260915_r1',
         'runtime/habitat/data', 'runtime/objectnav_hm3d_v2/data']
PUBLIC = ['runtime/zplusm', 'runtime/public_models', 'runtime/mtu3d', 'runtime/mtu3d_ovon', 'runtime/ptv3/checkpoints', 'runtime/ptv3/sonata', 'runtime/mvsplat',
          'runtime/fastsam', 'runtime/physbench_envs/hf_home']


def within(p, roots):
    return any(p == r or p.startswith(r + '/') for r in roots)


def tier(path, size):
    """Most valuable tier wins. A small text file is tier 1 wherever it lives, so no single closure decides whether it survives."""
    if SKIP.search(path):
        return 'none'
    if within(path, WEIGHTS):
        return '1'
    if size <= 16 * 2 ** 20 and TEXT.search(path) and not path.startswith('runtime/physbench_envs/'):
        return '1'
    if within(path, TIER1_DIRS):
        return 'public' if path.endswith('.safetensors') else '1'
    for name, roots in (('2', TIER2), ('3', TIER3), ('4', TIER4), ('5', TIER5), ('public', PUBLIC)):
        if within(path, roots):
            return name
    return 'none'


rows = []
for line in gzip.open(IN / 'all_files.tsv.gz', 'rt', encoding='utf-8', errors='replace'):
    s, _, p = line.rstrip('\n').split('\t', 2)
    rows.append((int(s), p))
inv = {p: s for s, p in rows}
by = collections.defaultdict(lambda: [0, 0])
pkg = collections.defaultdict(lambda: collections.Counter())
ext = collections.defaultdict(collections.Counter)
for s, p in rows:
    t = tier(p, s)
    by[t][0] += s
    by[t][1] += 1
    ext[t][os.path.splitext(p)[1].lower()] += s
    q = p.split('/')
    pkg['/'.join(q[:3]) if q[:2] == ['runtime', 'publication'] else '/'.join(q[:2])][t] += s

unc = []


def check(source, path, size=None):
    t = tier(path, size if size is not None else inv.get(path, 0))
    if t == 'none':
        unc.append((source, path, inv.get(path, size if size is not None else -1)))


for r in csv.DictReader(open(CL / 'closure_files.tsv', encoding='utf-8'), delimiter='\t'):
    if not SKIP.search(r['path']):
        check('closure', r['path'], int(r['bytes'] or 0))
for r in csv.DictReader(open(CL / 'bulk_dirs.tsv', encoding='utf-8'), delimiter='\t'):
    if not within(r['path'], TIER1_DIRS + TIER2 + TIER3 + TIER4 + TIER5 + PUBLIC):
        unc.append(('bulk_dir', r['path'], int(r['bytes'])))
for r in csv.DictReader(open(CL / 'external_paths.tsv', encoding='utf-8'), delimiter='\t'):
    if r['class'] in ('external_dataset', 'external_weights', 'environment', 'wrong_scene_maps') and not within(r['path'], TIER1_DIRS + TIER2 + TIER3 + TIER4 + TIER5 + PUBLIC):
        unc.append(('external:' + r['class'], r['path'], -1))
trace = json.load(gzip.open(IN / 'trace_files.json.gz', 'rt'))['read']
for p, s in trace.items():
    if p.startswith(PROJ) and 'release_prep_20261105_r1' not in p:
        q = re.sub(r'/__pycache__/([^/]+?)\.cpython-\d+\.pyc$', r'/\1.py', p[len(PROJ):])
        if q.endswith('.pyc'):
            continue
        check('trace', q, inv.get(q, s))

summary = {k: dict(gib=round(v[0] / G, 2), files=v[1], top_ext=[(a, round(b / G, 2)) for a, b in ext[k].most_common(5)]) for k, v in sorted(by.items())}
summary['uncovered'] = dict(total=len(unc), by_source=collections.Counter(u[0] for u in unc))
json.dump(summary, open(OUT / 'save_list_summary.json', 'w'), indent=1)
with open(OUT / 'save_list_by_package.tsv', 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, delimiter='\t')
    w.writerow(['package', 'tier1', 'tier2', 'tier3', 'tier4', 'tier5', 'public', 'not_saved', 'GiB_total'])
    for k, c in sorted(pkg.items(), key=lambda kv: -sum(kv[1].values())):
        w.writerow([k] + [round(c[t] / G, 3) for t in ('1', '2', '3', '4', '5', 'public', 'none')] + [round(sum(c.values()) / G, 3)])
with open(OUT / 'uncovered_dependencies.tsv', 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, delimiter='\t')
    w.writerow(['source', 'path', 'bytes'])
    w.writerows(unc)
print(json.dumps(summary, indent=1)[:2600])
g = collections.Counter()
for u in unc:
    g[(u[0], '/'.join(u[1].split('/')[:3]))] += max(u[2], 0)
for k, v in g.most_common(30):
    print(f'{v / G:8.3f} GiB {k}')
