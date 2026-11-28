"""List exactly which data.tar.gz members the 33 Table II sequences need. Reads records only; writes lists in the full trial folder.

selected.txt      files the evaluators open
listing_only.txt  external frames the evaluators only count through a directory listing
need_real.txt     union, extracted for the primary run
"""
import collections
import json
import re
import sys

H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
W = H + '/workspace/physbench_nav3r_objectnav_20260814'
T = H + '/trial/table2/full'
TF = H + '/_orig/runtime/publication/release_prep_20261105_r1/table2_full'
P = W + '/runtime/publication/physbench_binary5_reproduction_20260912'
S = W + '/runtime/publication/nav3r_v030_supplement_20260911'

members = {}
for line in open(TF + '/data.members.txt', encoding='utf-8'):
    perm, _, size, _, _, name = line.rstrip('\n').split(None, 5)
    if perm.startswith('-'):
        members[name] = int(size)
print('regular members in tar', len(members))

pre = json.load(open(P + '/evaluator_data_preflight.json'))
con = json.load(open(S + '/completion_r2_20260912/external_selected_input_contract.json'))
man = json.load(open(P + '/nav3r_external_blind_v1.json'))
assert con['selection_manifest'] == man, 'contract manifest differs from frozen manifest'

selected, listing, missing = [], [], []
report = {'hm3d': {}, '7scenes': {}, 'NRGBD': {}}
for r in pre['rows']:
    if r['dataset'] != 'HM3D':
        continue
    base = f"data/processed_hm3d/scans_test/{r['scene']}"
    fs = [base + '/new_scene_metadata.npz']
    for lab in r['labels']:
        b = lab.split('/')[1]
        fs += [f'{base}/color/{b}.jpg', f'{base}/depth/{b}.png', f'{base}/cam/{b}.npz']
    selected += fs
    miss = [f for f in fs if f not in members]
    missing += miss
    report['hm3d'][r['scene']] = f'{len(fs) - len(miss)}/{len(fs)}'

ext_sel = ['data/' + f['path'] for f in con['files']]
selected += ext_sel
missing += [f for f in ext_sel if f not in members]
sel_set = set(selected)
for seq, rec in man['datasets']['7scenes']['sequences'].items():
    pat = re.compile(re.escape(f'data/7scenes/{seq}/frame-') + r'\d+\.color\.png$')
    frames = [m for m in members if pat.match(m)]
    listing += [f for f in frames if f not in sel_set]
    need = [f for f in ext_sel if f.startswith(f'data/7scenes/{seq}/')]
    report['7scenes'][seq] = {'color_frames_in_tar': len(frames), 'manifest_frame_count': rec['frame_count'], 'selected_files': len(need),
                              'selected_present': sum(f in members for f in need), 'ok': len(frames) == rec['frame_count'] and all(f in members for f in need)}
for seq, rec in man['datasets']['NRGBD']['sequences'].items():
    pre_ = f'data/neural_rgbd/{seq}/images/'
    frames = [m for m in members if m.startswith(pre_)]
    listing += [f for f in frames if f not in sel_set]
    need = [f for f in ext_sel if f.startswith(f'data/neural_rgbd/{seq}/')]
    report['NRGBD'][seq] = {'image_files_in_tar': len(frames), 'manifest_frame_count': rec['frame_count'], 'selected_files': len(need),
                            'selected_present': sum(f in members for f in need), 'ok': len(frames) == rec['frame_count'] and all(f in members for f in need)}

need_real = sorted(set(selected) | set(listing))
for name, rows in (('selected.txt', sorted(sel_set)), ('listing_only.txt', sorted(set(listing))), ('need_real.txt', need_real)):
    open(f'{T}/{name}', 'w').write('\n'.join(rows) + '\n')
size = lambda rows: sum(members.get(f, 0) for f in rows)
report['counts'] = {'selected_files': len(sel_set), 'selected_bytes': size(sel_set), 'listing_only_files': len(set(listing)), 'listing_only_bytes': size(set(listing)),
                    'need_real_files': len(need_real), 'need_real_bytes': size(need_real), 'missing_in_tar': missing}
json.dump(report, open(T + '/need_report.json', 'w'), indent=1)
print(json.dumps(report['counts'], indent=1))
print('HM3D', report['hm3d'])
for g in ('7scenes', 'NRGBD'):
    bad = [k for k, v in report[g].items() if not v['ok']]
    print(g, 'sequences', len(report[g]), 'ok', len(report[g]) - len(bad), 'bad', bad)
print('kinds', collections.Counter(re.sub(r'\d+', 'N', f.split('/')[-1]) for f in sel_set).most_common(12))
sys.exit(1 if missing or any(not v['ok'] for g in ('7scenes', 'NRGBD') for v in report[g].values()) else 0)
