"""Full read-only inventory of the Nav3R project tree: one row per file (size, mtime, path) plus totals by extension class."""
import collections, gzip, json, os, sys
H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
ROOT = H + '/workspace/physbench_nav3r_objectnav_20260814'
OUT = sys.argv[1]
TEXT = {'.py', '.sh', '.json', '.jsonl', '.yaml', '.yml', '.md', '.txt', '.log', '.csv', '.tsv', '.toml', '.cfg', '.ini', '.patch', '.diff', '.tex', '.bib', '.cpp', '.cu', '.h', '.hpp', '.c', '.cc', '.cuh', '.pyx', '.ipynb', '.sha256', '.html', '.rst'}
ARR = {'.npz', '.npy', '.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.h5', '.pkl', '.ply', '.pcd', '.glb', '.basis', '.navmesh', '.ply', '.obj', '.mp4', '.png', '.jpg', '.jpeg', '.tar', '.gz', '.zip', '.zst', '.so', '.a', '.o', '.pyc'}
ext = collections.Counter(); extn = collections.Counter()
top = collections.defaultdict(collections.Counter); topn = collections.defaultdict(collections.Counter)
links = []
with gzip.open(OUT + '/all_files.tsv.gz', 'wt', encoding='utf-8', errors='surrogateescape') as f:
    for d, ds, fs in os.walk(ROOT):
        for n in ds:
            p = os.path.join(d, n)
            if os.path.islink(p):
                links.append((p, os.readlink(p)))
        rel = d[len(ROOT) + 1:]
        parts = rel.split('/')
        if parts[0] == 'runtime' and len(parts) > 2 and parts[1] in ('publication', 'staging', 'ptv3', 'objectnav_hm3d_v2'):
            key = '/'.join(parts[1:3])
        elif parts[0] == 'runtime' and len(parts) > 1:
            key = parts[1]
        else:
            key = parts[0] or '.'
        for n in fs:
            p = os.path.join(d, n)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if os.path.islink(p):
                links.append((p, os.readlink(p)))
                continue
            e = os.path.splitext(n)[1].lower()
            f.write(f'{st.st_size}\t{int(st.st_mtime)}\t{p[len(ROOT) + 1:]}\n')
            ext[e] += st.st_size; extn[e] += 1
            c = 'text' if e in TEXT else ('array' if e in ARR else 'other')
            top[key][c] += st.st_size; topn[key][c] += 1
json.dump(dict(ext=ext.most_common(), extn=extn, top={k: dict(v) for k, v in top.items()}, topn={k: dict(v) for k, v in topn.items()}, links=links[:3000], nlinks=len(links)), open(OUT + '/all_files_summary.json', 'w'))
print('done', sum(ext.values()) / 2**30, sum(extn.values()), len(links))
