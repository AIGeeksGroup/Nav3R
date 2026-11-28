"""Link the files that the archive deliberately leaves out (public models, HM3D) into the restored tree, pointing at /orig inside the sandbox."""
import gzip, os, sys
rest, tsv = sys.argv[1:3]
made = skip = 0
for l in gzip.open(tsv, 'rt', encoding='utf-8'):
    h, s, t, p = l.rstrip('\n').split('\t', 3)
    if p.startswith('runtime/physbench_envs/hf_home/'):
        continue
    d = os.path.join(rest, p)
    if os.path.lexists(d):
        skip += 1; continue
    os.makedirs(os.path.dirname(d), exist_ok=True)
    os.symlink('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/_orig/' + p, d); made += 1
hf = os.path.join(rest, 'runtime/physbench_envs/hf_home')
if not os.path.lexists(hf):
    os.symlink('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/_orig/runtime/physbench_envs/hf_home', hf)
print('external links', made, 'already present', skip)
