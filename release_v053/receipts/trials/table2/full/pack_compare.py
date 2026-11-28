"""Compare the pack-only runs with the primary runs on every numeric field of every sequence."""
import json
import sys

T = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/full'
L = lambda p: json.load(open(p))


def load(base):
    rows = {}
    for r in L(base + '/hm3d/HM3D/metrics.json')['scenes']:
        rows[('HM3D', r['scene_id'])] = r
    for g in ('7scenes', 'NRGBD'):
        for r in L(f'{base}/external/{g}/metrics.json')['per_scene']:
            rows[(g, r['scene_id'])] = r
    return rows


def timing(k):
    return any(x in k for x in ('runtime', 'seconds', 'peak_gpu', 'per_second', 'wall_clock'))


out, ok = {}, True
for m in ('nav3r', 'binary'):
    a, b = load(f'{T}/primary/{m}'), load(f'{T}/pack_run/{m}')
    assert a.keys() == b.keys()
    same = fields = 0
    bad = []
    for k, r in a.items():
        nums = [x for x in r if isinstance(r[x], (int, float)) and not isinstance(r[x], bool) and not timing(x)]
        d = [x for x in nums if r[x] != b[k].get(x)]
        fields += len(nums)
        same += len(nums) - len(d)
        if d:
            bad.append('/'.join(k))
    out[m] = {'sequences': len(a), 'identical_sequences': len(a) - len(bad), 'numeric_fields': fields, 'fields_identical': same, 'not_identical': bad}
    ok &= not bad
    print(m, out[m])
json.dump(out, open(T + '/compare_pack.json', 'w'), indent=1)
sys.exit(0 if ok else 1)
