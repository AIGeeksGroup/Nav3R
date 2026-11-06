"""Read-only spot checks of the 2026-10-28 cleanup list (A1/A2/A4).  Never writes anything.  Usage: check_cleanup_20261028_v1.py"""
import glob, json, os, subprocess

PUB = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
C = PUB + '/bare_active_osg_conf360_20261012_r1'
X = PUB + '/bare_active_osg_ext360_20261011_r1'


def shards(pkg, arms):
    return sorted(d for a in arms for d in glob.glob('%s/%s/runs/*' % (pkg, a)) if os.path.isdir(d + '/understanding/observed_frames'))


for name, pkg, arms, scoredirs in (('A1 conf360', C, ('E1', 'e1p1'), ('ref_scores_r1',)),
                                   ('A2 ext360', X, ('E1', 'e1p1', 'smoke_E1', 'smoke_e1p1'), ('semantic_scores_r1', 'ref_scores_r1', 'object_choice_review_r2'))):
    sh = shards(pkg, arms)
    man_ok = sum(1 for d in sh if glob.glob(d + '/understanding/observed_frames_manifest/*.jsonl'))
    print(name, 'shards with frames', len(sh), '| with frame manifest', man_ok)
    for sd in scoredirs:
        p = pkg + '/' + sd
        if not os.path.isdir(p):
            print('   ', sd, 'absent'); continue
        n = len(glob.glob(p + '/**/state_scores*.jsonl', recursive=True))
        print('   ', sd, 'state_scores files', n)
    # do any non-frame files in the package mention observed_frames/*.npz paths (would break if frames vanish)?
    out = subprocess.run(['grep', '-rIl', '--exclude-dir=observed_frames', '--exclude-dir=observed_frames_manifest', '--include=*.json', '--include=*.jsonl', '--include=*.html', '--include=*.md', '-e', 'observed_frames/', pkg],
                         capture_output=True, text=True).stdout.split()
    print('   files outside frames mentioning observed_frames/:', len(out), out[:6])

# human review status of the EXT360 active object-choice review
for p in glob.glob(X + '/object_choice_review_r2/*'):
    if os.path.isfile(p) and os.path.getsize(p) < 2e6 and p.endswith(('.json', '.md', '.txt')):
        print('review file', os.path.basename(p), os.path.getsize(p))
# active redesign dev rescoring (ref metric on ext360 + orig routes) retained?
print('active_redesign rescore_dev score files', len(glob.glob(PUB + '/active_redesign_20261012/rescore_dev/**/state_scores_ref.jsonl', recursive=True)))
# A4 references outside its own package
out = subprocess.run(['grep', '-rIl', '--include=*.py', '--include=*.sh', '--include=*.json', '-e', 'prepared_train_pts2', PUB, '--exclude-dir=bare_pts2_continuation_20261009_r1', '--exclude-dir=observed_frames', '--exclude-dir=clouds'],
                     capture_output=True, text=True, timeout=900).stdout.split()
print('A4 referenced outside its package:', len(out), out[:8])
