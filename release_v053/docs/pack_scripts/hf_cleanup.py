"""Remove the approved old items from main of the public model repo in one commit. History is untouched, so the pre-removal revision stays downloadable."""
import json, sys
from huggingface_hub import HfApi, CommitOperationDelete
out = sys.argv[1]
REPO = 'AIGeeksGroup/Nav3R'
PREFIX = ('experiments/objectnav_v182_v187_v189_v191/', 'experiments/objectnav_v179_global_semantic_b64_large66/',
          'experiments/offline_global_semantic_v2_b64_noappend_confirmatory4/', 'experiments/offline_global_semantic_v2_b64_noappend_confirmatory4_expanded16_20260823/')
EXACT = {'vggt/model.pt', 'nav3r/model_gt_prior.ckpt', 'nav3r/model_gt_prior.safetensors', 'nav3r/model_mvsplat_prior.ckpt',
         'nav3r_global_semantic_v2_b64_noappend_seed42.pt', 'nav3r_global_semantic_v2_b64_noappend_seed123.pt', 'nav3r_global_semantic_v2_b64_noappend_seed777.pt'}
KEEP_EXACT = {'nav3r/model_mvsplat_prior_zplusm.safetensors', 'nav3r/model_mvsplat_prior.safetensors', 'stream3r/model.safetensors', 'stream3r/config.json', '.gitattributes'}
KEEP_PREFIX = ('experiments/nav3r_binary5_retrained_baseline_20260912/', 'experiments/nav3r_v030_supplement_cpl_20260911/', 'experiments/nav3r_v030_repro_completion_20260912/', 'nav3r_v050/')
api = HfApi()
before = api.repo_info(REPO, repo_type='model', files_metadata=True)
files = {s.rfilename: s for s in before.siblings}
rm = [p for p in files if p in EXACT or p.startswith(PREFIX)]
keep = [p for p in files if p not in set(rm)]
assert not (set(rm) & KEEP_EXACT) and not any(p.startswith(KEEP_PREFIX) for p in rm)
assert KEEP_EXACT <= set(keep), KEEP_EXACT - set(keep)
assert EXACT <= set(rm), EXACT - set(rm)
unknown = [p for p in keep if p not in KEEP_EXACT and not p.startswith(KEEP_PREFIX)]
print('revision before', before.sha, 'files', len(files), 'remove', len(rm), 'keep', len(keep), 'unclassified kept', unknown[:10])
gb = sum(files[p].size or 0 for p in rm) / 1e9
print('remove GB', round(gb, 2))
manifest = dict(repo=REPO, restore_revision=before.sha, removed=[dict(path=p, size=files[p].size, lfs_sha256=(files[p].lfs.sha256 if files[p].lfs else None), blob=files[p].blob_id) for p in sorted(rm)])
json.dump(manifest, open(out + '/hf_public_removed_manifest.json', 'w'), indent=0)
c = api.create_commit(REPO, repo_type='model', operations=[CommitOperationDelete(path_in_repo=p) for p in rm],
    commit_message='Remove items not used by the current paper from main', commit_description=f'History is unchanged. Restore from revision {before.sha}.')
after = api.repo_info(REPO, repo_type='model', revision=c.oid, files_metadata=True)
now = {s.rfilename: s for s in after.siblings}
assert set(now) == set(keep), (len(now), len(keep))
for p in keep:
    a, b = files[p], now[p]
    assert a.size == b.size and (a.lfs.sha256 if a.lfs else a.blob_id) == (b.lfs.sha256 if b.lfs else b.blob_id), p
old = api.repo_info(REPO, repo_type='model', revision=before.sha)
print('commit', c.oid, 'files now', len(now), 'GB now', round(sum(s.size or 0 for s in now.values()) / 1e9, 2), 'old revision still lists', len(old.siblings))
print('kept files unchanged', len(keep))
