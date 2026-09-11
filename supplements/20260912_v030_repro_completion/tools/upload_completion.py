"""Explicitly upload a verified, additive server-side package, never old assets.

Requires configured HF authorization and hf CLI on PATH. Does not copy any data
to the user's PC. Stops if destination prefix already has files or quota fails.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from huggingface_hub import HfApi, hf_hub_download

REPO = 'AIGeeksGroup/Nav3R'
PREFIX = 'experiments/nav3r_v030_repro_completion_20260912'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if a.receipt.exists(): raise FileExistsError(a.receipt)
    m = json.loads((a.package/'asset_manifest.json').read_text())
    assert m['schema'] == 'nav3r-v030-additive-completion-assets/v1'
    assert m['videos_included'] is False and m['large_feature_caches_included'] is False
    expected = {x['path']:x for x in m['archives']}
    for name, x in expected.items():
        f = a.package/name
        assert f.is_file() and f.stat().st_size == x['bytes'] and sha(f) == x['sha256']
    api = HfApi()
    before = api.model_info(REPO)
    if any(x.startswith(PREFIX+'/') for x in api.list_repo_files(REPO,revision=before.sha)):
        raise FileExistsError('Additive prefix is not empty; inspect first, do not overwrite')
    cmd = ['hf','upload',REPO,str(a.package),PREFIX,'--repo-type','model',
           '--include','*.tar.gz','--include','*.json','--include','*.md',
           '--commit-message','Add v030 reproduction inputs, static arrays and cache regeneration provenance (no videos)']
    print(json.dumps({'command':cmd,'compressed_bytes':sum(x['bytes'] for x in expected.values()),'execute':a.execute}),flush=True)
    if not a.execute: return
    subprocess.run(cmd,check=True)
    after = api.model_info(REPO,files_metadata=True)
    siblings = {x.rfilename:x for x in after.siblings}
    for name, x in expected.items():
        item = siblings[PREFIX+'/'+name]
        assert item.size == x['bytes']
        assert item.lfs is not None and item.lfs.sha256 == x['sha256']
    downloaded = Path(hf_hub_download(REPO,PREFIX+'/asset_manifest.json',revision=after.sha))
    assert sha(downloaded) == sha(a.package/'asset_manifest.json')
    result = {'status':'passed','previous_revision':before.sha,'uploaded_revision':after.sha,'prefix':PREFIX,
              'archives':list(expected.values()),'manifest_sha256':sha(downloaded),
              'verified_files_via_manifest':len(m['files']), 'old_paths_modified':False,
              'scope':'Hub archive size/hash and manifest integrity; independent archive restore is a separate receipt'}
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    a.receipt.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
