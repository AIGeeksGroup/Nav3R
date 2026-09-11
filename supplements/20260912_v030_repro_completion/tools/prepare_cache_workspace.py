"""Copy frozen published code to a new runtime and relocate launcher paths only.

No download, collection, training, model changes or symlinks to private assets.
Install/link publicly acquired dependencies as described in CACHE_REGENERATION_ZH.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ORIGINAL = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repository', type=Path, required=True)
    p.add_argument('--workspace', type=Path, required=True)
    a = p.parse_args()
    repo = a.repository.resolve()
    root = a.workspace.resolve()
    if root.exists(): raise FileExistsError('Use a NEW workspace, not an old experiment')
    src = repo / 'supplements/20260911_v030_cpl/components/cpl_remote/code'
    assert (src / 'scripts/mtu3d_objectnav_worker.py').is_file()
    shutil.copytree(src, root / 'code')
    changes = []
    for path in sorted((root / 'code').rglob('*.sh')):
        before = path.read_bytes()
        after = before.replace(ORIGINAL.encode(), root.as_posix().encode())
        if before != after:
            path.write_bytes(after)
            changes.append({'file': path.relative_to(root).as_posix(), 'before_sha256': hashlib.sha256(before).hexdigest(),
                            'after_sha256': hashlib.sha256(after).hexdigest(), 'change': 'literal runtime root only'})
    stage = root / 'runtime/staging/v170_early_ptv3_token_srt_20260821'
    stage.parent.mkdir(parents=True)
    stage.symlink_to(root / 'code', target_is_directory=True)
    (root / 'workspace_preparation.json').write_text(json.dumps({
        'status': 'prepared_dependencies_not_installed', 'source': str(src), 'root': str(root),
        'source_kind': 'published recovered v187/cpl snapshot; NOT certified byte-identical v49 collector',
        'changes': changes, 'experiments_started': False}, indent=2)+'\n')
    print(root)


if __name__ == '__main__': main()
