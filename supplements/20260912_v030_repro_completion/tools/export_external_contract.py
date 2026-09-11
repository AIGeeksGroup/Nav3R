"""Write exact selected public-file hashes; don't redistribute public datasets."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20), b''): h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    m = json.loads(a.manifest.read_text())
    files = set()
    for ds, group in m['datasets'].items():
        for seq, spec in group['sequences'].items():
            if ds == '7scenes':
                files.add(Path('7scenes')/seq.split('/')[0]/'TestSplit.txt')
                for i in spec['selected_indices']:
                    for ext in ('.color.png', '.depth.proj.png', '.pose.txt'):
                        files.add(Path('7scenes')/seq/(f'frame-{i:06d}'+ext))
            elif ds == 'NRGBD':
                files.add(Path('neural_rgbd')/seq/'poses.txt')
                for i in spec['selected_indices']:
                    files.add(Path('neural_rgbd')/seq/'images'/f'img{i}.png')
                    files.add(Path('neural_rgbd')/seq/'depth'/f'depth{i}.png')
            else: raise ValueError(ds)
    result = {'schema': 'nav3r-external-selected-inputs/v1', 'selection_manifest_sha256': sha(a.manifest),
              'selection_manifest': m, 'files': [{'path':r.as_posix(), 'bytes':(a.data/r).stat().st_size, 'sha256':sha(a.data/r)} for r in sorted(files)]}
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'files':len(files), 'manifest_sha256':sha(a.manifest)}))


if __name__ == '__main__': main()
