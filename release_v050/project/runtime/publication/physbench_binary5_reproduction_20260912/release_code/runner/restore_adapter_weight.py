"""Rebuild a retrained full checkpoint from its verified initializer and tiny adapter.

Neither artifact is the missing historical a8150018 checkpoint. This utility is
only for lossless redistribution of this newly reproduced training run.
"""
import argparse
import hashlib
import json
from pathlib import Path
from safetensors.torch import load_file,save_file

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(16<<20),b''):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--initializer',required=True)
    ap.add_argument('--adapter',required=True)
    ap.add_argument('--manifest',required=True)
    ap.add_argument('--output',required=True)
    a=ap.parse_args()
    out=Path(a.output)
    assert not out.exists()
    m=json.loads(Path(a.manifest).read_text())
    assert sha(a.initializer)==m['initializer_sha256']
    assert sha(a.adapter)==m['adapter_sha256']
    initial=load_file(a.initializer)
    patch=load_file(a.adapter)
    state={m['output_prefix']+key[len(m['initializer_prefix']):]:value
           for key,value in initial.items() if key.startswith(m['initializer_prefix']) and key[len(m['initializer_prefix']):] in m['network_keys']}
    assert set(patch)==set(m['changed_keys'])
    assert set(state)=={m['output_prefix']+k for k in m['network_keys']}
    for key,value in patch.items():
        assert key in state and value.shape==state[key].shape
        state[key]=value
    save_file(state,out)
    actual=sha(out)
    assert actual==m['retrained_network_sha256'],(actual,m['retrained_network_sha256'])
    print(json.dumps({'verified':True,'sha256':actual,'file':str(out)},indent=2))

if __name__=='__main__':main()
