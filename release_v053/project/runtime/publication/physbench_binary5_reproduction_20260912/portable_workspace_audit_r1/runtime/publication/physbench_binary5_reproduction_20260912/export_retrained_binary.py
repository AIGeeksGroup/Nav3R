"""Export network-only fp32 state and a lossless, initializer-bound adapter patch."""
import argparse
import json
from pathlib import Path
import sys
import run_historical_binary as setup
import torch
from restore_adapter_weight import sha
from safetensors.torch import load_file,save_file
from nav3r.export_fp32_safetensors import _load_checkpoint_with_pytorch_compat,_find_state_dict,_to_fp32_cpu_state_dict,_verify_strict_load

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--training-output',default='formal_r1')
    a=ap.parse_args()
    assert Path(a.training_output).name==a.training_output
    out=setup.BASE/a.training_output
    audit=json.loads((out/'training_integrity_audit.json').read_text())
    assert audit['passed'] and audit['completed_steps']==100
    checkpoint=Path(audit['checkpoint_path'])
    obj=_load_checkpoint_with_pytorch_compat(checkpoint)
    state=_find_state_dict(obj)
    assert state is not None
    state=_to_fp32_cpu_state_dict({k:v for k,v in state.items() if k.startswith('net.')})
    assert len(state)==1408
    target=out/'model.safetensors'
    assert not target.exists()
    save_file(state,target)
    _verify_strict_load(target,5,local_hint_fusion=False,local_hint_hidden_dim=64)
    initializer=setup.BASE/'downloads/model/nav3r/model_mvsplat_prior.safetensors'
    initial=load_file(initializer)
    changed={k:v for k,v in state.items() if not torch.equal(v,initial[k])}
    allowed={'net.'+k for k in audit['trainable_names']}
    assert set(changed)<=allowed and changed
    patch=out/'binary5_retrained_adapter.safetensors'
    save_file(changed,patch)
    manifest={'training_output':a.training_output,'initializer_repo':'AIGeeksGroup/Nav3R','initializer_repo_type':'model',
              'initializer_revision':'ca730370406b5c94f009fc3a09c0c0a91453540a','initializer_filename':'nav3r/model_mvsplat_prior.safetensors',
              'initializer_sha256':sha(initializer),'initializer_prefix':'net.','output_prefix':'net.',
              'network_keys':sorted(k[4:] for k in state),'changed_keys':sorted(changed),
              'adapter_bytes':patch.stat().st_size,'adapter_sha256':sha(patch),'retrained_network_bytes':target.stat().st_size,
              'retrained_network_sha256':sha(target),'historical_missing_sha256':'a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed',
              'is_retrained_not_recovered_original':True,'network_strict_load':True,
              'frozen_network_exactly_equals_initializer':True,'checkpoint':str(checkpoint)}
    manifest_path=out/'adapter_manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    # Verify every reconstructed tensor; a separate restore call checks file SHA.
    rebuilt={k:initial[k] for k in state}
    rebuilt.update(load_file(patch))
    assert all(torch.equal(state[k],rebuilt[k]) for k in state)
    print(json.dumps({k:v for k,v in manifest.items() if k!='network_keys'},indent=2))

if __name__=='__main__':main()
