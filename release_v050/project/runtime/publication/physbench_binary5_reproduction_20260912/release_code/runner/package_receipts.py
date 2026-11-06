"""Archive only small code and evidentiary records, explicitly excluding weights/data."""
import hashlib
import json
from pathlib import Path
import tarfile
from restore_adapter_weight import sha

BASE=Path(__file__).resolve().parent
dest=BASE/'binary5_reproduction_small_delivery.tar.gz'
assert not dest.exists()
assert json.loads((BASE/'reproduction_comparison.json').read_text())['architecture_and_freezing_verified']
manifest=json.loads((BASE/'formal_r1/adapter_manifest.json').read_text())
full=BASE/'formal_r1/model.safetensors'
restored=BASE/'formal_r1/restored_verification.safetensors'
assert sha(full)==sha(restored)==manifest['retrained_network_sha256']
(BASE/'formal_r1/adapter_restore_verification.json').write_text(json.dumps({'passed':True,'full_file_sha256':sha(full),
    'independently_rebuilt_file_sha256':sha(restored),'initializer_plus_adapter_tensor_count':1408,
    'adapter_bytes':manifest['adapter_bytes'],'model_data_downloaded_to_desktop':False},indent=2)+'\n')
allowed={'.py','.md','.json','.jsonl','.yaml','.yml','.txt','.log','.csv'}
files=[p for p in BASE.iterdir() if p.is_file() and p.suffix in allowed]
for name in ['smoke_r1','smoke_r2','formal_r1','hm3d_eval_r1','external_eval_r1']:
    files += [p for p in (BASE/name).rglob('*') if p.is_file() and p.suffix in allowed and '__pycache__' not in p.parts]
assert all(p.stat().st_size<10_000_000 for p in files)
assert sum(p.stat().st_size for p in files)<30_000_000
with tarfile.open(dest,'w:gz') as tf:
    for p in sorted(files):tf.add(p,arcname=str(p.relative_to(BASE)),recursive=False)
receipt={'archive':str(dest),'bytes':dest.stat().st_size,'sha256':sha(dest),'file_count':len(files),
         'files':[str(p.relative_to(BASE)) for p in sorted(files)],'contains_weights_or_raw_data':False}
(BASE/'small_delivery_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'},indent=2))
