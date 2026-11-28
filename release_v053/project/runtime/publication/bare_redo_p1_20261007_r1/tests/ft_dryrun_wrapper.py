"""build-p1 TEST: run the UNCHANGED s1_finetune_pointsem_v1.py (byte-identical copy, sha-checked) for a few iterations under a
GPU memory cap (default 19 GiB on an 80 GiB card) and report the peak allocation.  Args after '--' go to the script."""
import atexit, hashlib, json, runpy, sys
from pathlib import Path
import torch

PKG = Path(__file__).resolve().parents[1]
ORIG = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_s1_pointsem_finetune_20260921_r1/s1_finetune_pointsem_v1.py')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(PKG / 's1_finetune_pointsem_v1.py') == sha(ORIG), 'copy differs from the original'
cap_gib = float(sys.argv[1]); args = sys.argv[sys.argv.index('--') + 1:]
total = torch.cuda.get_device_properties(0).total_memory; torch.cuda.set_per_process_memory_fraction(cap_gib * 2 ** 30 / total, 0)
atexit.register(lambda: print(json.dumps(dict(peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), cap_gib=cap_gib)), flush=True))
sys.argv = [str(PKG / 's1_finetune_pointsem_v1.py')] + args
runpy.run_path(str(PKG / 's1_finetune_pointsem_v1.py'), run_name='__main__')
