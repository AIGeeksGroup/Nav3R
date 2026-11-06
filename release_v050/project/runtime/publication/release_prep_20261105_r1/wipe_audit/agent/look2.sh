#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication
cd $P/bare_redo_closedloop_e1p1_20261008_r1
grep -nE 'environ|env\[|"PYTHON|HF_|TRANSFORMERS|TORCH_HOME|/dev/shm|SHM|python|physbench_envs|miniconda|checkpoint|--[a-z-]+"|cfg_|config|scenes|data_path|navmesh' run_redo_closedloop_e1p1_v1.py | head -120
echo ===== bare base runner in /closedloop
cd $P/bare_redo_closedloop_20261007_r1
ls | head -60
grep -nE 'environ|env\[|HF_|TRANSFORMERS|TORCH_HOME|/dev/shm|physbench_envs|miniconda|\.ckpt|\.bin|\.safetensors|\.pth|scene_dataset|data_path|navmesh|hm3d' redo_runner_entry_v1.py | head -80
echo ===== mtu3d worker
cd $R/staging/memory_fix_20260921/code
ls; ls third_party third_party/MTU3D | head -60
grep -nE 'environ|HF_|TRANSFORMERS|TORCH_HOME|from_pretrained|torch\.hub|load_state_dict|\.ckpt|\.bin|\.safetensors|\.pth|\.pt\b|clip\.|sentence|AutoTokenizer|FastSAM|nltk' scripts/mtu3d_objectnav_worker.py | head -80
