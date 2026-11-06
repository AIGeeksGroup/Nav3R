#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime
A=$R/publication/release_prep_20261105_r1/wipe_audit/agent
exec > $A/inv3.out 2>&1
echo "== rc files (non-secret)"; cat $H/.zshenv; echo ---; cat $H/.zshrc; echo ---; grep -nE 'export |PATH|conda|CUDA|LD_|HF_|TORCH' $H/.bashrc | sed -E 's/(TOKEN|KEY|SECRET)=.*/\1=<redacted>/I' ; echo ---; cat $H/.condarc; echo ---; cat $H/.gitconfig | sed -E 's/token.*/<redacted>/I'
echo "== ~/bin"; ls -la $H/bin
echo "== ~/data_root"; ls -la $H/data_root; find $H/data_root -maxdepth 3 | head -50; du -sh --apparent-size $H/data_root
echo "== ~/cuda-12.4-toolkit"; ls -la $H/cuda-12.4-toolkit; du -sh --apparent-size $H/cuda-12.4-toolkit; cat $H/cuda-12.4-toolkit/version.json 2>/dev/null | head -20; 
echo "== ~/runtime top"; ls -la $H/runtime | head -100; 
echo "== ~/nltk_data"; find $H/nltk_data -maxdepth 3 | head -30; du -sh $H/nltk_data
echo "== ~/.cache top (names only)"; ls -la $H/.cache | grep -v -E ' token$'
for d in torch huggingface clip pip uv matplotlib triton torch_extensions habitat_sim fontconfig; do [ -d $H/.cache/$d ] && du -sh --apparent-size $H/.cache/$d; done
echo "== .cache/torch"; find $H/.cache/torch -maxdepth 4 2>/dev/null | head -60
echo "== .cache/huggingface/hub"; ls -la $H/.cache/huggingface/hub 2>/dev/null | head -80
echo "== .cache/clip"; ls -la $H/.cache/clip 2>/dev/null
echo "== .triton"; du -sh --apparent-size $H/.triton; find $H/.triton -maxdepth 2 | head; 
echo "== .flex_gemm"; ls -la $H/.flex_gemm | head; du -sh $H/.flex_gemm
echo "== .local"; find $H/.local -maxdepth 4 | head -40; du -sh --apparent-size $H/.local
echo "== .conda"; find $H/.conda -maxdepth 3 | head; cat $H/.conda/environments.txt 2>/dev/null
echo "== .modelscope, .keras, .drjit";  du -sh --apparent-size $H/.modelscope $H/.keras $H/.drjit 2>/dev/null
echo "== miniconda envs"; ls -la $H/miniconda3/envs 2>/dev/null; du -sh --apparent-size $H/miniconda3
echo "== physbench_envs"; ls -la $R/physbench_envs; ls -la $R/physbench_envs/envs 2>/dev/null; for d in $R/physbench_envs/*; do du -sh --apparent-size "$d"; done;  for d in $R/physbench_envs/envs/*; do du -sh --apparent-size "$d"; done
echo "== /tmp and /dev/shm items owned by us (names)"; find /tmp /dev/shm -maxdepth 2 -user gaomingju 2>/dev/null | head -60
echo "== env vars of interest"; env | grep -E -i 'torch_home|hf_home|transformers_cache|hugging|xdg_cache|cuda_home|ld_library|nltk|triton|conda_prefix|^path=' | sed -E 's/(TOKEN|KEY|SECRET)=.*/\1=<redacted>/I'
echo "== nvidia"; nvidia-smi --query-gpu=name,driver_version --format=csv | head -3; nvcc --version 2>/dev/null | tail -2; cat /etc/os-release | head -3; uname -r; ldconfig -p | grep -E 'libEGL|libOpenGL|libGLX|libcudart' | head
echo DONE
