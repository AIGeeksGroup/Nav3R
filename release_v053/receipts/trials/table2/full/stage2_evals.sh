#!/bin/bash
# Stage 2: rebuild Binary weights, then run both models in parallel on one GPU (about 8 GB each).
set -u
. /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/full/full_env.sh
cd $T
if [ ! -f $BW ]; then
  ledger F4_rebuild_binary $PY $P/restore_adapter_weight.py \
    --initializer $P/hub_download_verification_r1/initializer/nav3r/model_mvsplat_prior.safetensors \
    --adapter $P/hf_release_payload/binary5_retrained_adapter.safetensors \
    --manifest $P/hf_release_payload/adapter_manifest.json --output $BW || { echo STOP_REBUILD; exit 2; }
fi
free=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)
echo "GPU $GPU free MiB $free"
[ "$free" -ge 34000 ] || { echo STOP_GPU_FREE; exit 3; }
bash $T/run_model.sh nav3r $T/inputs $T/primary/nav3r F5 &
a=$!
bash $T/run_model.sh binary $T/inputs $T/primary/binary F5 &
b=$!
wait $a; wait $b
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n 5,6p
ledger F6_compare $PY -I $T/full_compare.py
echo "== done"
