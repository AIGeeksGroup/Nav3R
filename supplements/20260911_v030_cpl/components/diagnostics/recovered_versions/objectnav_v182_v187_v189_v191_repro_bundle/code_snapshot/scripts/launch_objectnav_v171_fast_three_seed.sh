#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
STAGING="$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
CONTROLLER="$ROOT/runtime/ptv3/objectnav_v171_early_token_ground_fast_three_seed_controller_20260821"
TASK_DIR="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
LABEL="$ROOT/runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"

test -s "$CONTROLLER/preregistration.json"
mkdir -p "$CONTROLLER"

launch_one() {
    local seed="$1"
    local gpu="$2"
    local out="$ROOT/runtime/ptv3/objectnav_v171_early_token_ground_fast_seed${seed}_20260821"
    if [[ -e "$out" ]]; then
        echo "refusing to overwrite $out" >&2
        return 2
    fi
    mkdir -p "$out"
    (
        cd "$STAGING"
        exec env \
            CUDA_VISIBLE_DEVICES="$gpu" \
            CUBLAS_WORKSPACE_CONFIG=:4096:8 \
            OMP_NUM_THREADS=8 \
            PYTHONPATH="$STAGING/third_party/MTU3D:$STAGING" \
            MTU3D_QUERY_ONLY=1 \
            MTU3D_OFFLINE_CHECKPOINT_INIT=1 \
            HF_HUB_OFFLINE=1 \
            TRANSFORMERS_OFFLINE=1 \
            TOKENIZERS_PARALLELISM=false \
            "$PYTHON" scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py \
                --project-root "$STAGING" \
                --mtu3d-root "$STAGING/third_party/MTU3D" \
                --stage2-checkpoint "$ROOT/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
                --stage2-checkpoint-profile ovon \
                --sonata-checkpoint "$ROOT/runtime/ptv3/checkpoints/sonata.pth" \
                --fusion-mode objectnav_v171 \
                --shared-task-adapter "$TASK_DIR/best_objectnav_task_adapter.pt" \
                --shared-task-report "$TASK_DIR/training_report.json" \
                --allow-user-approved-shared-task-ground-shortfall \
                --label "$LABEL" \
                --output-dir "$out" \
                --seed "$seed" \
                --steps 1500 \
                --selection-interval 250 \
                --selection-scene-count 29 \
                --fold-count 1 \
                --fold-index 0 \
                --maximum-decisions-per-scene 96 \
                --bridge-learning-rate 0.0002 \
                --gate-learning-rate 0.001 \
                --ranking-weight 0.5 \
                --ranking-margin 0.20 \
                --point-aux-weight 0 \
                --semantic-aux-weight 0 \
                --ground-loss-weight 1 \
                --decision-loss-weight 0 \
                --harmful-override-weight 2.0 \
                --checkpoint-selection ground_preservation \
                --multi-positive-ground-loss listwise \
                --raw-gate-warmup-steps 25 \
                --v171-fast-baseline-correct-zero-only \
                --device cuda:0
    ) >"$out/launcher.log" 2>&1 &
    local pid="$!"
    printf '%s\n' "$pid" >"$out/pid"
    printf '%s\t%s\t%s\t%s\n' "$seed" "$gpu" "$pid" "$out" \
        >>"$CONTROLLER/launched.tsv"
}

# GPU4/7 are already compute-saturated by independent resident workloads.
# V171 is small and was measured at about 3 GiB, so two independent seeds on
# GPU5 improve aggregate throughput without changing any training parameter;
# GPU6 has enough free memory for the third seed.
launch_one 42 5
launch_one 123 5
launch_one 777 6

echo "v171 seed42/123/777 launched"
