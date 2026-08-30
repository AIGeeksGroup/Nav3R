#!/usr/bin/env bash
set -euo pipefail

# V182's supported claim is the official-HM3D-train offline layer3->layer4
# fusion result. Its pre-v187 historical online pilot predates the v183
# active-class and v186 reconstruction-state fixes and is not the V182 target.
root="${NAV3R_OBJECTNAV_ROOT:-/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814}"
runtime="${NAV3R_OBJECTNAV_RUNTIME:-$root/runtime}"
recovery="${NAV3R_OBJECTNAV_RECOVERY:-$runtime/publication/recovery_v182_v191_20260831}"
code="$runtime/staging/v170_early_ptv3_token_srt_20260821"
launcher="$code/scripts/launch_objectnav_v182_layer34_gate_smoke_h100.sh"
source="$runtime/ptv3/objectnav_v182_layer34_source_formal_r2_seed777_20260823"
selected_model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
selected_adapter="$selected_model/best_adapter_v182.pt"
selected_report="$selected_model/training_report.json"
out="${OBJECTNAV_RECOVERY_V182_ROOT:-$recovery/smoke_reproduction/v182_offline_gate_smoke_r1_20260831}"

test ! -e "$out"
for file in "$launcher" "$source/best_source_v182.pt" "$source/training_report.json" \
  "$selected_adapter" "$selected_report"; do test -s "$file"; done
test "$(sha256sum "$launcher" | awk '{print $1}')" = 4d9bde3cc649129695735831c3b1273d27d0cd83aaab8c9f7c5f13a1e6b2366b
selected_sha="$(sha256sum "$selected_adapter" | awk '{print $1}')"
test "$selected_sha" = 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
test "$selected_sha" = "$(jq -er '.adapter_checkpoint_sha256' "$selected_report")"
if [[ "${OBJECTNAV_RECOVERY_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  printf 'V182 offline gate smoke preflight: PASS\n'
  exit 0
fi

OBJECTNAV_V182_SOURCE="$source" \
OBJECTNAV_V182_OUTPUT="$out" \
OBJECTNAV_V182_GPU="${OBJECTNAV_RECOVERY_V182_GPU:-7}" \
  bash "$launcher"

jq -e '
  .schema == "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182" and
  .optimizer_steps == 2 and
  .formal_hm3d_validation_touched == false and
  .v182_onpolicy_label_acceptance.passed == true and
  .v182_frozen_source_load.complete == true and
  .v182_dynamic_layer34_source_audit.passed == true and
  .v182_dynamic_layer34_source_audit.single_insertion_after_layer3_before_layer4 == true and
  .v182_dynamic_layer34_source_audit.frozen_source_raw_query_delta_nonzero == true and
  .v182_dynamic_layer34_source_audit.trained_public_gate_nonzero == true and
  .v182_dynamic_layer34_source_audit.ptv3_zero_public_ground_exact_cached_baseline == true and
  .v182_dynamic_layer34_source_audit.ptv3_zero_public_decision_exact_cached_baseline == true and
  .frozen_integrity.mtu3d_state_unchanged == true and
  .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true and
  .frozen_integrity.v182_phase_a_source_frozen_unchanged_or_absent == true and
  .frozen_integrity.trainable_bridge_state_changed == true and
  .nonzero_bridge_gradient_steps > 0
' "$out/training_report.json" >/dev/null

jq -n \
  --arg selected_adapter_sha256 "$selected_sha" \
  --arg smoke_adapter_sha256 "$(sha256sum "$out/best_adapter_v182.pt" | awk '{print $1}')" \
  --arg source_adapter_sha256 "$(sha256sum "$source/best_source_v182.pt" | awk '{print $1}')" \
  --arg training_report_sha256 "$(sha256sum "$out/training_report.json" | awk '{print $1}')" \
  '{
    schema:"nav3r-v182-small-real-offline-reproduction-summary/v1",
    version:"v182",
    purpose:"actual_official_hm3d_train_two_optimizer_step_architecture_data_and_freeze_smoke_not_efficacy_evidence",
    selected_online_adapter_sha256:$selected_adapter_sha256,
    reproduced_smoke_adapter_sha256:$smoke_adapter_sha256,
    source_adapter_sha256:$source_adapter_sha256,
    training_report_sha256:$training_report_sha256,
    optimizer_steps:2,
    formal_hm3d_validation_touched:false,
    required_audits:{
      onpolicy_label_acceptance:true,
      dynamic_layer3_to_layer4_insertion:true,
      ptv3_zero_exact_cached_baseline:true,
      frozen_integrity:true,
      nonzero_trainable_gradient:true
    },
    passed:true
  }' >"$out/smoke_result.json"
printf 'V182 small real offline reproduction: PASS\n'
