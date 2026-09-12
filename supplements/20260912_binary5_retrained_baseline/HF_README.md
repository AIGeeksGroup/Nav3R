# Binary-hint 5-channel baseline — historical-recipe retraining supplement

This is a **new 2026-09-12 retraining**, NOT recovery of the missing historical
`a8150018...` checkpoint. No original experiment or paper value is overwritten.
This is the reconstruction-table baseline, not MTU3D/ObjectNav.

## Contents

- `binary5_retrained_adapter.safetensors`: 1,618,412-byte lossless replacement of
  exactly five trained tensors. No duplicate 4.76 GB backbone is uploaded.
- `adapter_manifest.json`: pinned initializer, full tensor keys, checksums and
  expected reconstructed network SHA256.
- `binary5_reproduction_small_delivery.tar.gz`: 92 small files including actual
  100-step training audit/trace/logs, preserved smoke failure, frozen-source and
  environment provenance, full 6 HM3D + 27 external sequence metrics/configs.
- `small_delivery_receipt.json`: archive checksum and member list.
- `reproduction_comparison.json`: all 33 paired sequences, all metrics and
  equal-sequence aggregates. External aggregation is 18 SevenScenes + 9 NRGBD,
  not a 50/50 average of the two datasets.
- `release_manifest.json`: SHA256/size for the above release files.

## Code, report and instructions

[GitHub supplement](https://github.com/AIGeeksGroup/Nav3R/tree/agent/publish-binary5-retrain-20260912/supplements/20260912_binary5_retrained_baseline)
contains the Chinese report, frozen configuration, workspace preparation,
download/checksum validation, weight-restoration and training/evaluation commands.
The pull request targets main; the branch link also works before merge.

## Existing required assets (do not download duplicates)

Initializer: model repo `AIGeeksGroup/Nav3R`, revision
`ca730370406b5c94f009fc3a09c0c0a91453540a`,
`nav3r/model_mvsplat_prior.safetensors`, SHA256
`112dd82a913d97201c130151513cf2a50bf82f43cde218b3a748c395aeaa471c`.

Original processed data: **dataset-type** repo `AIGeeksGroup/Nav3R`, revision
`8e07bbe128e4be22c613f76c039c582bd6391890`, `data.tar.gz`, SHA256
`defd8a3b1f28c0eaee0d37412629a320d49be98cb61d64065e6252fb154874b6`.
This corrects the earlier claim that the original data was unavailable: it was
already present in the dataset repository, not the same-name model repository.
Access and underlying dataset licenses remain required; no visibility change
is made by this supplement.

MVSplat re10k is an upstream dependency; obtain it via the pinned GitHub
supplement's weight-source instructions and verify SHA256
`83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a`.

Restored new network SHA256:
`307619dd7b0f47d8426ddff01c9854f0da22e76e1845ca6ee83eb73c4738adf1`.
Restoration is lossless for this new model. Fresh retraining need not be bitwise
identical across hardware/software environments.

## Result and limits

All 100 steps had nonzero finite gradients. Only the five hint-branch tensors
changed; frozen tensors remained bitwise identical. The largest relative
difference across the paper's six reconstruction error aggregates is **0.14576%**.
This is an observed difference, not a preregistered equivalence margin. Auxiliary
ICP metrics differ more and are fully disclosed in the report. Historical
five-channel tuning used test feedback before an independent validation split
was introduced; this supplement preserves that limitation and did not tune on
the new evaluations. It does not claim that every experiment in the whole paper
has been independently rerun.
