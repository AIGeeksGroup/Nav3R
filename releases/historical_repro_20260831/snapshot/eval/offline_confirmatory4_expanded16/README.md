# `global_semantic_v2_b64_noappend_confirmatory4` expanded offline evaluation

This package freezes the three previously released adapters and evaluates them
on 16 scene-disjoint HM3D scenes (1,024 paired decisions per seed), plus a
1,024-decision `no_point_signal` exact-baseline audit.

## Main result

- Ground Top-1: `+0.5208 pp` (3/3 seeds positive), scene-cluster 95% CI
  `[-0.7161, +1.6927] pp`.
- Joint: `+0.4557 pp`, scene-cluster 95% CI
  `[-0.4557, +1.3346] pp`.
- Ground Top-5: `+1.6927 pp` (3/3 seeds positive), scene-cluster 95% CI
  `[+0.7161, +3.0599] pp`.
- `no_point_signal`: every discrete Ground/Joint/Decision prediction exactly
  matches the frozen MTU3D baseline.

The original five-scene confirmatory result remains the largest observed
Top-1 effect (`Ground +4.5833 pp`); this expanded evaluation is the stronger
generalization audit and reports the smaller effect without selecting scenes
or seeds.

## Files

The complete result package is published at
[`experiments/offline_global_semantic_v2_b64_noappend_confirmatory4_expanded16_20260823`](https://huggingface.co/AIGeeksGroup/Nav3R/tree/main/experiments/offline_global_semantic_v2_b64_noappend_confirmatory4_expanded16_20260823).

- `formal_r2/seed{42,123,777}/result.json`: complete per-decision results.
- `formal_r2/no_point_seed42/result.json`: complete no-point control.
- `formal_r2/analysis.json`: paired aggregation and scene-cluster bootstrap.
- `preregistration.json` and `preregistration_amendment_r1.json`: locked
  protocol and the pre-metric infrastructure amendment.
- `evaluation_manifest.json`: scene and weight identities.
- `payload_sha_audit.json`, `transfer_audit.json`: cross-machine provenance.
- `analyze.py`, `run_expanded16*.sh`, `exact_code.tar.gz`: analysis and exact
  evaluation code snapshot.
- `global_semantic_v2_b64_noappend_confirmatory4扩大离线复测报告_20260823.md`:
  complete Chinese report.

The adapter weights are not duplicated in the expanded-result folder. They are the exact
SHA256-identified weights already published under the original
`global_semantic_v2_b64_noappend_confirmatory4` artifact in this repository.
Licensed HM3D assets, MTU3D, and Sonata/PTv3 base checkpoints are intentionally
not redistributed.
