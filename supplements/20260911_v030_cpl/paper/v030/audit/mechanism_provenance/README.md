# Mechanism66 metric provenance

> Historical endpoint audit. Preserved for provenance; these non-STOP values and equal-scene intervals no longer supply the current Figure 4. The 2026-09-08 STOP-required analysis in `../stop025_update_20260908/analysis_stop025.json` is authoritative for the overwritten v030.

This audit extracts 660 existing chain-audit projections (10 conditions, 66 matched identities, 36 scenes) and reproduces the archived Prox@0.25m scene bootstrap. It performs no navigation or model inference.

The final chain audit explicitly records `mtu3d_025m_requires_stop: false` for all ten conditions. Its implementation recomputes `success_025m` as `final_dtg_m <= 0.25` (lines 61–70), verifies SR/SPL against that definition (lines 384–391), and checks the stored non-STOP flag (line 395). Therefore the confirmed metric names are Prox/ProxSPL, not StopSR/StopSPL.

The projections contain identity, scene, success010/025, and geometric audit counts. They do not contain `stop_called`, final DTG, SPL, or SoftSPL. This audit does not assume that every proximity success also stopped and does not fabricate scene-weighted SPL estimates.

All ten identity sets match the selection exactly. There are six scenes with one episode and thirty with two. All nine SR intervals reproduce the archived analysis exactly using its original seeds and 100,000 bootstrap draws.

For correct minus coordinate corruption: the episode-weighted difference is 12.12 percentage points; the equally scene-weighted difference is 11.11 points, with 95% CI [1.39, 20.83].

Reproduce with `python reproduce_provenance.py` from this directory (requires NumPy). Outputs are written only into this directory.

## Source hashes

- `final_chain_audit_log`: `D:\Desktop\Nav3R\publication\objectnav_v187_v189_v191_cpl_20260901\results\mechanism66_final_20260905\formal_finalize_mechanism66_r11.log`
  SHA-256: `b292b706be9b3ad7169045f4fc50273f77e7c4123bcef1d017c4595200ef5a1e`
- `selection`: `D:\Desktop\Nav3R\publication\objectnav_v187_v189_v191_cpl_20260901\configs\v187_cpl_val36_balanced66.json`
  SHA-256: `7d0c5eae3ada3fd5a983a6cc202fedc66ec851e1e2e52b6cd1a810e4c5f11c44`
- `published_analysis`: `D:\Desktop\Nav3R\publication\objectnav_v187_v189_v191_cpl_20260901\results\mechanism66_final_20260905\analysis_cpl66.json`
  SHA-256: `dab1742f3701206f3c308571fb2fd9411433ec890310a7fca5869cd50493d650`
- `analysis_implementation`: `D:\Desktop\Nav3R\publication\objectnav_v187_v189_v191_cpl_20260901\scripts\analyze_cpl66.py`
  SHA-256: `9b6a882d625b96e367504184546e8884fd3543d6d64ffba6a4a9a56aac10118b`
- `chain_audit_implementation`: `D:\Desktop\Nav3R\publication\objectnav_v187_v189_v191_cpl_20260901\code\scripts\audit_objectnav_v26_ggf_chain.py`
  SHA-256: `8857e588c09e30ff5e02abdc6daf572b6b433a6991a79349b48411a1d59fe11b`

## Final-log non-STOP evidence

| Condition | Log block starts | `requires_stop: false` line |
|---|---:|---:|
| baseline | 1 | 84 |
| correct | 2418 | 2501 |
| coordinate | 4835 | 4918 |
| raw_rgbd | 7252 | 7335 |
| ptv3_zero | 9669 | 9752 |
| semantic_zero | 12086 | 12169 |
| semantic_shuffle | 14503 | 14586 |
| wrong_scene_1 | 16920 | 17003 |
| wrong_scene_2 | 19337 | 19420 |
| wrong_scene_3 | 21754 | 21837 |

## Reproduced scene-weighted SR contrasts

All values below are correct minus comparator, in percentage points.

| Comparator | Episode weighted | Scene weighted | Scene-mean 95% CI |
|---|---:|---:|---:|
| baseline | 7.575758 | 6.944444 | [-4.166667, 18.055556] |
| coordinate | 12.121212 | 11.111111 | [1.388889, 20.833333] |
| raw_rgbd | 7.575758 | 6.944444 | [-4.166667, 18.055556] |
| ptv3_zero | 9.090909 | 9.722222 | [0.000000, 19.444444] |
| semantic_zero | 9.090909 | 8.333333 | [-2.777778, 19.444444] |
| semantic_shuffle | 9.090909 | 8.333333 | [-2.777778, 19.444444] |
| wrong_scene_1 | 10.606061 | 9.722222 | [-1.388889, 20.833333] |
| wrong_scene_2 | 4.545455 | 2.777778 | [-8.333333, 12.500000] |
| wrong_scene_3 | 9.090909 | 9.722222 | [0.000000, 20.833333] |
