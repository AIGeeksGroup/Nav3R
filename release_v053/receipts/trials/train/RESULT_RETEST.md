# Retest of the two failures on the fixed archive (2026-11-06)

**Both failures are fixed, with no borrowed files.** No new missing file appeared.

## Tree checked

- `restore.out`: `RESTORE_OK`, 90 manifests, 0 failed. `restore_from_hf.sh` pins archive revision `6904ceccba61…`.
- Both files are regular files in the restored tree, not links. Inside the sandbox they have the expected size and sha256.
  - `verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt`: 645,898 bytes, `ee4b3147…`
  - `s_q_mlp_s42/best_head.pt`: 804,240 bytes, `5438dfc7…`
- My earlier overlay links were deleted before the retest. The trial folder has 0 symlinks.

## Results

| Test | Command | rc | Time | Result |
|---|---|---|---|---|
| Rows | `STAGE=rows bash run_p1v2_chain_v2_1.sh`, unmodified, default arguments | 0 | 63 s | 4 shards, 1 episode computed per shard; 596 to 600 published; cross-check **12/12 equal** to deployed `PointProposer` |
| `tests/t_chain_v2_1.py` | `--rows tests/stream_v2_1`, script identical to the original | 0 | 150 s | PASS; see below |

Both ran through `sbx.sh`. Drivers: `drivers/rt01_rows_chain.sh`, `drivers/rt02_t_chain.sh`.

### Rows

- **How the sample was limited:** the chain has no sample flag, but rows skips published episodes. I ran it on a writable copy of `runs/` with 4 episodes removed (`22a03d77bbec`, `27fdfa2eb719`, `e70e49306321`, `4bce2b1f4810`), so it computed only those 4.
- **Cross-check:** 3 decisions in each of the 4 shards. A mismatch would have been fatal.
- **Loader:** `load_rows` accepts the mixed directory: 600 episodes, 5,170 decisions, 5,506 clusters.
- **Against frozen rows** (4 episodes, 34 decisions): decision keys identical; `purity_target` difference 0; 115 vs 117 clusters.

Run-to-run noise, measured on the same 4 episodes:

| Pair | Decisions fully equal | Map sha equal | `cfeat` bit-exact |
|---|---|---|---|
| retest vs frozen | 20/34 | 25/34 | 2/115 |
| first trial vs frozen | 21/34 | 23/34 | 11/116 |
| repeat vs first trial | 21/34 | 23/34 | 38/116 |
| retest vs first trial | 15/34 | 20/34 | 29/115 |

The retest differs from frozen about as much as earlier runs did. The last row is lower; this retest ran as 4 concurrent shards and the earlier runs as 1 process, and I did not test whether that matters. Rows are not bit-reproducible, as already reported.

### `t_chain_v2_1.py`

All compared values equal the frozen `t_chain_v2_1.json`:

- PASS True, all 6 negative cases True
- theta_q 0.95, coverage exclusions 0/0/0
- rule-D vetoes 5, truncated_by_C 1, truncated partition confirmation
- calibration output identical, rule-D step rc=0

## Overlays used

Neither file was overlaid. Writable copies were bound only where the scripts write: `runs/` and `logs/` for rows, `tests/` for `t_chain`.

- **Rows caveat:** the S1 checkpoints were read from that copy of `runs/`, made inside the sandbox from the restored tree. The verifier and head were read from the restored tree itself.
- **Restored tree:** 0 new or changed files in the 4 packages checked since the rebuild. The working copies are deleted.

## Not exercised

- `STAGE=rows` on all 600 episodes (4 here).
- The other limits in `RESULT.md` still apply.
