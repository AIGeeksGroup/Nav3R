## Reader question and role

How does Nav3R accumulate a growing 3D scene from sequential RGB-D observations while keeping a bounded temporal feature cache? The main visual is the external whole-cloud view from the upper-left of the v10 animation, not the interior render.

## Caption intent

Nav3R incrementally reconstructs a scene from a stream of RGB-D observations. Selected RGB inputs appear above accumulated predicted geometry after 1, 7, and 45 observations, rendered with one common camera orientation and world scale. The feature-cache schematic retains the first-frame anchor and up to five recent views; geometry can continue to accumulate while this cache remains bounded. This qualitative HM3D sweep uses the previously disclosed known-intrinsics re-export of model-predicted depths, before navigation compression, without geometric completion. It is not a navigation-policy rollout or new benchmark result.

## Scientific facts to preserve

- Source: immutable scene_reselect_v09, HM3D WhNyDTnd9g5; 45 input observations, 44 accepted updates, 8,656,043 final point observations before navigation compression. The fifth observation fails admission, and the source renderer preserves the accepted state.
- Exact source snapshot: artifacts/code_snapshots/candidate_local_v170_v178_20260823/nav3r/stream_session.py, SHA256 d673f162c03678796fe6e17fe447b75900efc4bff28cbb9f263da355c037fb08, matches the inference_source_before.json record for stream_session_snapshot.py. _update_cache has window_size = 5; first-frame anchor plus trailing window, for both aggregator and camera-head KV caches. Transactional snapshot_state/restore_state preserves the accepted cache when an update fails. The source manifest reports window mode, a persistent session, 6 processed accepted observations by input 7, and 44 by input 45. Frame IDs in cache boxes are a schematic derived from accepted input ordering and this update rule, not tensor-value measurements.
- Source export preserves the predicted metric depths, colors, confidence and number of points under the disclosed known-sensor-intrinsics re-projection; it is not identical to the original estimated-intrinsics export and is not sensor-depth replacement.
- All original points of a displayed prefix must remain inside the external overview. Visibility is the ordinary opaque point z-buffer, with 4 mm splats. No clipping plane, filtering, inpainting, point sampling, completion, or generated scene images.
- Visual branding becomes Nav3R. Model/checkpoint/source identities remain untouched in old provenance records. No manuscript or Overleaf edits.

## Must not appear

- No large interior-photo-like panel in the static figure. No fabricated navigation outcome, benchmark number, camera trajectory or reconstructed surface.
- No indefinitely growing cache copied from the reference; no claim that cache block count equals point-cloud size.
- No claim of a completely vector-only figure: genuine RGB and point renders remain identified raster insets; lettering, cache blocks and arrows are native vectors.
- No new model inference or remote file modifications.

## Visual design

1520 x 800 initial canvas, full paper width 504 pt. Header Nav3R. Top filmstrip: observations 1, 2, 4, 7, 38, 45, with temporal gaps explicit. Three external accumulated cloud stages in one left-to-right row. Lower row: six-slot caches with retained view IDs. First frame uses warm orange; intermediate recent views teal; late recent views blue. Times New Roman vector typography, body at least 25 px; small fixed arrowheads, white background, minimal ink around real geometry. The supplied Stream3R figure is the approved layout reference. Preserve the previously authorized direct scientific-rendering / hybrid-vector workflow instead of PaperBanana generation. Asset-only QA, no manuscript insertion or compilation; verify the standalone PDF at its 504 pt placement width and a fresh rebuild.
