# Scene-selected dense teaser

Deliver only an animated teaser (MP4/GIF) and a first-page paper figure (PDF/SVG, PNG preview). Do not change manuscript text, navigation results, Overleaf or pre-existing remote files.

Use the actual HM3D validation scene cvZr5TUy5C5 from the navigation scene archive. The compact office has contiguous walls, windows, desk and chair, unlike the initially tested bedroom-doorway and disconnected hallway/staircase views. The scene is a qualitative selection, not a representative performance sample or new benchmark result.

The final candidate supplements six verified existing camera positions with local yaw offsets [-24, 0, 24] degrees and pitch offsets [0, 18, -18] degrees. These are newly rendered simulator RGB-D observations, not an actual navigation-policy rollout. HFOV 42 degrees and image resolution 640x360 are unchanged. Retain only input views having at least 60% valid 0.5–5m depth and at most 10% near-black RGB before inference; record every excluded input view. Verify fixed-pose rendering stability and exact replay of zero-offset reference observations. Never use render-warmup frames as separate inference observations.

Run the existing ZPlusM/CC-STream3R checkpoint and exact original CumulativeZPlusM class with its original admission gates, feature cache and metric calibration. Copy accepted predictions at the merge entry; the original bounded map merge runs unchanged, while the display side channel has no voxel merge or point cap. Preserve rejected updates in the timeline. No ground-truth point-cloud replacement, denoising, mesh completion or color correction.

Use STream3R's scene-first hierarchy: real input filmstrip, growing cumulative reconstructions, concise vector temporal links and bounded feature-cache symbols. Preserve common world scale for static stages and fixed center/scale during movie rotation. Reserve a separate lower area for the current RGB inset so no scene points are covered by UI labels. Use 1080p/30fps MP4 and a global-palette GIF.

User-approved workflow exceptions: no PaperBanana or third-party image-generation stage; real photographs and scientific point renders are permitted as individual raster insets within a vector layout. Retain raw pure-SVG scanner findings and describe the output as hybrid, not all-vector. Check four static rounds, narrow previews, 7-inch PDF print size, embedded fonts, source hashes, full video decoding and a fresh-directory rebuild before delivery.
