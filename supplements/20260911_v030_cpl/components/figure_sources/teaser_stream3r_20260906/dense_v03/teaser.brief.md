## Reader question and role
Show the density and progressive spatial coverage of original ZPlusM predictions in an actual HM3D navigation scene, before navigation-map compression.

## Caption intent
ZPlusM dense reconstruction from our RGB-D observation sequence in HM3D. Accepted metric-calibrated predictions are shown before navigation voxel merging and point-count truncation. The existing bounded navigation map and all original experiment files are unchanged.

## Scientific facts to preserve
Use the same CC-STream3R/ZPlusM weights, current-frame RGB-D inputs, simulator poses, stream cache and admission gates as the previous recorded sequence. Capture the accepted point/color/confidence arrays at the original CumulativeZPlusM._merge entry. The original merge still runs unchanged for the reconstruction state; the additional dense arrays are an output-only side channel. No voxelization or count cap is applied to the displayed dense prefix. This is a qualitative camera sequence in an ObjectNav scene, not a new policy rollout or benchmark.

## Must not appear
Synthetic geometry, ground-truth depth backprojection substituted for predictions, surface completion, changed reconstruction thresholds, modified original remote files, or a claim that the dense visualization is the compressed navigation input. A greater raw count is not a count of independent surfaces.

## Visual design
Preserve STream3R's compact input filmstrip and growing scene-first hierarchy. Use real RGB and dense prediction render insets; keep labels/cameras/temporal connectors native SVG/PDF. Paper width 7 inches, 22px minimum labels on 1520px canvas. Movie 1080p, 30fps, restrained typography and smooth display-camera motion. Preserve previous deliveries in their directories.

## Approved workflow exceptions
The user approved bypassing PaperBanana and directly rendering real data. Photographic and point-render raster insets are explicitly permitted in vector layouts. No manuscript insertion or Overleaf upload is requested. Verify the standalone PDF at publication size. Retain the raw pure-SVG audit with its raster exceptions instead of claiming a pure-vector pass.
