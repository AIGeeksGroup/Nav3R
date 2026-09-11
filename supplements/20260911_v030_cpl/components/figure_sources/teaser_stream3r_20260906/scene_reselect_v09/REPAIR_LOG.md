# v09 scene replacement and visual review

## Selection and provenance

- Rejected the old office for the already diagnosed source-window blur; left its files untouched.
- Inspected the previously reconstructed p53 corridor/living-room segment, but it did not provide a sufficiently coherent room-wide view.
- Scouted 33 additional HM3D scenes from the existing navigation-scene archives. Many archived positions were near floor level; these previews were not used as model outputs.
- Inspected explicit raised-camera previews in four shortlisted rooms. Selected WhNyDTnd9g5 for its sofa, armchair, wall art and glass-block window, with useful texture and depth structure in one view.
- Collected a qualitative sweep at three archived horizontal positions, with an explicitly generated +0.85 m height offset and yaw/pitch rotations. These are genuine simulator RGB-D observations, not a frozen policy rollout or a navigation benchmark.
- All 45 attempted input views passed the pre-inference RGB/depth checks. The unchanged model admission rejected view 5; all 44 accepted updates were preserved, giving 8,656,043 point observations, including multi-view duplicates.
- The remote root, original code, checkpoint, previous outputs and scene meshes remained read-only. Only the new `teaser_scene_reselect_20260907_009` run directory was writable. Watched original source hashes and modification times match before and after.

## Export boundary

Continues the explicitly disclosed v07 known-sensor-intrinsics re-export: preserve the calibrated predicted depth for each pixel, reproject through the known resized camera rays. This is **not** the original estimated-intrinsics point export and is **not** a new navigation result. Independent checks preserve all point counts, RGB colors and confidences exactly; maximum predicted-depth round-trip change is below 0.000001 m from float32 precision. No sensor-depth cloud substitution, ICP, nonrigid warp, point pruning, completion, inpainting, texture repair or generative retouching.

## Measured visual rounds

1. Initial 68-degree view; live-text layout passed. Uniform input sampling showed redundant ceiling images; intermediate stage was too late to clearly communicate room accumulation.
2. Selected informative input thumbnails with actual view numbers and an explicit “Selected” label; moved intermediate stage to view 7. A narrower camera removed some peripheral holes but cropped the circular mirror and tightened the artwork margin.
3. Rebalanced the mirror/artwork/sofa framing. Inspected full-size output, rather than accepting the 480-pixel thumbnail alone.
4. Raised the minimum annotation font to 25 design pixels (about 8.29 pt at the 504-pt paper width). Inspected full and print-scale exports. Investigated apparent artwork/mirror edge discontinuities instead of retouching them.
5. Compared 12 additional view-only alternatives. Selected an advance of 0.35 m with a 68-degree field of view, retaining the original predicted geometry. The main furniture is coherent and the peripheral table gap is largely outside this finite perspective viewport. The complete cloud remains visible in the same-scale overview. Raw RGB confirms that some block boundaries and colored fringes around the wall art already belong to the simulator scan texture; they are retained honestly.

## Final verification

Use `verification.json` for the machine-checked counts, exact source/asset hashes, font and bounds checks, clean-output rebuild comparison, ordinary all-point z-buffer visibility, reference-versus-accelerated raster equality, complete MP4/GIF decoding, duration and loop-endpoint measurements. Both assets use the same calibrated point set and the same final display-camera configuration.

Authorized figure-skill exceptions remain explicit: scientific rendering directly from real model data, no generative backend, and genuine raster RGB/cloud insets with editable vector annotations. Raw pure-SVG audit image/data-URI violations are retained in the audit, not suppressed or falsely reported as a pure-vector pass.

This is a presentation-quality qualitative example, not evidence of complete ground-truth geometry or a controlled superiority comparison with STream3R. Small source-scan defects and residual model errors remain. No manuscript edits, no Overleaf upload.
