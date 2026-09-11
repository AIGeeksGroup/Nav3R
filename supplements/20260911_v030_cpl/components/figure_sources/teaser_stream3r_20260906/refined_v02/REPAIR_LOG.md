# Refinement and evidence

- Round 1: replaced the large title/dashboard hierarchy with a compact chronological input strip and asymmetric scene regions. Full-width and 480px render inspection found a colliding footer and clipped bottom text; both were rejected. Camera exploration also exposed a left-handed projection/depth convention in the previous renderer. Replaced it with a right-handed camera basis and verified nearest-depth ordering. No source point arrays were changed.
- Round 2: moved stage titles below the clouds, recovered the former title band for the scenes, selected the 270-degree front view that agrees with the observed bedroom layout, and separated the footer into two aligned notes. Native text overlap/overflow errors are zero. Full/480px inspection still showed cramped lower spacing and weak camera glyphs.
- Round 3: enlarged the reconstruction band, added real lower margins, and replaced an ambiguous generic memory note with the anchor/recent feature-cache legend. Full/480px review and the embedded-font check found a 7.295pt minimum at 7-inch figure width. Generic card-based scanner warnings are retained, not reported as a pure-vector pass.
- Round 4: refined the same-size circular point primitives to 1.4cm radius for the 2cm-voxel output and camera wireframe strokes to 1.5px. This is standard point display, not mesh completion or filtering. Every source point and its RGB are retained. The whole paper figure is rendered again at full, narrow, and 300dpi publication width.

## Scope of verification

The user approved direct real-data rendering instead of PaperBanana and approved hybrid photographic/point-render insets. Thus the raw scanner's 18 image/data-URI errors are expected exceptions, not a passing pure-vector result. Its free-standing-label and camera-wireframe endpoint warnings remain in the original audit; these elements intentionally are not architecture cards. Native text bounding boxes, all actual image bounds, fonts, camera conventions, source hashes, and decoded motion are checked separately.

No manuscript or Overleaf files are changed. No remote machine access is required for this refinement.

## Final acceptance

The fourth-round PDF was visually inspected at 1520px and 480px and also rendered at 300dpi at its intended 7-inch width. It has one page, embedded/subset/Unicode Times New Roman regular and bold, 7.295pt minimum type, nine verified real-image insets, zero native text-overlap/canvas-overflow errors, and identical rendered pixels/text in a clean-directory rebuild. All points in the three static snapshots lie within their viewports, at the same world scale. Raw pure-SVG results remain 18 approved raster-related errors and 56 retained generic label/endpoint warnings, not a pure-vector pass.

The 1920x1080, 30fps MP4 fully decodes (696 frames, 23.2s). The 1280x720 GIF also fully decodes (348 frames, 23.2s) and loops. Every source state is represented; rejected updates retain exactly the preceding geometry. The original deliverables remain byte-identical. Verification details and source hashes are in verification.json.
