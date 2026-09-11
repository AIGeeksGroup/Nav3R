# Interior-view teaser refinement

## Reference and data boundary

Compared the saved official STream3R Figure 1 and eight frames across the official website GIF. Its paper teaser makes accumulation legible with exposed courtyard geometry; its website animation also contains indoor geometry and has its own holes. Do not infer a method ranking from these differently selected scenes. The full 46-view office sequence, checkpoint, gate decisions and raw prediction increments remain unchanged from the verified previous deliverable.

## Viewpoint exploration

Rendered twelve interior camera/FOV combinations and twelve full/sectioned orthographic combinations. The section plane at world y=2.10 m removed roof occlusion but did not remove the lower repeated surfaces. Rejected sectioning as the primary display. Interior perspective made the room recognizable, but local ghosts and inconsistent surface colors remained. Selected a 64-degree display FOV at the first existing camera position with a -7-degree local pitch, after testing a wider view. This is an explicit finite display frustum, not geometric deletion; the complete source remains visible alongside it in the overview.

## Four static refinement rounds

1. Established full-cloud accumulation plus a large interior panel. Full and narrow review found the three overview clouds too small, excessive left-side blank space, and an image extending two pixels beyond the initial 830-pixel canvas. This was a prototype, not a final pass.
2. Reorganized accumulation into two early stages above a larger final stage, all at one world scale. Replaced six large inputs with eight smaller chronological inputs to recover vertical space. Reserved a complete provenance band; all final image bounds fit the revised canvas. The 74-degree interior view made foreground ghosting overly dominant.
3. Set the display FOV to 64 degrees and pitch to -7 degrees, retaining the complete overview. Rerouted the second temporal connector toward the final stage, instead of ending in blank space. Full and 480-pixel review retained legible 7.96-point minimum paper text.
4. Added a native vector glyph at the exact interior display-camera position and orientation, with a measured leader and Viewpoint label. Updated the interior heading to refer to this marker, making the relationship between overview and detail explicit. Final PDF fonts, image bounds, full/narrow/print renders and fresh-directory rebuild are checked separately.

## Animation

Show the fixed-scale full cloud and finite-frustum interior rendering simultaneously, with a separate current RGB input inset. The blue camera glyph in the full-cloud view is computed from the actual display camera, not hand-positioned. During chronological accumulation the display camera is fixed. During final inspection, only the virtual display camera moves on a small closed path; source geometry does not interpolate. A labelled replay separates the initial completed-state preview from streaming growth. Rejected updates remain in the timeline.

Ordinary opaque depth-buffer point rasterization uses every point in the viewing frustum, original point colors, a 4 mm world-space splat radius, supersampling, and disclosed perspective footprint bounds. No confidence filter, surface reconstruction, hole filling, source color correction or source image substitution is performed.

## Acceptance scope

Raw pure-SVG audit findings remain: 12 individually identified real-image/render insets cause 24 raster/data-URI errors under the skill's pure-vector rule. The user-approved hybrid exception applies. Native text and structure are editable. Free-label/camera-line warnings are retained as flowchart heuristics; measured overlap/bounds, actual PDF fonts and visible inspection are the relevant additional checks.

No remote connection is made in this revision. Old deliverable hashes are checked, and all authoring outputs are under scene_view_v05. No manuscript or Overleaf change. Artifact validation is not a certification that overall reconstruction or aesthetic quality exceeds STream3R.

## Rendering performance and source-camera diagnostic

The perspective NumPy splat loop proved slow at full movie resolution. Reused the locally installed Numba runtime to compile the identical per-pixel visibility loop. Four comparisons (early/middle/final geometry, a moving camera, and full 1276x718 resolution) produced exactly equal RGB pixels and render metadata. At full resolution, a measured render fell from 10.84 s to 1.40 s. Only the uniquely identified Python process belonging to this render was stopped; its log is retained under performance/. Moving its temporary partial MP4 failed while the closing encoder still held the file, so that unfinished MP4 is replaced by the new render rather than claimed as archived. No other task was stopped. The final movie is re-rendered with the verified accelerator, not with fewer source points or interpolated geometry.

Own-camera reprojection checks of accepted updates at views 1, 12 and 24 show no obvious camera-axis inversion. The first input has approximately 2.02% pixels that are both near-black and nonpositive sensor depth, so some visible input boundary gaps precede model prediction. This does not explain away the separate multi-view ghosting and does not establish a full model diagnosis.
