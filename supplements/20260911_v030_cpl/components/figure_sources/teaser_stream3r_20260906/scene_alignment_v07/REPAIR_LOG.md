# v07 measured repair log

The revision corrects a verified estimated-versus-known camera-intrinsics mismatch. Raw inputs and old exports remain unchanged; the new coordinate export preserves all original predicted depths, colors, confidence and admissions. No new reconstruction benchmark result is claimed.

## Round 1
Known-intrinsics corrected points rendered at exactly the v06 display pose. Full and 480-px PDF renders inspected. Window/wall cross-frame discontinuities are visibly reduced, while residual monitor/desk geometry gaps remain. Native text/bounds audit: 0 errors. All point observations retained; whole-cloud framing recalculated from exact convex support, never by pruning.

## Round 2
Tested retreating the display camera by 0.20 m. Full and 480-px renders inspected. More of the desk becomes visible, but the unwanted left foreground begins to return; this camera is not selected. Native text/bounds audit: 0 errors.

## Round 3
Returned to the v06 display camera for matched-view comparison and reduced foreground interference. Full and 480-px renders inspected; projection-calibration disclosure remains readable. No cosmetic geometry edits. Native text/bounds audit: 0 errors. Fast and reference renderers compared on four calibrated-cloud cases, including final full-resolution and moving-view cases: all RGB pixels and metadata identical.

## Round 4
Retained round 3 geometry and typography for final export, print check and independent rebuild from copied build_v07.py/render_views.py in fresh_build, using immutable data and renderer dependencies. Native text/bounds audit: 0 errors. Raw pure-vector audit retains the authorized 12 real-image insets (24 image/data-URI exceptions); this is not a pure-vector pass. The intentional standalone labels and camera/temporal strokes retain the established warning policy. Final measured gates are stored in verification.json.

Final acceptance completed: full, narrow and 2100-px print previews visually inspected; one 504-pt-wide PDF page; minimum live text 7.957896 pt; both Times New Roman faces embedded/subset/Unicode. Fresh-build PDF text and all three rendered image sizes match. Prior v01–v06 deliverable hashes and all original point-array hashes remain unchanged. All 627 MP4 frames and all 314 GIF frames decode successfully; duration 20.9 s and loop endpoint mean absolute RGB difference 0.7942/255. Twelve full-movie contact frames visually inspected, including intermediate accumulation and final camera motion. Residual predicted-depth errors remain visible and are not a failed layout or hidden by image modification.
