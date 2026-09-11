# Animation v12 composition review

## Scope and reference

The immediately preceding inspection of STream3R's official `teaser_dynamic.gif` identified a geometry-first presentation with white background and supporting examples. This revision applies that visual hierarchy to one genuine Nav3R scene, without importing reference scene pixels or implying unmeasured additional examples.

## Native-resolution composition preview

Inspected `preview/frame_03.png` at 1920 × 1080 and `preview/contact.jpg`, containing input 1, rejected input 5, input 7, final reconstruction and two turning poses. The external reconstructed room clearly dominates; the two right-hand images are explicitly distinguished as RGB input and rendered interior. The table's missing samples, incomplete boundaries and ordinary occlusion remain visible; no retouching is performed. The blue frustum is a display-camera marker, not a robot trajectory.

All six preview renders project every source point into the external panel. Its world scale is 139.44239064021536 pixels/m, fixed across the sequence; the previous main-cloud small window used 62.67910999711491 pixels/m. The scene content therefore appears about 2.225 times larger linearly at the same overall video resolution. Early prefixes are intentionally smaller and are not independently zoomed to fill their panel.

## Typography check

`verify_v12.typography_check()` measured exact Arial / Arial Bold text boxes for all composition labels, using the installed fonts. Zero text overlaps and zero canvas overflows. Smallest font 21 pixels at 1080p (14 pixels in the 720p GIF). All visible branding is Nav3R.

## Encoded-media gate

Completed full independent MP4 / GIF decode: 769 MP4 frames at 1920 × 1080 / 30 fps, 25.6333 s; 385 GIF frames at 1280 × 720 / 15 fps, 25.67 s, infinite loop. All 203 protected source and previous-deliverable hashes match. The input/phase/camera timeline matches v10 exactly. All source points fit the external panel in every actual render, with constant 139.44239064021536 px/m world scale. The fifth rejected update remains unchanged. No text overlaps or canvas overflow were detected.

Inspected decoded `growth_contact.jpg`, `motion_contact.jpg`, and full-resolution `frame_552.jpg`, including the two turning extremes and the return toward the starting view. The external cloud remains dominant, the supporting images stay inside their column, and no panel or label clipping is visible in those samples. Ordinary geometric holes and self-occlusion remain visible. Contact-sheet frame numbers are QA-only overlays and are absent from the deliverables.

Encoded first/last frame mean absolute RGB difference is 0.446926 / 255, consistent with the same source pose and normal lossy encoding. Both point-cloud display cameras retain the final ten-second motion. These are full automated decodes plus sampled visual review, not a claim of uninterrupted human playback inspection.

The manifest's copied historical framing-scale field was corrected to the actual v12 scale (also recorded in every render). The builder was updated accordingly; this is a metadata correction only and did not alter the finished video or input geometry.
