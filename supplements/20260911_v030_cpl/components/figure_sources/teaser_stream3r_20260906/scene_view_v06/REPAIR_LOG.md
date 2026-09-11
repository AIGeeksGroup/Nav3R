# v06 camera-only revision

The prior version and all source point arrays remain immutable. No generative visual backend, section plane, point removal or geometric completion is used. This is a qualitative simulator camera sweep, not a navigation-policy rollout.

## Round 1 — lateral translation
24 camera candidates were rendered across two sweeps. Round 1 tests a 0.15 m rightward translation at HFOV 64 degrees. Compared with v05, the ragged foreground veil moves toward the left edge but remains partly visible; gaps beside the desk leg become more prominent. Native text/bounds audit: 0 errors. Full and 480 px exports inspected; existing layout retained.

## Round 2 — elevated, narrower candidate
Right 0.15 m, up 0.12 m, forward 0.10 m; HFOV 58 degrees. The frontmost veil exits the frame, but the raised angle exposes a more distracting gap above the monitor. Native text/bounds audit: 0 errors. Full and 480 px exports inspected. Not selected.

## Round 3 — forward interior placement
Right 0.10 m, up 0.05 m, forward 0.40 m in the v05 local camera axes; fixed desk/window target; HFOV 62 degrees. The distracting lower-left veil is no longer in the interior composition; the desk, monitor, windows and floor remain readable. Small source reconstruction gaps remain visible and are not repaired. Native text/bounds audit: 0 errors. Full and 480 px exports inspected. Selected camera_refinement/candidate_08.png.

Twelve evenly spaced frames on the proposed closed camera path were rendered and visually inspected. Motion uses a small one-sided forward/right arc instead of the v05 wide sideways sweep. The frontmost obstruction does not return in these inspected frames. This is visual QA, not an automatic obstruction-segmentation metric.

## Round 4 — final print and reproducibility gate
Same selected pose and layout as round 3. Export final vector-annotation PDF/SVG, full/narrow/print previews, then independently rebuild from a copied revision entry script in fresh_build using the same immutable renderer/data dependencies. Final automated evidence will be stored in verification.json. The raw pure-vector skill audit deliberately retains the approved image/data-URI exceptions for the 12 genuine scientific insets; no pure-vector pass is claimed.

Full, 480 px and 2100 px print exports visually inspected. Static verification passed: minimum text size 7.957896 pt at 504 pt paper width; both Times New Roman faces embedded/subset/Unicode; 0 native text/bounds errors. Raw skill audit retains exactly 24 approved hybrid-format errors, plus 20 floating-text and 11 dangling-connector warnings. These correspond to intentional figure labels and temporal/camera annotation strokes; their placement was visually checked. Fresh-build text and all three rasterized PDF sizes match exactly. All three complete-cloud inset images are byte-identical to v05. All prior deliverable hashes match the pre-revision snapshot. The 4.30 cm maximum display-camera excursion leaves a 0.335 m lower bound to observed predicted points; this is not full-mesh collision certification.

Final media verification passed: 627 MP4 frames fully decoded at 30 fps, duration 20.9 s; all 314 GIF frames decoded. Loop endpoint mean absolute RGB difference is 0.7840/255. All animation records match the new camera path and exact frustum marker. Twelve whole-movie contact frames visually inspected, including early incomplete geometry, intermediate accumulation and final inspection. Final files and hashes are recorded in verification.json; no original deliverables changed.
