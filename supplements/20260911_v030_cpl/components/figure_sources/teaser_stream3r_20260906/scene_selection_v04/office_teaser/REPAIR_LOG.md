# Office teaser refinement and selection log

## Scene and sequence selection

Screened the available real navigation-scene archive views. Black or invalid source-camera renders were diagnosed as input problems, not scored as failed reconstructions. The valid office and hallway/staircase sequences were reconstructed with the same original checkpoint. The hallway sequence remained visually fragmented. The six-view office had coherent walls and windows but limited field coverage. A verified 46-view yaw/pitch sweep at those same six positions expanded the office coverage; it is a qualitative simulator sweep, not a navigation policy rollout.

Considered retaining only its first 12 views because they looked less ghosted. Rejected that choice for the user's completeness request: observed-surface recall was lower than both the full sequence and original bedroom. The full 46-view sequence is the final source. None of its accepted point predictions are discarded to improve appearance. Holes, inconsistent surfaces and ghosting remain visible.

The observed-surface diagnostic compares the selected sequence with its own sensor-depth observations. Original bedroom: 88.90% within 5 cm and 96.76% within 10 cm; selected office: 89.90% and 99.35%. This is a scene-selection diagnostic on different observed surfaces, not a controlled benchmark, whole-room completeness score or evidence of a general model improvement. The depth reference is not rendered as reconstruction geometry.

## Four measured static rounds

All four snapshots retain genuine RGB inputs and the original predicted coordinates/colors. Each has full-size, 480-pixel narrow, and 2100-pixel PDF renders plus source-point framing and text-layout audits.

1. Initial office layout, yaw 45 degrees and elevation 20 degrees. Roof/ceiling dominated the reconstruction. Minimum type 7.63 pt at 7-inch print width. All source points fit inside their respective panels.
2. Lower viewing angle, yaw 30 and elevation 10. Windows and desk front became easier to read. The tradeoff is that prediction ghosting remains conspicuous; no cleaning or cropping was applied.
3. Increased the input-view label font from 23 to 25 canvas pixels. The overall minimum printed type becomes 7.96 pt. Retained common reconstruction scale and separate margins for cache and labels.
4. Added an explicit shared-3D-scale note alongside RGB-D calibration and simulator-sweep provenance. The final 504-pt-wide PDF retains embedded subset fonts and native vector labels/arrows/camera glyphs. Full, narrow and print previews are retained for inspection.

The motion uses a fixed world center and scale, chronological accepted prediction prefixes, explicit retained geometry for rejected updates, and a modest closed camera orbit. The source RGB inset occupies a separate lower band. A labelled replay separates the opening full-result preview from reconstruction growth. Playback is edited and is not a throughput claim.

## Workflow boundaries

The figure skill's pure-vector scanner correctly reports 18 raster-image/data-URI findings. They are retained under the user's explicit hybrid-figure exception: six RGB images and three scientific cloud renders; live text and structural marks remain vector. Free-label/camera-line warnings are also retained rather than claiming a pure-SVG pass. Native overlap/overflow, actual PDF fonts and fresh-build tests provide the applicable acceptance checks.

Remote scene/checkpoint/code/input hashes and modification timestamps are unchanged. New simulator observations and inference outputs are isolated in the new publication run directory; inference used a read-only bind of the existing filesystem. No original remote file, manuscript, Overleaf project or previous deliverable was modified.
