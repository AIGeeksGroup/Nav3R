# Camera-path QA

1. Established immutable v09 hashes before rendering. The earlier internal path moved only a few centimetres; the whole-cloud camera was static.
2. First candidate: 1.00 m lateral interior span with a fixed look target, plus a 64° overview yaw span and orthographic pan. Visual inspection revealed the right-hand scan boundary on the return arc (`preview`).
3. Second candidate: return-arc look bias excluded that boundary but revealed an unnecessarily large foreground chair-edge gap (`preview_02`).
4. Third candidate: asymmetric lateral trajectory (0.50 m right / 0.36 m left), preserving major motion while reducing the excursion toward the sparse foreground edge (`preview_03`).
5. Final candidate: reduced return-arc look bias to 2.5°. The room boundary stays outside the interior frustum in inspected samples, while the sparse lower-left corner is substantially reduced (`preview_04`). All original points remain in the overview. No source geometry is cut or altered. Existing sofa-edge and scan-texture artifacts remain visible.

Final path: 10 seconds, approximately 0.86 m interior lateral span, 0.32 m forward span, 0.14 m vertical span, 22° interior orientation span; 64° overview yaw span, 12° elevation span, 0.80/0.30 m projected pan span. Fixed overview world scale and smooth closed paths.

Preflight: 100 immutable file hashes matched; accelerated renderer matched the reference raster exactly at a turning pose. The conservative camera-distance bound is 0.88 m to observed cloud samples (not a full-mesh collision proof).

Encoded-media QA: all 769 MP4 frames and 385 GIF frames decode successfully. The overview includes all 8,656,043 points in every final-cloud render at one fixed scale. Maximum adjacent interior translation is 0.01771 m, maximum adjacent rotation 0.547 degrees. Start/end decoded mean absolute RGB difference is 0.601/255. All 100 immutable file hashes still match.

Inspected the actual encoded eight-frame motion contact and full-resolution turning extremes 552 and 636. Both panels show the intended large spatial changes; labels and the camera glyph remain legible, with no whole-cloud frame clipping. The adjusted return arc no longer exposes the conspicuous boundary strip from the first candidate. Existing furniture-edge gaps and scan-texture defects remain, as documented. This is encoded-keyframe visual review plus complete automated decode and per-render checks, not a claim of perfect scene geometry or continuous human playback inspection.

Final evidence is in `verification.json` and `decoded_qa`.
