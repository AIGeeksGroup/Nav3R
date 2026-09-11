## Reader question and role
Show the same model-predicted scene after correcting the mismatch between per-frame estimated camera rays and the simulator's known camera calibration.

## Caption intent
Retain the established streaming-input, complete-cloud and interior-view composition. State visibly: Known intrinsics; predicted depth preserved. Uncompressed; no geometric completion.

## Scientific facts to preserve
46 observations, 43 accepted updates, all 8,371,948 original model-predicted point observations, colors and confidences retained. Only the ray direction is corrected using the original 640 x 360, HFOV 42-degree camera and the actual 518 x 392 image resize. Preserve every original calibrated predicted depth, including its residual errors. Corrected coordinates are derived locally in a separate export. Original model, navigation implementation, experiments, remote files and all earlier deliverables remain unchanged.

## Must not appear
No claim that this is the unmodified old point export, or a new navigation result. No sensor-depth or mesh substitution, ICP, nonrigid warp, denoising, point pruning, section plane, completion or invented geometry. This is a known-intrinsics export correction, not evidence of improved learned depth predictions. Original-source RGB-D is used only as a diagnostic reference and for established depth-validity pixel correspondence.

## Visual design
Retain 1520 x 858 paper figure, 504 pt width, Times New Roman labels and 1920 x 1080 movie. Use the same v06 interior camera for a comparable result; test retreating alternatives before selecting. Genuine scientific-data raster insets plus vector annotation are the previously authorized hybrid-format exception. No image-generation backend. Four measured figure rounds, native and raw SVG audits, full/narrow/print inspection, independent rebuild, source-depth invariance and complete media decoding.
