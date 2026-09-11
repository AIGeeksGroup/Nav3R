## Reader question and role
How does CC-STream3R turn successive observations of our simulated indoor scene into persistent reconstructed geometry?

## Caption intent
New standalone teaser, not an edit to an existing paper figure. No paper integration requested. Reference: STream3R Figure 1 (arXiv:2508.10893), observed in the official PDF, and the official project's animated scene reconstruction.

## Scientific facts to preserve
The current paper states: "ObjectNav bypasses view selection and MVSplat, using validity-masked Habitat depth to condition CC-STream3R online." A separate tokenizer encodes depth, validity, and confidence. Causal attention reuses historical features. The deployed geometry uses predicted depth, current sensor metric calibration, known simulator poses, and geometric admission. Raw sensor backprojection must not be labelled model reconstruction.

For this qualitative teaser, render RGB-D at archived camera poses in our HM3D scene. Feed only current RGB-D to the existing frozen CC-STream3R provider, keep its historical cache, and run the existing CumulativeZPlusM calibration/admission/merge implementation. This is a scripted camera sequence, NOT an ObjectNav policy rollout or a new benchmark. Display actual accumulated model outputs; keep every rejected frame in provenance. No claim of localization or unseen-surface completion. Camera poses come from the simulator.

## Must not appear
STream3R's example scenes; invented model outputs; repaired or hallucinated furniture; scores; inference-speed claims; navigation-success claims; an offline full-clip prior presented as online; a GT cloud substituted for predictions; an unbounded cache diagram if a bounded window is used.

## Visual design
White publication background, warm amber / teal / blue temporal accents. Static canvas approximately 1520 x 700, full-width paper placement; minimum 22 px secondary text. Filmstrip of actual observations, three increasingly complete point-cloud panels in a common view, compact history-cache cue, a concise RGB-D conditioning label. Dynamic: 1440 x 810 (16:9), current RGB + progressively reconstructed scene, ending with a gentle virtual-camera orbit. No made-up intermediate model inference; cinematic display time explicitly distinct from runtime.

## Authorized workflow deviations
User explicitly approved skipping the third-party API / PaperBanana stage and directly using the STream3R reference with real data. No external image-generation backend used. Real RGB and scientific point rendering are legitimate raster insets inside a native editable vector layout; the zero-raster gate is not applicable and must not be reported passed. No paper changes, Overleaf upload, or original remote file edits. Four measured layout/legibility rounds remain required.
