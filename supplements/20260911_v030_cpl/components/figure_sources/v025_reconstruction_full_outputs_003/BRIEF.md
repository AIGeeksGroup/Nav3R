# Full-output reconstruction figure repair

## Reader question and role
Show how CC-STream3R conditions a causal reconstruction stream, using actual matched model outputs in the ICLR-backbone composition.

## Caption intent
Retain the established reconstruction architecture and the original three-frame, four-output-per-frame layout, with two larger accumulated-reconstruction panels. Replace only the missing/derived image payloads with direct predictions from the same five-frame sequence.

## Scientific facts to preserve
- Frozen RGB encoding, separate depth/validity/confidence hint encoding and gating, post-RGB additive conditioning, causal attention and memory.
- Global XYZ and its confidence are the point head's direct outputs; local depth and its confidence are the depth head's direct outputs.
- The offline input_both setting and fixed MVSplat prior reproduce the archived illustration protocol, not online ObjectNav.
- This is a training-scene qualitative illustration, not held-out evidence. Two/five-view panels represent subsets of one five-frame causal-decoder run, not independently inferred online prefixes.

## Must not appear
No fabricated confidence, synthetic replacement scene, hidden crop intended to improve apparent reconstruction, GT geometry substituted for predictions, or claim that this is a new quantitative experiment. No changes to any pre-existing remote files.

## Visual design
Reuse the user's selected original-layout candidate and its 17 exact image slots. Native vector architecture, typography and arrows; explicitly approved local raster photographic and scientific-render insets. This is a Stage-R payload repair, not a fresh image-generation/vectorization run. No new PaperBanana/DrawAI generation is needed.

## Isolation
Fresh remote directory v025_cc_full_export_20260905_003. Entire original filesystem mounted read-only by bubblewrap, except new directory; caches redirected there. Pinned SSH identity, offline inference, no package installs. Source evaluator is instrumented only in Python memory. Hash/mtime verification before and after for original source, weights, archived result, config and scene files. No Overleaf or paper replacement before author review.
