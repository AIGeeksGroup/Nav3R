# Reconstruction facade: author-review candidates

## Reader question and role
How does a geometric hint condition an RGB reconstruction stream while causal attention and a growing cache preserve its streaming organization?

## Caption intent
Existing v025 caption, unchanged in the manuscripts:
“CC-STream3R conditions causal reconstruction on geometric hints. (a) Hints come from frozen MVSplat on reconstruction benchmarks or masked sensor depth in online ObjectNav. (b) A separate hint embedding modulates frozen RGB patch tokens with confidence and validity. (c) Shared causal blocks carry memory across observations and predict global/local XYZ and confidence. Point maps are schematic, not measured outputs.”

This caption needs replacing only after figure approval. The current implementation exposes world XYZ/confidence and depth/confidence, not a separate local XYZ head. Both candidates label the local branch as depth. Camera prediction exists but is not expanded in this reconstruction overview.

## Scientific facts to preserve
- Frozen RGB ViT embedding precedes the additive hint injection (`streamaggregator.py`, 375-536).
- Separate hint PatchEmbed and LayerNorm; valid-only pooled confidence scales hints, then the tanh scalar gate controls addition. Special camera/register tokens are concatenated afterwards.
- Current Phase3X freezes backbone and local correction, trains the hint path and camera/depth heads; do not copy the old camera/register-token flame marks.
- Frame self attention and causal cross-frame attention share weights through time; the KV cache accumulates earlier view content.
- Offline reconstruction prior: overlap-aware pair selection and frozen MVSplat projection to depth/validity/confidence. Online ObjectNav: sensor depth with validity support, bypassing MVSplat and pair selection.
- The three illustrated rows are selected stream steps, not a new experiment or a full description of all transformer layers.

## Must not appear
- Fabricated confidence heatmaps, invented camera intrinsics/frustums, invented CC outputs, or claims of a held-out qualitative comparison.
- A two-frame subset of a five-frame prior-conditioned archive labelled as a separately evaluated causal two-view run.
- A claim that the kitchen images are current CC-STream3R predictions.
- A claim that embedded photographs or photo-internal patch grids/frustums are native vector.

## Visual design
- Preserve the original PNG's three RGB frames, encoder wedges, time-colored tokens, attention loops, memory strips, per-frame global/local branches, two large textured reconstruction panels.
- Canvas 1620 x 1000; 22 px body, 23-26 px labels, 29 px title, Times New Roman / SimSun; physical figure width 504 pt.
- Geometric hints in a compact blue inset below the backbone, not a dominating separate pipeline.
- Native architecture paths/shapes/live text; tightly bounded raster scene/photo regions expressly approved by the author.

## Skill adaptations and approval gate
The author supplied and selected the original PNG; no PaperBanana candidate generation is needed. The explicit native-structure + local-photo request overrides the vectorizer's whole-raster hybrid default and the native-SVG skill's no-image default. DrawAI/SAM/OCR were not run and no automated DrawAI/PaperBanana success is claimed. Manual region reading and native scene-graph reconstruction are used, with retained repair rounds, the suite audit, additional raster-aware checks, and PDF render review. Suite no-image errors are retained in reports, not disguised as a strict all-vector PASS.

Only standalone candidate figures are produced. Do not change v025 manuscript sources, PDFs, packages, or Overleaf before author approval.
