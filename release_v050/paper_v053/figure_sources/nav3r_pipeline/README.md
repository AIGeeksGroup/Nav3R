# v052 pipeline (Figure 2 of paper v052)

Copied from `nav3r_pipeline_v046_p1`. Rebuilding the v046 script with reportlab 5.0.1 reproduces the v046 PDF content stream and all 16 image objects byte for byte, so every difference below is intentional.

Changes, all in panel (c) and the panel (b) crop, to match the method text of v052:
- The dashed q_k box was a fixed 1.1 x 0.9 x 1.1 m box drawn around a frozen MTU3D candidate, not a real proposal. Removed; the crop shows retained memory points only.
- "Frozen layers 1-3" -> "Frozen MTU3D policy (all layers)"; nothing is injected between layers.
- "Baseline (unmodified h_i)" -> "Frozen heads (Decision, Ground)"; "Frozen layers 4+ / Self-Attn -> Heads" -> "Frozen outputs: Decision d0, Ground l0".
- "Baseline Ground" / "Ground logits (base) b_i" -> "Top object logit l*" and "Platt calibration P(l*)", with an arrow into the gate; gate label "q > P(b_i)" -> "q > P(l*)" as in Eq. (6).
- The frozen outputs feed the rejection branch directly; "else y-hat = baseline" -> "else frozen l0, d0".
Panels (a), (b) apart from the q_k box, the header strip, legend and all bitmaps are unchanged.
Built with reportlab 5.0.1 in a scratch venv. Layout audit: 115 texts, 19 bitmaps, no overlaps, no connector-text crossings, no missing glyphs.
