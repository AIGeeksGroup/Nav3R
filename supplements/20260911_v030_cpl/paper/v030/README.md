# Nav3R v030 — English manuscript and bilingual source release

**Latest revision, 2026-09-09:** Figure 3 now uses the user-approved `v030_fig3_refined_20260909` real-case diagram, with the corresponding Chinese figure. Only Figure 3 and its caption changed in the manuscripts; all other body text, equations, tables, data and figure assets are unchanged. Figure 3 remains on page 4 in both languages. The taller figure causes pagination to increase to **9 English pages and 8 Chinese pages**, including references. See [Figure 3 replacement](FIGURE3_REPLACEMENT_20260909.md).

**Latest revision, 2026-09-08:** Figure 4 has been refined using four published ICRA papers as design references: continuous baseline guides, lighter grouping, aligned values, distinct marker shapes and a graphical legend. Only Figure 4 and its caption change (English page 7; Chinese page 6); all 44 values and plotted positions are preserved. See [Figure 4 improvements and reference study](FIGURE4_IMPROVEMENTS_20260908.md).

**Earlier update, 2026-09-08:** Figure 4 and its mechanism analysis now require STOP at 0.25m, using the supplied reanalysis and matched episode-weighted scene-cluster intervals. Only PTv3-zero changes two plot values (36.36% StopSR; 8.72% StopSPL). See [STOP update](STOP_UPDATE_20260908.md). `audit/mechanism_provenance/` preserves the historical endpoint audit; current evidence is in `audit/stop025_update_20260908/`.

English final: `root.pdf` (9 pages including references). Chinese review version: `../v030_zh_literal_review/root_zh_literal.pdf` (8 pages). Both are based on v029. Earlier page-specific reviews describe their dated revisions; current Figure 3 and pagination verification is in `audit/figure3_install_20260909/verification.json`.

## Compile

Run from the appropriate language folder, with Tectonic and the required fonts available:

```powershell
tectonic -X compile root.tex
```

For Chinese, run `tectonic -X compile root_zh_literal.tex` from the sibling Chinese folder. Both were tested with the bundled Windows Tectonic; Times New Roman is used in the English source, and the Chinese source additionally uses SimSun / Microsoft YaHei. XeLaTeX + BibTeX can also process this source structure but was not the independently verified release build. Keep the bundled `ieeeconf.cls`, `IEEEtran.bst`, bibliography and `figures/` together.

## Editable figures and data

Figures 1 and 2 retain v029 assets. Figures 3 and 4 are supplied as native editable SVG and font-embedded PDF. Regenerate the latter with Python + ReportLab on Windows:

```powershell
python figure_source/draw_figures.py --round regenerated
```

The generator expects both language folders to remain siblings and reads `results.facts.json` in this folder. It uses `C:/Windows/Fonts/times.ttf`, `timesbd.ttf` and `simsun.ttc`; adapt font paths for other platforms. Figure 3 now restores the exact approved masters from `figure_source/navigation_refined/`; Figure 4 is drawn from the data. Use `--figure navigation` or `--figure mechanism` to select one. The approved Figure 3's native builder and measured raster assets are included in the master folder. Rebuilding the paper does not require regenerating figures.

## Package and verification

`../Nav3R_v030_bilingual_sources.zip` contains both language sources, all figure PDFs/SVGs, compiled bibliography files, the figure generator, release notes and compact audit evidence. The two final manuscript PDFs are delivered separately. Private reference-paper downloads, page renders and build intermediates are excluded from the source archive.

The source archive includes hashes and build/visual verification. `audit/mechanism_provenance/` records an existing-data reanalysis, not new rollouts. Its extraction script refers to archived project source paths documented there; those large original experiment logs are not duplicated in the paper source archive.
