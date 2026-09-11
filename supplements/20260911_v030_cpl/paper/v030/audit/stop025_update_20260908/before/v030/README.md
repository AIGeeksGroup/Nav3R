# Nav3R v030 — English manuscript and bilingual source release

English final: `root.pdf` (8 pages including references). Chinese review version: `../v030_zh_literal_review/root_zh_literal.pdf` (7 pages). Both are based on v029. See [page-specific changes](CHANGES_v030.md), [ICRA reference study](ICRA_REFERENCE_NOTES.md), [implementation checks](IMPLEMENTATION_CHECKS.md) and [review closure](logs/5_review.io.md).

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

The generator expects both language folders to remain siblings and reads `results.facts.json` in this folder. It uses `C:/Windows/Fonts/times.ttf`, `timesbd.ttf` and `simsun.ttc`; adapt font paths for other platforms. It rewrites both languages' last two figures and saves an audit snapshot. Rebuilding the paper does not require regenerating figures.

## Package and verification

`../Nav3R_v030_bilingual_sources.zip` contains both language sources, all figure PDFs/SVGs, compiled bibliography files, the figure generator, release notes and compact audit evidence. The two final manuscript PDFs are delivered separately. Private reference-paper downloads, page renders and build intermediates are excluded from the source archive.

The source archive includes hashes and build/visual verification. `audit/mechanism_provenance/` records an existing-data reanalysis, not new rollouts. Its extraction script refers to archived project source paths documented there; those large original experiment logs are not duplicated in the paper source archive.
