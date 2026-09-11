"""Package the already verified v030 sources; do not modify manuscript assets."""
from pathlib import Path
import hashlib, json, re, zipfile

HERE = Path(__file__).resolve().parent
EN = HERE.parent
VERSIONS = EN.parent
ZH = VERSIONS / 'v030_zh_literal_review'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

verification = json.loads((HERE / 'bilingual_verification.json').read_text(encoding='utf-8'))
visual = {'version': 'v030', 'date': '2026-09-08', 'languages': {},
          'review_method': 'Manual inspection of every final manuscript page, figure-detail inspection, actual Times New Roman/SimSun text metrics, and native-PDF/font checks.',
          'scope': 'No visible text overlap, cropped figures, collisions, unresolved references or broken glyphs found in final pages. Small diagram sketches are explicitly schematic.'}
for folder, stem in [(EN, 'root'), (ZH, 'root_zh_literal')]:
    release = verification['languages'][folder.name]
    assert digest(folder / (stem + '.tex')) == release['tex_sha256']
    assert digest(folder / (stem + '.pdf')) == release['pdf_sha256']
    pages = []
    for page in range(1, release['pages'] + 1):
        p = folder / 'audit' / 'final_pages' / f'page-{page}.png'
        assert p.is_file()
        pages.append({'page': page, 'reviewed': True, 'render_sha256': digest(p)})
    for figure in ['navigation_interface', 'mechanism_comparison']:
        metrics = json.loads((folder / 'figures' / (figure + '.metrics.json')).read_text(encoding='utf-8'))
        assert metrics['errors'] == []
        assert metrics['min_font_pt'] >= 8
    visual['languages'][folder.name] = {'pages': pages, 'final_pdf_sha256': release['pdf_sha256'],
        'actual_font_metric_errors': 0, 'min_design_font_pt': 8.064,
        'all_pages_visually_passed': True, 'native_figure_3_4': True}
visual['revision'] = 'Figure 4 presentation refinement after STOP update, 2026-09-08'
visual['current_revision_validation'] = 'Both changed figure pages and enlarged figures inspected; all other pages pixel-identical to the preserved release. See figure4_refine_20260908/verification.json.'
visual['svg_heuristic_warnings'] = {
    'disposition': 'Original v030 heuristic audits are historical. For this numeric/label update, current actual-font text metrics and final page renders were checked; no new claim of zero heuristic warnings.'}
(HERE / 'visual_review.json').write_text(json.dumps(visual, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

include = []
for folder, stem in [(EN, 'root'), (ZH, 'root_zh_literal')]:
    for name in [stem + '.tex', stem + '.bbl', 'ieeeconf.cls', 'IEEEtran.bst', 'nav3r_references.bib', 'README.md']:
        p = folder / name
        assert p.is_file(), p
        include.append(p)
    for p in sorted((folder / 'figures').iterdir()):
        if p.suffix in {'.pdf', '.svg', '.json'}:
            include.append(p)
    for name in ['release_verification.json', 'source_diff_from_v029.patch', 'bibliography_diff_from_v029.patch']:
        include.append(folder / 'audit' / name)
include += [EN / name for name in ['CHANGES_v030.md', 'STOP_UPDATE_20260908.md', 'FIGURE4_IMPROVEMENTS_20260908.md', 'ICRA_REFERENCE_NOTES.md', 'IMPLEMENTATION_CHECKS.md', 'TEMPLATE_PROVENANCE.json', 'results.facts.json']]
include += [EN / 'figure_source' / 'draw_figures.py', EN / 'logs' / '5_review.io.md']
include += [HERE / name for name in ['bilingual_verification.json', 'visual_review.json', 'figure_brief_and_style.json', 'bibliography_corrections.json', 'editorial_changes.json', 'concision_changes.json', 'package_release.py']]
include += sorted(p for p in (HERE / 'mechanism_provenance').iterdir() if p.is_file() and p.suffix in {'.md', '.json', '.py'})
include += sorted(p for p in (HERE / 'stop025_update_20260908').iterdir() if p.is_file() and p.suffix in {'.md', '.json', '.py', '.patch'} and p.name!='before_sha256.json')
include += sorted(p for p in (HERE / 'figure4_refine_20260908').iterdir() if p.is_file() and p.suffix in {'.md', '.json', '.py', '.patch'} and p.name!='before_sha256.json')
include.append(HERE / 'verify_release.py')
include = sorted(set(include))
assert all(p.is_file() for p in include)
names = {p.relative_to(VERSIONS).as_posix(): p for p in include}
assert not any('/references/' in n or '/clean_build/' in n or '/final_pages/' in n for n in names)
for folder, stem in [(EN, 'root'), (ZH, 'root_zh_literal')]:
    tex = (folder / (stem + '.tex')).read_text(encoding='utf-8')
    for ref in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex):
        assert (folder.name + '/' + ref) in names, ref
    for bib in re.findall(r'\\bibliography\{([^}]+)\}', tex):
        for ref in bib.split(','):
            assert (folder.name + '/' + ref + '.bib') in names, ref

manifest = {'version': 'v030', 'revision': 'Figure 4 presentation refinement after STOP update', 'date': '2026-09-08',
            'scope': 'Bilingual compilable source release; main PDFs delivered separately. No external-paper downloads or intermediate page renders.',
            'files': {n: {'sha256': digest(p), 'bytes': p.stat().st_size} for n, p in names.items()}}
archive = VERSIONS / 'Nav3R_v030_bilingual_sources.zip'
if archive.exists():
    # User explicitly requested overwriting v030; preserve the verified old release.
    backup = HERE / 'figure4_refine_20260908/before' / archive.name
    hashes = json.loads((HERE / 'figure4_refine_20260908/before_sha256.json').read_text(encoding='utf-8'))
    assert backup.is_file() and digest(backup)==hashes[archive.name]
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for name, p in names.items():
        z.write(p, name)
    z.writestr('SOURCE_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert set(z.namelist()) == set(names) | {'SOURCE_MANIFEST.json'}
    for n, p in names.items():
        assert z.read(n) == p.read_bytes(), n
report = {'version': 'v030', 'archive': str(archive), 'sha256': digest(archive),
          'bytes': archive.stat().st_size, 'entries': len(names) + 1,
          'crc_all_passed': True, 'every_entry_matches_source_bytes': True,
          'all_tex_graphics_and_bibliographies_present': True,
          'external_paper_downloads_excluded': True, 'main_pdfs_delivered_separately': True}
(HERE / 'package_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
