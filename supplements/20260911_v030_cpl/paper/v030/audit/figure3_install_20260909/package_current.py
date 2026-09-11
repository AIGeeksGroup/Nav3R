"""Package the current approved Figure 3 release, with current source hashes."""
from pathlib import Path
import hashlib,json,re,zipfile
HERE=Path(__file__).resolve().parent;V=HERE.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
report=json.loads((HERE/'verification.json').read_text(encoding='utf-8'))
for ver,stem in [('v030','root'),('v030_zh_literal_review','root_zh_literal')]:
 r=report['languages'][ver]
 assert sha(V/ver/(stem+'.tex'))==r['tex_sha256']
 assert sha(V/ver/(stem+'.pdf'))==r['pdf_sha256']
 assert r['all_relevant_pages_visually_reviewed']
basefile=HERE/'package_base_entries.json'
if not basefile.exists():
 with zipfile.ZipFile(HERE/'before/Nav3R_v030_bilingual_sources.zip') as z:
  base=[n for n in z.namelist() if n!='SOURCE_MANIFEST.json']
 basefile.write_text(json.dumps(base,indent=2))
else:base=json.loads(basefile.read_text())
names=set(base)
for p in (V/'v030/figure_source/navigation_refined').rglob('*'):
 if p.is_file() and '__pycache__' not in str(p):names.add(p.relative_to(V).as_posix())
for p in [V/'v030/FIGURE3_REPLACEMENT_20260909.md',V/'v030/audit/CURRENT_REVISION.json']:
 names.add(p.relative_to(V).as_posix())
for name in ['verification.json','installed_assets.json','before_hashes.json','v030_caption.patch','v030_zh_literal_review_caption.patch','verify_install.py','package_current.py','package_base_entries.json']:
 names.add((HERE/name).relative_to(V).as_posix())
assert all((V/n).is_file() for n in names)
for ver,stem in [('v030','root'),('v030_zh_literal_review','root_zh_literal')]:
 tex=(V/ver/(stem+'.tex')).read_text(encoding='utf-8')
 for graphic in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',tex):assert ver+'/'+graphic in names
manifest={'version':'v030','date':'2026-09-09','revision':'User-approved refined Figure 3 replacement',
 'current_verification':'v030/audit/figure3_install_20260909/verification.json',
 'pages':{k:x['pages'] for k,x in report['languages'].items()},
 'main_pdfs_delivered_separately':True,
 'historical_audits':'Older dated audits remain historical; CURRENT_REVISION.json identifies current validation.',
 'files':{n:{'sha256':sha(V/n),'bytes':(V/n).stat().st_size} for n in sorted(names)}}
out=V/'Nav3R_v030_bilingual_sources.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for n in sorted(names):z.write(V/n,n)
 z.writestr('SOURCE_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None
 for n in names:assert z.read(n)==(V/n).read_bytes(),n
print(json.dumps({'archive':str(out),'bytes':out.stat().st_size,'entries':len(names)+1,'sha256':sha(out),'entries_match_current_source':True},indent=2))
