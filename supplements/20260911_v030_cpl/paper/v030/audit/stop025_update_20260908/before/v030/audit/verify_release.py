from pathlib import Path
import sys,json,hashlib,re,shutil,subprocess,difflib,collections,os
import xml.etree.ElementTree as ET
from pypdf import PdfReader
from PIL import Image,ImageDraw
sys.path.insert(0,'D:/Desktop/Nav3R/tools/pikepdf_runtime')
import pikepdf

V=Path(__file__).resolve().parents[2]
A=V/'v030/audit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def content(p):
 c=p.get('/Contents')
 if isinstance(c,pikepdf.Stream):return c.read_bytes()
 return b''.join(x.read_bytes() for x in c) if c else b''
def image_streams(pdf):
 out=[]
 for o in pdf.objects:
  if isinstance(o,pikepdf.Stream) and o.get('/Subtype')=='/Image':
   try:b=o.read_bytes()
   except pikepdf.PdfError:b=o.read_raw_bytes()
   out.append((int(o['/Width']),int(o['/Height']),hashlib.sha256(b).hexdigest()))
 return sorted(out)
def fonts(pdf):
 rows=[]
 for o in pdf.objects:
  if isinstance(o,pikepdf.Dictionary) and o.get('/Type')=='/Font':
   assert o.get('/Subtype')!='/Type3'
   if o.get('/Subtype')=='/Type0':continue
   d=o.get('/FontDescriptor');assert d and any(k in d for k in ['/FontFile','/FontFile2','/FontFile3'])
   rows.append(str(o.get('/BaseFont')))
 return sorted(set(rows))
def tables(s):
 out={}
 for b in re.findall(r'\\begin\{table\*?\}.*?\\end\{table\*?\}',s,re.S):
  label=re.search(r'\\label\{([^}]+)\}',b)[1]
  out[label]=re.search(r'\\begin\{tabularx?\}.*?\\end\{tabularx?\}',b,re.S)[0]
 return out
def svg_values(p):return {e.attrib['id']:e.text for e in ET.parse(p).getroot().iter() if e.attrib.get('id','').startswith('value-')}
def texts(p):return [(q.extract_text() or '') for q in PdfReader(p).pages]
def render(pdf,out):
 out.mkdir(parents=True,exist_ok=True)
 subprocess.run(['pdftoppm','-r','105','-png',str(pdf),str(out/'page')],check=True,capture_output=True)
 return sorted(out.glob('page-*.png'))

protected=json.loads((A/'v029_protected_hashes.json').read_text())
for rel,d in protected.items():assert sha(V/rel)==d,rel
summary={'version':'v030','protected_v029_files':len(protected),'languages':{},'verification_scope':'Two-round independent paper review; local implementation/data provenance; bilingual numeric and source checks; final PDF rendering and clean rebuild.'}
for name,stem,expected in [('v030','root',8),('v030_zh_literal_review','root_zh_literal',7)]:
 r=V/name;b=V/name.replace('v030','v029');a=r/'audit'
 report=a/'release_verification.json'
 if report.exists():
  saved=json.loads(report.read_text(encoding='utf-8'))
  if saved['tex_sha256']==sha(r/(stem+'.tex')) and saved['pdf_sha256']==sha(r/(stem+'.pdf')):
   summary['languages'][name]=saved;print(name,'unchanged verified artifact reused');continue
 old=(b/(stem+'.tex')).read_text(encoding='utf-8');new=(r/(stem+'.tex')).read_text(encoding='utf-8')
 assert tables(old)==tables(new) and len(tables(new))==4
 for pattern in [r'\\begin\{equation\}.*?\\end\{equation\}',r'\\begin\{align\}.*?\\end\{align\}']:
  assert re.findall(pattern,old,re.S)==re.findall(pattern,new,re.S)
 assert collections.Counter(re.findall(r'\\cite\{[^}]+\}',old))==collections.Counter(re.findall(r'\\cite\{[^}]+\}',new))
 assert old.split('\\begin{abstract}')[0].replace('v029','v030')==new.split('\\begin{abstract}')[0]
 for rel in ['ieeeconf.cls','IEEEtran.bst','TEMPLATE_PROVENANCE.json','figures/teaser.pdf','figures/reconstruction.pdf','figures/reconstruction.svg']:
  if (b/rel).exists():assert sha(b/rel)==sha(r/rel),rel
 assert svg_values(b/'figures/mechanism_comparison.svg')==svg_values(r/'figures/mechanism_comparison.svg')
 assert len(svg_values(r/'figures/mechanism_comparison.svg'))==44
 assert '[-0.41,4.46]' in new and '701' not in new and '216' not in new
 log=(r/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
 assert not re.search(r'Overfull|undefined references|Citation .* undefined|Reference .* undefined|Missing character:|Fatal error',log,re.I)
 for fig in ['navigation_interface','mechanism_comparison']:
  with pikepdf.open(r/'figures'/(fig+'.pdf')) as p:
   assert len(p.pages)==1 and not image_streams(p);ff=fonts(p);assert ff
  metrics=json.loads((r/'figures'/(fig+'.metrics.json')).read_text(encoding='utf-8'))
  assert not metrics['errors'] and metrics['min_font_pt']>=8
 raw=a/'unoptimized_compiled.pdf';shutil.copy2(r/(stem+'.pdf'),raw)
 with pikepdf.open(raw) as p:
  assert len(p.pages)==expected,(name,len(p.pages))
  old_contents=[content(x) for x in p.pages];old_images=image_streams(p)
  for key in list(p.docinfo.keys()):del p.docinfo[key]
  p.save(r/(stem+'.pdf'),force_version='1.4',object_stream_mode=pikepdf.ObjectStreamMode.disable,compress_streams=True,recompress_flate=True,linearize=True)
 with pikepdf.open(r/(stem+'.pdf')) as p:
  assert p.pdf_version=='1.4' and p.is_linearized
  assert [content(x) for x in p.pages]==old_contents and image_streams(p)==old_images
  assert all(list(x.MediaBox)==[0,0,612,792] for x in p.pages)
  assert all(not x.get('/Annots') for x in p.pages)
  used_fonts=fonts(p)
 final_text=texts(r/(stem+'.pdf'));assert len(final_text)==expected
 (a/'final_extracted.txt').write_text('\n'.join(f'\nPAGE {i+1}\n'+t for i,t in enumerate(final_text)),encoding='utf-8')
 pages=render(r/(stem+'.pdf'),a/'final_pages')
 sheet=Image.new('RGB',(1960,1300),'#E8E8E8')
 for i,p in enumerate(pages):
  im=Image.open(p);im.thumbnail((490,650));sheet.paste(im,((i%4)*490,(i//4)*650))
 sheet.save(a/'contact_final.png')
 # A fresh minimal source build ensures no old aux or staging dependencies.
 clean=a/'clean_build';clean.mkdir(exist_ok=False)
 for rel in [stem+'.tex','nav3r_references.bib','ieeeconf.cls','IEEEtran.bst']:shutil.copy2(r/rel,clean/rel)
 (clean/'figures').mkdir()
 for p in (r/'figures').glob('*.pdf'):shutil.copy2(p,clean/'figures'/p.name)
 env=dict(os.environ,TECTONIC_CACHE_DIR='D:/Desktop/Nav3R/tools/tectonic/cache')
 run=subprocess.run(['D:/Desktop/Nav3R/tools/tectonic/bin/tectonic.exe','-X','compile',stem+'.tex','--keep-logs','--keep-intermediates'],cwd=clean,env=env,capture_output=True)
 (a/'clean_build_stdout.txt').write_bytes(run.stdout+run.stderr);assert run.returncode==0
 assert texts(clean/(stem+'.pdf'))==final_text
 fresh=render(clean/(stem+'.pdf'),clean/'rendered')
 assert len(fresh)==len(pages)
 for x,y in zip(pages,fresh):assert Image.open(x).tobytes()==Image.open(y).tobytes(),(x,y)
 (a/'source_diff_from_v029.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=b.name+'/'+stem+'.tex',tofile=name+'/'+stem+'.tex')),encoding='utf-8')
 bb_old=(b/'nav3r_references.bib').read_text(encoding='utf-8');bb_new=(r/'nav3r_references.bib').read_text(encoding='utf-8')
 (a/'bibliography_diff_from_v029.patch').write_text(''.join(difflib.unified_diff(bb_old.splitlines(True),bb_new.splitlines(True),fromfile='v029/references.bib',tofile='v030/references.bib')),encoding='utf-8')
 aux=(r/(stem+'.aux')).read_text(encoding='utf-8')
 label_pages={m[0]:int(m[2]) for m in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{(\d+)\}',aux)}
 result={'pages':expected,'label_pages':label_pages,'pdf_sha256':sha(r/(stem+'.pdf')),'tex_sha256':sha(r/(stem+'.tex')),'table_bodies_unchanged':True,'displayed_equations_unchanged':True,'citations_unchanged':True,'first_two_figure_assets_unchanged':True,'all_44_mechanism_values_unchanged':True,'pdf_version':'1.4','all_fonts_embedded':True,'no_type3_fonts':True,'native_last_two_figures_without_raster':True,'figure_min_font_pt':8.064,'no_overfull_or_missing_glyphs_or_unresolved_references':True,'clean_build_identical_text_and_all_page_pixels':True,'lossless_pdf_content_and_image_streams':True,'fonts':used_fonts}
 (a/'release_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 summary['languages'][name]=result
 print(name,expected,'pages; source/data/font/clean-build checks passed')
for rel,d in protected.items():assert sha(V/rel)==d,rel
(A/'bilingual_verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
