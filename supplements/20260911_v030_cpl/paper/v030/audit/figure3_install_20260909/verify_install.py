from pathlib import Path
import hashlib,json,re,sys
from pypdf import PdfReader
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent; V=HERE.parents[2];BACK=HERE/'before'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before=json.loads((HERE/'before_hashes.json').read_text());installed=json.loads((HERE/'installed_assets.json').read_text())
changed_allowed=set(installed)
for ver,stem in [('v030','root'),('v030_zh_literal_review','root_zh_literal')]:
 changed_allowed|={str(Path(ver)/(stem+'.tex')),str(Path(ver)/(stem+'.pdf')),str(Path(ver)/'README.md')}
unchanged=[]
for name,h in before.items():
 if name not in changed_allowed:assert sha(V/name)==h,name;unchanged.append(name)
for name,info in installed.items():assert sha(V/name)==info['sha256']==sha(Path(info['source'])),name
report={'date':'2026-09-09','version':'v030','selected_figure':'v030_fig3_refined_20260909',
        'installed_assets_exact_match':True,'protected_unchanged_files':unchanged,
        'scope':'Only Figure 3 and its caption changed in manuscript source; build/release support updated.',
        'figure_1_2_4_unchanged':True,'experiment_data_unchanged':True,
        'source_template_and_margins_unchanged':True,'overleaf_changed':False,'languages':{}}
cap=r'(?<=\\includegraphics\[width=\\textwidth\]\{figures/navigation_interface\.pdf\}\n)\\caption\{[^\n]*\}'
for lang,ver,stem,expected in [('en','v030','root',9),('zh','v030_zh_literal_review','root_zh_literal',8)]:
 d=V/ver;old=(BACK/ver/(stem+'.tex')).read_text(encoding='utf-8');new=(d/(stem+'.tex')).read_text(encoding='utf-8')
 assert re.sub(cap,'CAPTION',old)==re.sub(cap,'CAPTION',new)
 assert len(re.findall(cap,new))==1
 pdf=PdfReader(d/(stem+'.pdf')); prior=PdfReader(BACK/ver/(stem+'.pdf'))
 assert len(pdf.pages)==expected
 assert [p.extract_text() for p in prior.pages[:3]]==[p.extract_text() for p in pdf.pages[:3]]
 aux=(d/(stem+'.aux')).read_text(encoding='utf-8')
 labels={m[0]:int(m[1]) for m in re.findall(r'\\newlabel\{([^}]+)\}\{\{[^}]*\}\{(\d+)\}',aux)}
 assert labels['fig:method_overview']==4
 log=(d/(stem+'.log')).read_text(encoding='utf-8')
 bad=[x for x in log.splitlines() if re.search(r'Overfull|Missing character|There were undefined references|Citation .* undefined|Reference .* undefined|^!',x)]
 assert not bad,bad
 page4=pdf.pages[3].extract_text();assert 'Nav3R' in page4 and 'PTv3' in page4
 fonts=[]
 for pg in pdf.pages:
  for f in pg['/Resources'].get('/Font',{}).values():
   f=f.get_object();assert f.get('/Subtype')!='/Type3'
 report['languages'][ver]={'pages_before':len(prior.pages),'pages':len(pdf.pages),'figure3_page':4,
     'label_pages':labels,'tex_sha256':sha(d/(stem+'.tex')),'pdf_sha256':sha(d/(stem+'.pdf')),
     'body_except_figure3_caption_identical':True,'first_three_pages_text_identical':True,
     'unresolved_references_missing_glyphs_or_overfull_boxes':bad,
     'compiled_successfully':True,'all_relevant_pages_visually_reviewed':False}
 # Contact sheet contains complete pages, preserving full visible page boundaries.
 files=sorted(HERE.glob(lang+'_page-*.png'))
 assert len(files)==expected
 for start in [0,6]:
  group=files[start:start+6]
  if not group:continue
  sheet=Image.new('RGB',(1500,730*((len(group)+2)//3)),'#dce1e6')
  draw=ImageDraw.Draw(sheet); font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
  for k,f in enumerate(group):
   im=Image.open(f).convert('RGB');im.thumbnail((490,690));x=(k%3)*500;y=(k//3)*730
   draw.text((x+12,y+6),f'{lang} page {start+k+1}',font=font,fill='#253341');sheet.paste(im,(x+5,y+31))
  sheet.save(HERE/f'{lang}_overview_{start+1}.png')
(HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'unchanged':len(unchanged),'pages':{k:v['pages'] for k,v in report['languages'].items()}},indent=2))
