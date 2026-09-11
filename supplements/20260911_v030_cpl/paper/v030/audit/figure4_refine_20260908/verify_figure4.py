"""Check the figure-only refinement against the preserved STOP-aware v030."""
from pathlib import Path
import difflib, hashlib, json, re, subprocess
import xml.etree.ElementTree as ET
from PIL import Image, ImageChops

A = Path(__file__).resolve().parent
V = A.parents[2]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def elements(p):
    return list(ET.parse(p).getroot())

def values(es):
    return {e.attrib['id']: e.text for e in es if e.attrib.get('id','').startswith('value-')}

def point_center(e):
    d = e.attrib
    if e.tag.endswith('circle'):
        return float(d['cx']), float(d['cy'])
    if e.tag.endswith('rect'):
        return float(d['x'])+float(d['width'])/2, float(d['y'])+float(d['height'])/2
    xy = [tuple(map(float,p.split(','))) for p in d['points'].split()]
    return sum(x for x,y in xy)/len(xy), sum(y for x,y in xy)/len(xy)

def strip_caption(s):
    return re.sub(r'\\caption\{\\textbf\{(?:Memory interventions test|记忆干预检验)[^\n]+\n','',s)

report = {'revision':'ICRA-referenced Figure 4 presentation refinement','languages':{}}
for name, stem, figure_page in [('v030','root',7), ('v030_zh_literal_review','root_zh_literal',6)]:
    r, b = V/name, A/'before'/name
    old, new = elements(b/'figures/mechanism_comparison.svg'), elements(r/'figures/mechanism_comparison.svg')
    old_values, new_values = values(old), values(new)
    assert old_values == new_values and len(new_values) == 44
    oi = {e.attrib.get('id'):e for e in old}
    ni = {e.attrib.get('id'):e for e in new}
    point_ids = [i.replace('value-','point-',1).removesuffix('-0') for i in old_values]
    for ident in point_ids:
        a, z = point_center(oi[ident]), point_center(ni[ident])
        assert max(abs(x-y) for x,y in zip(a,z)) < 1e-9, (ident,a,z)
    order = {e.attrib.get('id'):i for i,e in enumerate(new)}
    guides = [i for i in order if i and i.startswith(('grid-','baseline-guide-'))]
    assert len(guides) == 16
    assert order['correct-row-background'] < min(order[i] for i in guides)
    assert max(order[i] for i in guides) < min(order[i] for i in point_ids)
    old_tex, new_tex = (b/(stem+'.tex')).read_text(encoding='utf-8'), (r/(stem+'.tex')).read_text(encoding='utf-8')
    assert strip_caption(old_tex) == strip_caption(new_tex)
    for rel in ['figures/teaser.pdf','figures/reconstruction.pdf','figures/navigation_interface.pdf','figures/navigation_interface.svg','figures/navigation_interface.metrics.json','nav3r_references.bib']:
        assert sha(b/rel)==sha(r/rel),rel
    metrics=json.loads((r/'figures/mechanism_comparison.metrics.json').read_text(encoding='utf-8'))
    assert metrics['errors']==[] and metrics['min_font_pt'] >= 8
    old_render = A/'before_pages'/name
    old_render.mkdir(parents=True,exist_ok=True)
    subprocess.run(['pdftoppm','-r','105','-png',str(b/(stem+'.pdf')),str(old_render/'page')],check=True,capture_output=True)
    changes=[]
    old_pages=sorted(old_render.glob('page-*.png'))
    new_pages=sorted((r/'audit/final_pages').glob('page-*.png'))
    assert len(old_pages)==len(new_pages)
    for p,q in zip(old_pages,new_pages):
        if Image.open(p).tobytes()!=Image.open(q).tobytes(): changes.append(int(p.stem.split('-')[-1]))
    assert changes==[figure_page],changes
    (A/(name+'_source_changes.patch')).write_text(''.join(difflib.unified_diff(old_tex.splitlines(True),new_tex.splitlines(True),fromfile='before/'+name,tofile='after/'+name)),encoding='utf-8')
    report['languages'][name]={'all_44_numeric_labels_unchanged':True,'all_44_point_positions_unchanged':True,'all_16_guides_above_background_and_below_markers':True,'manuscript_only_figure4_caption_changed':True,'first_three_figures_and_bibliography_unchanged':True,'page_count_unchanged':len(new_pages),'only_changed_rendered_page':figure_page,'all_other_pages_pixel_identical':True,'text_metric_errors':[],'min_font_pt':metrics['min_font_pt'],'figure_sha256':sha(r/'figures/mechanism_comparison.pdf'),'manuscript_sha256':sha(r/(stem+'.pdf'))}
assert sha(A/'before/v030/results.facts.json')==sha(V/'v030/results.facts.json')
(A/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
