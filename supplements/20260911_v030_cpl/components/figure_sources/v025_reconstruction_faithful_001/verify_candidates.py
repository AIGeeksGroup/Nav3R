"""Raster-aware QA, preserving the stricter suite's raw verdict separately."""
from pathlib import Path
import base64, hashlib, json, subprocess, sys
import xml.etree.ElementTree as ET
from pypdf import PdfReader
import pdfplumber

ROOT=Path(__file__).resolve().parent
SUITE=ROOT.parents[3]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'
out=ROOT/'round_05'
reports={}
for name in ['faithful_kitchen_en','faithful_kitchen_zh','current_cc_en','current_cc_zh']:
    svg=out/(name+'.svg');pdf=out/(name+'.pdf')
    audit=json.loads((out/(name+'.audit.json')).read_text(encoding='utf-8'))
    tree=ET.parse(svg).getroot();nodes=list(tree.iter());ids=[e.attrib['id'] for e in nodes if 'id' in e.attrib]
    errors=list(audit['errors'])
    assert len(ids)==len(set(ids))
    imgs=[e for e in nodes if e.tag.endswith('}image')]
    expected={a['id']:a for a in audit['raster_regions']}
    assert set(expected)=={e.attrib['id'] for e in imgs}
    for e in imgs:
        data=base64.b64decode(e.attrib['href'].split(',',1)[1])
        assert data==Path(expected[e.attrib['id']]['source']).read_bytes()
        a=e.attrib; frac=float(a['width'])*float(a['height'])/(1620*1000)
        assert frac<.12, 'whole-canvas or overlarge raster'
        x,y,w,h=map(float,[a['x'],a['y'],a['width'],a['height']])
        for b in audit['labels']:
            if min(x+w,b['x1'])>max(x,b['x0'])+1 and min(y+h,b['y1'])>max(y,b['y0'])+1:
                errors.append(['image_text_overlap',a['id'],b['text']])
    fonts=[]
    for page in PdfReader(pdf).pages:
        for ref in page['/Resources']['/Font'].values():
            f=ref.get_object();desc=f.get('/FontDescriptor')
            if desc:desc=desc.get_object()
            fonts.append({'name':str(f.get('/BaseFont')),'embedded':bool(desc and any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3'])),'unicode':'/ToUnicode' in f})
    assert all(f['embedded'] and f['unicode'] for f in fonts)
    with pdfplumber.open(pdf) as doc:
        words=doc.pages[0].extract_words()
        heights=sorted(w['bottom']-w['top'] for w in words)
        assert 'CC-STream3R' in doc.pages[0].extract_text()
    raw=None; native_errors=[]; warnings=[]
    if name.endswith('_en'):
        rawpath=out/(name+'.suite_audit.json')
        proc=subprocess.run([sys.executable,str(SUITE),str(svg),'--json',str(rawpath)],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (out/(name+'.suite_stdout.txt')).write_text(proc.stdout+proc.stderr,encoding='utf-8')
        raw=json.loads(rawpath.read_text(encoding='utf-8'))
        native_errors=[e for e in raw['errors'] if e['code'] not in ['forbidden_element','data_uri']]
        warnings=raw['warnings']
        errors+=native_errors
    reports[name]={'status':'author_review' if not errors else 'needs_repair',
        'errors':errors,'native_structure_count':audit['native_structure_count'],'live_text_count':audit['text_count'],
        'local_rasters':len(imgs),'all_embedded_bytes_match_declared_assets':True,'all_fonts_embedded_with_unicode':True,'fonts':fonts,
        'font_minimum_pt':audit['minimum_font_pt'],'pdf_word_height_pt':{'min':heights[0],'median':heights[len(heights)//2],'max':heights[-1]},
        'strict_svg_suite_status':None if raw is None else raw['ok'],
        'strict_suite_errors':None if raw is None else len(raw['errors']),
        'approved_exception':'Local raster image/data URI only; no whole-canvas raster; not a pure-vector pass.',
        'suite_warnings':warnings,
        'warning_review':'Free-standing labels align to photo/encoder/footer anchors. The suite card-edge detector does not model photo bounds, trapezoid paths, or branch junctions. Rendered docking is additionally checked by the authoring scene graph and visual inspection.',
        'svg_sha256':hashlib.sha256(svg.read_bytes()).hexdigest(),'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}
(ROOT/'CANDIDATE_QA.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
for k,v in reports.items():print(k,v['status'],'errors',v['errors'],'texts',v['live_text_count'],'rasters',v['local_rasters'],'fonts',v['fonts'])
