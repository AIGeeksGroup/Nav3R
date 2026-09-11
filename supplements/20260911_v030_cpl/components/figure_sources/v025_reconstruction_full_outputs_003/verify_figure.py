"""Render and verify full-output hybrid figures, with honest raster exceptions."""
from pathlib import Path
import argparse, base64, hashlib, json, subprocess, sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--round',type=int,required=True);a=ap.parse_args()
out=ROOT/f'round_{a.round:02d}';results={}
for lang in ['en','zh']:
    name='cc_stream3r_full_'+lang
    contract=json.loads((out/(name+'.contract.json')).read_text(encoding='utf-8'))
    audit=json.loads((out/(name+'.audit.json')).read_text(encoding='utf-8'))
    root=ET.parse(out/(name+'.svg')).getroot();nodes=list(root.iter())
    ids=[n.get('id') for n in nodes if n.get('id')];assert len(ids)==len(set(ids))
    imgs=[n for n in nodes if n.tag.endswith('}image')]
    assert len(imgs)==17 and contract['missing_placeholders']==0
    assert len(contract['original_slots_unchanged'])==17
    assert contract['source_archive_exact_reproduced']
    assert contract['native_camera_frustums']==7
    errors=list(audit['errors'])
    for image in audit['raster_regions']:
        x,y,w,h=image['bbox']
        for t in audit['labels']:
            if min(x+w,t['x1'])>max(x,t['x0'])+1 and min(y+h,t['y1'])>max(y,t['y0'])+1:
                errors.append(['image_text_overlap',image['id'],t['text']])
    for img in imgs:
        expected=contract['original_slots_unchanged'][img.get('id')]
        actual={k:float(img.get({'w':'width','h':'height'}.get(k,k))) for k in ['x','y','w','h']}
        assert expected==actual
        sha=hashlib.sha256(base64.b64decode(img.get('href').split(',',1)[1])).hexdigest()
        record=next(r for r in contract['records'] if r['id']==img.get('id'))
        assert record['sha256']==sha
    pdf=PdfReader(out/(name+'.pdf'));assert len(pdf.pages)==1
    txt=pdf.pages[0].extract_text();assert not any(x in txt for x in ['Not saved','未归档'])
    (out/(name+'.text.txt')).write_text(txt,encoding='utf-8')
    fonts=[]
    for ref in pdf.pages[0]['/Resources']['/Font'].values():
        f=ref.get_object();desc=f['/FontDescriptor'].get_object()
        assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3']) and '/ToUnicode' in f
        fonts.append(str(f['/BaseFont']))
    raw=None
    if lang=='en':
        script=ROOT.parents[3]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'
        proc=subprocess.run([sys.executable,str(script),str(out/(name+'.svg')),'--json',str(out/'suite_audit.json')],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (out/'suite_stdout.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
        raw=json.loads((out/'suite_audit.json').read_text(encoding='utf-8'))
        errors += [e for e in raw['errors'] if e['code'] not in ('forbidden_element','data_uri')]
    for width,suffix in [(1620,''),(850,'_small')]:
        subprocess.run(['pdftoppm','-scale-to',str(width),'-png','-singlefile',str(out/(name+'.pdf')),str(out/(name+suffix))],check=True,capture_output=True)
    results[lang]={'errors':errors,'live_text':audit['text_count'],'native_structure':audit['native_structure_count'],
                   'font_floor_pt':audit['minimum_font_pt'],'embedded_fonts_with_unicode':fonts,
                   'image_slots':17,'actual_confidence_images':6,'native_camera_frustums':7,
                   'strict_pure_vector_suite_ok':None if raw is None else raw['ok'],
                   'raster_exception':'17 author-approved local photo/scientific-render insets; not pure vector',
                   'suite_warnings':None if raw is None else raw['warnings']}
    prior=ROOT.parent/'v025_reconstruction_faithful_001/review'/('faithful_kitchen_'+lang+'.png')
    old=np.asarray(Image.open(prior).convert('RGB'));new=np.asarray(Image.open(out/(name+'.png')).convert('RGB'))
    assert old.shape==new.shape
    keep=np.ones(old.shape[:2],bool)
    for b in contract['original_slots_unchanged'].values():
        x,y,w,h=[b[k] for k in ['x','y','w','h']]
        keep[max(0,int(y)-3):int(y+h)+4,max(0,int(x)-3):int(x+w)+4]=False
    keep[945:]=False
    diff=np.abs(old.astype(int)-new.astype(int)).max(-1)
    results[lang]['locked_layout_pixel_comparison']={'compared':int(keep.sum()),'changed_over_2':int(((diff>2)&keep).sum())}
    if ((diff>2)&keep).any():errors.append('Pixel changes outside authorized local insets/footer')
    if a.round>1:
        last=ROOT/f'round_{a.round-1:02d}'/(name+'.png')
        if last.exists():results[lang]['same_png_as_previous_round']=hashlib.sha256(last.read_bytes()).hexdigest()==hashlib.sha256((out/(name+'.png')).read_bytes()).hexdigest()
(out/'verification.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:{'errors':v['errors'],'layout':v['locked_layout_pixel_comparison']} for k,v in results.items()},ensure_ascii=False))
if any(v['errors'] for v in results.values()):sys.exit(1)
