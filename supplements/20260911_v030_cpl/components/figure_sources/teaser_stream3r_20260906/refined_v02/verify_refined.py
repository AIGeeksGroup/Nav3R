"""Acceptance for the explicitly authorized hybrid teaser, not a pure SVG pass."""
from pathlib import Path
import base64, hashlib, importlib.util, json, shutil, subprocess, sys
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pdfplumber
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT.parent;DATA=SOURCE/'data';FINAL=ROOT/'round_04';OUT=ROOT/'deliverables'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    spec=importlib.util.spec_from_file_location('render_code',ROOT/'build_refined.py')
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    assert all(np.allclose(np.linalg.det(b.basis(a,e)),1) for a,e in [(0,0),(90,30),(270,18),(284,24)])
    q=np.array([[0,0,1],[0,0,-1]])@b.basis(0,0).T
    assert q[0,2]<q[1,2] # +Z camera: point at +Z must win the nearest-depth test.
    provenance=json.loads((DATA/'inference.json').read_text())
    rejects=[];inputs=[]
    for row in provenance['rows']:
        i=row['index'];p=DATA/'predictions'/f'cloud_{i:03d}.npz'
        with np.load(p) as d:
            assert len(d['points'])==row['points'] and np.isfinite(d['points']).all()
            if not row['accepted']:
                with np.load(DATA/'predictions'/f'cloud_{i-1:03d}.npz') as prev:assert all(np.array_equal(d[k],prev[k]) for k in d.files)
                rejects.append(i+1)
        inputs.append({'file':str(p),'sha256':sha(p)})
    assert rejects==[4,9,22,23,24,32]
    source_check=json.loads((DATA/'source_before.json').read_text())==json.loads((DATA/'source_after.json').read_text())
    assert source_check
    xml=ET.parse(FINAL/'nav3r_teaser_refined.svg').getroot();ns={'s':'http://www.w3.org/2000/svg'}
    ids=[e.get('id') for e in xml.iter() if e.get('id')];assert len(ids)==len(set(ids))
    imgs=xml.findall('.//s:image',ns);assert len(imgs)==9
    embedded=[]
    for el in imgs:
        ident=el.get('id');idx=int(ident.rsplit('-',1)[-1])
        p=DATA/'observations'/f'rgb_{idx-1:03d}.png' if ident.startswith('observation') else FINAL/'assets'/f'cloud_{idx}.png'
        raw=base64.b64decode(el.get('href').split(',',1)[1]);assert hashlib.sha256(raw).hexdigest()==sha(p)
        embedded.append({'id':ident,'sha256':sha(p)})
    assert not xml.findall('.//s:script',ns)
    native=json.loads((FINAL/'nav3r_teaser_refined.audit.json').read_text());assert not native['errors']
    skill=json.loads((FINAL/'skill_audit.json').read_text());assert all(e['code'] in ['forbidden_element','data_uri'] for e in skill['errors'])
    records=json.loads((FINAL/'render_manifest.json').read_text())
    assert all(r['input_points']==r['projected_in_view'] for r in records)
    scales=[r['scale'] for r in records];assert max(scales)-min(scales)<1e-8
    reader=PdfReader(FINAL/'nav3r_teaser_refined.pdf');assert len(reader.pages)==1
    fonts=[]
    for ref in reader.pages[0]['/Resources']['/Font'].get_object().values():
        f=ref.get_object();desc=f['/FontDescriptor'].get_object()
        assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3']) and '/ToUnicode' in f
        assert '+' in str(f['/BaseFont']);fonts.append(str(f['/BaseFont']))
    with pdfplumber.open(FINAL/'nav3r_teaser_refined.pdf') as pdf:
        page=pdf.pages[0];sizes=[c['size'] for c in page.chars if c['text'].strip()]
        assert min(sizes)>7.2 and abs(page.width-504)<.001
        assert all(c['x0']>=0 and c['x1']<=page.width and c['top']>=0 and c['bottom']<=page.height for c in page.chars)
        text=page.extract_text()
    fresh=ROOT/'fresh_build/round_04'
    for suffix in ['', '_column','_print']:
        assert sha(FINAL/f'nav3r_teaser_refined{suffix}.png')==sha(fresh/f'nav3r_teaser_refined{suffix}.png')
    assert len(PdfReader(fresh/'nav3r_teaser_refined.pdf').pages)==1
    # Compare same-engine text, rather than treating differing whitespace as a pass.
    assert reader.pages[0].extract_text()==PdfReader(fresh/'nav3r_teaser_refined.pdf').pages[0].extract_text()
    for ext in ['pdf','svg','png']:shutil.copy2(FINAL/f'nav3r_teaser_refined.{ext}',OUT/f'nav3r_teaser_refined.{ext}')
    anim=json.loads((ROOT/'animation_manifest.json').read_text());assert anim['fps']==30 and anim['resolution']==[1920,1080]
    assert anim['plan'][0]==dict(anim['plan'][-1],frame=0)
    seen={f['source_snapshot'] for f in anim['plan'] if f['phase']=='stream'};assert seen==set(range(40))
    with Image.open(OUT/'nav3r_teaser_refined.gif') as gif:
        count=gif.n_frames;duration=0;assert gif.size==(1280,720) and gif.info['loop']==0
        for i in range(count):gif.seek(i);gif.load();duration+=gif.info['duration']
        assert abs(duration/1000-anim['duration_seconds'])<.2
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
    check=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(OUT/'nav3r_teaser_refined.mp4'),'-f','null','-'],capture_output=True)
    assert check.returncode==0 and not check.stderr
    # The earlier deliverables remain byte-for-byte unchanged.
    previous=json.loads((SOURCE/'verification.json').read_text())['files']
    assert all(sha(SOURCE/'deliverables'/name)==data['sha256'] for name,data in previous.items())
    report={'status':'verified_authorized_hybrid','rounds':4,'pdf_pages':1,'paper_width_pt':504,'minimum_text_pt':min(sizes),
       'embedded_subset_unicode_fonts':fonts,'native_text_overlap_overflow_errors':0,'real_image_insets':len(imgs),
       'raw_pure_svg_pass':False,'raw_svg_errors':dict(Counter(e['code'] for e in skill['errors'])),
       'raw_svg_warnings_retained':dict(Counter(e['code'] for e in skill['warnings'])),
       'camera_basis_determinant':1,'nearest_depth_test_passed':True,'same_world_scale_for_static_stages':True,
       'all_static_points_in_view':True,'fresh_build_same_text_and_render':True,'rejected_geometry_exactly_retained':rejects,
       'scene':'5cdEh9F2hJL','observations':40,'accepted_updates':34,'old_deliverables_unchanged':True,
       'new_remote_access':False,'manuscript_changed':False,'gif_duration_seconds':duration/1000,
       'gif_frames':count,'mp4_full_decode_ok':True,'inputs':inputs,'embedded':embedded,
       'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.iterdir() if p.is_file()}}
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ['status','minimum_text_pt','gif_duration_seconds','gif_frames','files']},indent=2))

if __name__=='__main__':main()
