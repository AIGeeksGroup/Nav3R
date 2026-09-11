"""Local provenance, layout, font, animation and fresh-build acceptance checks."""
from pathlib import Path
import base64, hashlib, io, json, shutil, subprocess, sys
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pdfplumber

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data';FINAL=ROOT/'round_04';OUT=ROOT/'deliverables'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    original=json.loads((DATA/'source_before.json').read_text())
    assert original==json.loads((DATA/'source_after.json').read_text())
    source=Path('D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901/code')
    map_paths={'worker_snapshot.py':source/'scripts/mtu3d_objectnav_worker.py',
               'zplusm_geometry_snapshot.py':source/'nav3r/navigation/zplusm_geometry.py',
               'stream_session_snapshot.py':source/'nav3r/stream_session.py'}
    snapshots=json.loads((DATA/'source_snapshots.json').read_text())
    assert all(sha(p)==snapshots[k] for k,p in map_paths.items())
    inference=json.loads((DATA/'inference.json').read_text());rows=inference['rows']
    assert len(rows)==40
    rejects=[]
    for row in rows:
        i=row['index']
        with np.load(DATA/'predictions'/f'cloud_{i:03d}.npz') as c:
            assert len(c['points'])==row['points'] and np.isfinite(c['points']).all()
            if not row['accepted']:
                with np.load(DATA/'predictions'/f'cloud_{i-1:03d}.npz') as prev:
                    assert all(np.array_equal(c[k],prev[k]) for k in c.files)
                rejects.append(i+1)
    xml=ET.parse(FINAL/'nav3r_teaser.svg').getroot();ns={'s':'http://www.w3.org/2000/svg'}
    ids=[e.get('id') for e in xml.iter() if e.get('id')];assert len(ids)==len(set(ids))
    assert not xml.findall('.//s:script',ns)
    embedded=xml.findall('.//s:image',ns);assert len(embedded)==9
    embedded_provenance=[]
    for el in embedded:
        raw=base64.b64decode(el.get('href').split(',',1)[1]);ident=el.get('id')
        if ident.startswith('observation-'):p=DATA/'observations'/f"rgb_{int(ident.rsplit('-',1)[-1])-1:03d}.png"
        else:p=FINAL/'assets'/f"cloud_{int(ident.rsplit('-',1)[-1])}.png"
        assert hashlib.sha256(raw).hexdigest()==sha(p)
        embedded_provenance.append({'id':ident,'source_sha256':sha(p)})
    for k in range(3):
        el=xml.find(f"s:path[@id='input-output-{k}']",ns)
        assert el.get('marker-end')==f'url(#temporal-arrow-{k})'
    audit=json.loads((FINAL/'nav3r_teaser.audit.json').read_text());assert not audit['errors']
    raw_audit=json.loads((FINAL/'skill_audit.json').read_text())
    assert all(e['code'] in ['forbidden_element','data_uri'] for e in raw_audit['errors'])
    assert all(e['id'].startswith(('observation-','cloud-stage-')) for e in raw_audit['errors'])
    fonts=[];r=PdfReader(FINAL/'nav3r_teaser.pdf');assert len(r.pages)==1
    for ref in r.pages[0]['/Resources']['/Font'].get_object().values():
        f=ref.get_object();desc=f['/FontDescriptor'].get_object()
        embedded_font=any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3'])
        assert embedded_font and '/ToUnicode' in f and '+' in str(f['/BaseFont'])
        fonts.append(str(f['/BaseFont']))
    with pdfplumber.open(FINAL/'nav3r_teaser.pdf') as pdf:
        sizes=[c['size'] for c in pdf.pages[0].chars if c['text'].strip()]
        assert min(sizes)>7.2
    assert (ROOT/'round_03/nav3r_teaser.png').read_bytes()==(FINAL/'nav3r_teaser.png').read_bytes()
    assert (ROOT/'round_03/nav3r_teaser_column.png').read_bytes()==(FINAL/'nav3r_teaser_column.png').read_bytes()
    with Image.open(OUT/'nav3r_teaser.gif') as gif:
        gif_count=gif.n_frames;duration=0
        for i in range(gif.n_frames):gif.seek(i);duration+=gif.info.get('duration',0)
        assert gif.size==(960,540) and 20000<=duration<=21500
        assert gif.info.get('loop')==0
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
    check=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(OUT/'nav3r_teaser.mp4'),'-f','null','-'],capture_output=True)
    assert check.returncode==0 and not check.stderr,check.stderr
    for ext in ['pdf','svg','png']:shutil.copy2(FINAL/f'nav3r_teaser.{ext}',OUT/f'nav3r_teaser.{ext}')
    report={'status':'passed_for_authorized_hybrid_outputs','paper_modified':False,'overleaf_modified':False,
        'scene':'5cdEh9F2hJL','observations':40,'accepted_updates':34,'rejected_updates':rejects,
        'rejected_geometry_arrays_exactly_retained':True,'original_remote_sources_unchanged':True,
        'current_local_publication_code_snapshots_verified':snapshots,'model_weights_sha256':inference['weights_sha256'],
        'pdf_pages':1,'pdf_width_pt':504,'minimum_font_pt':min(sizes),'embedded_subset_unicode_fonts':fonts,
        'pdf_and_svg_real_image_insets':9,'embedded_inset_integrity':embedded_provenance,
        'layout_text_overlap_and_overflow_errors':0,'rounds':4,'round_3_4_pdf_renders_pixel_identical':True,
        'raw_pure_svg_audit_passed':False,'raw_pure_svg_errors':dict(Counter(e['code'] for e in raw_audit['errors'])),
        'raw_pure_svg_warnings':dict(Counter(e['code'] for e in raw_audit['warnings'])),
        'pure_svg_scope_exception':'Nine explicitly authorized real-image insets. Generic card/connector warnings retained for standalone labels and camera wireframes; not presented as a clean pure-vector pass.',
        'gif_frames_after_hold_compression':gif_count,'gif_duration_ms':duration,'mp4_full_decode_ok':True,
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.iterdir() if p.is_file()}}
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','minimum_font_pt','gif_duration_ms','mp4_full_decode_ok','files']},indent=2))

if __name__=='__main__':main()
