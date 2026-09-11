"""Data, print and media acceptance for the authorized hybrid figure."""
from pathlib import Path
import base64, hashlib, json, shutil, subprocess, sys
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pdfplumber
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT.parent;DATA=ROOT/'data'
FINAL=ROOT/'round_04';OUT=ROOT/'deliverables';NAME='nav3r_teaser_refined'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert manifest['all_navigation_outputs_exactly_reproduced']
    assert manifest['nav_map_algorithm_unchanged'] and manifest['navigation_admission_unchanged']
    assert manifest['source_files_unchanged'] and not manifest['display_voxel_downsample']
    assert manifest['display_point_count_cap'] is None
    assert json.loads((DATA/'original_before.json').read_text())==json.loads((DATA/'original_after.json').read_text())
    total=0;rejects=[];inputs=[]
    for row in manifest['rows']:
        p=DATA/row['file'];assert sha(p)==row['sha256']
        with np.load(p) as d:
            n=len(d['points']);assert n==row['dense_new_points']
            assert np.isfinite(d['points']).all() and d['points'].shape==(n,3)
            assert d['colors'].shape==(n,3) and len(d['confidence'])==n
            assert d['colors'].dtype==np.uint8
        total+=n;assert total==row['dense_cumulative_points']
        assert row['navigation_output_equal_to_previous']
        if not row['accepted']:
            assert n==0;rejects.append(row['index']+1)
        inputs.append({'file':row['file'],'points':n,'sha256':sha(p)})
    assert total==6110549 and rejects==[4,9,22,23,24,32]
    round_reports=[]
    for i in range(1,5):
        work=ROOT/f'round_{i:02d}'
        native=json.loads((work/(NAME+'.audit.json')).read_text());assert not native['errors']
        rr=json.loads((work/'render_manifest.json').read_text())
        assert all(r['input_points']==r['projected_in_view'] and not r['geometry_decimation'] for r in rr)
        assert max(r['scale'] for r in rr)-min(r['scale'] for r in rr)<1e-8
        round_reports.append(dict(round=i,minimum_font_pt=native['minimum_font_pt'],
            text_overlap_or_overflow_errors=0,points=[r['input_points'] for r in rr],
            yaw=rr[0]['yaw'],all_points_in_view=True))
    xml=ET.parse(FINAL/(NAME+'.svg')).getroot();ns={'s':'http://www.w3.org/2000/svg'}
    ids=[e.get('id') for e in xml.iter() if e.get('id')];assert len(ids)==len(set(ids))
    imgs=xml.findall('.//s:image',ns);assert len(imgs)==9
    embedded=[]
    for el in imgs:
        ident=el.get('id');idx=int(ident.rsplit('-',1)[-1])
        p=SOURCE/'data/observations'/f'rgb_{idx-1:03d}.png' if ident.startswith('observation') else FINAL/'assets'/f'cloud_{idx}.png'
        raw=base64.b64decode(el.get('href').split(',',1)[1]);assert hashlib.sha256(raw).hexdigest()==sha(p)
        embedded.append(dict(id=ident,sha256=sha(p)))
    assert not xml.findall('.//s:script',ns)
    skill=json.loads((FINAL/'skill_audit.json').read_text())
    assert len(skill['errors'])==18
    assert all(e['code'] in ['forbidden_element','data_uri'] for e in skill['errors'])
    reader=PdfReader(FINAL/(NAME+'.pdf'));assert len(reader.pages)==1
    fonts=[]
    for ref in reader.pages[0]['/Resources']['/Font'].get_object().values():
        f=ref.get_object();desc=f['/FontDescriptor'].get_object()
        assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3']) and '/ToUnicode' in f
        assert '+' in str(f['/BaseFont']);fonts.append(str(f['/BaseFont']))
    with pdfplumber.open(FINAL/(NAME+'.pdf')) as pdf:
        page=pdf.pages[0];sizes=[c['size'] for c in page.chars if c['text'].strip()]
        assert min(sizes)>7.6 and abs(page.width-504)<.001
        assert all(c['x0']>=0 and c['x1']<=page.width and c['top']>=0 and c['bottom']<=page.height for c in page.chars)
    fresh=ROOT/'fresh_build/round_04'
    for suffix in ['', '_column','_print']:
        assert sha(FINAL/f'{NAME}{suffix}.png')==sha(fresh/f'{NAME}{suffix}.png')
    assert reader.pages[0].extract_text()==PdfReader(fresh/(NAME+'.pdf')).pages[0].extract_text()
    OUT.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:shutil.copy2(FINAL/f'{NAME}.{ext}',OUT/f'zplusm_dense_teaser.{ext}')
    anim=json.loads((ROOT/'animation_manifest.json').read_text())
    assert anim['fps']==30 and anim['resolution']==[1920,1080] and anim['frames']==696
    assert not anim['geometry_interpolation'] and not anim['point_decimation']
    assert anim['plan'][0]==dict(anim['plan'][-1],frame=0)
    assert {f['source_view'] for f in anim['plan'] if f['phase']=='stream'}==set(range(1,41))
    assert all(r['input_points']==r['projected_in_view'] for r in anim['renders'])
    assert all(not r['geometry_decimation'] and not r['navigation_compression'] for r in anim['renders'])
    for f in anim['plan']:assert f['dense_points']==manifest['rows'][f['source_view']-1]['dense_cumulative_points']
    with Image.open(OUT/'zplusm_dense_teaser.gif') as gif:
        count=gif.n_frames;duration=0;assert gif.size==(1280,720) and gif.info['loop']==0
        for i in range(count):gif.seek(i);gif.load();duration+=gif.info['duration']
        assert abs(duration/1000-anim['duration_seconds'])<.2
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
    ff=imageio_ffmpeg.get_ffmpeg_exe();video=OUT/'zplusm_dense_teaser.mp4'
    check=subprocess.run([ff,'-v','error','-i',str(video),'-progress','pipe:1','-f','null','-'],capture_output=True)
    assert check.returncode==0 and not check.stderr and 'frame=696' in check.stdout.decode()
    ends=[]
    for n in [0,695]:
        result=subprocess.run([ff,'-v','error','-i',str(video),'-vf',f'select=eq(n\\,{n})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True)
        ends.append(np.frombuffer(result.stdout,np.uint8).astype(np.float32))
    loop_error=float(np.abs(ends[0]-ends[1]).mean());assert loop_error<1
    old=[]
    for directory in [SOURCE,SOURCE/'refined_v02']:
        previous=json.loads((directory/'verification.json').read_text())['files']
        assert all(sha(directory/'deliverables'/name)==entry['sha256'] for name,entry in previous.items())
        old.append(str(directory/'deliverables'))
    report=dict(status='verified_authorized_hybrid',scene=manifest['scene'],observations=40,accepted_updates=34,
        point_observations=total,point_count_includes_multiview_duplicates=True,rejected_views=rejects,
        dense_source='Accepted ZPlusM predictions before navigation voxelization and point cap',
        remote_originals_unchanged=True,all_40_navigation_outputs_exactly_reproduced=True,
        no_geometry_filter_or_completion=True,all_static_and_animation_points_in_view=True,
        pdf_pages=1,paper_width_pt=504,minimum_text_pt=min(sizes),fonts=fonts,real_image_insets=len(imgs),
        raw_pure_svg_pass=False,raw_svg_errors=dict(Counter(e['code'] for e in skill['errors'])),
        raw_svg_warnings_retained=dict(Counter(e['code'] for e in skill['warnings'])),
        fresh_build_same_text_and_renders=True,rounds=round_reports,old_deliverables_unchanged=old,
        manuscript_changed=False,overleaf_uploaded=False,mp4_full_decode_ok=True,mp4_frames=696,
        duration_seconds=23.2,gif_frames=count,gif_duration_seconds=duration/1000,
        loop_first_last_mean_abs_rgb=loop_error,inputs=inputs,embedded=embedded,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file()})
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['status','point_observations','minimum_text_pt','gif_frames','loop_first_last_mean_abs_rgb','files']},indent=2))

if __name__=='__main__':main()
