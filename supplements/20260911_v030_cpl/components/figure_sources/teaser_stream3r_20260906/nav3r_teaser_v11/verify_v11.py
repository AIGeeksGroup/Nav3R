"""Verify the asset-only Nav3R figure and video revision without editing sources."""
from pathlib import Path
from collections import Counter
import base64, hashlib, json, shutil, subprocess, sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pdfplumber
import build_v11 as m

ROOT=m.ROOT;NAME=m.NAME;FINAL=ROOT/'round_04';OUT=ROOT/'deliverables'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def main():
    assert m.snapshot()==read(ROOT/'source_before.json')
    cache_code=m.SOURCE.parents[2]/'artifacts/code_snapshots/candidate_local_v170_v178_20260823/nav3r/stream_session.py'
    cache_sha=m.sha(cache_code)
    assert cache_sha=='d673f162c03678796fe6e17fe447b75900efc4bff28cbb9f263da355c037fb08'
    source_hashes=read(m.old.DATA/'inference_source_before.json')
    assert any(p.endswith('/stream_session_snapshot.py') and r['sha256']==cache_sha for p,r in source_hashes.items())
    rounds=[]
    for n in range(1,5):
        work=ROOT/f'round_{n:02d}';native=read(work/f'{NAME}.audit.json');assert not native['errors']
        records=read(work/'render_manifest.json');geom=[r for r in records if r['kind']=='whole_cloud']
        assert [r['index'] for r in geom]==m.STAGES
        for r in geom:
            assert r['input_points']==r['projected_in_view']==m.old.v.M['rows'][r['index']]['dense_cumulative_points']
            assert not r['geometry_decimation'] and not r['navigation_compression']
        assert np.ptp([r['scale'] for r in geom])<1e-8
        caches=[r for r in records if r['kind']=='cache_schematic']
        assert [r['retained_input_ids'] for r in caches]==[[1],[1,2,3,4,6,7],[1,41,42,43,44,45]]
        skill=read(work/'skill_audit.json')
        if n>=2:assert all(e['code'] in ['forbidden_element','data_uri'] for e in skill['errors'])
        rounds.append(dict(round=n,errors=dict(Counter(e['code'] for e in skill['errors'])),warnings=dict(Counter(e['code'] for e in skill['warnings'])),minimum_font_pt=native['minimum_font_pt']))
    svg=ET.parse(FINAL/f'{NAME}.svg').getroot();ns={'s':m.NS}
    image_elements=svg.findall('.//s:image',ns);assert len(image_elements)==9
    identifiers=[e.get('id') for e in svg.iter() if e.get('id')];assert len(identifiers)==len(set(identifiers))
    assert not svg.findall('.//s:script',ns)
    raster=[]
    for el in image_elements:
        ident=el.get('id');view=int(ident.rsplit('-',1)[1])
        source=m.old.DATA/'observations'/f'rgb_{view-1:03d}.png' if ident.startswith('input-') else FINAL/'assets'/f'geometry_{view}.png'
        raw=base64.b64decode(el.get('href').split(',',1)[1]);assert hashlib.sha256(raw).hexdigest()==m.sha(source)
        x,y,w,h=[float(el.get(k)) for k in ['x','y','width','height']]
        assert x>=0 and y>=0 and x+w<=1520.01 and y+h<=840.01
        raster.append(dict(id=ident,sha256=m.sha(source)))
    reader=PdfReader(FINAL/f'{NAME}.pdf');assert len(reader.pages)==1
    text=reader.pages[0].extract_text();assert 'Nav3R' in text and 'CC-STream3R' not in text and 'CC-stream3R' not in text
    assert 'Interior view' not in text and 'Known intrinsics' in text
    assert 'Nav3R' in str(reader.metadata.title) and 'CC-' not in str(reader.metadata)
    fonts=[]
    for ref in reader.pages[0]['/Resources']['/Font'].get_object().values():
        f=ref.get_object();descriptor=f['/FontDescriptor'].get_object()
        assert '/ToUnicode' in f and '+' in str(f['/BaseFont'])
        assert any(k in descriptor for k in ['/FontFile','/FontFile2','/FontFile3'])
        fonts.append(str(f['/BaseFont']))
    with pdfplumber.open(FINAL/f'{NAME}.pdf') as pdf:
        page=pdf.pages[0];assert abs(page.width-504)<1e-5
        sizes=[c['size'] for c in page.chars if c['text'].strip()]
        assert min(sizes)>8.25
        assert all(c['x0']>=0 and c['top']>=0 and c['x1']<=page.width and c['bottom']<=page.height for c in page.chars)
    fresh=ROOT/'fresh_build/round_04'
    assert PdfReader(fresh/f'{NAME}.pdf').pages[0].extract_text()==text
    for suffix in ['', '_column','_print']:
        assert m.sha(fresh/f'{NAME}{suffix}.png')==m.sha(FINAL/f'{NAME}{suffix}.png')
    video=OUT/'nav3r_livingroom_motion.mp4';gif=video.with_suffix('.gif');ff=m.ffmpeg()
    cp=subprocess.run([ff,'-v','error','-i',str(video),'-progress','pipe:1','-f','null','-'],capture_output=True,text=True)
    assert cp.returncode==0 and not cp.stderr
    frames=[int(l.split('=')[1]) for l in cp.stdout.splitlines() if l.startswith('frame=')][-1]
    assert frames==769
    duration=0
    with Image.open(gif) as g:
        assert g.size==(1280,720) and g.info.get('loop')==0 and g.n_frames==385
        for i in range(g.n_frames):g.seek(i);g.convert('RGB').load();duration+=g.info['duration']
    assert abs(duration/1000-769/30)<.15
    indices=[0,45,174,429,552,636,744,768]
    select='+'.join(f'eq(n\\,{i})' for i in indices)
    def decode(path):
        p=subprocess.run([ff,'-v','error','-i',str(path),'-vf',f'select={select}','-vsync','vfr','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True)
        return np.frombuffer(p.stdout,np.uint8).reshape(len(indices),1080,1920,3)
    new=decode(video);prior=decode(m.V10/'deliverables/cc_stream3r_livingroom_motion_v10.mp4')
    diffs=[];qa=ROOT/'decoded_qa';qa.mkdir(exist_ok=True)
    for index,a,b in zip(indices,new,prior):
        # Lossy re-encoding changes some pixels; require the non-header video to
        # remain closely matched at the same frame indices (not pixel-identical).
        dif=float(np.abs(a[120:].astype(np.int16)-b[120:].astype(np.int16)).mean())
        assert dif<2.5,dif
        diffs.append(dict(frame=index,non_header_mean_abs_rgb= dif))
        Image.fromarray(a).save(qa/f'frame_{index:03d}.jpg',quality=95)
    loop=float(np.abs(new[0].astype(np.int16)-new[-1].astype(np.int16)).mean());assert loop<1.5
    # Move copies into the new delivery directory only; never overwrite v09/v10.
    for ext in ['pdf','svg','png']:shutil.copy2(FINAL/f'{NAME}.{ext}',OUT/f'{NAME}.{ext}')
    assert m.snapshot()==read(ROOT/'source_before.json')
    report=dict(status='automated_checks_passed_pending_final_visual_review',source_files_unchanged=True,
        source_hash_count=len(read(ROOT/'source_before.json')),remote_access=False,manuscripts_changed=False,
        source_code_sha256=cache_sha,cache_rule='first accepted frame anchor + up to five recent accepted views',
        cache_ids_are_derived_schematic=True,source_points=8656043,source_observations=45,accepted_updates=44,
        identical_source_insets=True,raster_insets=9,raster=raster,authorized_hybrid=True,
        pure_vector=False,final_non_hybrid_svg_errors=0,rounds=rounds,
        pdf_pages=1,pdf_width_pt=504,minimum_text_pt=min(sizes),fonts=fonts,
        fresh_build_identical_text_and_three_renders=True,mp4_frames=frames,mp4_fps=30,mp4_seconds=frames/30,
        gif_frames=385,gif_seconds=duration/1000,loop_mean_abs_rgb=loop,
        rebrand_non_header_frame_comparisons=diffs,video_layout_and_motion_unchanged=True,
        visual_brand='Nav3R',figure_has_no_interior_panel=True,
        files={p.name:dict(bytes=p.stat().st_size,sha256=m.sha(p)) for p in OUT.iterdir() if p.suffix in ['.pdf','.svg','.png','.mp4','.gif']})
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ['status','minimum_text_pt','mp4_frames','loop_mean_abs_rgb','rebrand_non_header_frame_comparisons','files']},indent=2))


if __name__=='__main__':main()
