"""Verify real-data provenance, hybrid print output, media and preserved originals."""
from pathlib import Path
import argparse,base64,hashlib,json,shutil,subprocess,sys
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pdfplumber

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]
DATA=ROOT.parent/'data/candidates/cvZr5TUy5C5_scan2'
FINAL=ROOT/'round_04';OUT=ROOT/'deliverables';NAME='zplusm_office_teaser'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf8'))

def main(static_only=False):
    manifest=read(DATA/'manifest.json');meta=read(DATA/'observations.json')
    assert manifest['weights_sha256']=='68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
    assert manifest['nav_map_algorithm_unchanged'] and manifest['navigation_admission_unchanged']
    assert manifest['source_files_unchanged'] and not manifest['display_voxel_downsample']
    assert manifest['display_point_count_cap'] is None and manifest['no_ground_truth_cloud_substitution']
    assert meta['not_a_navigation_policy_rollout'] and meta['not_a_benchmark']
    assert meta['rendered_views']==46 and meta['attempted_views']==54
    assert len(meta['excluded_input_views'])==8 and meta['fixed_pose_observation_repeat_verified']
    assert read(DATA/'source_before.json')==read(DATA/'source_after.json')
    proof=read(DATA/'inference_source_before.json')
    assert proof==read(DATA/'inference_source_after.json')
    copied_inputs=[]
    for remote,rec in proof.items():
        marker='/candidates/cvZr5TUy5C5_scan2/'
        if marker in remote:
            local=DATA/remote.split(marker,1)[1]
            assert sha(local)==rec['sha256'];copied_inputs.append(local.name)
    total=0;rejects=[];inputs=[]
    poses=np.load(DATA/'camera_poses.npz')['poses']
    base=DATA.parent/'cvZr5TUy5C5';base_poses=np.load(base/'camera_poses.npz')['poses']
    assert poses.shape==(46,4,4) and base_poses.shape==(6,4,4)
    for row,obs in zip(manifest['rows'],meta['rows']):
        p=DATA/row['file'];assert sha(p)==row['sha256']
        with np.load(p) as d:
            n=len(d['points']);assert n==row['dense_new_points']
            assert np.isfinite(d['points']).all() and d['points'].shape==(n,3)
            assert d['colors'].shape==(n,3) and d['confidence'].shape==(n,)
            assert d['colors'].dtype==np.uint8
        total+=n;assert total==row['dense_cumulative_points']
        if not row['accepted']:assert n==0;rejects.append(row['index']+1)
        i=obs['index'];center=obs['source_position_index']
        yaw,pitch=np.deg2rad([obs['yaw_offset_deg'],obs['pitch_offset_deg']])
        Ry=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
        Rx=np.array([[1,0,0],[0,np.cos(pitch),-np.sin(pitch)],[0,np.sin(pitch),np.cos(pitch)]])
        expected=base_poses[center].copy();expected[:3,:3]=expected[:3,:3]@Ry@Rx
        assert np.allclose(poses[i],expected,atol=1e-6)
        rgb=DATA/'observations'/f'rgb_{i:03d}.png'
        with Image.open(rgb) as image:
            assert image.size==(640,360)
            black=float((np.asarray(image).max(2)<5).mean())
        with np.load(DATA/'observations'/f'depth_{i:03d}.npz') as depth_file:
            depth=depth_file['depth'];valid=float(((depth>=.5)&(depth<5)).mean())
        assert abs(black-obs['black_fraction'])<1e-9 and abs(valid-obs['valid_depth_fraction'])<1e-9
        assert valid>=.60 and black<=.10
        if yaw==0 and pitch==0:assert sha(rgb)==sha(base/'observations'/f'rgb_{center:03d}.png')
        inputs.append(dict(file=row['file'],points=n,sha256=sha(p)))
    assert total==8371948 and len(rejects)==3
    rounds=[]
    for i in range(1,5):
        work=ROOT/f'round_{i:02d}'
        native=read(work/(NAME+'.audit.json'));assert not native['errors']
        rr=read(work/'render_manifest.json')
        assert all(r['input_points']==r['projected_in_view'] and not r['geometry_decimation'] for r in rr)
        assert max(r['scale'] for r in rr)-min(r['scale'] for r in rr)<1e-8
        for suffix in ['', '_column','_print']:assert (work/f'{NAME}{suffix}.png').is_file()
        rounds.append(dict(round=i,minimum_font_pt=native['minimum_font_pt'],
            text_overlap_or_overflow_errors=0,points=[r['input_points'] for r in rr],
            yaw=rr[0]['yaw'],elev=rr[0]['elev'],all_points_in_view=True))
    xml=ET.parse(FINAL/(NAME+'.svg')).getroot();ns={'s':'http://www.w3.org/2000/svg'}
    ids=[e.get('id') for e in xml.iter() if e.get('id')];assert len(ids)==len(set(ids))
    imgs=xml.findall('.//s:image',ns);assert len(imgs)==9
    embedded=[]
    for el in imgs:
        ident=el.get('id');idx=int(ident.rsplit('-',1)[-1])
        p=DATA/'observations'/f'rgb_{idx-1:03d}.png' if ident.startswith('observation') else FINAL/'assets'/f'cloud_{idx}.png'
        raw=base64.b64decode(el.get('href').split(',',1)[1]);assert hashlib.sha256(raw).hexdigest()==sha(p)
        embedded.append(dict(id=ident,sha256=sha(p)))
    assert not xml.findall('.//s:script',ns)
    skill=read(FINAL/'skill_audit.json')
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
        assert min(sizes)>7.95 and abs(page.width-504)<.001
        assert all(c['x0']>=0 and c['x1']<=page.width and c['top']>=0 and c['bottom']<=page.height for c in page.chars)
    fresh=ROOT/'fresh_build/round_04'
    for suffix in ['', '_column','_print']:assert sha(FINAL/f'{NAME}{suffix}.png')==sha(fresh/f'{NAME}{suffix}.png')
    assert reader.pages[0].extract_text()==PdfReader(fresh/(NAME+'.pdf')).pages[0].extract_text()
    old=[]
    for directory in [SOURCE,SOURCE/'refined_v02',SOURCE/'dense_v03']:
        previous=read(directory/'verification.json')['files']
        assert all(sha(directory/'deliverables'/name)==entry['sha256'] for name,entry in previous.items())
        old.append(str(directory/'deliverables'))
    report=dict(status='static_verified_authorized_hybrid',scene=manifest['scene'],observations=46,accepted_updates=43,
        point_observations=total,point_count_includes_multiview_duplicates=True,rejected_views=rejects,
        dense_source=manifest['display_source'],same_checkpoint_as_previous=True,
        remote_originals_unchanged=True,input_quality_selection_before_inference=True,
        selected_camera_positions=6,additional_yaw_pitch_views=True,not_a_policy_rollout=True,
        no_geometry_filter_or_completion=True,pdf_pages=1,paper_width_pt=504,minimum_text_pt=min(sizes),fonts=fonts,
        real_image_insets=len(imgs),raw_pure_svg_pass=False,
        raw_svg_errors=dict(Counter(e['code'] for e in skill['errors'])),
        raw_svg_warnings_retained=dict(Counter(e['code'] for e in skill['warnings'])),
        fresh_build_same_text_and_renders=True,rounds=rounds,old_deliverables_unchanged=old,
        manuscript_changed=False,overleaf_uploaded=False,inputs=inputs,embedded=embedded,
        coverage_diagnostic=read(ROOT.parent/'coverage/cvZr5TUy5C5_scan2.json'))
    if static_only:
        (ROOT/'static_verification.json').write_text(json.dumps(report,indent=2));print('STATIC_VERIFIED',total,rejects);return
    OUT.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:shutil.copy2(FINAL/f'{NAME}.{ext}',OUT/f'{NAME}.{ext}')
    anim=read(ROOT/'animation_manifest.json');frames=anim['frames']
    assert anim['fps']==30 and anim['resolution']==[1920,1080] and frames==651
    assert not anim['geometry_interpolation'] and not anim['point_decimation']
    assert anim['plan'][0]==dict(anim['plan'][-1],frame=0)
    assert {f['source_view'] for f in anim['plan'] if f['phase']=='stream'}==set(range(1,47))
    assert all(r['input_points']==r['projected_in_view'] for r in anim['renders'])
    assert all(not r['geometry_decimation'] and not r['navigation_compression'] for r in anim['renders'])
    for f in anim['plan']:assert f['dense_points']==manifest['rows'][f['source_view']-1]['dense_cumulative_points']
    with Image.open(OUT/f'{NAME}.gif') as gif:
        count=gif.n_frames;duration=0;assert gif.size==(1280,720) and gif.info['loop']==0
        for i in range(count):gif.seek(i);gif.load();duration+=gif.info['duration']
        assert abs(duration/1000-anim['duration_seconds'])<.2
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
    ff=imageio_ffmpeg.get_ffmpeg_exe();video=OUT/f'{NAME}.mp4'
    check=subprocess.run([ff,'-v','error','-i',str(video),'-progress','pipe:1','-f','null','-'],capture_output=True)
    assert check.returncode==0 and not check.stderr and f'frame={frames}' in check.stdout.decode()
    ends=[]
    for n in [0,frames-1]:
        result=subprocess.run([ff,'-v','error','-i',str(video),'-vf',f'select=eq(n\\,{n})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True)
        ends.append(np.frombuffer(result.stdout,np.uint8).astype(np.float32))
    loop_error=float(np.abs(ends[0]-ends[1]).mean());assert loop_error<1
    report.update(status='verified_authorized_hybrid',all_static_and_animation_points_in_view=True,
        mp4_full_decode_ok=True,mp4_frames=frames,duration_seconds=frames/30,gif_frames=count,
        gif_duration_seconds=duration/1000,loop_first_last_mean_abs_rgb=loop_error,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file()})
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['status','point_observations','minimum_text_pt','gif_frames','loop_first_last_mean_abs_rgb','files']},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--static-only',action='store_true');a=ap.parse_args();main(a.static_only)
