"""Artifact acceptance, not a claim of superiority to another reconstruction method."""
from pathlib import Path
import argparse,base64,hashlib,json,shutil,subprocess,sys
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pdfplumber
import build_v09 as build
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT.parent;DATA=build.DATA;NAME=build.NAME;FINAL_ROUND=build.STYLE['final_round'];FINAL=ROOT/f'round_{FINAL_ROUND:02d}';OUT=ROOT/'deliverables'

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def main(static_only=False):
 from verify_depth_invariance import verify as verify_depth
 calibration_checks=verify_depth()
 m=read(DATA/'manifest.json');assert m['observations']==build.COUNT and m['display_point_count_cap'] is None
 assert not m['display_voxel_downsample'] and m['source_files_unchanged'] and m['no_ground_truth_cloud_substitution']
 assert m['weights_sha256']=='68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
 assert read(DATA/'source_before.json')==read(DATA/'source_after.json')
 assert read(DATA/'inference_source_before.json')==read(DATA/'inference_source_after.json')
 total=0;rejects=[];inputs=[]
 for row in m['rows']:
  p=DATA/row['file'];assert sha(p)==row['sha256']
  with np.load(p) as z:
   n=len(z['points']);assert n==row['dense_new_points'] and z['points'].shape==(n,3)
   assert np.isfinite(z['points']).all() and z['colors'].shape==(n,3) and z['colors'].dtype==np.uint8
  total+=n;assert total==row['dense_cumulative_points']
  if not row['accepted']:assert n==0;rejects.append(row['index']+1)
  inputs.append(dict(file=row['file'],sha256=sha(p)))
 assert total==m['rows'][-1]['dense_cumulative_points'] and total==calibration_checks['points']
 old=[]
 for parent in [SOURCE,SOURCE/'refined_v02',SOURCE/'dense_v03',SOURCE/'scene_selection_v04/office_teaser',SOURCE/'scene_view_v05',SOURCE/'scene_view_v06',SOURCE/'scene_alignment_v07']:
  previous=read(parent/'verification.json')['files']
  assert all(sha(parent/'deliverables'/name)==rec['sha256'] for name,rec in previous.items())
  old.append(str(parent/'deliverables'))
 rounds=[]
 for i in range(1,FINAL_ROUND+1):
  work=ROOT/f'round_{i:02d}';native=read(work/f'{NAME}.audit.json');assert not native['errors']
  renders=read(work/'render_manifest.json');glob=[r for r in renders if r['kind']=='full_geometry']
  assert len(glob)==3 and all(r['input_points']==m['rows'][r['index']]['dense_cumulative_points'] for r in glob)
  assert all(r['input_points']==r['projected_in_view'] and not r['geometry_decimation'] for r in glob)
  assert max(r['scale'] for r in glob)-min(r['scale'] for r in glob)<1e-8
  local=next(r for r in renders if r['kind']=='interior_perspective')
  assert local['input_points']==total and local['source_geometry_modified'] and local['known_sensor_intrinsics_corrected'] and local['predicted_depth_preserved'] and not local['source_decimated']
  assert local['section_y_m'] is None and not local['source_colors_modified']
  for suffix in ['', '_column','_print']:assert (work/f'{NAME}{suffix}.png').is_file()
  rounds.append(dict(round=i,minimum_text_pt=native['minimum_font_pt'],native_text_errors=0,
   global_source_counts=[r['input_points'] for r in glob],interior_hfov=local['hfov'],inside_frustum=local['points_inside_display_frustum']))
 xml=ET.parse(FINAL/f'{NAME}.svg').getroot();ns={'s':'http://www.w3.org/2000/svg'}
 ids=[e.get('id') for e in xml.iter() if e.get('id')];assert len(ids)==len(set(ids));assert not xml.findall('.//s:script',ns)
 images=xml.findall('.//s:image',ns);assert len(images)==12
 embedded=[]
 for el in images:
  ident=el.get('id')
  if ident=='rendered-interior':p=FINAL/'assets/interior_final.png'
  elif ident.startswith('observation-'):p=DATA/'observations'/f"rgb_{int(ident.rsplit('-',1)[1])-1:03d}.png"
  else:p=FINAL/'assets'/f"geometry_{ident.rsplit('-',1)[1]}.png"
  raw=base64.b64decode(el.get('href').split(',',1)[1]);assert hashlib.sha256(raw).hexdigest()==sha(p)
  x,y,w,h=[float(el.get(k)) for k in ['x','y','width','height']]
  assert 0<=x and 0<=y and x+w<=1520 and y+h<=858
  embedded.append(dict(id=ident,source=str(p),sha256=sha(p)))
 skill=read(FINAL/'skill_audit.json');assert len(skill['errors'])==24
 assert all(e['code'] in ['forbidden_element','data_uri'] for e in skill['errors'])
 reader=PdfReader(FINAL/f'{NAME}.pdf');assert len(reader.pages)==1
 fonts=[]
 for ref in reader.pages[0]['/Resources']['/Font'].get_object().values():
  f=ref.get_object();desc=f['/FontDescriptor'].get_object();assert '/ToUnicode' in f
  assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3']) and '+' in str(f['/BaseFont']);fonts.append(str(f['/BaseFont']))
 with pdfplumber.open(FINAL/f'{NAME}.pdf') as pdf:
  page=pdf.pages[0];sizes=[c['size'] for c in page.chars if c['text'].strip()]
  assert min(sizes)>8.25 and abs(page.width-504)<1e-5
  assert all(c['x0']>=0 and c['top']>=0 and c['x1']<=page.width and c['bottom']<=page.height for c in page.chars)
 fresh=ROOT/f'fresh_build_{FINAL_ROUND:02d}'/f'round_{FINAL_ROUND:02d}'
 for suffix in ['', '_column','_print']:assert sha(FINAL/f'{NAME}{suffix}.png')==sha(fresh/f'{NAME}{suffix}.png')
 assert reader.pages[0].extract_text()==PdfReader(fresh/f'{NAME}.pdf').pages[0].extract_text()
 build.v.load();distance=np.linalg.norm(build.v.POINTS-build.EYE,axis=1);nearest=float(distance.min())
 camera_motion=[build.camera_at(t)[0] for t in np.linspace(0,1,501)]
 maximum_displacement=float(max(np.linalg.norm(p-build.EYE) for p in camera_motion))
 # A lower bound to every observed predicted point, not complete-mesh collision certification.
 minimum_observed_clearance_bound=nearest-maximum_displacement
 assert minimum_observed_clearance_bound>.08
 report=dict(calibration_checks=calibration_checks,status='static_verified_authorized_hybrid',scene=m['scene'],source_observations=build.COUNT,accepted_updates=sum(r['accepted'] for r in m['rows']),
  source_point_observations=total,point_count_includes_multiview_duplicates=True,rejected_updates=rejects,
  original_source_files_unchanged=True,known_sensor_intrinsics_corrected=True,original_depth_preserved=True,original_colors_preserved=True,no_geometry_decimation_or_completion=True,no_section_plane=True,
  global_overview_all_points_inside_frame=True,interior_is_finite_perspective_render=True,interior_is_not_input_photo=True,
  minimum_text_pt=min(sizes),paper_width_pt=504,pdf_pages=1,fonts=fonts,raster_insets=12,
  raw_pure_svg_pass=False,raw_svg_error_types=dict(Counter(e['code'] for e in skill['errors'])),
  raw_svg_warning_types=dict(Counter(e['code'] for e in skill['warnings'])),rounds=rounds,embedded=embedded,source_hashes=inputs,
  fresh_build_same_text_and_renders=True,old_deliverables_unchanged=old,remote_access_this_revision=True,remote_original_files_read_only=True,qualitative_camera_height_offset_m=.85,source_scene_reselected=True,
  manuscript_changed=False,overleaf_uploaded=False,display_camera_motion_max_displacement_m=maximum_displacement,
  display_camera_observed_point_clearance_lower_bound_m=minimum_observed_clearance_bound,
  motion_clearance_is_not_full_mesh_collision_certification=True,
  quality_scope='Known-intrinsics export correction, not a new navigation result or a change to learned depth. Residual depth errors remain.')
 if static_only:
  (ROOT/'static_verification.json').write_text(json.dumps(report,indent=2));print('STATIC_VERIFIED',total,minimum_observed_clearance_bound);return
 anim=read(ROOT/'animation_manifest.json');frames=anim['frames'];assert frames==619 and anim['fps']==30
 accelerated=read(ROOT/'fast_raster_verification.json');assert accelerated['status']=='pixel_identical'
 assert len(accelerated['tests'])==4 and all(t['maximum_rgb_difference']==0 and t['all_render_metadata_equal'] for t in accelerated['tests'])
 assert anim['source_geometry_modified'] and anim['known_sensor_intrinsics_corrected'] and anim['predicted_depth_preserved'] and not anim['source_decimated'] and not anim['geometry_interpolation']
 assert anim['section_plane'] is None and anim['plan'][0]==dict(anim['plan'][-1],frame=0)
 assert {f['source_view'] for f in anim['plan'] if f['phase']=='stream'}==set(range(1,build.COUNT+1))
 for f in anim['plan']:assert f['point_observations']==m['rows'][f['source_view']-1]['dense_cumulative_points']
 for r in anim['renders']:
  g=r['global_view'];local=r['local']
  assert g['input_points']==g['projected_in_view']==local['input_points']
  assert not g['geometry_decimation'] and not local['source_decimated'] and local['section_y_m'] is None
  if r['local']['index']==build.LAST:assert local['projected_surface_coverage']>.95
 with Image.open(OUT/f'{NAME}.gif') as gif:
  count=gif.n_frames;duration=0;assert gif.size==(1280,720) and gif.info['loop']==0
  for i in range(count):gif.seek(i);gif.load();duration+=gif.info['duration']
  assert abs(duration/1000-frames/30)<.2
 sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
 ff=imageio_ffmpeg.get_ffmpeg_exe();video=OUT/f'{NAME}.mp4'
 check=subprocess.run([ff,'-v','error','-i',str(video),'-progress','pipe:1','-f','null','-'],capture_output=True)
 assert check.returncode==0 and not check.stderr and f'frame={frames}' in check.stdout.decode()
 ends=[]
 for n in [0,frames-1]:
  p=subprocess.run([ff,'-v','error','-i',str(video),'-vf',f'select=eq(n\\,{n})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True)
  ends.append(np.frombuffer(p.stdout,np.uint8).astype(np.float32))
 loop_error=float(np.abs(ends[0]-ends[1]).mean());assert loop_error<1
 for ext in ['pdf','svg','png']:shutil.copy2(FINAL/f'{NAME}.{ext}',OUT/f'{NAME}.{ext}')
 report.update(status='verified_authorized_hybrid',mp4_full_decode_ok=True,mp4_frames=frames,duration_seconds=frames/30,
  gif_frames=count,gif_duration_seconds=duration/1000,loop_mean_abs_rgb=loop_error,
  accelerated_raster_verified_pixel_identical=accelerated,
  minimum_final_cloud_interior_pixel_coverage=min(r['local']['projected_surface_coverage'] for r in anim['renders'] if r['local']['index']==build.LAST),
  files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file()})
 (ROOT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['status','minimum_text_pt','duration_seconds','gif_frames','loop_mean_abs_rgb','files']},indent=2))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--static-only',action='store_true');a=ap.parse_args();main(a.static_only)
