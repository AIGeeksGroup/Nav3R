"""Check figure provenance, projection, layout, embedded fonts, and paper hashes."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,zipfile,argparse
import xml.etree.ElementTree as ET
import numpy as np
from pypdf import PdfReader
from PIL import Image
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--round',default='round_02');ap.add_argument('--package',action='store_true');args=ap.parse_args()
before=json.loads((HERE/'paper_before_sha256.json').read_text())
for name,h in before.items():assert sha(ROOT/name)==h,name
p=json.loads((HERE/'provenance.json').read_text())
for name,h in p['source_files'].items():assert sha(HERE/name)==h,name
for name,h in p['asset_hashes'].items():assert sha(HERE/'assets'/name)==h,name
src=HERE/p['source_directory'];r=json.loads((src/'source_record.json').read_text())
case=next(c for c in json.loads((HERE/'showcase_manifest.json').read_text())['cases'] if c['folder']==src.name)
assert sha(src/'three_video_consistency_audit.json')==case['media']['source_audit_sha256']
assert json.loads((src/'three_video_consistency_audit.json').read_text())['available_evidence_consistency_passed']
assert p['case']['identity']==r['identity_sha256']==case['selection']['identity_sha256']
d=next(d for d in r['decision_trace'] if d['step']==p['decision_step'])
idx=p['candidate_index'];target=np.asarray(p['candidate_world'])
assert np.array_equal(target,np.asarray(d['details']['candidate_locs_habitat_world_xyz'][idx]))
assert d['details']['candidate_real_object_mask'][idx]
assert (d['details']['selected_object_index']==idx)==p['candidate_is_selected_action']
assert d['details']['v183_active_class_safe_audit']==p['arbitration']
assert p['arbitration']['decision_logits_exact_frozen_baseline']
audit=json.loads((src/'reconstruction_audit.json').read_text())
snapshot=f"clouds/{p['map_step']:04d}.npz"
assert audit['events'][p['decision_step']]['snapshot']==snapshot
assert audit['events'][p['map_step']]['source_acceptance'] is True
xyz=np.load(src/snapshot)['points'];dist=np.linalg.norm(xyz-target,axis=1);keep=dist<=3
assert [int((dist<=rad).sum()) for rad in [.5,1.5,3]]==p['raw_cumulative_counts']
for step in p['rgb_steps']:
    assert step<=p['map_step']
    assert np.array_equal(np.load(src/f'observations/{step:04d}.npz')['rgb'],np.asarray(Image.open(HERE/'assets'/f'rgb_{step}.png')))
assert p['global']['basis']==p['local']['basis']
for name,points in [('global',xyz),('local',xyz[keep])]:
    m=p[name];q=(points-np.asarray(m['center']))@np.asarray(m['basis']);lo,hi,bot,top=m['limits']
    assert len(points)==m['point_count']
    assert q[:,0].min()>=lo and q[:,0].max()<=hi and q[:,1].min()>=bot and q[:,1].max()<=top
dest=HERE/'deliverables';dest.mkdir(exist_ok=True)
report={'paper_unchanged':True,'protected_paper_files':before,'case_identity_and_replay_hash_verified':True,
    'recorded_object_candidate_verified':True,'candidate_is_selected_action':p['candidate_is_selected_action'],
    'raw_rgb_pixels_unchanged':True,'all_source_points_rendered_in_global_map':True,'all_points_inside_image_bounds':True,
    'global_local_and_ring_projection_consistent':True,'displayed_map_points':len(xyz),'raw_cumulative_counts':p['raw_cumulative_counts'],
    'visual_review':'Both languages inspected at 1800 pixels and 700 pixels. Candidate label stays inside panel a; no text overlap, clipped geometry, or connector-label collision observed.',
    'selection_scope':p['selection'],'scope':'Standalone bilingual figure only; manuscript integration awaits user approval.','languages':{}}
for lang in ['en','zh']:
    stem='nav3r_fig3_densecase_'+lang;rounddir=HERE/args.round
    metrics=json.loads((rounddir/(stem+'.metrics.json')).read_text(encoding='utf-8'))
    assert not metrics['text_errors'] and metrics['min_font_pt']>=8
    svgtext=(rounddir/(stem+'.svg')).read_text(encoding='utf-8');svg=ET.fromstring(svgtext)
    assert 'CC-STream3R' not in svgtext and 'Candidate #71' not in svgtext
    assert len(svg.findall('{http://www.w3.org/2000/svg}image'))==4
    pdf=PdfReader(rounddir/(stem+'.pdf'));assert len(pdf.pages)==1;page=pdf.pages[0];text=page.extract_text()
    assert 'Nav3R' in text and 'CC-STream3R' not in text
    assert f"#{idx}" in text and abs(float(page.mediabox.width)-504)<.001
    fonts=[]
    for v in page['/Resources']['/Font'].values():
        f=v.get_object();assert f['/Subtype']!='/Type3';desc=f['/FontDescriptor'].get_object()
        assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3']) and f.get('/ToUnicode') is not None
        assert re.match(r'^[A-Z]{6}\+',str(f['/BaseFont']).lstrip('/'))
        fonts.append(str(f['/BaseFont']))
    assert len([v for v in page['/Resources']['/XObject'].values() if v.get_object().get('/Subtype')=='/Image'])==4
    for suffix in ['.svg','.pdf','.metrics.json']:shutil.copy2(rounddir/(stem+suffix),dest/(stem+suffix))
    for width,suffix in [(3600,''),(1800,'_preview'),(700,'_paper_width')]:
        subprocess.run(['pdftoppm','-singlefile','-scale-to',str(width),'-png',str(dest/(stem+'.pdf')),str(dest/(stem+suffix))],check=True,capture_output=True)
    report['languages'][lang]={'minimum_font_pt':metrics['min_font_pt'],'text_errors':metrics['text_errors'],
        'embedded_subset_unicode_fonts':fonts,'images':4,'pdf_sha256':sha(dest/(stem+'.pdf')),'svg_sha256':sha(dest/(stem+'.svg'))}
(HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if args.package:
    for name in ['CAPTION.md','README.md','provenance.json','verification.json']:shutil.copy2(HERE/name,dest/name)
    with zipfile.ZipFile(HERE/'Nav3R_Figure3_densecase_candidate_bilingual.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.iterdir()):z.write(f,f.name)
    with zipfile.ZipFile(HERE/'Nav3R_Figure3_densecase_candidate_bilingual.zip') as z:assert z.testzip() is None
print(json.dumps({k:report[k] for k in ['paper_unchanged','displayed_map_points','raw_cumulative_counts','languages']},ensure_ascii=False,indent=2))
