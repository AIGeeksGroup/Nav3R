"""Verify real assets, method-critical paths, fonts, layout and unchanged papers."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,zipfile,argparse,base64,io
import xml.etree.ElementTree as ET
import numpy as np
from pypdf import PdfReader
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
OLD=HERE.parent/'v030_fig3_densecase_20260908'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pixels(im):
    im=im.convert('RGB')
    return (im.size,hashlib.sha256(im.tobytes()).hexdigest())
def segment_hits_rect(a,b,rect):
    # Liang-Barsky clipping against a slightly inset text box.
    x0,y0,x1,y1=rect;dx=b[0]-a[0];dy=b[1]-a[1];low,high=0.,1.
    for v,w in [(-dx,a[0]-x0),(dx,x1-a[0]),(-dy,a[1]-y0),(dy,y1-a[1])]:
        if abs(v)<1e-10:
            if w<0:return False
        elif v<0:low=max(low,w/v)
        else:high=min(high,w/v)
        if low>high:return False
    return True
ap=argparse.ArgumentParser();ap.add_argument('--round',default='round_05');ap.add_argument('--package',action='store_true');args=ap.parse_args()
before=json.loads((HERE/'paper_before_sha256.json').read_text())
for name,h in before.items():assert sha(ROOT/name)==h,name
p=json.loads((HERE/'provenance.json').read_text())
for name,h in p['source_files'].items():assert sha(OLD/name)==h,name
for name,h in p['asset_hashes'].items():assert sha(HERE/'assets'/name)==h==sha(OLD/'assets'/name),name
oldreport=json.loads((OLD/'verification.json').read_text(encoding='utf-8'))
for lang,data in oldreport['languages'].items():assert sha(OLD/'deliverables'/f'nav3r_fig3_densecase_{lang}.pdf')==data['pdf_sha256']
src=OLD/p['source_directory'];row=json.loads((src/'source_record.json').read_text())
case=next(c for c in json.loads((OLD/'showcase_manifest.json').read_text())['cases'] if c['folder']==src.name)
assert sha(src/'three_video_consistency_audit.json')==case['media']['source_audit_sha256']
assert json.loads((src/'three_video_consistency_audit.json').read_text())['available_evidence_consistency_passed']
assert p['case']['identity']==row['identity_sha256']==case['selection']['identity_sha256']
d=next(x for x in row['decision_trace'] if x['step']==43)
target=np.asarray(p['candidate_world']);assert np.array_equal(target,np.asarray(d['details']['candidate_locs_habitat_world_xyz'][24]))
assert d['details']['candidate_real_object_mask'][24]
assert d['details']['selected_object_index'] is None
assert d['details']['v183_active_class_safe_audit']==p['arbitration']
assert p['arbitration']['early_forced_frontier'] and not p['arbitration']['accept_point_branch']
audit=json.loads((src/'reconstruction_audit.json').read_text())
assert audit['events'][43]['snapshot']=='clouds/0042.npz' and audit['events'][42]['source_acceptance']
xyz=np.load(src/'clouds/0042.npz')['points'];dist=np.linalg.norm(xyz-target,axis=1);keep=dist<=3
assert [int((dist<=r).sum()) for r in [.5,1.5,3]]==p['raw_cumulative_counts']==[5991,38807,82467]
for step in [35,42]:assert np.array_equal(np.load(src/f'observations/{step:04d}.npz')['rgb'],np.asarray(Image.open(HERE/'assets'/f'rgb_{step}.png')))
assert p['global']['basis']==p['local']['basis']
for name,points in [('global',xyz),('local',xyz[keep])]:
    m=p[name];q=(points-np.asarray(m['center']))@np.asarray(m['basis']);lo,hi,bot,top=m['limits']
    assert len(points)==m['point_count']
    assert q[:,0].min()>=lo and q[:,0].max()<=hi and q[:,1].min()>=bot and q[:,1].max()<=top
dest=HERE/'deliverables';dest.mkdir(exist_ok=True)
report={'paper_unchanged':True,'protected_paper_files':before,'previous_candidate_pdfs_unchanged':True,
        'case_and_candidate_verified':True,'source_geometry_and_rgb_unchanged':True,
        'candidate_is_selected_action':False,'actual_early_guard_preserved_in_caption':True,
        'map_points':len(xyz),'raw_cumulative_counts':p['raw_cumulative_counts'],
        'minimum_body_font_pt':8.4,'local_inset_area_increase_percent':((724/602)**2-1)*100,
        'source_archive_directory':str(OLD),'scope':'Independent bilingual figure candidate; no manuscript installation.',
        'languages':{}}
expected_pixels=sorted(pixels(Image.open(HERE/'assets'/name)) for name in p['asset_hashes'])
expected_hashes=set(p['asset_hashes'].values())
for lang in ['en','zh']:
    stem='nav3r_fig3_refined_'+lang;rdir=HERE/args.round
    metrics=json.loads((rdir/(stem+'.metrics.json')).read_text(encoding='utf-8'))
    assert not metrics['text_errors'] and metrics['min_font_pt']>=8.4
    overlaps=[]
    for line in metrics['arrows']:
        for a,b in zip(line['points'],line['points'][1:]):
            for t in metrics['texts']:
                rect=[t['x0']+2,t['y0']+2,t['x1']-2,t['y1']-2]
                if rect[0]<rect[2] and rect[1]<rect[3] and segment_hits_rect(a,b,rect):
                    overlaps.append({'text':t['text'],'segment':[a,b]})
    assert not overlaps,overlaps
    # The PTv3-to-Key branch and independent Value feed must both exist.
    paths=[a['points'] for a in metrics['arrows']]
    assert [[790,861],[790,811],[835,811],[835,789]] in paths
    assert [[775,861],[812,861]] in paths
    assert [[1767,455],[1780,455],[1780,925],[1756,925]] in paths
    assert metrics['geometry_projections']['shell_intervals']==[[0,.5],[.5,1.5],[1.5,3.]]
    assert metrics['geometry_projections']['capacities']==[32,20,12]
    for name in ['global','local']:
        m=p[name];q=(target-np.asarray(m['center']))@np.asarray(m['basis']);lo,hi,bot,top=m['limits']
        x,y,w,h=metrics['geometry_projections'][name]['box']
        xy=[x+(q[0]-lo)/(hi-lo)*w,y+(top-q[1])/(top-bot)*h]
        assert np.allclose(xy,metrics['geometry_projections'][name]['candidate_pixel'],atol=1e-8)
    svgtext=(rdir/(stem+'.svg')).read_text(encoding='utf-8');svg=ET.fromstring(svgtext)
    assert 'CC-STream3R' not in svgtext and 'Step 43: early guard active' not in svgtext
    svgimages=svg.findall('{http://www.w3.org/2000/svg}image');assert len(svgimages)==4
    embedded_hashes={hashlib.sha256(base64.b64decode(im.attrib['{http://www.w3.org/1999/xlink}href'].split(',',1)[1])).hexdigest() for im in svgimages}
    assert embedded_hashes==expected_hashes
    pdf=PdfReader(rdir/(stem+'.pdf'));assert len(pdf.pages)==1;page=pdf.pages[0];txt=page.extract_text()
    assert 'Nav3R' in txt and 'CC-STream3R' not in txt and 'γ' in txt and 'Δh' in txt
    assert abs(float(page.mediabox.width)-504)<.001 and abs(float(page.mediabox.height)-268.8)<.001
    fonts=[]
    for v in page['/Resources']['/Font'].values():
        f=v.get_object();assert f['/Subtype']!='/Type3';desc=f['/FontDescriptor'].get_object()
        assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3']) and f.get('/ToUnicode') is not None
        assert re.match(r'^[A-Z]{6}\+',str(f['/BaseFont']).lstrip('/'));fonts.append(str(f['/BaseFont']))
    assert sorted(pixels(im.image) for im in page.images)==expected_pixels
    for suffix in ['.pdf','.svg','.metrics.json']:shutil.copy2(rdir/(stem+suffix),dest/(stem+suffix))
    for width,suffix in [(3600,''),(1800,'_preview'),(700,'_paper_width')]:
        subprocess.run(['pdftoppm','-singlefile','-scale-to',str(width),'-png',str(dest/(stem+'.pdf')),str(dest/(stem+suffix))],check=True,capture_output=True)
    report['languages'][lang]={'body_font_min_pt':metrics['min_font_pt'],'text_errors':metrics['text_errors'],
        'arrow_text_collisions':overlaps,'fonts_embedded_subset_unicode':fonts,'four_images_match_source_pixels':True,
        'svg_embedded_images_exact_source_hashes':True,'pdf_sha256':sha(dest/(stem+'.pdf')),'svg_sha256':sha(dest/(stem+'.svg'))}
(HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if args.package:
    for name in ['CAPTION.md','README.md','provenance.json','verification.json','CHANGELOG.md']:shutil.copy2(HERE/name,dest/name)
    with zipfile.ZipFile(HERE/'Nav3R_Figure3_refined_bilingual_20260909.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.iterdir()):z.write(f,f.name)
    with zipfile.ZipFile(HERE/'Nav3R_Figure3_refined_bilingual_20260909.zip') as z:assert z.testzip() is None
print(json.dumps({k:report[k] for k in ['paper_unchanged','previous_candidate_pdfs_unchanged','map_points','minimum_body_font_pt','languages']},ensure_ascii=False,indent=2))
