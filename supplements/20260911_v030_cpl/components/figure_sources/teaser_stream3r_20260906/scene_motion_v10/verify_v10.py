"""Source preservation, complete media decoding, camera motion, encoded-frame QA."""
from pathlib import Path
import json, os, subprocess
import numpy as np
from PIL import Image
import build_v10 as m

ROOT=m.ROOT


def preflight():
    before=json.loads((ROOT/'source_before.json').read_text(encoding='utf8'))
    after=m.snapshot()
    assert before==after, 'An immutable source/deliverable changed'
    m.v.load()
    points=m.v.POINTS
    nearest=float('inf')
    for start in range(0,len(points),250000):
        nearest=min(nearest,float(np.linalg.norm(points[start:start+250000]-m.old.EYE,axis=1).min()))
    metrics=m.motion_metrics()
    bound=nearest-metrics['interior_max_displacement_from_base_m']
    assert bound>.4, 'Display-camera clearance bound too small'
    # Independently compare exact reference and accelerated splats at a turning
    # extreme; camera changes must not alter the scientific renderer semantics.
    eye,rotation=m.interior_camera(.64)
    os.environ['NAV3R_RASTER_FAST']='0'
    ref,r0=m.v.perspective(m.old.LAST,(638,359),eye,rotation,m.old.HFOV,ss=2)
    os.environ['NAV3R_RASTER_FAST']='1'
    fast,r1=m.v.perspective(m.old.LAST,(638,359),eye,rotation,m.old.HFOV,ss=2)
    difference=np.abs(np.asarray(ref,dtype=np.int16)-np.asarray(fast,dtype=np.int16))
    assert not difference.any() and r0==r1
    result=dict(immutable_source_hashes_match=True,checked_files=len(before),
        nearest_observed_point_to_base_camera_m=nearest,
        conservative_clearance_to_observed_points_over_complete_path_m=bound,
        clearance_scope='Distance bound to observed cloud samples, not proof of collision-free motion against a complete scene mesh.',
        reference_fast_raster_max_pixel_difference=int(difference.max()),motion=metrics)
    (ROOT/'preflight.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)
    return result


def verify():
    result=preflight()
    manifest=json.loads((ROOT/'animation_manifest.json').read_text(encoding='utf8'))
    ff=m.ffmpeg();video=ROOT/'deliverables'/f'{m.NAME}.mp4';gif=video.with_suffix('.gif')
    cp=subprocess.run([ff,'-v','error','-i',str(video),'-progress','pipe:1','-f','null','-'],capture_output=True,text=True)
    assert cp.returncode==0 and not cp.stderr.strip(),cp.stderr
    decoded=[int(line.split('=')[1]) for line in cp.stdout.splitlines() if line.startswith('frame=')][-1]
    assert decoded==manifest['frames']==len(m.animation_plan())
    assert manifest['resolution']==[1920,1080] and manifest['fps']==30
    duration=0;gif_frames=0
    with Image.open(gif) as g:
        assert g.size==(1280,720) and g.info['loop']==0
        for k in range(g.n_frames):
            g.seek(k);g.convert('RGB').load();duration+=g.info.get('duration',0);gif_frames+=1
    assert abs(duration/1000-manifest['duration_seconds'])<.15
    plan=manifest['plan'];assert plan[0]==dict(plan[-1],frame=0)
    assert set(p['source_view'] for p in plan if p['phase']=='stream')==set(range(1,46))
    assert len([p for p in plan if p['display_motion_t'] is not None])==m.MOTION_FRAMES
    final_surface=[];scales=[];eyes=[];rots=[];yaws=[];pans=[]
    for rec in manifest['renders']:
        local,glob=rec['local'],rec['global_view'];i=local['index']
        assert local['input_points']==glob['input_points']==glob['projected_in_view']==m.v.ENDS[i]
        assert local['section_y_m'] is None
        assert not local['source_decimated'] and not local['source_colors_modified']
        assert not glob['geometry_decimation'] and not glob['navigation_compression']
        scales.append(glob['scale'])
        assert local['point_radius_m']==glob['point_radius_m']==.004
        if i==m.old.LAST:
            final_surface.append(local['projected_surface_coverage'])
        if plan[rec['frame']]['display_motion_t'] is not None:
            eyes.append(local['display_eye']);rots.append(local['display_R'])
            yaws.append(glob['yaw']);pans.append(glob['display_pan_projected_m'])
    assert np.ptp(scales)<1e-10
    eyes=np.array(eyes);rots=np.array(rots);pans=np.array(pans)
    delta=(eyes-m.old.EYE)@m.old.R
    assert np.ptp(delta[:,0])>.8 and np.ptp(yaws)>60 and np.ptp(pans[:,0])>.7
    assert min(final_surface)>.98, min(final_surface)
    step_rot=np.einsum('nij,nij->n',rots[1:],rots[:-1])
    max_rotation_step=float(np.degrees(np.arccos(np.clip((step_rot-1)/2,-1,1))).max())
    assert max_rotation_step<1.0
    assert np.linalg.norm(np.diff(eyes,axis=0),axis=1).max()<.03
    work=ROOT/'decoded_qa';work.mkdir(exist_ok=True)
    indices=[0,78,174,429,445,480,519,552,579,594,609,636,669,699,744,768]
    select='+'.join(f'eq(n\\,{k})' for k in indices)
    cp=subprocess.run([ff,'-v','error','-i',str(video),'-vf',f'select={select}','-vsync','vfr','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True)
    assert cp.returncode==0 and not cp.stderr,cp.stderr
    frames=np.frombuffer(cp.stdout,np.uint8).reshape(len(indices),1080,1920,3)
    for k,(index,frame) in enumerate(zip(indices,frames)):
        Image.fromarray(frame).save(work/f'frame_{index:03d}.jpg',quality=95)
    contact=Image.new('RGB',(1536,4*432),'white')
    for j,k in enumerate([4,6,7,9,10,11,12,14]):
        im=Image.fromarray(frames[k]).resize((768,432),Image.Resampling.LANCZOS)
        contact.paste(im,((j%2)*768,(j//2)*432))
    contact.save(work/'contact.jpg',quality=94)
    loop_difference=np.abs(frames[0].astype(np.int16)-frames[-1].astype(np.int16))
    assert loop_difference.mean()<1.5,float(loop_difference.mean())
    for name,box in [('overview',(24,188,584,672)),('interior',(604,172,1880,890))]:
        x0,y0,x1,y1=box
        diff=np.abs(frames[7,y0:y1,x0:x1].astype(np.int16)-frames[11,y0:y1,x0:x1].astype(np.int16))
        result[name+'_encoded_extreme_mean_abs_rgb_difference']=float(diff.mean())
        assert diff.mean()>5
    # Hash once more after all rendering and complete media QA.
    assert m.snapshot()==json.loads((ROOT/'source_before.json').read_text(encoding='utf8'))
    result.update(status='automated_checks_passed_pending_visual_review',
        mp4_frames=decoded,mp4_resolution=[1920,1080],mp4_fps=30,mp4_seconds=manifest['duration_seconds'],
        gif_frames=gif_frames,gif_resolution=[1280,720],gif_seconds=duration/1000,
        gif_loop=0,loop_mean_abs_rgb_difference=float(loop_difference.mean()),
        all_source_views_preserved=True,all_points_inside_overview_every_render=True,
        overview_world_scale_constant=True,minimum_final_interior_screen_coverage=min(final_surface),
        coverage_scope='Fraction of raster pixels covered by projected splats; not a scene-completeness metric.',
        maximum_interior_rotation_per_frame_deg=max_rotation_step,
        maximum_interior_translation_per_frame_m=float(np.linalg.norm(np.diff(eyes,axis=0),axis=1).max()),
        encoded_visual_qa_indices=indices,
        files={p.name:dict(bytes=p.stat().st_size,sha256=m.sha(p)) for p in [video,gif]})
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    import sys
    preflight() if '--preflight' in sys.argv else verify()
