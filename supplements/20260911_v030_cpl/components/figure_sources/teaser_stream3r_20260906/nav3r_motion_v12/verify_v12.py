"""Check actual encoded media, complete geometry framing, and immutability."""
from pathlib import Path
import json, subprocess
import numpy as np
from PIL import Image, ImageDraw
import build_v12 as m


def typography_check():
    # Explicit final composition strings: exact installed font metrics, no OCR.
    specs=[
        (40,28,'Nav3R',44,True,None),
        (224,42,'Streaming 3D reconstruction',28,False,None),
        (1880,44,'HM3D simulation / RGB-D',23,False,'ra'),
        (40,121,'Accumulated point cloud',27,True,None),
        (1410,125,'Sequential observations',23,False,'ra'),
        (1488,160,'Current RGB input',25,True,None),
        (1488,438,'Observation 45 / 45',23,False,None),
        (1488,474,'Update rejected; map retained',21,False,None),
        (1488,536,'Reconstructed interior',25,True,None),
        (1522,818,'Marked display camera',22,False,None),
        (1488,866,'Same point cloud, another view',22,False,None),
        (40,964,'Uncompressed predicted geometry',23,False,None),
        (40,1034,'Known intrinsics; predicted depths preserved; no completion',21,False,None),
        (1880,1034,'Simulator camera sweep / edited playback',21,False,'ra'),
    ]
    draw=ImageDraw.Draw(Image.new('RGB',m.SIZE,'white'));boxes=[]
    for x,y,text,size,bold,anchor in specs:
        box=draw.textbbox((x,y),text,font=m.old.font(size,bold),anchor=anchor)
        assert 0<=box[0]<box[2]<=1920 and 0<=box[1]<box[3]<=1080,(text,box)
        assert 'CC-' not in text
        boxes.append(dict(text=text,bbox=list(box),font_size=size))
    for i,a in enumerate(boxes):
        for b in boxes[i+1:]:
            x,y,xx,yy=a['bbox'];u,v,uu,vv=b['bbox']
            assert min(xx,uu)<=max(x,u) or min(yy,vv)<=max(y,v),(a,b)
    return dict(text_boxes=boxes,overlaps=0,canvas_overflows=0,smallest_font_px=21,smallest_gif_font_px=14)


def verify():
    root=m.ROOT;out=root/'deliverables';ff=m.prior.ffmpeg()
    manifest=json.loads((root/'animation_manifest.json').read_text())
    before=json.loads((root/'source_before.json').read_text())
    assert m.snapshot()==before, 'Source files or previous deliverables changed'
    m.v.load()
    assert manifest['frames']==len(m.prior.animation_plan())==769
    old_manifest=json.loads((m.SOURCE/'scene_motion_v10/animation_manifest.json').read_text())
    assert manifest['plan']==old_manifest['plan'], 'Input or camera timeline changed'
    plan=manifest['plan']
    assert set(r['source_view'] for r in plan if r['phase']=='stream')==set(range(1,46))
    assert m.v.ENDS[4]==m.v.ENDS[3]
    scales=[];motion=[];coverages=[]
    for rec in manifest['renders']:
        glob,local=rec['global_view'],rec['local'];i=glob['index']
        assert glob['input_points']==glob['projected_in_view']==local['input_points']==m.v.ENDS[i]
        assert glob['size']==list(m.MAIN[2:])
        assert not glob['geometry_decimation'] and not glob['navigation_compression']
        assert glob['point_radius_m']==local['point_radius_m']==.004
        assert local['section_y_m'] is None and not local['source_decimated'] and not local['source_colors_modified']
        assert local['predicted_depth_preserved'] and local['known_sensor_intrinsics_corrected']
        scales.append(glob['scale'])
        t=plan[rec['frame']]['display_motion_t']
        t=0 if t is None else t
        eye,rr=m.prior.interior_camera(t)
        yaw,elev,pan=m.prior.overview_camera(t)
        assert np.allclose(eye,local['display_eye']) and np.allclose(rr,local['display_R'])
        assert abs(yaw-glob['yaw'])<1e-10 and abs(elev-glob['elev'])<1e-10
        assert np.allclose(pan,glob['display_pan_projected_m'])
        if plan[rec['frame']]['display_motion_t'] is not None:motion.append(rec)
        if i==m.old.LAST:coverages.append(local['projected_surface_coverage'])
    assert len(motion)==300
    assert np.ptp(scales)<1e-10
    assert min(coverages)>.98
    video=out/f'{m.NAME}.mp4';gif=out/f'{m.NAME}.gif'
    cp=subprocess.run([ff,'-v','error','-i',str(video),'-progress','pipe:1','-f','null','-'],capture_output=True,text=True)
    assert cp.returncode==0 and not cp.stderr.strip(),cp.stderr
    decoded=[int(s.split('=')[1]) for s in cp.stdout.splitlines() if s.startswith('frame=')][-1]
    assert decoded==769
    seconds=0
    with Image.open(gif) as g:
        assert g.size==(1280,720) and g.info['loop']==0
        gif_frames=g.n_frames
        for k in range(g.n_frames):
            g.seek(k);g.convert('RGB').load();seconds+=g.info.get('duration',0)/1000
    assert abs(seconds-manifest['duration_seconds'])<.15
    work=root/'decoded_qa';work.mkdir(exist_ok=True)
    indices=[0,44,69,102,174,429,445,480,519,552,579,594,609,636,669,699,744,768]
    select='+'.join(f'eq(n\\,{k})' for k in indices)
    cp=subprocess.run([ff,'-v','error','-i',str(video),'-vf',f'select={select}','-vsync','vfr','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True)
    assert cp.returncode==0 and not cp.stderr,cp.stderr
    frames=np.frombuffer(cp.stdout,np.uint8).reshape(len(indices),1080,1920,3)
    for index,frame in zip(indices,frames):Image.fromarray(frame).save(work/f'frame_{index:03d}.jpg',quality=95)
    for group,chosen in [('growth',[2,3,4,5]),('motion',[6,8,9,11,12,13,14,16])]:
        contact=Image.new('RGB',(1536,432*((len(chosen)+1)//2)),'white')
        for j,k in enumerate(chosen):
            im=Image.fromarray(frames[k]).resize((768,432),Image.Resampling.LANCZOS)
            draw=ImageDraw.Draw(im);draw.rectangle((0,0,135,24),fill='white')
            draw.text((6,3),f'frame {indices[k]}',font=m.old.font(16),fill=m.INK)
            contact.paste(im,((j%2)*768,(j//2)*432))
        contact.save(work/f'{group}_contact.jpg',quality=94)
    loop=float(np.abs(frames[0].astype(np.int16)-frames[-1].astype(np.int16)).mean())
    assert loop<1.5
    differences={}
    for name,(x,y,w,h) in [('main',m.MAIN),('interior',(m.SIDE_X,578,m.SIDE_W,m.SIDE_H))]:
        a=frames[9,y:y+h,x:x+w].astype(np.int16)
        b=frames[13,y:y+h,x:x+w].astype(np.int16)
        differences[name]=float(np.abs(a-b).mean())
        assert differences[name]>5
    # The artifact generation and full-decode checks must not mutate a source.
    assert m.snapshot()==before
    result=dict(status='automated_checks_passed_pending_visual_review',source_hash_count=len(before),source_hashes_unchanged=True,
        typography=typography_check(),
        timeline_matches_v10_exactly=True,mp4_frames=decoded,mp4_resolution=[1920,1080],mp4_fps=30,seconds=manifest['duration_seconds'],
        gif_frames=gif_frames,gif_resolution=[1280,720],gif_fps=15,gif_seconds=seconds,gif_loop=0,
        main_panel=list(m.MAIN),main_panel_area_ratio_to_v10=(m.MAIN[2]*m.MAIN[3])/(560*484),
        world_scale_px_per_m=scales[0],world_scale_ratio_to_v10=scales[0]/m.prior.overview_framing_context()[1],
        all_points_inside_external_panel_every_render=True,constant_world_scale=True,rejected_fifth_update_preserved=True,
        final_point_observations=m.v.ENDS[-1],motion_frames=len(motion),motion_seconds=10,
        camera_metrics=manifest['motion'],minimum_interior_pixel_coverage=min(coverages),
        coverage_scope='Projected splat pixel coverage, not scene reconstruction completeness.',
        encoded_loop_mean_abs_rgb_difference=loop,encoded_motion_extreme_rgb_differences=differences,
        actual_encoded_qa_indices=indices,
        files={p.name:dict(bytes=p.stat().st_size,sha256=m.sha(p)) for p in [video,gif,out/'nav3r_motion_poster.png']})
    (root/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':verify()
