"""Decode every frame and check delivery metadata. No experiment mutation."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()


def main(a):
    source=json.loads((a.output/'source_record.json').read_text())
    consistency=json.loads((a.output/'three_video_consistency_audit.json').read_text())
    assert consistency['available_evidence_consistency_passed']
    expected=len(source['action_trace'])*5+60
    results=[]
    for name in ['reconstruction','egoview','bev']:
        p=a.output/f'{name}_replay.mp4'
        cap=cv2.VideoCapture(str(p))
        fps=cap.get(cv2.CAP_PROP_FPS);reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        decoded=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape[:2]==(height,width)
            decoded+=1
        cap.release()
        probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(p)],capture_output=True,text=True)
        video_line=next((x.strip() for x in probe.stderr.splitlines() if 'Video:' in x),'')
        assert 'Video: h264' in video_line and 'yuv420p' in video_line,video_line
        assert fps==30 and reported==decoded==expected,(name,fps,reported,decoded,expected)
        results.append({'kind':name,'filename':p.name,'sha256':digest(p),'bytes':p.stat().st_size,
            'fps':fps,'frames':decoded,'duration_seconds':decoded/fps,'resolution':[width,height],
            'ffmpeg_stream':video_line,'complete_decode_passed':True})
    result={'identity_sha256':source['identity_sha256'],'scene_id':source['scene_id'],
        'episode_id':source['episode_id'],'category':source['object_category'],
        'source_original_video':source['video'],'source_original_video_sha256':digest(Path(source['video'])),
        'replay_consistency_passed':True,'all_media_passed':True,'videos':results,
        'scope':'Three additional visualizations, not a new policy rollout or replacement of scientific results.'}
    (a.output/'delivery_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args())
