"""Decode actual encoded key frames, not just pre-encode render buffers."""
from pathlib import Path
import sys,subprocess,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime')
import imageio_ffmpeg
def main():
 out=ROOT/'decoded_qa';out.mkdir(exist_ok=False)
 frames=[0,230,460,540,600]
 expr='+'.join(f'eq(n\\,{n})' for n in frames)
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(ROOT/'deliverables/cc_stream3r_livingroom_teaser.mp4'),
  '-vf','select='+expr,'-vsync','vfr','-frames:v',str(len(frames)),str(out/'frame_%02d.png')],check=True)
 (out/'frames.json').write_text(json.dumps(frames))
if __name__=='__main__':main()
