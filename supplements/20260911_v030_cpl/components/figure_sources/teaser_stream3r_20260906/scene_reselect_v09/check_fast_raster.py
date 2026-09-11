"""Verify exact RGB equality before using the accelerator for the animation."""
from pathlib import Path
import json,os,time
import numpy as np
import build_v09 as b
ROOT=Path(__file__).resolve().parent
def main():
 b.v.load();records=[]
 for j,(i,t,size) in enumerate([(0,None,(640,360)),(11,None,(640,360)),(b.LAST,.31,(640,360)),(b.LAST,None,(1276,718))]):
  eye,R=(b.EYE,b.R) if t is None else b.camera_at(t)
  os.environ['NAV3R_RASTER_FAST']='0';start=time.perf_counter();a,ra=b.v.perspective(i,size,eye,R,b.HFOV,ss=2);slow=time.perf_counter()-start
  os.environ['NAV3R_RASTER_FAST']='1';start=time.perf_counter();z,rz=b.v.perspective(i,size,eye,R,b.HFOV,ss=2);fast=time.perf_counter()-start
  delta=np.abs(np.asarray(a).astype(np.int16)-np.asarray(z).astype(np.int16));assert delta.max()==0 and ra==rz
  row=dict(source_view=i+1,motion_t=t,size=size,numpy_seconds=slow,compiled_seconds=fast,maximum_rgb_difference=int(delta.max()),all_render_metadata_equal=True)
  records.append(row);print(row,flush=True)
 (ROOT/'fast_raster_verification.json').write_text(json.dumps(dict(status='pixel_identical',source_decimation=False,tests=records),indent=2))
if __name__=='__main__':main()
