"""Diagnose camera-ray calibration using immutable accepted predictions."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent
SELECTION=json.loads((ROOT/'selection.json').read_text())
DATA=ROOT/SELECTION['data_relative']
M=json.loads((DATA/'manifest.json').read_text())
POSES=np.load(DATA/'camera_poses.npz')['poses']
W,H=518,392

def read_frame(i):
    row=M['rows'][i]
    with np.load(DATA/row['file']) as z:
        points=z['points'].copy();colors=z['colors'].copy();confidence=z['confidence'].copy()
    raw=np.load(DATA/'observations'/f'depth_{i:03d}.npz')['depth']
    raw=np.where((raw>=.5)&(raw<5),raw,0).astype(np.float32)
    depth=cv2.resize(raw,(W,H),interpolation=cv2.INTER_NEAREST)
    yy,xx=np.indices((H,W));mask=(depth>.05)&(depth<5)&np.isfinite(depth)
    assert int(mask.sum())==len(points),(i,int(mask.sum()),len(points))
    rgb=cv2.imread(str(DATA/'observations'/f'rgb_{i:03d}.png'))[:,:,::-1]
    resized=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)[mask]
    assert np.array_equal(colors,resized),('pixel correspondence mismatch',i)
    pose=POSES[i];q=(points-pose[:3,3])@pose[:3,:3]
    q=q*np.array([1.,-1.,-1.])
    return points,colors,confidence,q,xx[mask],yy[mask],depth[mask]

def main():
    rows=[];f0=320/math.tan(math.radians(42)/2);fx=f0*W/640;fy=f0*H/360
    for i,row in enumerate(M['rows']):
        if not row['accepted']:continue
        p,c,confidence,q,x,y,d=read_frame(i)
        fits=[];rmse=[]
        for coordinate,pixel in [(q[:,0]/q[:,2],x),(q[:,1]/q[:,2],y)]:
            A=np.stack([coordinate,np.ones(len(q))],axis=1)
            coeff=np.linalg.lstsq(A,pixel,rcond=None)[0]
            fits.append(coeff.tolist());rmse.append(float(np.sqrt(np.mean((A@coeff-pixel)**2))))
        # Resize-aware sensor pixel centers, also test original W/2 convention later.
        cx=(W-1)/2;cy=(H-1)/2
        rays=np.stack([(x-cx)/fx,(y-cy)/fy,np.ones(len(x))],axis=1)
        target=q[:,2,None]*rays
        error=np.linalg.norm(target-q,axis=1)
        rec=dict(view=i+1,points=len(p),color_pixel_correspondence_exact=True,
            estimated_fx_cx=fits[0],estimated_fy_cy=fits[1],ray_lattice_rmse_pixels=rmse,
            ray_correction_distance_median_m=float(np.median(error)),ray_correction_distance_p90_m=float(np.percentile(error,90)),
            original_depth_mae_m=float(np.abs(q[:,2]-d).mean()),original_depth_median_error_m=float(np.median(np.abs(q[:,2]-d))),
            source_sha256=hashlib.sha256((DATA/row['file']).read_bytes()).hexdigest())
        assert rec['source_sha256']==row['sha256'];rows.append(rec)
        print('VIEW',i+1,'K',np.round([fits[0][0],fits[1][0]],2),'RMSE',np.round(rmse,6),'lateral_cm',round(100*np.median(error),2),flush=True)
    out=dict(sensor_intrinsics_resized=dict(fx=fx,fy=fy,cx=(W-1)/2,cy=(H-1)/2),
        source_size=[640,360],prediction_size=[W,H],sensor_hfov=42,rows=rows,
        source_geometry_modified=False,source_files_modified=False)
    (ROOT/'ray_diagnosis.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
