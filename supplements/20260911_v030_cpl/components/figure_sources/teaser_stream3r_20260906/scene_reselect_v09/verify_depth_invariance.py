"""Independent verification of calibration, using NumPy only."""
from pathlib import Path
import hashlib,json,math
import numpy as np

def verify():
    root=Path(__file__).resolve().parent;source=root/json.loads((root/'selection.json').read_text())['data_relative']
    data=root/'calibrated_data';m=json.loads((data/'manifest.json').read_text());poses=np.load(source/'camera_poses.npz')['poses']
    width,height=518,392;f=320/math.tan(math.radians(21));fx=f*width/640;fy=f*height/360
    yy,xx=np.indices((height,width));depth_rows=np.floor(np.arange(height)*360/height).astype(int);depth_cols=np.floor(np.arange(width)*640/width).astype(int)
    n=0;max_z=0;max_projection=0;hashes=[]
    for i,row in enumerate(m['rows']):
        old=source/row['file'];new=data/row['file']
        assert hashlib.sha256(old.read_bytes()).hexdigest()==row['source_sha256']
        assert hashlib.sha256(new.read_bytes()).hexdigest()==row['sha256']
        with np.load(old) as a,np.load(new) as b:
            p=a['points'];q=b['points'];assert p.shape==q.shape and np.array_equal(a['colors'],b['colors']) and np.array_equal(a['confidence'],b['confidence'])
            n+=len(p)
            if not len(p):continue
            raw=np.load(source/'observations'/f'depth_{i:03d}.npz')['depth'];resized=raw[np.ix_(depth_rows,depth_cols)]
            mask=(resized>=.5)&(resized<5);assert int(mask.sum())==len(p)
            pose=poses[i];a_camera=(p-pose[:3,3])@pose[:3,:3];b_camera=(q-pose[:3,3])@pose[:3,:3]
            difference=float(np.max(np.abs(a_camera[:,2]-b_camera[:,2])));max_z=max(max_z,difference);assert difference<2e-6
            z=-b_camera[:,2]
            projected_x=fx*b_camera[:,0]/z+(width-1)/2;projected_y=-fy*b_camera[:,1]/z+(height-1)/2
            error=max(float(np.max(np.abs(projected_x-xx[mask]))),float(np.max(np.abs(projected_y-yy[mask]))));max_projection=max(max_projection,error)
            assert error<.003,('calibration reprojection',i,error)
            assert np.isfinite(q).all()
            hashes.append(dict(view=i+1,corrected_sha256=row['sha256'],original_sha256=row['source_sha256']))
    assert n==m['source_point_observations']
    return dict(points=n,point_count_preserved=True,exact_original_colors_and_confidence=True,maximum_depth_difference_m=max_z,
        maximum_known_intrinsics_projection_error_pixels=max_projection,
        no_sensor_depth_substitution=True,no_icp=True,no_point_pruning=True,files=hashes)

if __name__=='__main__':print(json.dumps(verify(),indent=2))
