"""Known-intrinsics export correction; no depth substitution or learned-model change."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from scipy.spatial import ConvexHull
from diagnose_rays import ROOT,SOURCE,DATA,M,POSES,W,H,read_frame

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(a):
    return dict(mean=float(np.mean(a)),median=float(np.median(a)),p90=float(np.percentile(a,90)))

def main():
    out=ROOT/'calibrated_data';dense=out/'dense';dense.mkdir(parents=True,exist_ok=True)
    f0=320/math.tan(math.radians(42)/2);fx=f0*W/640;fy=f0*H/360;cx=(W-1)/2;cy=(H-1)/2
    rows=[];old_errors=[];new_errors=[];hulls={};support=np.empty((0,3),np.float32);total=0;max_z_error=0
    for i,row in enumerate(M['rows']):
        if row['accepted']:
            p,c,conf,q,x,y,reference_depth=read_frame(i)
            rays=np.stack([(x-cx)/fx,(y-cy)/fy,np.ones(len(x))],axis=1)
            corrected_camera=rays*q[:,2,None]
            corrected_gl=corrected_camera*np.array([1.,-1.,-1.]);pose=POSES[i]
            corrected=(corrected_gl@pose[:3,:3].T+pose[:3,3]).astype(np.float32)
            roundtrip=(corrected-pose[:3,3])@pose[:3,:3]
            z_error=float(np.max(np.abs(-roundtrip[:,2]-q[:,2])));max_z_error=max(max_z_error,z_error)
            assert z_error<2e-6
            # Sensor geometry is a diagnostic reference only, NEVER the rendered point source.
            reference=rays*reference_depth[:,None]
            olderr=np.linalg.norm(q-reference,axis=1);newerr=np.linalg.norm(corrected_camera-reference,axis=1)
            old_errors.append(olderr);new_errors.append(newerr)
            rec=dict(original_3d_error_to_source_sensor_m=stats(olderr),corrected_3d_error_to_source_sensor_m=stats(newerr),
                     maximum_predicted_depth_change_m=z_error,
                     pixel_correspondence_verified_by_exact_colors=True)
            support=np.concatenate([support,corrected]);support=support[ConvexHull(support).vertices]
        else:
            corrected=np.empty((0,3),np.float32);c=np.empty((0,3),np.uint8);conf=np.empty(0,np.float32);rec={}
        path=dense/f'view_{i:03d}.npz';assert not path.exists(),('Refusing overwrite',path)
        np.savez_compressed(path,points=corrected,colors=c,confidence=conf)
        total+=len(corrected);assert len(corrected)==row['dense_new_points']
        rows.append(dict(index=i,accepted=row['accepted'],file=f'dense/view_{i:03d}.npz',sha256=sha(path),source_file=str(DATA/row['file']),
                         source_sha256=sha(DATA/row['file']),dense_new_points=len(corrected),dense_cumulative_points=total,**rec))
        assert rows[-1]['source_sha256']==row['sha256']
        hulls[f'hull_{i}']=support.copy()
        print('CORRECTED',i+1,len(corrected),flush=True)
    np.savez_compressed(ROOT/'framing_hulls.npz',**hulls)
    report=dict(model='ZPlusM / CC-STream3R',scene=M['scene'],observations=len(M['rows']),accepted_updates=sum(r['accepted'] for r in M['rows']),source_point_observations=total,
        export_variant='known_sensor_intrinsics_reprojection_of_unchanged_model_predicted_depth',
        not_original_uncorrected_export=True,not_a_new_navigation_experiment=True,
        original_source_manifest=str(DATA/'manifest.json'),weights_sha256=M['weights_sha256'],source_files_modified=False,
        point_positions_corrected=True,predicted_depth_preserved=True,colors_preserved=True,confidence_preserved=True,
        no_point_removal_or_compression=True,no_sensor_depth_substitution=True,no_icp_or_nonrigid_warp=True,
        known_intrinsics=dict(fx=fx,fy=fy,cx=cx,cy=cy,original_hfov_deg=42),
        original_image_size=[640,360],resized_image_size=[W,H],
        maximum_predicted_depth_change_m=max_z_error,
        diagnostic_only_source_sensor_3d_error_m=dict(original=stats(np.concatenate(old_errors)),corrected=stats(np.concatenate(new_errors))),rows=rows)
    (out/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['diagnostic_only_source_sensor_3d_error_m'],indent=2))

if __name__=='__main__':main()
