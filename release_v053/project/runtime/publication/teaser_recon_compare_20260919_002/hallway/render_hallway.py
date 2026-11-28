"""Hallway scan p53SfW6mjZe: (1) accumulated-map stages for both models at one shared view/scale,
(2) single-frame point clouds of the example frames (paired_frames from the paper's screening) at several yaws.

Writes <run>/frames/{stream3r,nav3r}/stage_XX.png, <run>/frames/examples/frame_FFF_yawYYY_{model}.png, render_manifest.json.
Same rasterization as the paper figure: all points projected, exact z-buffer, 4 mm points, 2x supersampling, no decimation.
"""
import json, math, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
RUN = Path(__file__).resolve().parent; SCENE = 'p53SfW6mjZe'
SRC = {'stream3r': ROOT/'runtime/publication/reconstruction_scene_screening_20260917_001'/SCENE,
       'nav3r': ROOT/'runtime/publication/teaser_scene_selection_20260906_004/candidates'/SCENE}
PAIRED = ROOT/'runtime/publication/reconstruction_scene_screening_20260917_001'/SCENE/'paired_frames'
STAGE_SIZE = (900, 560); EX_SIZE = (620, 400); SS = 2; RADIUS = 0.004; PAD = 24
BASE_YAW, BASE_ELEV = 108.0, 16.0
EXAMPLES = [4, 11]; EX_YAWS = [150, 210, 270]; EX_ELEV = 16
dev = torch.device('cuda:0')


def basis(yaw, elev):
    a, e = np.deg2rad([yaw, elev]); right = np.array([np.cos(a), 0, -np.sin(a)])
    outward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    return np.stack([right, np.cross(right, outward), -outward]).astype(np.float32)


def load(root):
    m = json.loads((root/'manifest.json').read_text()); pts, cols, ends, n = [], [], [], 0
    for row in m['rows']:
        with np.load(root/row['file']) as f:
            pts.append(f['points'].astype(np.float32)); cols.append(f['colors'].astype(np.uint8)); n += len(f['points']); ends.append(n)
    return torch.from_numpy(np.concatenate(pts)).to(dev), torch.from_numpy(np.concatenate(cols)).to(dev), ends, m


def bounds(P, yaw, elev):
    q = P @ torch.from_numpy(basis(yaw, elev)).to(dev).T; return q.min(0).values, q.max(0).values


def render(P, C, yaw, elev, mid, scale, size):
    w, h = size[0] * SS, size[1] * SS
    q = P @ torch.from_numpy(basis(yaw, elev)).to(dev).T
    xy = torch.round(((q[:, :2] - mid[:2]) * scale + torch.tensor(size, dtype=torch.float32, device=dev) / 2) * SS).long(); z = q[:, 2]
    r = max(.75 * SS, RADIUS * scale * SS); rr = math.ceil(r)
    good = (xy[:, 0] >= rr) & (xy[:, 0] < w - rr) & (xy[:, 1] >= rr) & (xy[:, 1] < h - rr)
    xy, z, c = xy[good], z[good], C[good]; flat = xy[:, 1] * w + xy[:, 0]
    depth = torch.full((h * w,), float('inf'), device=dev); depth.scatter_reduce_(0, flat, z, reduce='amin', include_self=True)
    mask = z <= depth[flat]; rgb = torch.full((h * w, 3), 255, dtype=torch.uint8, device=dev); rgb[flat[mask]] = c[mask]
    depth = depth.view(h, w); rgb = rgb.view(h, w, 3); outd = depth.clone(); out = rgb.clone()
    for dy in range(-rr, rr + 1):
        for dx in range(-rr, rr + 1):
            if (dx == 0 and dy == 0) or dx * dx + dy * dy > r * r: continue
            sd = torch.full_like(depth, float('inf')); sc = torch.full_like(rgb, 255)
            ys = slice(max(0, dy), h + min(0, dy)); xs = slice(max(0, dx), w + min(0, dx)); yd = slice(max(0, -dy), h + min(0, -dy)); xd = slice(max(0, -dx), w + min(0, -dx))
            sd[ys, xs] = depth[yd, xd]; sc[ys, xs] = rgb[yd, xd]; take = sd < outd; outd = torch.where(take, sd, outd); out = torch.where(take[..., None], sc, out)
    return Image.fromarray(out.cpu().numpy()).resize(size, Image.Resampling.LANCZOS), dict(input_points=int(len(P)), projected_in_view=int(good.sum().item()))


def framing(clouds, yaw, elev, size):
    bb = [bounds(P, yaw, elev) for P in clouds]
    lo = torch.stack([b[0] for b in bb]).min(0).values; hi = torch.stack([b[1] for b in bb]).max(0).values
    return (lo + hi) / 2, min((size[0] - 2 * PAD) / (hi[0] - lo[0]).item(), (size[1] - 2 * PAD) / (hi[1] - lo[1]).item())


def main():
    t0 = time.time(); frames = RUN/'frames'; frames.mkdir(); (frames/'examples').mkdir(); records = []
    clouds = {m: load(SRC[m]) for m in SRC}; n = len(clouds['nav3r'][2]); assert len(clouds['stream3r'][2]) == n
    mid, scale = framing([clouds[m][0] for m in SRC], BASE_YAW, BASE_ELEV, STAGE_SIZE)
    for m in SRC:
        P, C, ends, man = clouds[m]; (frames/m).mkdir()
        for i in range(n):
            im, rec = render(P[:ends[i]], C[:ends[i]], BASE_YAW, BASE_ELEV, mid, scale, STAGE_SIZE); name = f'{m}/stage_{i:02d}.png'; im.save(frames/name)
            records.append(dict(model=m, kind='stage', index=i, file=name, yaw=BASE_YAW, elev=BASE_ELEV, accepted=bool(man['rows'][i]['accepted']), **rec))
        print(m, 'stages done', round(time.time() - t0, 1), 's', flush=True)
    for f in EXAMPLES:
        d = np.load(PAIRED/f'frame_{f:03d}.npz'); pts = [torch.from_numpy(d[f'points_{k}'].astype(np.float32)).to(dev) for k in (0, 1)]
        col = torch.from_numpy(d['colors'].astype(np.uint8)).to(dev); errs = [d['error_0'], d['error_1']]
        for yaw in EX_YAWS:
            emid, escale = framing(pts, yaw, EX_ELEV, EX_SIZE)
            for k, m in enumerate(('stream3r', 'nav3r')):
                im, rec = render(pts[k], col, yaw, EX_ELEV, emid, escale, EX_SIZE); name = f'examples/frame_{f:03d}_yaw{yaw}_{m}.png'; im.save(frames/name)
                records.append(dict(model=m, kind='example', frame=f, file=name, yaw=yaw, elev=EX_ELEV, mean_residual_m=float(errs[k].mean()), p90_residual_m=float(np.percentile(errs[k], 90)), **rec))
        print('example frame', f, 'done', flush=True)
    assert all(r['projected_in_view'] == r['input_points'] for r in records), 'a point fell outside the frame'
    (RUN/'render_manifest.json').write_text(json.dumps(dict(scene=SCENE, size=STAGE_SIZE, example_size=EX_SIZE, supersampling=SS, point_radius_m=RADIUS, shared_scale_px_per_m=scale,
        base_view=dict(yaw=BASE_YAW, elev=BASE_ELEV), observations=n, orbit_frames=0, examples=EXAMPLES, example_yaws=EX_YAWS,
        models={m: dict(points_per_stage=clouds[m][2], accepted=[bool(r['accepted']) for r in clouds[m][3]['rows']], model=clouds[m][3]['model'], weights_sha256=clouds[m][3]['weights_sha256']) for m in SRC},
        geometry_decimation=False, navigation_compression=False, all_points_in_view=True, frames=records), indent=1))
    print('RENDER_COMPLETE', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
