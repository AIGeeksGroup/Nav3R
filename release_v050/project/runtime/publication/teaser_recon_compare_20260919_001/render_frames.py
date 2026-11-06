"""GPU rasterization of the two streaming reconstructions for the teaser comparison animation.

Reads   <run>/stream3r/{manifest.json,dense/}  and  <run>/nav3r/{manifest.json,dense/}
Writes  <run>/frames/<model>/stage_XX.png   accumulated cloud after observation XX+1 (fixed view)
        <run>/frames/<model>/orbit_KKK.png  final cloud, slow orbit around the paper-figure view
        <run>/frames/inputs/rgb_XXX.png     copies of the input RGB observations
        <run>/render_manifest.json

Same rasterization semantics as the paper figure (original_rasterizer.render): every point is projected,
exact opaque z-buffer, 4 mm world-space point primitives, 2x supersampling, no decimation. One metric scale
is shared by both models, all stages and all orbit angles, so growth and shape are directly comparable.
"""
import json, math, shutil, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
RUN = Path(__file__).resolve().parent
DATA = ROOT/'runtime/publication/teaser_scene_reselect_20260907_009/candidates/WhNyDTnd9g5_scan'
MODELS = ['stream3r', 'nav3r']
SIZE = (900, 560); SS = 2; RADIUS = 0.004; PAD = 24
ORBIT = 180; BASE_YAW, BASE_ELEV = 18.0, 16.0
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
    q = P @ torch.from_numpy(basis(yaw, elev)).to(dev).T
    return q.min(0).values, q.max(0).values


def render(P, C, yaw, elev, mid, scale):
    w, h = SIZE[0] * SS, SIZE[1] * SS
    q = P @ torch.from_numpy(basis(yaw, elev)).to(dev).T
    xy = torch.round(((q[:, :2] - mid[:2]) * scale + torch.tensor(SIZE, dtype=torch.float32, device=dev) / 2) * SS).long(); z = q[:, 2]
    r = max(.75 * SS, RADIUS * scale * SS); rr = math.ceil(r)
    good = (xy[:, 0] >= rr) & (xy[:, 0] < w - rr) & (xy[:, 1] >= rr) & (xy[:, 1] < h - rr)
    xy, z, c = xy[good], z[good], C[good]; flat = xy[:, 1] * w + xy[:, 0]
    depth = torch.full((h * w,), float('inf'), device=dev); depth.scatter_reduce_(0, flat, z, reduce='amin', include_self=True)
    mask = z <= depth[flat]
    rgb = torch.full((h * w, 3), 255, dtype=torch.uint8, device=dev); rgb[flat[mask]] = c[mask]
    depth = depth.view(h, w); rgb = rgb.view(h, w, 3); outd = depth.clone(); out = rgb.clone()
    for dy in range(-rr, rr + 1):
        for dx in range(-rr, rr + 1):
            if (dx == 0 and dy == 0) or dx * dx + dy * dy > r * r: continue
            sd = torch.full_like(depth, float('inf')); sc = torch.full_like(rgb, 255)
            ys = slice(max(0, dy), h + min(0, dy)); xs = slice(max(0, dx), w + min(0, dx))
            yd = slice(max(0, -dy), h + min(0, -dy)); xd = slice(max(0, -dx), w + min(0, -dx))
            sd[ys, xs] = depth[yd, xd]; sc[ys, xs] = rgb[yd, xd]
            take = sd < outd; outd = torch.where(take, sd, outd); out = torch.where(take[..., None], sc, out)
    im = Image.fromarray(out.cpu().numpy()).resize(SIZE, Image.Resampling.LANCZOS)
    return im, dict(input_points=int(len(P)), projected_in_view=int(good.sum().item()))


def main():
    t0 = time.time(); clouds = {m: load(RUN/m) for m in MODELS}
    n_obs = len(clouds[MODELS[0]][2]); assert all(len(clouds[m][2]) == n_obs for m in MODELS)
    orbit = [(BASE_YAW + 14 * math.sin(2 * math.pi * t) * math.sin(math.pi * t) ** 2, BASE_ELEV + 6 * math.sin(math.pi * t) ** 2) for t in [(k + 1) / ORBIT for k in range(ORBIT)]]
    angles = [(BASE_YAW, BASE_ELEV)] + orbit; mids, scales = [], []
    for yaw, elev in angles:                                   # union of both final clouds -> shared framing
        bb = [bounds(clouds[m][0], yaw, elev) for m in MODELS]
        lo = torch.stack([b[0] for b in bb]).min(0).values; hi = torch.stack([b[1] for b in bb]).max(0).values
        mids.append((lo + hi) / 2); scales.append(min((SIZE[0] - 2 * PAD) / (hi[0] - lo[0]).item(), (SIZE[1] - 2 * PAD) / (hi[1] - lo[1]).item()))
    scale = min(scales); print('framing: shared scale', round(scale, 3), 'px/m over', len(angles), 'angles', flush=True)
    frames = RUN/'frames'; frames.mkdir(); (frames/'inputs').mkdir()
    for i in range(n_obs): shutil.copyfile(DATA/'observations'/f'rgb_{i:03d}.png', frames/'inputs'/f'rgb_{i:03d}.png')
    records = []
    for m in MODELS:
        P, C, ends, manifest = clouds[m]; (frames/m).mkdir()
        for i in range(n_obs):
            im, rec = render(P[:ends[i]], C[:ends[i]], BASE_YAW, BASE_ELEV, mids[0], scale)
            name = f'{m}/stage_{i:02d}.png'; im.save(frames/name)
            records.append(dict(model=m, kind='stage', index=i, file=name, yaw=BASE_YAW, elev=BASE_ELEV, accepted=bool(manifest['rows'][i]['accepted']), **rec))
        for k, (yaw, elev) in enumerate(orbit):
            im, rec = render(P, C, yaw, elev, mids[k + 1], scale)
            name = f'{m}/orbit_{k:03d}.png'; im.save(frames/name)
            records.append(dict(model=m, kind='orbit', index=k, file=name, yaw=yaw, elev=elev, **rec))
        print(m, 'rendered', n_obs, 'stages +', ORBIT, 'orbit frames;', ends[-1], 'points;', round(time.time() - t0, 1), 's', flush=True)
    assert all(r['projected_in_view'] == r['input_points'] for r in records), 'a point fell outside the frame'
    (RUN/'render_manifest.json').write_text(json.dumps(dict(
        size=SIZE, supersampling=SS, point_radius_m=RADIUS, shared_scale_px_per_m=scale, base_view=dict(yaw=BASE_YAW, elev=BASE_ELEV),
        observations=n_obs, orbit_frames=ORBIT, models={m: dict(points_per_stage=clouds[m][2], accepted=[bool(r['accepted']) for r in clouds[m][3]['rows']],
                                                                model=clouds[m][3]['model'], weights_sha256=clouds[m][3]['weights_sha256']) for m in MODELS},
        geometry_decimation=False, navigation_compression=False, all_points_in_view=True, frames=records), indent=1))
    print('RENDER_COMPLETE', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
