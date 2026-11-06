"""Preview the three screened scans (both models' archived accepted-dense outputs) to pick the comparison case
with the most visible difference. Writes preview_<scene>.jpg (rows: STream3R / ZPlusM, cols: 4 yaw angles) and
candidates.json (points, acceptance, and per-point divergence between the two maps on commonly accepted frames)."""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw

ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
OUT = Path(__file__).resolve().parent
SCENES = {'cvZr5TUy5C5': 'cvZr5TUy5C5', 'p53SfW6mjZe': 'p53SfW6mjZe', 'cvZr5TUy5C5_scan2': 'cvZr5TUy5C5_scan2'}
SRC = {'stream3r': ROOT/'runtime/publication/reconstruction_scene_screening_20260917_001', 'nav3r': ROOT/'runtime/publication/teaser_scene_selection_20260906_004/candidates'}
SIZE = (620, 400); SS = 2; RADIUS = 0.004; PAD = 20; ANGLES = [(18, 16), (108, 16), (198, 16), (288, 16)]
dev = torch.device('cuda:0')


def basis(yaw, elev):
    a, e = np.deg2rad([yaw, elev]); right = np.array([np.cos(a), 0, -np.sin(a)])
    outward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    return np.stack([right, np.cross(right, outward), -outward]).astype(np.float32)


def load(root):
    m = json.loads((root/'manifest.json').read_text()); per = []
    for row in m['rows']:
        with np.load(root/row['file']) as f: per.append((f['points'].astype(np.float32), f['colors'].astype(np.uint8), bool(row['accepted'])))
    return per, m


def render(P, C, yaw, elev, mid, scale):
    w, h = SIZE[0] * SS, SIZE[1] * SS
    q = P @ torch.from_numpy(basis(yaw, elev)).to(dev).T
    xy = torch.round(((q[:, :2] - mid[:2]) * scale + torch.tensor(SIZE, dtype=torch.float32, device=dev) / 2) * SS).long(); z = q[:, 2]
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
    return Image.fromarray(out.cpu().numpy()).resize(SIZE, Image.Resampling.LANCZOS)


def main():
    report = {}
    for scene in SCENES:
        t0 = time.time(); data = {}
        for m, root in SRC.items(): data[m] = load(root/SCENES[scene])
        n = len(data['nav3r'][0]); both = [i for i in range(n) if data['nav3r'][0][i][2] and data['stream3r'][0][i][2]]
        # per-point divergence on commonly accepted frames (exports keep pixel order, so points correspond 1:1)
        d_all = []
        for i in both:
            a, b = data['stream3r'][0][i][0], data['nav3r'][0][i][0]
            if len(a) == len(b): d_all.append(np.linalg.norm(a - b, axis=1))
        d = np.concatenate(d_all) if d_all else np.zeros(1)
        clouds = {m: (torch.from_numpy(np.concatenate([p for p, c, ok in data[m][0]])).to(dev), torch.from_numpy(np.concatenate([c for p, c, ok in data[m][0]])).to(dev)) for m in SRC}
        sheet = Image.new('RGB', (SIZE[0] * len(ANGLES), SIZE[1] * 2 + 30), 'white'); dr = ImageDraw.Draw(sheet)
        for j, (yaw, elev) in enumerate(ANGLES):
            B = torch.from_numpy(basis(yaw, elev)).to(dev); los, his = [], []
            for m in SRC: q = clouds[m][0] @ B.T; los.append(q.min(0).values); his.append(q.max(0).values)
            lo = torch.stack(los).min(0).values; hi = torch.stack(his).max(0).values; mid = (lo + hi) / 2
            scale = min((SIZE[0] - 2 * PAD) / (hi[0] - lo[0]).item(), (SIZE[1] - 2 * PAD) / (hi[1] - lo[1]).item())
            for r, m in enumerate(SRC):
                sheet.paste(render(*clouds[m], yaw, elev, mid, scale), (j * SIZE[0], 30 + r * SIZE[1]))
            dr.text((j * SIZE[0] + 6, 8), f'yaw {yaw}', fill='black')
        dr.text((6, 34), 'STream3R', fill=(180, 0, 0)); dr.text((6, 34 + SIZE[1]), 'ZPlusM (Nav3R)', fill=(0, 110, 120))
        sheet.save(OUT/f'preview_{scene}.jpg', quality=85)
        report[scene] = dict(frames=n, accepted_stream3r=sum(ok for _, _, ok in data['stream3r'][0]), accepted_nav3r=sum(ok for _, _, ok in data['nav3r'][0]), common_accepted=len(both),
                             points_nav3r=int(sum(len(p) for p, _, _ in data['nav3r'][0])), divergence_m=dict(mean=float(d.mean()), median=float(np.median(d)), p90=float(np.percentile(d, 90)), frac_over_10cm=float((d > .1).mean())),
                             per_frame_mean_divergence_m=[float(x.mean()) for x in d_all])
        print(scene, json.dumps({k: v for k, v in report[scene].items() if k != 'per_frame_mean_divergence_m'}), f'{time.time() - t0:.1f}s', flush=True)
    (OUT/'candidates.json').write_text(json.dumps(report, indent=1)); print('DONE')


if __name__ == '__main__':
    main()
