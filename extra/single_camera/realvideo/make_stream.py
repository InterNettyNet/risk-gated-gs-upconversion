"""Real 3D Gaussian stream for ../stream3d/s3d.py (--data realvideo), from one RGB-D camera of ULB ChocoFountainBxl
(CC BY 4.0, Zenodo 5960227): texture + MPEG IVDE depth of v12, 97 frames @ 30 fps.
Sender side (has every frame): one flat Gaussian per 2x2 pixels of frame 0, back-projected with its depth, then
new ones every 4 frames where the v12 view is uncovered (alive mask), all tracked frame to frame with optical flow (RAFT, torchvision weights, BSD-3) and re-lifted with that frame's depth.
Same ids every frame, colour fixed (frame 0), like the synthetic streams. World frame = v12 camera (OpenCV axes).
Held-out views: the four array neighbours v11, v13, v02, v22 (15 cm / 10 cm away), poses from cameras.json.
Writes data/transforms.json + data/geom.npz (loader stubs) and ../stream3d/runs/stream_realvideo.pt.
"""
import json, math, os, zipfile
import numpy as np, torch, torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
ROOT = os.path.dirname(os.path.abspath(__file__)); D = f"{ROOT}/data"; DEV = "cuda"
W0, H0, S = 3712, 2064, 4                     # full size, downscale
W, H = W0 // S, H0 // S                       # 928 x 516
FR = W0 * H0 * 3 // 2 * 2
cams = {c["Name"]: c for c in json.load(open(f"{D}/cameras.json"))["cameras"]}
c12 = cams["v12"]; znear, zfar = c12["Depth_range"]
fx, fy = (f / S for f in c12["Focal"]); cx, cy = ((p + 0.5) / S - 0.5 for p in c12["Principle_point"])


def planes(zname):
    z = zipfile.ZipFile(f"{D}/{zname}")
    with z.open(next(n for n in z.namelist() if n.endswith(".yuv"))) as f:
        while len(b := f.read(FR)) == FR:
            a = torch.from_numpy(np.frombuffer(b, np.uint16).astype(np.float32)).to(DEV)
            yield a[:W0 * H0].view(H0, W0), a[W0 * H0:W0 * H0 * 5 // 4].view(H0 // 2, W0 // 2), a[W0 * H0 * 5 // 4:].view(H0 // 2, W0 // 2)


def rgb(y, u, v):                              # 10-bit BT.709 limited range -> RGB at W x H
    y = F.avg_pool2d(((y - 64) / 876)[None, None], S)[0, 0]
    u, v = (F.avg_pool2d(((c - 512) / 896)[None, None], S // 2)[0, 0] for c in (u, v))
    return torch.stack([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u]).clamp(0, 1)


def depth(y):                                  # 16-bit normalised disparity -> metres; nearest (no mixing across edges)
    d = y[S // 2::S, S // 2::S] / 65535
    return 1 / (d * (1 / znear - 1 / zfar) + 1 / zfar)


def c2w_cv(c):                                 # OMAF: X forward, Y left, Z up; yaw-pitch-roll in degrees
    yw, pt, rl = (math.radians(a) for a in c["Rotation"])
    Rz = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pt), 0, math.sin(pt)], [0, 1, 0], [-math.sin(pt), 0, math.cos(pt)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(rl), -math.sin(rl)], [0, math.sin(rl), math.cos(rl)]])
    A = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])         # columns: CV right, down, forward in OMAF axes
    M = np.eye(4); M[:3, :3] = Rz @ Ry @ Rx @ A; M[:3, 3] = c["Position"]
    return M


def lift(uv, z):                               # pixel (x, y) + depth -> v12 camera coordinates
    return torch.stack([(uv[:, 0] - cx) / fx * z, (uv[:, 1] - cy) / fy * z, z], -1)


tex, dep = planes("v12_texture.zip"), planes("v12_depth_3712x2064_yuv420p16le.zip")
raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(DEV).eval()
ys, xs = torch.meshgrid(torch.arange(0.5, H, 2, device=DEV), torch.arange(0.5, W, 2, device=DEV), indexing="ij")
uv = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)        # one Gaussian per 2x2 pixels
im = rgb(*next(tex)); z = depth(next(dep)[0])


def at(img, uv, mode):                         # sample (C,H,W) at pixel coords
    g = torch.stack([uv[:, 0] / W * 2 - 1, uv[:, 1] / H * 2 - 1], -1)[None, None]
    return F.grid_sample(img[None], g, mode=mode, align_corners=False, padding_mode="border")[0, :, 0].T


import sys; sys.path.insert(0, f"{ROOT}/../freshness"); import fresh as Fr
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=DEV); CAM12 = dict(viewmat=torch.eye(4, device=DEV))
grid = uv.clone()
zg = at(z[None], uv, "nearest")[:, 0]
col = torch.cat([at(im, uv, "bilinear"), torch.ones(len(uv), 1, device=DEV)], -1)
sig = zg / fx * 1.2                            # disc radius ~ the 2-px footprint at that depth
hist, born, n_jump = [lift(uv, zg)], [0] * len(uv), 0
died = torch.full((len(uv),), 10 ** 6, device=DEV); ghost = torch.zeros(len(uv), dtype=torch.bool, device=DEV)
pad = (0, 0, 0, (8 - H % 8) % 8)
with torch.no_grad():
    for t, (yuv, dy) in enumerate(zip(tex, dep), 1):
        im2, z2 = rgb(*yuv), depth(dy[0])
        flow = raft(F.pad(im[None] * 2 - 1, pad, mode="replicate"), F.pad(im2[None] * 2 - 1, pad, mode="replicate"))[-1][0, :, :H]
        uv = (uv + at(flow, uv, "bilinear")).clamp(torch.tensor([0, 0], device=DEV), torch.tensor([W - 1, H - 1], device=DEV))
        zn = at(z2[None], uv, "nearest")[:, 0]
        jump = zn < zg - 0.15                  # something else in front: occluded, keep its depth
        ghost = ghost | (zn > zg + 0.15)       # the surface it sat on moved away behind it: floating in front, delete
        zg = torch.where(jump, zg, zn); n_jump += int(jump.sum())
        cur = lift(uv, zg)
        if t % 4 == 0:                         # births and deaths only at multiples of 4 (key frames for m = 2, 4)
            seen_wrong = ((at(im2, uv, "bilinear") - col[:, :3]).abs().mean(-1) > 0.15) & ~jump & (died > t)
            died[(seen_wrong | ghost) & (died > t)] = t   # visible but no longer its colour, or floating: left by the tracker
            sc = torch.stack([sig, sig, sig * 0.1], -1); qq = torch.zeros(len(cur), 4, device=DEV); qq[:, 0] = 1
            _, al = Fr.render((cur, qq, sc, None), col[:, 3] * (died > t), col[:, :3], CAM12, K, W, H)
            new = at(al[None], grid, "bilinear")[:, 0] < 0.5
            nz = at(z2[None], grid[new], "nearest")[:, 0]
            uv = torch.cat([uv, grid[new]]); zg = torch.cat([zg, nz]); cur = torch.cat([cur, lift(grid[new], nz)])
            col = torch.cat([col, torch.cat([at(im2, grid[new], "bilinear"), torch.ones(int(new.sum()), 1, device=DEV)], -1)])
            sig = torch.cat([sig, nz / fx * 1.2]); born += [t] * int(new.sum())
            died = torch.cat([died, torch.full((int(new.sum()),), 10 ** 6, device=DEV)])
            ghost = torch.zeros(len(uv), dtype=torch.bool, device=DEV)
        hist.append(cur); im = im2
        if t % 16 == 0: print("frame", t, "occluded share", round(float(jump.float().mean()), 3), "N", len(uv), "dead", int((died <= t).sum()), flush=True)
born = torch.tensor(born, device=DEV); Nf = len(born)
means = []
for t, h in enumerate(hist):                   # before birth: parked at the birth position, invisible (alive = 0)
    pad_n = Nf - len(h)
    means.append(torch.cat([h, torch.zeros(pad_n, 3, device=DEV)]))
P = torch.stack(means)
for i in torch.unique(born).tolist():          # fill pre-birth positions with the birth position
    sel = born == i
    P[:i, sel] = P[i, sel]
tt = torch.arange(len(P), device=DEV)[:, None]
alive = (tt >= born[None]) & (tt < died[None])
N, T = P.shape[1], P.shape[0]
Q = torch.zeros(T, N, 4, device=DEV); Q[..., 0] = 1
os.makedirs(f"{ROOT}/../stream3d/runs", exist_ok=True)
torch.save(dict(means=P, quats=Q, sig=sig, col=col, alive=alive), f"{ROOT}/../stream3d/runs/stream_realvideo.pt")
inv12 = np.linalg.inv(c2w_cv(c12)); GL = np.diag([1., -1, -1, 1])
meta = dict(w=W, h=H, fx=fx, fy=fy, cx=cx, cy=cy, fps=30, T=T, people=["stub"],
            cams=[dict(name=n, split="heldout", c2w=(inv12 @ c2w_cv(cams[n]) @ GL).tolist()) for n in ("v11", "v13", "v02", "v22")])
json.dump(meta, open(f"{D}/transforms.json", "w"), indent=1)
np.savez(f"{D}/geom.npz", stub_verts=np.zeros((1, 3, 3), np.float32), stub_tris=np.array([[0, 1, 2]]), stub_mat=np.zeros(1, np.int64))
print("N", N, "T", T, "z range", float(P[0, :, 2].min()), float(P[0, :, 2].max()),
      "cams", [[round(x, 3) for x in np.array(c["c2w"])[:3, 3]] for c in meta["cams"]],
      "mean motion mm/frame", 1000 * float((P[1:] - P[:-1]).norm(dim=-1).mean()), "occluded share total", n_jump / (N * (T - 1)))
