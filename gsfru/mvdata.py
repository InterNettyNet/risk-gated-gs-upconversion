"""Multi-view video datasets behind one interface, for train_stream.py, evaluate.py, make_fig.py.
  choco                ULB ChocoFountainBxl (CC BY 4.0), as written by prep_choco.py: 15 cameras, 928x516, 97 frames,
                       held out v11 v13, world = camera v12 (metres); init from v12's MPEG depth
  n3dv/<scene>[@s]     Neural 3D Video (Li et al., CVPR 2022; CC BY-NC 4.0, research evaluation only): one mp4 per camera
                       (2704x2028, 30 fps, 300 frames) + LLFF poses_bounds.npy; size 1/s (default 4: 676x507);
                       held out cam00 (the usual protocol); world rescaled so the median scene depth is about 2.5;
                       init from a plane sweep over the training cameras at frame 0
Data in $DATA (default ../data). Run with python -I (the data is downloaded, untrusted). Frames are decoded with ffmpeg ($FFMPEG)."""
import json, os, subprocess, sys, zipfile
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get("DATA", f"{ROOT}/../data"); DEV = "cuda"
RUNS = os.environ.get("RUNS", f"{ROOT}/../runs")                   # where streams are written and read
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


class DS:
    def frame(self, t): raise NotImplementedError             # -> [V,H,W,3] float in 0..1, on the GPU
    def init(self): raise NotImplementedError                 # -> points [N,3], colours [N,3], scales [N], depths [N]
    def gt(self, t): return torch.from_numpy(np.ascontiguousarray(self.test_rgb[:, t])).to(DEV)   # [nTE,H,W,3] uint8
    def keep(self, P): return torch.ones(P.shape[1], dtype=torch.bool)   # sender-side pruning of a stream P [T,N,3]; none by default


class Choco(DS):
    def __init__(self):
        cams = json.load(open(f"{D}/mv_cams.json")); self.name, self.tag = "choco", "mv"
        self.VM = torch.tensor([c["viewmat"] for c in cams], device=DEV).float(); self.KS = torch.tensor([c["K"] for c in cams], device=DEV).float()
        self.TR = [i for i, c in enumerate(cams) if c["split"] == "train"]; self.TE = [i for i, c in enumerate(cams) if c["split"] == "test"]
        self.rgb = np.load(f"{D}/mv_rgb.npy", mmap_mode="r"); _, self.T, self.H, self.W, _ = self.rgb.shape
        self.test_rgb = self.rgb[self.TE]

    def frame(self, t): return torch.from_numpy(np.ascontiguousarray(self.rgb[:, t])).to(DEV).float() / 255

    def init(self):                                           # one Gaussian per 2x2 px of v12's MPEG depth (v12 = world)
        c12 = json.load(open(f"{D}/cameras.json"))["cameras"][7]; assert c12["Name"] == "v12"; zn, zf = c12["Depth_range"]
        with zipfile.ZipFile(f"{D}/v12_depth_3712x2064_yuv420p16le.zip") as z, z.open(next(n for n in z.namelist() if n.endswith(".yuv"))) as f:
            y = np.frombuffer(f.read(3712 * 2064 * 2), np.uint16).reshape(2064, 3712)
        d = torch.from_numpy(y[2::4, 2::4].astype(np.float32)).to(DEV) / 65535
        z = 1 / (d * (1 / zn - 1 / zf) + 1 / zf)
        return grid_points(z, self.KS[7], torch.eye(4, device=DEV), self.frame(0)[7])


def grid_points(z, K, c2w, img):                              # one point per 2x2 px of a depth map [H,W] seen by camera (K, c2w)
    H, W = z.shape
    ys, xs = torch.meshgrid(torch.arange(0.5, H, 2, device=DEV), torch.arange(0.5, W, 2, device=DEV), indexing="ij")
    zz = z[ys.long(), xs.long()]
    pc = torch.stack([(xs - K[0, 2]) / K[0, 0] * zz, (ys - K[1, 2]) / K[1, 1] * zz, zz], -1).reshape(-1, 3)
    p = pc @ c2w[:3, :3].T + c2w[:3, 3]
    return p, img[ys.long(), xs.long()].reshape(-1, 3), (zz / K[0, 0] * 1.2).reshape(-1), zz.reshape(-1)


class N3DV(DS):
    def __init__(self, scene, s=4):
        self.name, self.tag, self.s = f"n3dv/{scene}@{s}", f"n3dv_{scene}_s{s}", s
        d = f"{D}/n3dv/{scene}"
        if not os.path.isdir(d):
            with zipfile.ZipFile(f"{D}/n3dv/{scene}.zip") as z: z.extractall(f"{D}/n3dv")   # zipfile strips absolute paths and ..
        self.dir = d; self.names = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".mp4"))
        pb = np.load(f"{d}/poses_bounds.npy"); assert len(pb) == len(self.names), (len(pb), self.names)
        P_ = pb[:, :15].reshape(-1, 3, 5); bounds = pb[:, 15:]; h0, w0, f0 = P_[0, :, 4]
        self.W, self.H, self.T = int(round(w0 / s)), int(round(h0 / s)), 300
        self.k = 2.5 / float(np.median(bounds.mean(1)))       # world scale
        c2w = np.tile(np.eye(4), (len(pb), 1, 1)); c2w[:, :3, 0], c2w[:, :3, 1], c2w[:, :3, 2] = P_[:, :, 1], P_[:, :, 0], -P_[:, :, 2]   # LLFF (down,right,back) -> OpenCV
        c2w[:, :3, 3] = P_[:, :, 3] * self.k
        self.c2w = torch.tensor(c2w, device=DEV).float(); self.VM = torch.linalg.inv(self.c2w)
        K = [[f0 / s, 0, w0 / 2 / s - 0.5], [0, f0 / s, h0 / 2 / s - 0.5], [0, 0, 1]]
        self.KS = torch.tensor(K, device=DEV).float().repeat(len(pb), 1, 1)
        self.bounds = bounds * self.k
        self.TE = [self.names.index("cam00")]; self.TR = [i for i in range(len(self.names)) if i not in self.TE]
        self._pipes, self._t = None, -1
        f = f"{d}/test_rgb_s{s}.npy"
        if not os.path.exists(f):
            arr = np.lib.format.open_memmap(f + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(self.TE), self.T, self.H, self.W, 3))
            for i, v in enumerate(self.TE):
                p = self._open(v)
                for t in range(self.T): arr[i, t] = self._read(p)
                p.kill()
            arr.flush(); del arr; os.replace(f + ".tmp.npy", f)
        self.test_rgb = np.load(f, mmap_mode="r")

    def keep(self, P):                                        # drop Gaussians that come closer to a training camera than 0.9 x the
        cen, lim, k = self.c2w[self.TR, :3, 3], 0.9 * float(self.bounds[self.TR, 0].min()), torch.ones(P.shape[1], dtype=torch.bool)  # rig's near bound
        for t in range(P.shape[0]):                           # at any frame: unseen haze right in front of the rig (uses no test data)
            k &= (torch.cdist(P[t].to(DEV).float(), cen).amin(1) > lim).cpu()
        return k

    def _open(self, v):
        return subprocess.Popen([FFMPEG, "-loglevel", "error", "-i", f"{self.dir}/{self.names[v]}.mp4", "-vf", f"scale={self.W}:{self.H}:flags=area",
                                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.W * self.H * 3 * 4)

    def _read(self, p):
        b = p.stdout.read(self.W * self.H * 3); assert len(b) == self.W * self.H * 3
        return np.frombuffer(b, np.uint8).reshape(self.H, self.W, 3)

    def frame(self, t):                                       # sequential decoding of every camera; restarts if asked out of order
        if self._pipes is None or t <= self._t:
            if self._pipes: [p.kill() for p in self._pipes]
            self._pipes, self._t = [self._open(v) for v in range(len(self.names))], -1
        while self._t < t:
            fr = [self._read(p) for p in self._pipes]; self._t += 1
        return torch.from_numpy(np.stack(fr)).to(DEV).float() / 255

    def init(self, nd=128):                                   # plane sweep at the training camera nearest the rig centre, frame 0
        img = self.frame(0); cen = self.c2w[self.TR, :3, 3].mean(0)
        r = self.TR[int((self.c2w[self.TR, :3, 3] - cen).norm(dim=-1).argmin())]; others = [v for v in self.TR if v != r]
        K, H, W = self.KS[r], self.H, self.W
        ys, xs = torch.meshgrid(torch.arange(H, device=DEV).float(), torch.arange(W, device=DEV).float(), indexing="ij")
        ray = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], -1)
        near, far = float(self.bounds[self.TR, 0].min()) * 0.9, float(self.bounds[self.TR, 1].max())   # training cameras only
        deps = 1 / torch.linspace(1 / near, 1 / far, nd, device=DEV)
        ref = img[r]; best = torch.full((H, W), 1e9, device=DEV); z = torch.full((H, W), far, device=DEV)
        box = lambda c: F.avg_pool2d(c[None, None], 7, 1, 3, count_include_pad=False)[0, 0]
        with torch.no_grad():
            for dd in deps:
                Xw = (ray * dd) @ self.c2w[r, :3, :3].T + self.c2w[r, :3, 3]
                costs = []
                for j in others:
                    Xc = Xw @ self.VM[j, :3, :3].T + self.VM[j, :3, 3]; zc = Xc[..., 2].clamp_min(1e-3)
                    u = Xc[..., 0] / zc * self.KS[j, 0, 0] + self.KS[j, 0, 2]; v = Xc[..., 1] / zc * self.KS[j, 1, 1] + self.KS[j, 1, 2]
                    g = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1)[None]
                    smp = F.grid_sample(img[j].permute(2, 0, 1)[None], g, align_corners=False, padding_mode="border")[0].permute(1, 2, 0)
                    c = (smp - ref).abs().mean(-1); c[(g[0].abs() > 1).any(-1) | (Xc[..., 2] <= 0)] = 1.0
                    costs.append(c)
                c = box(torch.stack(costs).sort(0).values[: max(2, len(others) // 2)].mean(0))   # best half of the views: occlusions
                upd = c < best; best[upd], z[upd] = c[upd], dd
        self.sweep = (z, best, r)
        return grid_points(z, K, self.c2w[r], ref)


def open_ds(name):
    if name == "choco": return Choco()
    if name.startswith("n3dv/"):
        sc, _, s = name[5:].partition("@"); return N3DV(sc, int(s) if s else 4)
    raise ValueError(name)


if __name__ == "__main__":                                    # check: python -I mvdata.py n3dv/cook_spinach -> depth image + reprojection
    ds = open_ds(sys.argv[1]); print(ds.name, ds.W, ds.H, ds.T, "cams", len(ds.names) if hasattr(ds, "names") else len(ds.VM), "test", ds.TE)
    p, c, s, _ = ds.init(); print("init points", len(p), "scale median", float(s.median()))
    if hasattr(ds, "sweep"):
        z, best, r = ds.sweep
        print("sweep ref", ds.names[r], "depth range", float(z.min()), float(z.max()), "median cost", float(best.median()))
        zz = ((1 / z - 1 / z.max()) / (1 / z.min() - 1 / z.max())).clamp(0, 1)
        out = os.environ.get("OUT", "sweep.png")
        import PIL.Image; PIL.Image.fromarray(np.concatenate([(ds.frame(0)[r].cpu().numpy() * 255).astype(np.uint8), (zz[..., None].repeat(1, 1, 3).cpu().numpy() * 255).astype(np.uint8)], 1)).save(out)
