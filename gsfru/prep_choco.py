"""All 15 cameras of ULB ChocoFountainBxl (CC BY 4.0, Zenodo 5960227) for the multi-view test.
yuv420p10le 3712x2064, 97 frames @ 30 fps -> RGB uint8 at 1/4 size (928 x 516).
World frame = camera v12 (OpenCV axes). Run with python -I (reads downloaded files).
Writes data/mv_rgb.npy [15, 97, 516, 928, 3] uint8 and data/mv_cams.json (name, K, viewmat, split).
"full" instead writes the held-out cameras at full size, frames FULL_T only: data/mv_full_test.npy [2, 24, 2064, 3712, 3];
"fulltrain" the 13 training cameras at full size, frames TRAIN_FT: data/mv_full_train.npy [13, 9, 2064, 3712, 3].
  python -I prep_choco.py [full | fulltrain]"""
import json, math, os, sys, zipfile
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get("DATA", f"{ROOT}/../data"); DEV = "cuda"
W0, H0, S = 3712, 2064, 4
W, H, T = W0 // S, H0 // S, 97
FR = W0 * H0 * 3 // 2 * 2
NAMES = ["v00", "v01", "v02", "v03", "v04", "v10", "v11", "v12", "v13", "v14", "v20", "v21", "v22", "v23", "v24"]
TEST = ("v11", "v13")                                         # interior cameras of the 3 x 5 array, never trained on


def c2w_cv(c):                                                # OMAF: X forward, Y left, Z up; yaw-pitch-roll in degrees
    yw, pt, rl = (math.radians(a) for a in c["Rotation"])
    Rz = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pt), 0, math.sin(pt)], [0, 1, 0], [-math.sin(pt), 0, math.cos(pt)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(rl), -math.sin(rl)], [0, math.sin(rl), math.cos(rl)]])
    A = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    M = np.eye(4); M[:3, :3] = Rz @ Ry @ Rx @ A; M[:3, 3] = c["Position"]
    return M


FULL_T = list(range(2, T, 4))                                 # 24 frames, mid-way between keys at m=4


def yuv2rgb(b, S):                                            # one yuv420p10le frame -> RGB [H0/S, W0/S, 3] in 0..1 (BT.709 limited)
    a = torch.from_numpy(np.frombuffer(b, np.uint16).astype(np.float32)).to(DEV)
    y = ((a[:W0 * H0].view(H0, W0) - 64) / 876)[None, None]
    u, v = (((p.view(H0 // 2, W0 // 2) - 512) / 896)[None, None] for p in (a[W0 * H0:W0 * H0 * 5 // 4], a[W0 * H0 * 5 // 4:]))
    if S > 1: y, u, v = F.avg_pool2d(y, S), F.avg_pool2d(u, S // 2), F.avg_pool2d(v, S // 2)
    else: u, v = (F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False) for c in (u, v))
    y, u, v = y[0, 0], u[0, 0], v[0, 0]
    return torch.stack([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u], -1).clamp(0, 1)


def zipname(n):
    return f"{D}/v12_texture.zip" if n == "v12" else f"{D}/mv/{n}_texture_3712x2064_yuv420p10le.zip"


TRAIN_FT = list(range(0, T, 12))                             # 9 frames of the 13 training cameras, for training the post-filter


if __name__ == "__main__" and sys.argv[1:2] in (["full"], ["fulltrain"]):
    names, ts = (TEST, FULL_T) if sys.argv[1] == "full" else ([n for n in NAMES if n not in TEST], TRAIN_FT)
    arr = np.lib.format.open_memmap(f"{D}/mv_full_{'test' if sys.argv[1] == 'full' else 'train'}.npy", mode="w+", dtype=np.uint8, shape=(len(names), len(ts), H0, W0, 3))
    for i, n in enumerate(names):
        with zipfile.ZipFile(zipname(n)) as z, z.open(next(m for m in z.namelist() if m.endswith(".yuv"))) as f:
            for t in range(T):
                b = f.read(FR); assert len(b) == FR, (n, t)
                if t in ts: arr[i, ts.index(t)] = (yuv2rgb(b, 1) * 255 + 0.5).byte().cpu().numpy()
        print(n, "done", flush=True)
    arr.flush()
elif __name__ == "__main__":
    cams = {c["Name"]: c for c in json.load(open(f"{D}/cameras.json"))["cameras"]}
    inv12 = np.linalg.inv(c2w_cv(cams["v12"]))
    out = []
    for n in NAMES:
        c = cams[n]
        K = [[c["Focal"][0] / S, 0, (c["Principle_point"][0] + 0.5) / S - 0.5], [0, c["Focal"][1] / S, (c["Principle_point"][1] + 0.5) / S - 0.5], [0, 0, 1]]
        out.append(dict(name=n, K=K, viewmat=np.linalg.inv(inv12 @ c2w_cv(c)).tolist(), split="test" if n in TEST else "train"))
    json.dump(out, open(f"{D}/mv_cams.json", "w"), indent=1)
    arr = np.lib.format.open_memmap(f"{D}/mv_rgb.npy", mode="w+", dtype=np.uint8, shape=(len(NAMES), T, H, W, 3))
    for i, n in enumerate(NAMES):
        z = zipfile.ZipFile(zipname(n))
        with z.open(next(m for m in z.namelist() if m.endswith(".yuv"))) as f:
            for t in range(T):
                b = f.read(FR); assert len(b) == FR, (n, t)
                arr[i, t] = (yuv2rgb(b, S) * 255 + 0.5).byte().cpu().numpy()
        print(n, "done", flush=True)
    arr.flush()
    print("cams", [round(float(np.linalg.inv(np.array(c["viewmat"]))[0, 3]), 3) for c in out])
