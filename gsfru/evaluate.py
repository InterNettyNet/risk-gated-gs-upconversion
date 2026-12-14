"""Multi-view real test: keys every m frames of the tracked stream (train_stream.py), in-between frames made at the
held-out cameras (N3DV cam00; Choco v11, v13) and scored against their real images (and against the full-rate stream).
  hold      last key, rendered
  lin/cub   this method: positions linear / Catmull-Rom between keys, rotations nlerp (shortest arc), rendered
  rife      receiver renders the keys at the view, then 2D frame interpolation (RIFE v4.25) - same received data
  gate      cub, blended per pixel towards the fallback where the predicted shift (risk channel) exceeds 2 px
  blend     control for gate: the same mean weight, but uniform over the image (does the risk put it in the right place?)
  fallback  the full-rate stream at 1/4 resolution, upsampled (what the gate falls back to)
  full      the full-rate stream rendered (needs every frame sent: the upper bound)
  rife_cam  RIFE on the held-out camera's own real key frames (reference: as if that camera were a 2D video feed)
PSNR on the whole frame and on moving pixels (real image differs from that camera's temporal median by > 0.03).
Colours are interpolated linearly when the stream carries colour per frame.
Run with python -I. MVDS=<dataset, see mvdata> python -I evaluate.py [m [stream name, default stream_mv]]"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
from gsplat import rasterization
ROOT = os.path.dirname(os.path.abspath(__file__)); DEV = "cuda"
sys.path.insert(0, ROOT); import mvdata, rife_ifnet as ifnet
M = int(sys.argv[1]) if len(sys.argv) > 1 else 4
DS = mvdata.open_ds(os.environ.get("MVDS", "choco"))
VM, KS, T, H, W = DS.VM[DS.TE], DS.KS[DS.TE], DS.T, DS.H, DS.W
GT = DS.gt(slice(None))                                                                         # [nTE,T,H,W,3] uint8
MED = GT.float().median(1).values / 255                                                         # per camera temporal median
NAME = sys.argv[2] if len(sys.argv) > 2 else "stream_mv"
S = torch.load(f"{mvdata.RUNS}/{NAME}.pt", weights_only=True, mmap=True)          # long streams stay on the CPU
keep = DS.keep(S["means"])                                                                      # sender-side pruning (see mvdata)
P, Q = S["means"][:, keep], S["quats"][:, keep]; sc, op, rgb = S["scales"][keep].to(DEV), S["opac"][keep].to(DEV), S["rgb"]
rgb = rgb[:, keep] if rgb.dim() == 3 else rgb[keep]
print(f"{DS.name} {NAME}: {int(keep.sum())} of {len(keep)} Gaussians kept", flush=True)
G = lambda x: x.to(DEV).float()
rife = ifnet.load(os.environ.get("RIFE_WEIGHTS", f"{ROOT}/../weights/rife/flownet.pkl")); rh, rw = (-H) % 128, (-W) % 128

col = (lambda t: G(rgb[t])) if rgb.dim() == 3 else (lambda t: G(rgb))
def render(p, q, c):
    return rasterization(p, F.normalize(q, dim=-1), sc, op, c, VM, KS, W, H, sh_degree=None, packed=False)[0].clamp(0, 1)   # [nTE,H,W,3]

def render_risk(p, q, c, risk):                              # colour + predicted shift r f / z, each held-out view with its own f and z
    o, a = zip(*(rasterization(p, F.normalize(q, dim=-1), sc, op, torch.cat([c, (risk * KS[v, 0, 0] / (p @ VM[v, 2, :3] + VM[v, 2, 3]).clamp_min(0.1))[:, None]], -1),
                               VM[v:v + 1], KS[v:v + 1], W, H, sh_degree=None, packed=False)[:2] for v in range(len(VM))))
    o, a = torch.cat(o), torch.cat(a)
    return o[..., :3].clamp(0, 1), o[..., 3:], a              # shift channel is alpha-composited like a colour

def nlerp(q1, q2, s): return F.normalize(q1 * (1 - s) + q2 * torch.sign((q1 * q2).sum(-1, keepdim=True)) * s, dim=-1)   # shortest arc

def rife_mid(x, y, s):                                        # [2,H,W,3] each
    f = lambda im: F.pad(im.permute(0, 3, 1, 2), (0, rw, 0, rh), mode="replicate")
    return rife(torch.cat([f(x), f(y)], 1), s, [16, 8, 4, 2, 1])[2][-1][:, :, :H, :W].permute(0, 2, 3, 1).clamp(0, 1)

def scores(x, g, mov):
    e = ((x - g) ** 2).mean(-1)                               # [2,H,W]
    return 10 * torch.log10(1 / e.mean()).item(), 10 * torch.log10(1 / e[mov].mean()).item()

names = ["hold", "lin", "cub", "gate", "blend", "fallback", "rife", "full", "rife_cam"]
res = {n: [] for n in names}; vs_full = {n: [] for n in ["hold", "lin", "cub", "gate", "blend", "fallback", "rife"]}
tail = {n: [] for n in ["cub", "gate", "blend", "fallback"]}            # 99th percentile of squared error vs real, per frame
with torch.no_grad():
    for t in range(M + 1, T - 2 * M):
        if t % M == 0: continue
        k = t // M; s = (t % M) / M
        if (k + 2) * M >= T: break
        p0, p1, p2, p3 = (G(P[(k + i) * M]) for i in (-1, 0, 1, 2))
        q1, q2 = G(Q[k * M]), G(Q[(k + 1) * M])
        g = GT[:, t].float() / 255; mov = ((g - MED).abs().mean(-1) > 0.03)
        c1, c2 = col(k * M), col((k + 1) * M); ct = c1 * (1 - s) + c2 * s
        k1, k2 = render(p1, q1, c1), render(p2, q2, c2)
        pc = 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)
        a_, j3 = (p2 - 2 * p1 + p0).norm(dim=-1), (p3 - 3 * p2 + 3 * p1 - p0).norm(dim=-1)
        risk = j3 * s * (1 - s) / 4 + 0.25 * a_ * s * (1 - s) * (j3 > a_).float()
        qs = nlerp(q1, q2, s)
        cub, sh, al = render_risk(pc, qs, ct, risk)
        full = render(G(P[t]), G(Q[t]), col(t))
        fb = F.interpolate(F.avg_pool2d(full.permute(0, 3, 1, 2), 4), size=(H, W), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
        wg = 1 / (1 + (sh / 2.0) ** 4) * al + (1 - al)
        out = dict(hold=k1, lin=render(p1 + (p2 - p1) * s, qs, ct), cub=cub, gate=wg * cub + (1 - wg) * fb, fallback=fb,
                   blend=wg.mean((1, 2, 3), keepdim=True) * cub + (1 - wg.mean((1, 2, 3), keepdim=True)) * fb,
                   rife=rife_mid(k1, k2, s), full=full,
                   rife_cam=rife_mid(GT[:, k * M].float() / 255, GT[:, (k + 1) * M].float() / 255, s))
        for n in tail: tail[n].append(torch.quantile(((out[n] - g) ** 2).mean(-1).reshape(-1)[::7], 0.99).item())
        for n in names: res[n].append(scores(out[n], g, mov))
        for n in vs_full: vs_full[n].append(10 * torch.log10(1 / ((out[n] - out["full"]) ** 2).mean()).item())
n = len(res["hold"])
print(f"m={M} ({30 / M:.1f} fps keys -> 30 fps), {n} in-between frames x {len(DS.TE)} held-out cameras ({DS.name}); moving pixels {100 * float(mov.float().mean()):.1f}% (last frame)")
print("  method     PSNR vs real (all / moving)   PSNR vs full-rate stream")
for k_ in names:
    a = np.array(res[k_]); vf = f"{np.mean(vs_full[k_]):6.2f}" if k_ in vs_full else "     -"
    print(f"  {k_:9s}  {a[:, 0].mean():6.2f} / {a[:, 1].mean():6.2f}               {vf}")
print("  99th percentile of per-pixel squared error (as PSNR):", ", ".join(f"{n} {10 * np.log10(1 / np.mean(v)):.2f}" for n, v in tail.items()),
      f"; gate weight on Gaussians, last frame {float(wg.mean()):.2f}")
for a_, b_ in [("cub", "rife"), ("cub", "lin"), ("cub", "hold"), ("gate", "cub"), ("gate", "blend"), ("gate", "fallback")]:
    for j, lab in ((0, "all"), (1, "moving")):
        d = np.array(res[a_])[:, j] - np.array(res[b_])[:, j]
        print(f"  {a_} - {b_} ({lab}): {d.mean():+.3f} dB, 95% CI +-{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}, {100 * (d > 0).mean():.0f}% of frames better")
