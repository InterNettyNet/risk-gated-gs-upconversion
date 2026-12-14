"""Paper figure: qualitative crops at the held-out camera, and receiver timing. Same methods and constants as
evaluate.py (cubic + risk channel, gate at 2 px towards the 1/4-resolution fallback, RIFE on rendered keys).
  MVDS=n3dv/<scene> python -I make_fig.py <stream name> <m>  -> ../paper/fig/<scene>_m<m>_*.png and .json
The frame is the in-between frame (s = 1/2) where cubic interpolation has the largest error on moving pixels."""
import json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from gsplat import rasterization
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = f"{HERE}/../paper/fig"; DEV = "cuda"
sys.path.insert(0, HERE); import mvdata, rife_ifnet as ifnet
NAME, M = sys.argv[1], int(sys.argv[2])
DS = mvdata.open_ds(os.environ.get("MVDS", "choco")); TAG = DS.name.split("/")[-1].split("@")[0]
VM, KS, T, H, W = DS.VM[DS.TE][:1], DS.KS[DS.TE][:1], DS.T, DS.H, DS.W
GT = DS.gt(slice(None))[:1]; MED = GT.float().median(1).values / 255
S = torch.load(f"{mvdata.RUNS}/{NAME}.pt", weights_only=True, mmap=True); keep = DS.keep(S["means"])
P, Q = S["means"][:, keep], S["quats"][:, keep]; sc, op, rgb = S["scales"][keep].to(DEV), S["opac"][keep].to(DEV), S["rgb"]
rgb = rgb[:, keep] if rgb.dim() == 3 else rgb[keep]
G = lambda x: x.to(DEV).float(); col = (lambda t: G(rgb[t])) if rgb.dim() == 3 else (lambda t: G(rgb))
rife = ifnet.load(os.environ.get("RIFE_WEIGHTS", f"{HERE}/../weights/rife/flownet.pkl")); rh, rw = (-H) % 128, (-W) % 128

def nlerp(q1, q2, s): return F.normalize(q1 * (1 - s) + q2 * torch.sign((q1 * q2).sum(-1, keepdim=True)) * s, dim=-1)   # shortest arc

def render(p, q, c, extra=None):
    cc = c if extra is None else torch.cat([c, extra], -1)
    o, a, _ = rasterization(p, F.normalize(q, dim=-1), sc, op, cc, VM, KS, W, H, sh_degree=None, packed=False)
    return (o.clamp(0, 1), None, None) if extra is None else (o[..., :3].clamp(0, 1), o[..., 3:], a)

def rife_mid(x, y, s):
    f = lambda im: F.pad(im.permute(0, 3, 1, 2), (0, rw, 0, rh), mode="replicate")
    return rife(torch.cat([f(x), f(y)], 1), s, [16, 8, 4, 2, 1])[2][-1][:, :, :H, :W].permute(0, 2, 3, 1).clamp(0, 1)

def frame_out(t):
    k, s = t // M, (t % M) / M
    p0, p1, p2, p3 = (G(P[(k + i) * M]) for i in (-1, 0, 1, 2)); q1, q2 = G(Q[k * M]), G(Q[(k + 1) * M])
    c1, c2 = col(k * M), col((k + 1) * M); ct = c1 * (1 - s) + c2 * s
    pc = 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)
    a_, j3 = (p2 - 2 * p1 + p0).norm(dim=-1), (p3 - 3 * p2 + 3 * p1 - p0).norm(dim=-1)
    risk = j3 * s * (1 - s) / 4 + 0.25 * a_ * s * (1 - s) * (j3 > a_).float()
    zc = torch.einsum("nk,vjk->vnj", pc, VM[:, :3, :3])[..., 2] + VM[:, None, 2, 3]
    cub, sh, al = render(pc, nlerp(q1, q2, s), ct, (risk * KS[0, 0, 0] / zc.clamp_min(0.1)[0])[:, None])   # one view
    full = render(G(P[t]), G(Q[t]), col(t))[0]
    fb = F.interpolate(F.avg_pool2d(full.permute(0, 3, 1, 2), 4), size=(H, W), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
    wg = 1 / (1 + (sh / 2.0) ** 4) * al + (1 - al)
    k1, k2 = render(p1, q1, c1)[0], render(p2, q2, c2)[0]
    return dict(hold=k1, rife=rife_mid(k1, k2, s), cub=cub, gate=wg * cub + (1 - wg) * fb, fallback=fb, full=full), sh, wg

with torch.no_grad():
    cand = [t for t in range(M + M // 2, T - 2 * M, M) if (t // M + 2) * M < T]
    def err(t):
        o, _, _ = frame_out(t); g = GT[:, t].float() / 255; mov = (g - MED).abs().mean(-1) > 0.03
        return float(((o["cub"] - g) ** 2).mean(-1)[mov].mean()) if mov.any() else 0.0
    errs = [err(t) for t in cand]; t = cand[int(np.argmax(errs))]
    out, sh, wg = frame_out(t); g = GT[:, t].float() / 255; mov = (g - MED).abs().mean(-1) > 0.03
    # crop: the 40% x 40% window with the most cubic-interpolation error
    e = ((out["cub"] - g) ** 2).mean(-1)[0]; ch, cw = int(H * 0.4), int(W * 0.4)
    ii = F.avg_pool2d(e[None, None], (ch, cw), stride=4)[0, 0]; y0, x0 = np.unravel_index(int(ii.argmax()), ii.shape); y0, x0 = 4 * y0, 4 * x0
    os.makedirs(FIG, exist_ok=True); stem = f"{FIG}/{TAG}_m{M}"
    save = lambda im, n: Image.fromarray((im[y0:y0 + ch, x0:x0 + cw].cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(f"{stem}_{n}.png")
    save(g[0], "gt")
    res = {}
    for n in ["hold", "rife", "cub", "gate", "fallback", "full"]:
        save(out[n][0], n); d = ((out[n] - g) ** 2).mean(-1)
        res[n] = dict(crop=10 * np.log10(1 / float(d[0, y0:y0 + ch, x0:x0 + cw].mean())), moving=10 * np.log10(1 / float(d[mov].mean())))
    # colour maps without matplotlib: a few anchor colours of magma / viridis, linearly interpolated
    MAGMA = np.array([[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]]) / 255
    VIRIDIS = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]) / 255
    def cmap(x, lut):
        x = np.clip(x, 0, 1) * (len(lut) - 1); i = np.minimum(x.astype(int), len(lut) - 2); f = (x - i)[..., None]
        return torch.from_numpy(lut[i] * (1 - f) + lut[i + 1] * f).float()
    save(cmap((sh[0, ..., 0] / 4).cpu().numpy(), MAGMA), "risk")                                       # predicted shift, 0..4 px
    save(cmap((1 - wg[0, ..., 0]).cpu().numpy(), VIRIDIS), "weight")                                   # weight on the fallback
    for n in ["rife", "cub", "gate"]:
        save(cmap(((out[n][0] - g[0]).abs().mean(-1) * 4).cpu().numpy(), MAGMA), f"err_{n}")          # |error|, 0..0.25
    # full frame with the crop box, for the teaser
    full_img = (g[0].cpu().numpy() * 255).astype(np.uint8).copy(); b = 3
    for yy, xx in ((slice(y0, y0 + b), slice(x0, x0 + cw)), (slice(y0 + ch - b, y0 + ch), slice(x0, x0 + cw)), (slice(y0, y0 + ch), slice(x0, x0 + b)), (slice(y0, y0 + ch), slice(x0 + cw - b, x0 + cw))):
        full_img[yy, xx] = (255, 210, 0)
    Image.fromarray(full_img).save(f"{stem}_frame.png")

    # ---- timing at this resolution, one view: what the receiver runs per displayed in-between frame ----
    def tm(fn, n=30):
        for _ in range(5): fn()
        torch.cuda.synchronize(); ts = []
        for _ in range(n):
            a = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True); a.record(); fn(); b_.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b_))
        return float(np.median(ts))
    k, s = t // M, 0.5
    p0, p1, p2, p3 = (G(P[(k + i) * M]) for i in (-1, 0, 1, 2)); q1, q2 = G(Q[k * M]), G(Q[(k + 1) * M]); c1, c2 = col(k * M), col((k + 1) * M)
    lo = F.avg_pool2d(out["full"].permute(0, 3, 1, 2), 4)                    # the 1/4-resolution fallback as received
    def ours(gate=True):
        pc = 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)
        qs, cs = nlerp(q1, q2, s), c1 * (1 - s) + c2 * s
        if not gate: return render(pc, qs, cs)[0]
        a_, j3 = (p2 - 2 * p1 + p0).norm(dim=-1), (p3 - 3 * p2 + 3 * p1 - p0).norm(dim=-1)
        risk = j3 * s * (1 - s) / 4 + 0.25 * a_ * s * (1 - s) * (j3 > a_).float()
        zc = torch.einsum("nk,vjk->vnj", pc, VM[:, :3, :3])[..., 2] + VM[:, None, 2, 3]
        c_, sh_, al_ = render(pc, qs, cs, (risk * KS[0, 0, 0] / zc.clamp_min(0.1)[0])[:, None])
        fb = F.interpolate(lo, size=(H, W), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
        w_ = 1 / (1 + (sh_ / 2.0) ** 4) * al_ + (1 - al_); return w_ * c_ + (1 - w_) * fb
    k1, k2 = out["hold"], render(p2, q2, c1)[0]
    timing = dict(render_key=tm(lambda: render(p1, q1, c1)), ours_cub=tm(lambda: ours(False)), ours_gate=tm(ours), rife=tm(lambda: rife_mid(k1, k2, s)))
    n_g = int(keep.sum())
json.dump(dict(scene=DS.name, stream=NAME, m=M, t=t, crop=[int(y0), int(x0), ch, cw], H=H, W=W, gaussians=n_g, psnr=res, timing_ms=timing,
               gpu=torch.cuda.get_device_name()), open(f"{stem}.json", "w"), indent=1)
print(json.dumps(dict(t=t, psnr=res, timing_ms=timing, gaussians=n_g), indent=1))
