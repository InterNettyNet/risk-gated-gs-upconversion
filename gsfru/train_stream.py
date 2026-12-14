"""Sender side, offline: a tracked Gaussian stream (same ids every frame) from the 13 training cameras of
ChocoFountainBxl, in the manner of Dynamic 3D Gaussians (Luiten et al., 3DV 2024), re-implemented on gsplat:
  frame 0: init one Gaussian per 2x2 px of v12's MPEG depth, optimise everything (no densification);
  frame t: colours, scales, opacities fixed; positions and rotations start from a constant-velocity guess and are
  optimised against frame t, with local rigidity, rotation similarity and isometry losses on k nearest neighbours.
Held-out cameras (v11, v13; N3DV cam00) are never used. Dataset from $MVDS (see mvdata.py; default choco). Run with python -I.
With "dens": frame 0 grows and prunes Gaussians (gsplat DefaultStrategy) and colours are re-fitted every frame
(the stream then carries colour per frame).
Writes $RUNS/stream_<dataset>[_dens].pt (default ../runs). python -I train_stream.py [iters0 iters_t [dens]]"""
import math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from gsplat import rasterization
ROOT = os.path.dirname(os.path.abspath(__file__)); DEV = "cuda"
I0, IT = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (4000, 300)
DENS = len(sys.argv) > 3 and sys.argv[3] == "dens"
sys.path.insert(0, ROOT); import mvdata
DS = mvdata.open_ds(os.environ.get("MVDS", "choco"))        # dataset: choco (default), n3dv/<scene>[@s]
VM, KS, TR, TE, T, H, W, frame = DS.VM, DS.KS, DS.TR, DS.TE, DS.T, DS.H, DS.W, DS.frame
torch.manual_seed(0)
P0, c0, s0, z0 = DS.init()
N = len(P0); print(DS.name, "Gaussians", N, flush=True)
logit = lambda x: torch.log(x / (1 - x))
prm = torch.nn.ParameterDict(dict(means=P0.clone(), quats=torch.tensor([1., 0, 0, 0], device=DEV).repeat(N, 1),
           scales=torch.log(s0)[:, None].repeat(1, 3), opacities=torch.full((N,), 2.0, device=DEV),
           colors=logit(c0.clamp(0.02, 0.98))))

_g = torch.exp(-((torch.arange(11, device=DEV) - 5.0) ** 2) / (2 * 1.5 ** 2)); _g = (_g / _g.sum())
_w = (_g[:, None] * _g[None])[None, None].repeat(3, 1, 1, 1)
def ssim(a, b):                                               # [B,H,W,3] in [0,1]
    a, b = a.permute(0, 3, 1, 2), b.permute(0, 3, 1, 2); f = lambda x: F.conv2d(x, _w, padding=5, groups=3)
    ma, mb = f(a), f(b); va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean()

def render(means, quats, idx, col=None, info=False):
    out, _, inf = rasterization(means, F.normalize(quats, dim=-1), prm["scales"].exp(), torch.sigmoid(prm["opacities"]),
                                torch.sigmoid(prm["colors"] if col is None else col), VM[idx], KS[idx], W, H, sh_degree=None, packed=False)
    return (out, inf) if info else out

def photo(out, gt): return 0.8 * (out - gt).abs().mean() + 0.2 * (1 - ssim(out, gt))
psnr = lambda a, b: (10 * torch.log10(1 / ((a - b) ** 2).mean())).item()

# ---- frame 0 ----
t0 = time.time(); gt0 = frame(0)
opts = {k: torch.optim.Adam([prm[k]], lr=lr) for k, lr in dict(means=2e-4, quats=1e-3, scales=5e-3, opacities=5e-2, colors=5e-3).items()}
if DENS:
    from gsplat.strategy import DefaultStrategy
    strat = DefaultStrategy(refine_stop_iter=int(I0 * 0.7), reset_every=3000)
    strat.check_sanity(prm, opts); sstate = strat.initialize_state(scene_scale=float(z0.median()))
for it in range(I0):
    opts["means"].param_groups[0]["lr"] = 2e-4 * 0.01 ** (it / I0)
    idx = [TR[i] for i in torch.randperm(len(TR))[:3]]
    out, inf = render(prm["means"], prm["quats"], idx, info=True)
    if DENS: strat.step_pre_backward(prm, opts, sstate, it, inf)
    loss = photo(out, gt0[idx])
    for o in opts.values(): o.zero_grad()
    loss.backward()
    for o in opts.values(): o.step()
    if DENS: strat.step_post_backward(prm, opts, sstate, it, inf, packed=False)
N = len(prm["means"]); print("Gaussians after frame 0", N, flush=True)
with torch.no_grad():
    o = render(prm["means"], prm["quats"], TR + TE)
    print(f"frame 0: {time.time() - t0:.0f} s, PSNR train {psnr(o[:len(TR)], gt0[TR]):.2f}, test {psnr(o[len(TR):], gt0[TE]):.2f}", flush=True)
prm = {k: v.detach() for k, v in prm.items()}

# ---- neighbours (frame 0) ----
KN = 20
with torch.no_grad():
    nb = torch.empty(N, KN, dtype=torch.long, device=DEV); nd = torch.empty(N, KN, device=DEV)
    for i in range(0, N, 512):
        dd, ii = torch.cdist(prm["means"][i:i + 512], prm["means"]).topk(KN + 1, largest=False)
        nb[i:i + 512], nd[i:i + 512] = ii[:, 1:], dd[:, 1:]
    wnb = torch.exp(-2000 * nd ** 2)
    d0 = nd

def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)
def qrot(q, v):                                               # rotate v by unit q
    qv = torch.cat([torch.zeros_like(v[..., :1]), v], -1)
    return qmul(qmul(q, qv), q * torch.tensor([1., -1, -1, -1], device=DEV))[..., 1:]

# ---- frames 1..T-1 ----
pm, pq, pc = prm["means"].clone(), F.normalize(prm["quats"], dim=-1), prm["colors"].clone()
pmm, pqq = pm, pq                                             # frame t-2
hist_m, hist_q, hist_c = [pm.cpu()], [pq.half().cpu()], [pc.half().cpu()]   # rotations and colours kept in fp16
for t in range(1, T):
    gt = frame(t)
    m = 2 * pm - pmm; q = F.normalize(2 * pq - pqq, dim=-1); c = pc.clone()
    m.requires_grad_(True); q.requires_grad_(True); c.requires_grad_(DENS)
    opt = torch.optim.Adam([dict(params=[m], lr=1e-4), dict(params=[q], lr=1e-3)] + ([dict(params=[c], lr=2.5e-3)] if DENS else []))
    off_prev = pm[nb] - pm[:, None]                           # [N,K,3]
    for it in range(IT):
        idx = [TR[i] for i in torch.randperm(len(TR))[:3]]
        qn = F.normalize(q, dim=-1)
        rel = qmul(qn, pq * torch.tensor([1., -1, -1, -1], device=DEV))                    # rotation since t-1
        off = m[nb] - m[:, None]
        rigid = (wnb[..., None] * (off_prev - qrot((rel * torch.tensor([1., -1, -1, -1], device=DEV))[:, None].expand(-1, KN, -1), off))).norm(dim=-1).mean()
        rot = (wnb[..., None] * (rel[nb] - rel[:, None])).norm(dim=-1).mean()
        iso = (wnb * (off.norm(dim=-1) - d0).abs()).mean()
        loss = photo(render(m, qn, idx, c), gt[idx]) + 4 * rigid + 4 * rot + 2 * iso
        opt.zero_grad(); loss.backward(); opt.step()
    pmm, pqq = pm, pq
    pm, pq, pc = m.detach().clone(), F.normalize(q.detach(), dim=-1), c.detach().clone()
    hist_m.append(pm.cpu()); hist_q.append(pq.half().cpu()); hist_c.append(pc.half().cpu())
    if t % 8 == 0 or t == T - 1:
        with torch.no_grad():
            o = render(pm, pq, TR + TE, pc)
            print(f"frame {t}: {time.time() - t0:.0f} s, PSNR train {psnr(o[:len(TR)], gt[TR]):.2f}, test {psnr(o[len(TR):], gt[TE]):.2f}", flush=True)
os.makedirs(f"{mvdata.RUNS}", exist_ok=True)
torch.save(dict(means=torch.stack(hist_m), quats=torch.stack(hist_q), scales=prm["scales"].exp().cpu(), opac=torch.sigmoid(prm["opacities"]).cpu(),
                rgb=torch.sigmoid(torch.stack(hist_c).float()).half() if DENS else torch.sigmoid(prm["colors"]).cpu(), iters=(I0, IT), secs=time.time() - t0),
           f"{mvdata.RUNS}/stream_{DS.tag}{'_dens' if DENS else ''}.pt")
print("saved", flush=True)
