"""Freshness experiment: Gaussians that remember when each part was last observed.

Geometry is the ground-truth posed mesh (oracle); appearance (colour + opacity) is
estimated every frame from the currently active input cameras only. This isolates the
question: how good is carried-over appearance for parts no camera sees right now, and
does the elapsed time since the last observation predict its error?

  python fresh.py check              # camera / projection sanity check on frame 0
  python fresh.py run --drop 2.0     # one camera-dropout schedule (seconds hidden; 0 = none)

Conditions rendered into the 12 held-out cameras:
  B0  now only      : colour from the current frame; unobserved Gaussians are empty (holes)
  B1  naive carry   : unobserved Gaussians keep their last observed value, no age
  P1  fresh, 2-state: now/memory blended by observation quality q and memory freshness w
  P2  fresh, 3-state: P1, then decays towards a body-part prior as w falls; never-seen -> prior
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F, imageio.v2 as imageio
from gsplat import rasterization

DEV = "cuda"
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA, RUNS = f"{ROOT}/data", f"{ROOT}/runs"
FPS, N_GAUSS, EPS_DEPTH, KAPPA = 15, 120_000, 0.02, 0.5
CONDS = ["B0", "B1", "P1", "P2"]
CLASSES = ["obs", "t<0.5", "0.5-1", "1-2", "2-4", "t>4", "never"]


# ---------------------------------------------------------------- data
def load():
    meta = json.load(open(f"{DATA}/transforms.json"))
    K = torch.tensor([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]], device=DEV)
    cams = []
    for c in meta["cams"]:
        c2w = torch.tensor(c["c2w"]) @ torch.diag(torch.tensor([1., -1, -1, 1]))  # GL -> CV
        cams.append(dict(name=c["name"], split=c["split"], viewmat=torch.linalg.inv(c2w).to(DEV), pos=c2w[:3, 3].to(DEV)))
    g = np.load(f"{DATA}/geom.npz")
    verts, tris, grp, off = [], [], [], 0
    for p, name in enumerate(meta["people"]):
        v = torch.from_numpy(g[f"{name}_verts"]); t = torch.from_numpy(g[f"{name}_tris"]).long()
        verts.append(v); tris.append(t + off); off += v.shape[1]
        grp.append(torch.from_numpy(g[f"{name}_mat"]).long() + 100 * p)  # (person, material) prior group
    return meta, K, cams, torch.cat(verts, 1).to(DEV), torch.cat(tris).to(DEV), torch.cat(grp).to(DEV)


def load_img(cam, t):  # premultiplied RGBA float on GPU
    x = torch.from_numpy(imageio.imread(f"{DATA}/images/{cam['name']}_{t:03d}.png")).to(DEV).float() / 255
    return torch.cat([x[..., :3] * x[..., 3:], x[..., 3:]], -1)


# ---------------------------------------------------------------- Gaussians on the posed mesh
def mat_to_quat(m):  # (...,3,3) -> wxyz
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = m.flatten(-2).unbind(-1)
    qa = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    qa = qa.clamp_min(0).sqrt()
    cand = torch.stack([
        torch.stack([qa[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, qa[..., 1] ** 2, m10 + m01, m02 + m20], -1),
        torch.stack([m02 - m20, m10 + m01, qa[..., 2] ** 2, m12 + m21], -1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, qa[..., 3] ** 2], -1)], -2)
    cand = cand / (2 * qa[..., None].clamp_min(0.1))
    return cand.gather(-2, qa.argmax(-1)[..., None, None].expand(*qa.shape[:-1], 1, 4))[..., 0, :]


def anchors(v0, tris, n_total=N_GAUSS, seed=0):
    torch.manual_seed(seed)
    tri = v0[tris]
    area = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1) / 2
    cnt = (n_total * area / area.sum()).round().clamp_min(1).long()
    fid = torch.repeat_interleave(torch.arange(len(tris), device=DEV), cnt)
    bary = torch.distributions.Dirichlet(torch.ones(3, device=DEV)).sample((len(fid),))
    return fid, bary, (area[fid] / cnt[fid]).sqrt() * 0.5


def gaussians(vt, tris, fid, bary, sig):
    tri = vt[tris[fid]]
    means = (bary[:, :, None] * tri).sum(1)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = F.normalize(torch.cross(e1, e2, dim=-1), dim=-1); t1 = F.normalize(e1, dim=-1)
    quats = mat_to_quat(torch.stack([t1, torch.cross(n, t1, dim=-1), n], -1))
    return means, quats, torch.stack([sig, sig, sig * 0.1], -1), n


def render(g, opac, colors, cam, K, W, H, mode="RGB"):
    means, quats, scales, _ = g
    out, alpha, _ = rasterization(means, quats, scales, opac, colors, cam["viewmat"][None], K[None], W, H,
                                  sh_degree=None, packed=False, render_mode=mode)
    return out[0], alpha[0, ..., 0]


def observe(g, cams, imgs, K, W, H):
    """Per Gaussian: cos-weighted mean of premultiplied RGBA over the cameras that see it."""
    means, _, _, nrm = g
    N = len(means)
    acc, wsum = torch.zeros(N, 4, device=DEV), torch.zeros(N, device=DEV)
    ones, zeros3 = torch.ones(N, device=DEV), torch.zeros(N, 3, device=DEV)
    for c, img in zip(cams, imgs):
        out, _ = render(g, ones, zeros3, c, K, W, H, "RGB+ED")
        pc = means @ c["viewmat"][:3, :3].T + c["viewmat"][:3, 3]
        z = pc[:, 2]
        uv = (pc @ K.T)[:, :2] / z.clamp_min(1e-6)[:, None]
        grid = torch.stack([uv[:, 0] / W * 2 - 1, uv[:, 1] / H * 2 - 1], -1)[None, None]
        d = F.grid_sample(out[..., 3][None, None], grid, mode="nearest", align_corners=False)[0, 0, 0]
        rgba = F.grid_sample(img.permute(2, 0, 1)[None], grid, align_corners=False)[0, :, 0].T
        cosv = (nrm * F.normalize(c["pos"] - means, dim=-1)).sum(-1).abs()  # abs: robust to winding
        vis = (z > 0) & (grid[0, 0].abs() < 1).all(-1) & (z < d + EPS_DEPTH) & (cosv > 0.1)
        w = cosv * vis
        acc += w[:, None] * rgba; wsum += w
    a = acc[:, 3] / wsum.clamp_min(1e-6)
    rgb = acc[:, :3] / acc[:, 3:].clamp_min(1e-4)
    return torch.cat([rgb.clamp(0, 1), a[:, None]], -1), wsum


def active_cams(t, drop):
    """1 s with all cameras, then repeating windows: `drop` seconds with 3 adjacent of the 8
    cameras hidden (a 135-degree arc, moving each window), then 1 s with all cameras."""
    if drop <= 0 or t < FPS:
        return list(range(8))
    period, hide = int(round((drop + 1) * FPS)), int(round(drop * FPS))
    k, ph = divmod(t - FPS, period)
    if ph >= hide:
        return list(range(8))
    off = {(3 * k + j) % 8 for j in range(3)}
    return [i for i in range(8) if i not in off]


def group_mean(x, gid, mask):  # per (person, material) mean of x over mask, gathered back
    n_g = int(gid.max()) + 1
    s = torch.zeros(n_g, x.shape[1], device=DEV).index_add_(0, gid[mask], x[mask])
    c = torch.zeros(n_g, device=DEV).index_add_(0, gid[mask], torch.ones(int(mask.sum()), device=DEV))
    return (s / c.clamp_min(1)[:, None])[gid]


def spearman(a, b):
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


# ---------------------------------------------------------------- experiment
def run(args):
    meta, K, cams, verts, tris, grp = load()
    W, H, T = meta["w"], meta["h"], meta["T"]
    inp = [c for c in cams if c["split"] == "input"]; ho = [c for c in cams if c["split"] == "heldout"]
    fid, bary, sig = anchors(verts[0], tris)
    gid = grp[fid]; N = len(fid)
    gen = torch.Generator(device=DEV).manual_seed(1)
    drift_dir = F.normalize(torch.randn(int(gid.max()) + 1, 3, device=DEV, generator=gen), dim=-1)
    print(f"gaussians {N}, frames {T}, drop {args.drop}s, T_decay {args.tdecay}s")

    mem = torch.zeros(N, 4, device=DEV); last = torch.zeros(N, 4, device=DEV)
    t_last = torch.full((N,), -1e9, device=DEV); seen = torch.zeros(N, dtype=torch.bool, device=DEV)
    n_obs = torch.zeros(N, device=DEV)
    sse = {c: torch.zeros(len(CLASSES)) for c in CONDS}; holes = {c: torch.zeros(len(CLASSES)) for c in CONDS}
    npx = torch.zeros(len(CLASSES)); calib = []; t_upd = []; t_ren = []
    qual = None
    for t in range(T):
        act = active_cams(t, args.drop)
        g = gaussians(verts[t], tris, fid, bary, sig)
        imgs = [load_img(inp[i], t) for i in act]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        # ---- update (the part that would run live)
        now, wsum = observe(g, [inp[i] for i in act], imgs, K, W, H)
        obs = wsum > 1e-3
        q = (1 - torch.exp(-wsum / KAPPA)) * obs
        tau = (t - t_last) / FPS
        wm = torch.exp(-tau / args.tdecay) * seen
        prior = group_mean(mem, gid, seen)
        den = q + (1 - q) * wm                       # confidence: current evidence + fresh memory
        blend = (q[:, None] * now + ((1 - q) * wm)[:, None] * mem) / den.clamp_min(1e-6)[:, None]
        p1 = torch.where(obs[:, None], blend, mem * seen[:, None])   # 2-state: unobserved -> memory as is
        conf = den.clamp(0, 1)
        p2 = conf[:, None] * p1 + (1 - conf)[:, None] * prior        # 3-state: stale -> prior
        u_p2 = 1 - conf
        out = {"B0": now * obs[:, None],
               "B1": torch.where(obs[:, None], now, last * seen[:, None]),
               "P1": p1, "P2": p2}
        mem = torch.where(obs[:, None], p1, mem)
        last = torch.where(obs[:, None], now, last)
        t_last = torch.where(obs, torch.full_like(t_last, t), t_last); seen |= obs; n_obs += obs
        torch.cuda.synchronize(); t_upd.append(time.perf_counter() - t0)

        # ---- evaluation in held-out cameras
        tau_now = ((t - t_last) / FPS).clamp(max=10)
        aux_feat = torch.stack([obs.float(), tau_now, (~seen).float(), u_p2, 1 / (1 + n_obs)], -1)
        # carried Gaussians are placed by an estimated motion that drifts while unobserved:
        # displacement = drift speed * time unseen (capped 4 s), one random direction per body part
        disp = args.drift * tau_now.clamp(max=4)[:, None] * drift_dir[gid] * (~obs)[:, None]
        gd = (g[0] + disp,) + g[1:]
        for c in ho:
            gt = load_img(c, t)
            fg = gt[..., 3] > 0.5
            aux, a_aux = render(g, torch.ones(N, device=DEV), aux_feat, c, K, W, H)
            aux = aux / a_aux.clamp_min(1e-6)[..., None]
            cls = 1 + torch.bucketize(aux[..., 1], torch.tensor([0.5, 1, 2, 4], device=DEV))
            cls = torch.where(aux[..., 2] > 0.5, torch.full_like(cls, 6), cls)
            cls = torch.where(aux[..., 0] > 0.5, torch.full_like(cls, 0), cls)
            core = ~(F.max_pool2d((~fg).float()[None, None], 5, 1, 2)[0, 0] > 0)  # drop 2-px silhouette band
            valid = core & (a_aux > 0.5)
            npx += torch.bincount(cls[valid], minlength=len(CLASSES)).cpu().float()
            for name in CONDS:
                if c is ho[0]:
                    torch.cuda.synchronize(); r0 = time.perf_counter()
                img, a = render(gd, out[name][:, 3], out[name][:, :3], c, K, W, H)
                if c is ho[0]:
                    torch.cuda.synchronize(); t_ren.append(time.perf_counter() - r0)
                err = ((img - gt[..., :3]) ** 2).mean(-1)
                sse[name] += torch.zeros(len(CLASSES), device=DEV).index_add_(0, cls[valid], err[valid]).cpu()
                holes[name] += torch.bincount(cls[valid & (a < 0.5)], minlength=len(CLASSES)).cpu().float()
                if name == "P2" and t % 3 == 0:
                    sel = valid & (cls > 0)  # unobserved pixels only
                    l1 = (img - gt[..., :3]).abs().mean(-1)
                    calib.append(torch.stack([aux[..., 3][sel], aux[..., 4][sel], l1[sel]], -1).cpu())
            # qualitative: the held-out view with most unobserved pixels at the end of the 1st window
            if t == FPS + int(round(args.drop * FPS)) - 1 or (args.drop <= 0 and t == T // 2):
                frac = float((valid & (cls > 0)).sum())
                if qual is None or frac > qual[0]:
                    imgs_q = [gt[..., :3]] + [render(gd, out[n][:, 3], out[n][:, :3], c, K, W, H)[0] for n in CONDS]
                    p2img = imgs_q[-1]; u_img = aux[..., 3:4] * (a_aux[..., None] > 0.5)
                    gray = p2img.mean(-1, keepdim=True).expand_as(p2img)
                    honest = p2img * (1 - u_img) + (0.35 + 0.3 * gray) * u_img  # inferred parts shown desaturated
                    heat = torch.cat([u_img, 1 - u_img, torch.zeros_like(u_img)], -1) * (a_aux[..., None] > 0.5)
                    qual = (frac, c["name"], t, torch.cat(imgs_q + [honest, heat], 1))
        if t % 15 == 0:
            print(f"t={t:3d} active={act} observed={float(obs.float().mean()):.3f} seen={float(seen.float().mean()):.3f}", flush=True)

    res = {"drop": args.drop, "tdecay": args.tdecay, "drift": args.drift, "n_gauss": N, "classes": CLASSES,
           "pixels": npx.tolist(),
           "psnr": {n: [float(-10 * torch.log10(sse[n][k] / npx[k])) if npx[k] > 0 else None for k in range(len(CLASSES))] for n in CONDS},
           "psnr_unobserved": {n: float(-10 * torch.log10(sse[n][1:].sum() / npx[1:].sum())) for n in CONDS},
           "hole_rate": {n: [float(holes[n][k] / npx[k]) if npx[k] > 0 else None for k in range(len(CLASSES))] for n in CONDS},
           "update_ms": 1000 * float(np.median(t_upd[1:])), "render_ms_per_view": 1000 * float(np.median(t_ren[1:]))}
    if calib:
        cb = torch.cat(calib)
        if len(cb) > 200_000:
            cb = cb[torch.randperm(len(cb))[:200_000]]
        res["spearman_err_vs_staleness"] = spearman(cb[:, 0], cb[:, 2])
        res["spearman_err_vs_viewcount_proxy"] = spearman(cb[:, 1], cb[:, 2])
    os.makedirs(RUNS, exist_ok=True)
    tag = f"drop{args.drop}_T{args.tdecay}" + (f"_drift{args.drift}" if args.drift else "")
    json.dump(res, open(f"{RUNS}/{tag}.json", "w"), indent=1)
    if qual is not None:
        imageio.imwrite(f"{RUNS}/{tag}_{qual[1]}_t{qual[2]}.png", (qual[3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    print(json.dumps(res, indent=1))


def check(_):
    meta, K, cams, verts, tris, grp = load()
    W, H = meta["w"], meta["h"]
    fid, bary, sig = anchors(verts[0], tris)
    g = gaussians(verts[0], tris, fid, bary, sig)
    N = len(fid)
    for c in cams[:2] + cams[8:10]:
        gt = load_img(c, 0)
        _, a = render(g, torch.ones(N, device=DEV), torch.zeros(N, 3, device=DEV), c, K, W, H)
        inter = ((a > 0.5) & (gt[..., 3] > 0.5)).sum(); uni = ((a > 0.5) | (gt[..., 3] > 0.5)).sum()
        print(c["name"], "silhouette IoU", round(float(inter / uni), 4))
    inp = [c for c in cams if c["split"] == "input"]
    now, wsum = observe(g, inp, [load_img(c, 0) for c in inp], K, W, H)
    print("observed fraction (8 cams, frame 0):", round(float((wsum > 1e-3).float().mean()), 3))
    for c in cams[8:10]:  # re-render the 8-camera estimate into held-out views: should be close to GT
        gt = load_img(c, 0)
        img, a = render(g, now[:, 3] * (wsum > 1e-3), now[:, :3], c, K, W, H)
        m = gt[..., 3] > 0.5
        print(c["name"], "PSNR on foreground", round(float(-10 * torch.log10(((img - gt[..., :3]) ** 2).mean(-1)[m].mean())), 2))
    assert (wsum > 1e-3).float().mean() > 0.8, "projection/visibility looks broken"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check"])
    ap.add_argument("--drop", type=float, default=2.0)
    ap.add_argument("--tdecay", type=float, default=2.0)
    ap.add_argument("--drift", type=float, default=0.0, help="m/s drift of carried Gaussians")
    a = ap.parse_args()
    {"run": run, "check": check}[a.cmd](a)
