"""Receiver-side frame-rate rebuild of a Gaussian stream (3D), with per-Gaussian confidence.

Scene: the two-person CC0 multi-camera capture from ../freshness (Blender, 15 fps, 90 frames, 20 cameras).
Sender: the full-rate stream = Gaussians attached to the moving meshes (tracked: same ids every frame),
colours fixed (time-averaged from the 8 input cameras), so only geometry moves.
It sends key frames every m frames, optionally plus position corrections for some Gaussians in between.
Receiver: rebuilds the in-between frames
  hold    - last key frame
  extrap  - constant velocity from the last two key frames (no delay)
  interp  - linear between key frames (delay: one key interval)
and a per-Gaussian risk from the key frames themselves (second difference of the trajectory -> predicted
position error at that instant). The risk is rendered as a channel; "gated" blends each pixel towards a
cheap full-rate 2D fallback (the same view as a 1/4-resolution video, upsampled), where confidence is low.
Corrections (budget: rho * N Gaussians per in-between frame) go to the riskiest Gaussians. The ranking is
computed from decoded key frames, so sender and receiver agree on it: no indices are sent ("implicit").
"oracle" ranks by the true error and must send an index per correction; "random" uses a shared seed.

  python s3d.py --m 4 --mode interp --rho 0.05 --rank implicit --tag x      # appends to runs/results.jsonl
"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ROOT}/../freshness")
import fresh as Fr

DEV = "cuda"
BITS_KEY, BITS_CORR, BITS_IDX = 3 * 16 + 4 * 8, 3 * 16, 17      # per Gaussian: position + rotation / position / index


def ent_bits(v):   # ideal adaptive entropy coder: empirical entropy of the integer symbols, per component
    v = v.round().long().reshape(-1, v.shape[-1]) if v.dim() > 1 else v.round().long()[:, None]
    tot = 0.0
    for j in range(v.shape[1]):
        _, c = torch.unique(v[:, j], return_counts=True)
        p_ = c.float() / c.sum()
        tot += float(-(c.float() * torch.log2(p_)).sum())
    return tot


def prepare(data):
    cache = f"{ROOT}/runs/stream.pt" if data == "freshness" else f"{ROOT}/runs/stream_{data}.pt"
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    meta, K, cams, verts, tris, grp = Fr.load()
    fid, bary, sig = Fr.anchors(verts[0], tris)
    T = meta["T"]; inp = [c for c in cams if c["split"] == "input"]
    means, quats = [], []
    acc = torch.zeros(len(fid), 4, device=DEV); wacc = torch.zeros(len(fid), device=DEV)
    for t in range(T):
        g = Fr.gaussians(verts[t], tris, fid, bary, sig)
        means.append(g[0]); quats.append(g[1])
        if t in meta.get("color_steps", range(0, T, 3)):   # colour: weighted mean over time of what the input cameras see
            col, w = Fr.observe(g, inp, [Fr.load_img(c, t) for c in inp], K, meta["w"], meta["h"])
            acc += w[:, None] * col; wacc += w
    col = acc / wacc.clamp_min(1e-6)[:, None]
    d = dict(means=torch.stack(means), quats=torch.stack(quats), sig=sig, col=col)
    os.makedirs(f"{ROOT}/runs", exist_ok=True); torch.save(d, cache)
    return d


def run(args):
    Fr.DATA = f"{ROOT}/../{args.data}/data"
    meta, K, cams, _, _, _ = Fr.load()
    FPS = meta["fps"]
    W, H, T = meta["w"], meta["h"], meta["T"]
    ho = [c for c in cams if c["split"] == "heldout"]
    S = prepare(args.data)
    P, Q, sig, col = S["means"][::args.speed], S["quats"][::args.speed], S["sig"], S["col"]   # speed: faster motion
    A = S["alive"][::args.speed].float() if "alive" in S else None   # real stream: Gaussians born at key frames
    T = P.shape[0]
    N = P.shape[1]; m = args.m
    scales = torch.stack([sig, sig, sig * 0.1], -1)
    rgb, op = col[:, :3], col[:, 3].clamp(0, 1)
    keys = list(range(0, T, m))
    qs = args.q / 1000.0
    if qs > 0:   # predictive coding: key frames from the previous decoded key frame (or previous frame for pframe)
        D = {}; bits = 0.0
        for k in keys:
            ref = D[k - m] if k - m in D else torch.zeros_like(P[k])
            sym = torch.round((P[k] - ref) / qs); D[k] = ref + sym * qs; bits += ent_bits(sym)
    gen = torch.Generator(device=DEV).manual_seed(0)
    sums = {k: [0.0, 0] for k in ("gauss", "fallback", "gated")}; sums_ref = [0.0, 0]
    pairs = []; tails = {k: [] for k in ("gauss", "fallback", "gated")}; t_recv = []
    if qs <= 0: bits = len(keys) * N * BITS_KEY
    pos_err = []
    t0 = time.time()
    for t in range(T):
        k0 = (t // m) * m; s = (t - k0) / m
        if t in keys or (args.mode == "interp" and k0 + m >= T):
            if t not in keys: continue                 # no next key frame yet: nothing to interpolate towards
            Ph, Qh, risk = (P[t] if qs <= 0 else D[t]), Q[t], torch.zeros(N, device=DEV)
        else:
            if args.mode == "hold" or (args.mode == "extrap" and k0 - m < 0):
                Ph, Qh = P[k0], Q[k0]
                v = P[k0] - P[k0 - m] if k0 - m >= 0 else torch.zeros_like(P[k0])
                risk = v.norm(dim=-1) * s                 # it moves about as much as last interval, we don't
            elif args.mode == "extrap":
                v = P[k0] - P[k0 - m]
                Ph = P[k0] + v * s; Qh = Q[k0]
                a = (P[k0] - 2 * P[k0 - m] + P[k0 - 2 * m]) if k0 - 2 * m >= 0 else v
                risk = a.norm(dim=-1) * s * s / 2 + 1e-4
                if args.order >= 2 and k0 - 3 * m >= 0:   # constant acceleration; what it misses grows with the jerk
                    v2 = v + 0.5 * a
                    Ph = P[k0] + v2 * s + 0.5 * a * s * s
                    j3 = P[k0] - 3 * P[k0 - m] + 3 * P[k0 - 2 * m] - P[k0 - 3 * m]
                    risk = j3.norm(dim=-1) * (s ** 3 / 6 + s * s / 2) + 1e-4
            else:
                k1 = k0 + m
                PK = P if qs <= 0 else D
                Ph = PK[k0] * (1 - s) + PK[k1] * s
                Qh = F.normalize(Q[k0] * (1 - s) + Q[k1] * s * torch.sign((Q[k0] * Q[k1]).sum(-1, keepdim=True)), dim=-1)
                a = (PK[k1] - 2 * PK[k0] + PK[k0 - m]) if k0 - m >= 0 else (PK[k1 + m] - 2 * PK[k1] + PK[k0] if k1 + m < T and (qs <= 0 or k1 + m in D) else torch.zeros_like(P[k0]))
                risk = a.norm(dim=-1) * s * (1 - s) / 2
                if args.order == 3 and k0 - m >= 0 and k1 + m < T and qs <= 0:   # Catmull-Rom: arcs, not chords
                    p0, p1, p2, p3 = P[k0 - m], P[k0], P[k1], P[k1 + m]
                    Ph = 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)
                    j3 = p3 - 3 * p2 + 3 * p1 - p0                  # third difference: what a cubic cannot follow
                    risk = j3.norm(dim=-1) * s * (1 - s) / 4 + 0.25 * a.norm(dim=-1) * s * (1 - s) * (j3.norm(dim=-1) > a.norm(dim=-1)).float()
            nc = int(args.rho * N)
            if nc:   # corrections: true positions for nc Gaussians at this in-between frame
                if args.rank == "implicit": sel = risk.topk(nc).indices
                elif args.rank == "oracle": sel = (Ph - P[t]).norm(dim=-1).topk(nc).indices
                else: sel = torch.randperm(N, device=DEV, generator=gen)[:nc]
                Ph = Ph.clone(); risk = risk.clone(); risk[sel] = 0
                if qs > 0:   # corrections are residuals against the receiver's own prediction, entropy coded
                    sym = torch.round((P[t][sel] - Ph[sel]) / qs); Ph[sel] = Ph[sel] + sym * qs
                    bits += ent_bits(sym) + (nc * BITS_IDX if args.rank == "oracle" else 0)
                else:
                    Ph[sel] = P[t][sel]
                    bits += nc * (BITS_CORR + (BITS_IDX if args.rank == "oracle" else 0))
        pos_err.append(float((Ph - P[t]).norm(dim=-1).mean()))
        conf = torch.exp(-risk / args.sigma)
        nrm = torch.zeros_like(Ph)
        sob = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEV) / 8
        op_t, op_k = (op, op) if A is None else (op * A[t], op * A[k0])   # the receiver knows births from key frames
        for c in ho:
            full, _ = Fr.render((P[t], Q[t], scales, nrm), op_t, rgb, c, K, W, H)
            y = full.clamp(0, 1)
            tc = t * args.speed          # reference: the full-rate stream (codec convention: distortion vs the source)
            torch.cuda.synchronize(); tr0 = time.perf_counter()
            zc = (Ph @ c["viewmat"][:3, :3].T + c["viewmat"][:3, 3])[:, 2].clamp_min(0.1)
            rpx = risk * K[0, 0] / zc                                   # predicted displacement in this view, px
            out, alpha = Fr.render((Ph, Qh, scales, nrm), op_k, torch.cat([rgb, conf[:, None], rpx[:, None]], -1), c, K, W, H)
            g = out[..., :3].clamp(0, 1)
            if args.pix:   # pixel error ~ displacement x local contrast (a shift on a flat colour costs nothing)
                lum = g.mean(-1)[None, None]
                gm = torch.sqrt(F.conv2d(F.pad(lum, (1,) * 4, mode="replicate"), sob[None, None]) ** 2
                                + F.conv2d(F.pad(lum, (1,) * 4, mode="replicate"), sob.T[None, None]) ** 2)[0, 0]
                gm = F.max_pool2d(gm[None, None], 5, 1, 2)[0, 0]          # an edge within reach of the shift
                pred = out[..., 4] * gm
                if args.spread:   # the error also lands where the content should be but is not drawn: spread by the shift
                    rmap = F.max_pool2d((out[..., 4] * (alpha > 0.05))[None, None], 2 * args.spread + 1, 1, args.spread)[0, 0]
                    pred = torch.maximum(pred, rmap * gm)
                    cf = torch.exp(-pred / args.sigma_px)
                else:
                    cf = torch.exp(-pred / args.sigma_px) * alpha + (1 - alpha)
            else:
                cf = out[..., 3].clamp(0, 1) + (1 - alpha)   # empty pixels: nothing guessed
            lo = F.avg_pool2d(y.permute(2, 0, 1)[None], 4)
            fb = F.interpolate(lo, size=(H, W), mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
            if args.gate_px:   # both errors ~ contrast x (shift or blur radius): Gaussians win where shift < blur radius
                sh = out[..., 4]
                if args.gate_spread:   # shifted content also spoils the pixels it moves into
                    sh = torch.maximum(sh, F.max_pool2d((sh * (alpha > 0.05))[None, None], 2 * args.gate_spread + 1, 1, args.gate_spread)[0, 0])
                    wg = 1 / (1 + (sh / args.gate_px) ** 4)
                else:
                    wg = (1 / (1 + (sh / args.gate_px) ** 4)) * alpha + (1 - alpha)
            else:
                wg = cf
            gated = wg[..., None] * g + (1 - wg[..., None]) * fb
            torch.cuda.synchronize(); t_recv.append(time.perf_counter() - tr0)   # receiver: render + confidence + gate
            for name, im in (("gauss", g), ("fallback", fb), ("gated", gated)):
                e2 = ((im - y) ** 2).mean(-1)
                sums[name][0] += float(e2.mean()); sums[name][1] += 1
                if t not in keys: tails[name].append(float(torch.quantile(e2.reshape(-1)[::5], 0.99)))
            if t not in keys:
                sums_ref[0] += float(((g - y) ** 2).mean()); sums_ref[1] += 1   # in-between frames only
                fgm = (alpha > 0.5) | (y.sum(-1) > 0)            # calibration on the people only, not empty background
                if A is not None:   # real footage has no empty background: calibrate on the pixels that change since the key frame
                    yk = Fr.render((P[k0], Q[k0], scales, nrm), op_k, rgb, c, K, W, H)[0].clamp(0, 1)
                    fgm = (y - yk).abs().mean(-1) > 0.02
                e = ((g - y) ** 2).mean(-1)[fgm]
                pairs.append(torch.stack([1 - cf[fgm], e], 1)[::7].cpu())
    from scipy.stats import spearmanr
    ep = torch.cat(pairs).numpy() if pairs else np.zeros((2, 2))
    fg = ep[:, 1] > 0
    log = dict(order=args.order, data=args.data, speed=args.speed, m=args.m, mode=args.mode, rho=args.rho, rank=args.rank, sigma=args.sigma, tag=args.tag,
               psnr={k: -10 * math.log10(a / b) for k, (a, b) in sums.items()},
               psnr_inbetween=-10 * math.log10(sums_ref[0] / sums_ref[1]) if sums_ref[1] else None,
               spearman_unconf_vs_err=float(spearmanr(ep[:, 0], ep[:, 1]).correlation) if pairs else None,
               mean_pos_err_mm=1000 * float(np.mean(pos_err)), mbit_per_s=bits / (T / FPS) / 1e6,
               p99_inbetween={k: float(np.mean(v)) if v else None for k, v in tails.items()},
               receiver_ms_per_view=1000 * float(np.median(t_recv)) if t_recv else None,
               bits_vs_every_frame=bits / (T * N * BITS_KEY), q_mm=args.q, bits_per_gauss_frame=bits / (T * N), sec=time.time() - t0)
    with open(f"{ROOT}/runs/results.jsonl", "a") as f: f.write(json.dumps(log) + "\n")
    print(args.mode, f"m={m} rho={args.rho} {args.rank}", {k: round(v, 2) for k, v in log["psnr"].items()},
          "p99", {k: (None if v is None else round(v, 4)) for k, v in log["p99_inbetween"].items()}, "recv ms", round(log["receiver_ms_per_view"] or 0, 2), "in-between", None if log["psnr_inbetween"] is None else round(log["psnr_inbetween"], 2),
          "rho_s", None if log["spearman_unconf_vs_err"] is None else round(log["spearman_unconf_vs_err"], 3),
          "pos err mm", round(log["mean_pos_err_mm"], 2), "bits/G/frame", round(log["bits_per_gauss_frame"], 2), f"{log['mbit_per_s']:.1f} Mbit/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=4, help="key frame every m frames")
    ap.add_argument("--mode", default="interp", choices=["hold", "extrap", "interp"])
    ap.add_argument("--order", type=int, default=3, help="interp: 1 linear, 3 Catmull-Rom (one more key interval of delay)")
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--rank", default="implicit", choices=["implicit", "oracle", "random"])
    ap.add_argument("--sigma", type=float, default=0.005, help="m of predicted error at which confidence is 1/e")
    ap.add_argument("--pix", type=int, default=1, help="confidence from displacement x image contrast")
    ap.add_argument("--gate_px", type=float, default=2.0, help="gate by predicted shift vs fallback blur radius (0: by confidence)")
    ap.add_argument("--gate_spread", type=int, default=7)
    ap.add_argument("--spread", type=int, default=3, help="px: also predict error around content, by its shift")
    ap.add_argument("--sigma_px", type=float, default=0.1)
    ap.add_argument("--speed", type=int, default=1, help="play the capture k times faster (every k-th frame)")
    ap.add_argument("--q", type=float, default=0.0, help="mm: predictive coding with this quantiser step (0: fixed-length model)")
    ap.add_argument("--data", default="freshness", help="capture folder next to this one: freshness or sports")
    ap.add_argument("--tag", default="")
    run(ap.parse_args())
