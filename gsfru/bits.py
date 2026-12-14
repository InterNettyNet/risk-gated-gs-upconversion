"""Rate-quality at matched bits, fallback video included (multi-view real stream, held-out cameras v11, v13).
GS stream coding model: closed-loop prediction from the previous coded frame, uniform quantisation (positions
LAM mm, rotations LAM x 2e-3, colours LAM x 2/255 in the 0..1 domain), cost = zeroth-order entropy of the symbols
per component and frame (an adaptive arithmetic coder lands close to it). Frame 0 (intra) and the static attributes
are the same for every option and are left out.
  full      every frame coded, rendered as is
  cub       keys every M frames coded (each predicted from the previous key), in-between by Catmull-Rom
  gate      cub + confidence gate towards the fallback: the server renders its full-rate stream at the viewer's
            view at 1/4 size, x265-coded (bits per viewer; reported apart from the shared GS bits)
Scores over frames M .. T-2M-1 (keys included) against the real images. python -I bits.py [stream] [M]   (Choco only: data from prep_choco.py)"""
import json, os, subprocess, sys, tempfile
import numpy as np, torch, torch.nn.functional as F
from gsplat import rasterization
ROOT = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get("DATA", f"{ROOT}/../data"); DEV = "cuda"
NAME = sys.argv[1] if len(sys.argv) > 1 else "stream_mv_dens"; M = int(sys.argv[2]) if len(sys.argv) > 2 else 4
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
cams = json.load(open(f"{D}/mv_cams.json")); TE = [i for i, c in enumerate(cams) if c["split"] == "test"]
VM = torch.tensor([c["viewmat"] for c in cams], device=DEV).float()[TE]; KS = torch.tensor([c["K"] for c in cams], device=DEV).float()[TE]
RGB = np.load(f"{D}/mv_rgb.npy", mmap_mode="r"); _, T, H, W, _ = RGB.shape
GT = torch.from_numpy(np.ascontiguousarray(RGB[TE])).to(DEV); MED = GT.float().median(1).values / 255
S = torch.load(os.environ.get("RUNS", f"{ROOT}/../runs") + f"/{NAME}.pt", weights_only=True)
P, Q, C = S["means"], S["quats"], S["rgb"]                    # stream stays on the CPU; frames move to the GPU when used
G = lambda x: x.to(DEV).float()
sc, op = S["scales"].to(DEV), S["opac"].to(DEV); N = P.shape[1]
SECS = T / 30

def render(p, q, c):
    o, a, _ = rasterization(p, F.normalize(q, dim=-1), sc, op, c, VM, KS, W, H, sh_degree=None, packed=False)
    return o.clamp(0, 1), a

def render_risk(p, q, c, risk):                              # as evaluate.py: each held-out view with its own f and z
    o, a = zip(*(rasterization(p, F.normalize(q, dim=-1), sc, op, torch.cat([c, (risk * KS[v, 0, 0] / (p @ VM[v, 2, :3] + VM[v, 2, 3]).clamp_min(0.1))[:, None]], -1),
                               VM[v:v + 1], KS[v:v + 1], W, H, sh_degree=None, packed=False)[:2] for v in range(len(VM))))
    o, a = torch.cat(o), torch.cat(a)
    return o[..., :3].clamp(0, 1), o[..., 3:], a

def bd_rate(r1, d1, r2, d2):                                 # Bjontegaard: mean log-rate difference of 2 over 1 at equal PSNR, cubic fits
    l1, l2 = np.log(r1), np.log(r2); p1, p2 = np.polyfit(d1, l1, 3), np.polyfit(d2, l2, 3)
    lo, hi = max(min(d1), min(d2)), min(max(d1), max(d2)); i1, i2 = np.polyint(p1), np.polyint(p2)
    a1, a2 = np.polyval(i1, hi) - np.polyval(i1, lo), np.polyval(i2, hi) - np.polyval(i2, lo)
    return 100 * (np.exp((a2 - a1) / (hi - lo)) - 1), (lo, hi)

def nlerp(q1, q2, s): return F.normalize(q1 * (1 - s) + q2 * torch.sign((q1 * q2).sum(-1, keepdim=True)) * s, dim=-1)   # shortest arc

def ent(sym):                                                 # bits, zeroth order, per column
    b = 0.0
    for j in range(sym.shape[1]):
        _, n = torch.unique(sym[:, j], return_counts=True); p = n.double() / n.sum()
        b += float(-(n.double() * torch.log2(p)).sum())
    return b

def code(frames, lam):                                        # -> decoded {t: (p, q, c)}, bits over frames[1:]
    st = dict(p=1e-3 * lam, q=2e-3 * lam, c=2 / 255 * lam); bits = 0.0
    dp, dq, dc = G(P[frames[0]]), G(Q[frames[0]]), G(C[frames[0]]); dec = {frames[0]: (P[frames[0]], Q[frames[0]], C[frames[0]])}
    for t in frames[1:]:
        out = []
        qt = G(Q[t])
        for x, d, k in ((G(P[t]), dp, "p"), (qt * torch.sign((qt * dq).sum(-1, keepdim=True)), dq, "q"), (G(C[t]), dc, "c")):
            s = torch.round((x - d) / st[k]).to(torch.int32); bits += ent(s); out.append(d + s.float() * st[k])
        dp, dq, dc = out[0], F.normalize(out[1], dim=-1), out[2].clamp(0, 1); dec[t] = (dp.cpu(), dq.cpu(), dc.cpu())
    return dec, bits

def x265(frames_u8, crf):                                     # [T,h,w,3] uint8 -> decoded, bytes
    T_, h, w, _ = frames_u8.shape; hp, wp = h + h % 2, w + w % 2
    x = np.pad(frames_u8, ((0, 0), (0, hp - h), (0, wp - w), (0, 0)), mode="edge")
    with tempfile.TemporaryDirectory() as td:
        f = f"{td}/fb.hevc"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wp}x{hp}", "-r", "30", "-i", "-",
                        "-c:v", "libx265", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-x265-params", "log-level=error", f],
                       input=x.tobytes(), check=True)
        n = os.path.getsize(f)
        y = subprocess.run([FFMPEG, "-loglevel", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(y, np.uint8).reshape(T_, hp, wp, 3)[:, :h, :w], n

def scores(x, g, mov):
    e = ((x - g) ** 2).mean(-1); return 10 * np.log10(1 / e.mean().item()), 10 * np.log10(1 / e[mov].mean().item())

if __name__ == "__main__":
    with torch.no_grad():
        d = (P[1:] - P[:-1]).norm(dim=-1)
        print(f"{NAME}: {N} Gaussians; per-frame motion median {1e3 * d.median():.2f} mm, 99th pct {1e3 * torch.quantile(d[::7].flatten()[::97], 0.99):.1f} mm; scale median {1e3 * sc.median():.2f} mm", flush=True)
        # fallback: server's own full-rate stream at the viewer's view, 1/4 size, per camera
        lo = torch.stack([F.avg_pool2d(render(G(P[t]), G(Q[t]), G(C[t]))[0].permute(0, 3, 1, 2), 4) for t in range(T)])   # [T,2,3,h,w]
        lo8 = (lo.permute(1, 0, 3, 4, 2) * 255 + 0.5).byte().cpu().numpy()                                          # [2,T,h,w,3]
        FB = {}
        for crf in (24, 30, 36):
            dec, nb = zip(*(x265(lo8[v], crf) for v in range(2)))
            fb = torch.from_numpy(np.stack(dec)).to(DEV).float().permute(1, 0, 4, 2, 3) / 255                     # [T,2,3,h,w]
            FB[crf] = (fb, 8 * sum(nb) / 2 / SECS / 1e3)                                                             # kbps per viewer
        ts = [t for t in range(M, T - 2 * M) ]
        rows = []
        for lam in (0.5, 1, 2, 4):
            df, bf = code(list(range(T)), lam); dk, bk = code(list(range(0, T, M)), lam)
            res = {k: [] for k in ["full", "cub"] + [f"gate{c}" for c in FB]}
            for t in ts:
                g = GT[:, t].float() / 255; mov = (g - MED).abs().mean(-1) > 0.03
                res["full"].append(scores(render(*map(G, df[t]))[0], g, mov))
                k = t // M; s = (t % M) / M
                p0, p1, p2, p3 = (G(dk[(k + i) * M][0]) for i in (-1, 0, 1, 2))
                (_, q1, c1), (_, q2, c2) = (map(G, dk[k * M]), map(G, dk[(k + 1) * M]))
                pc = 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)
                a_, j3 = (p2 - 2 * p1 + p0).norm(dim=-1), (p3 - 3 * p2 + 3 * p1 - p0).norm(dim=-1)
                risk = j3 * s * (1 - s) / 4 + 0.25 * a_ * s * (1 - s) * (j3 > a_).float()
                cub, sh, al = render_risk(pc, nlerp(q1, q2, s), c1 * (1 - s) + c2 * s, risk)
                res["cub"].append(scores(cub, g, mov))
                wg = 1 / (1 + (sh / 2.0) ** 4) * al + (1 - al)
                for crf, (fb, _) in FB.items():
                    up = F.interpolate(fb[t], size=(H, W), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
                    res[f"gate{crf}"].append(scores(wg * cub + (1 - wg) * up, g, mov))
            for k_, v in res.items():
                a = np.array(v); gs = (bf if k_ == "full" else bk) / SECS / 1e3; fbk = FB[int(k_[4:])][1] if k_.startswith("gate") else 0.0
                rows.append((k_, lam, gs, fbk, a[:, 0].mean(), a[:, 1].mean()))
                print(f"  {k_:7s} step x{lam:<4} GS {gs:9.0f} kbps  fallback {fbk:6.0f} kbps/viewer  PSNR {a[:, 0].mean():6.2f} / moving {a[:, 1].mean():6.2f}", flush=True)
        # BD-rate against sending every frame. Rate = GS stream + (gate) the x265 fallback for one viewer, in kbps.
        for j, lab in ((4, "whole frame"), (5, "moving pixels")):
            ref = [r for r in rows if r[0] == "full"]
            for k_ in ["cub"] + [f"gate{c}" for c in FB]:
                tst = [r for r in rows if r[0] == k_]
                bd, (lo, hi) = bd_rate([r[2] + r[3] for r in ref], [r[j] for r in ref], [r[2] + r[3] for r in tst], [r[j] for r in tst])
                print(f"  BD-rate {k_:7s} vs full ({lab}): " + (f"{bd:+.1f}%  (PSNR overlap {lo:.2f}-{hi:.2f} dB)" if hi > lo else "n/a (PSNR ranges do not overlap)"), flush=True)
        print("fallback alone (decoded, upsampled), PSNR all:", {c: round(float(np.mean([scores(F.interpolate(fb[t], size=(H, W), mode='bicubic', align_corners=False).permute(0, 2, 3, 1).clamp(0, 1), GT[:, t].float() / 255, (GT[:, t].float() / 255 - MED).abs().mean(-1) > 0.03)[0] for t in ts])), 2) for c, (fb, k) in FB.items()})
