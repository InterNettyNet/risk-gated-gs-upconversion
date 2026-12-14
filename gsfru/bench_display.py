"""Receiver time per displayed frame at display resolution (default 8K, 7680x4320), on a real tracked stream.
Per displayed in-between frame: evaluate the Catmull-Rom curve (coefficients and risk made once per key interval,
when a key arrives), interpolate rotations and colours, and render colour + predicted shift with the gate and the fp16
display output fused into the kernel (mvrast.py). The view is the held-out camera with its focal length scaled to the
display width (centred). The fallback is a constant image, looked up without filtering inside the kernel: this measures
rendering time only (decoding and upsampling the real fallback video are not included). Every method starts with no key
on the GPU, so each pays the same key upload and per-key setup.
Compared with gsplat + the same gate as separate PyTorch ops (what evaluate.py does).
  MVDS=<dataset> python bench_display.py <stream> [W H]  -> ../results/bench_display_<scene>_<W>x<H>.json
Needs a CUDA toolkit and a C++ compiler: mvrast.py builds its kernel on first use (Windows: run from an MSVC x64 prompt)."""
import json, os, sys, time
import torch, torch.nn.functional as F
from gsplat import rasterization
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mvdata, mvrast as MV
NAME = sys.argv[1]; W, H = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (7680, 4320)
M, TAU, DEV = 4, 2.0, "cuda"
DS = mvdata.open_ds(os.environ.get("MVDS", "choco")); TAG = DS.name.split("/")[-1].split("@")[0]
S = torch.load(f"{mvdata.RUNS}/{NAME}.pt", weights_only=True, mmap=True); keep = DS.keep(S["means"])
sc, op = S["scales"][keep].to(DEV), S["opac"][keep].to(DEV); N = int(keep.sum())
rgb = S["rgb"]; per_frame_rgb = rgb.dim() == 3
v = DS.TE[0]; vm = DS.VM[v]; K0 = DS.KS[v]; z = W / DS.W
K = torch.tensor([[K0[0, 0] * z, 0, W / 2], [0, K0[1, 1] * z, H / 2], [0, 0, 1]], device=DEV)
fb = torch.full((1, H // 4, W // 4, 3), 0.5, device=DEV)
key = {}
def load_key(k):                                              # one decoded key on the GPU
    if k not in key:
        t = k * M
        key[k] = (S["means"][t][keep].to(DEV).float(), S["quats"][t][keep].to(DEV).float(),
                  (rgb[t][keep] if per_frame_rgb else rgb[keep]).to(DEV).float())
    return key[k]
C = {}
def setup(k):                                                 # once per key interval, when key k+2 arrives
    (p0, _, _), (p1, q1, c1), (p2, q2, c2), (p3, _, _) = (load_key(k + i) for i in (-1, 0, 1, 2))
    a, j = (p2 - 2 * p1 + p0).norm(dim=-1), (p3 - 3 * p2 + 3 * p1 - p0).norm(dim=-1)
    C.update(k=k, c3=0.5 * (-p0 + 3 * p1 - 3 * p2 + p3), c2=0.5 * (2 * p0 - 5 * p1 + 4 * p2 - p3), c1=0.5 * (p2 - p0), c0=p1,
             r=(j + a * (j > a).float()) * (K[0, 0] / 4), q0=q1, dq=q2 * torch.sign((q1 * q2).sum(-1, keepdim=True)) - q1, col0=c1, dcol=c2 - c1)
def state(t):
    k, s = t // M, (t % M) / M
    if C.get("k") != k: setup(k)
    Ph = torch.add(C["c2"], C["c3"], alpha=s).mul_(s).add_(C["c1"]).mul_(s).add_(C["c0"])
    Qh = F.normalize(torch.add(C["q0"], C["dq"], alpha=s), dim=-1)                   # dq aligned to the shortest arc
    col = torch.add(C["col0"], C["dcol"], alpha=s)
    sh = C["r"] * (s * (1 - s)) / (Ph @ vm[2, :3] + vm[2, 3]).clamp_min(0.1)          # predicted shift, display px
    return Ph, Qh, col, sh
def fused(gate):
    def fn(t):
        Ph, Qh, col, sh = state(t)
        return MV.render_display(Ph, Qh, sc, op, torch.cat([col, sh[:, None]], -1) if gate else col, vm[None], K[None], W, H, 16,
                                 up=1, fb=fb if gate else None, fbd=4, gs=1 / TAU)
    return fn
def gsplat_gate(t):
    Ph, Qh, col, sh = state(t)
    o, a, _ = rasterization(Ph, Qh, sc, op, torch.cat([col, sh[:, None]], -1), vm[None], K[None], W, H, sh_degree=None, packed=False)
    w = a / (1 + (o[..., 3:] / TAU) ** 4) + (1 - a)
    up = F.interpolate(fb.permute(0, 3, 1, 2), size=(H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    return (w * o[..., :3].clamp(0, 1) + (1 - w) * up).half()
def timeit(fn, t0=4 * M + 1):                                 # consecutive displayed frames, key setup included when due
    ts = []; key.clear(); C.clear()                          # same cold start for every method
    with torch.no_grad():
        for t in range(t0, t0 + 8): fn(t)
        for t in range(t0 + 8, t0 + 48):
            torch.cuda.synchronize(); c = time.perf_counter(); fn(t); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - c))
    ts.sort(); return dict(mean=sum(ts) / len(ts), median=ts[len(ts) // 2], p90=ts[int(0.9 * len(ts))])
with torch.no_grad():                                         # check: fused output = gsplat + separate gate, up to fp16 and fallback upsampling
    d = (fused(True)(4 * M + 2).float() - gsplat_gate(4 * M + 2).float()).abs()
res = dict(scene=DS.name, stream=NAME, gaussians=N, W=W, H=H, m=M, gpu=torch.cuda.get_device_name(),
           fused_gate=timeit(fused(True)), fused_no_gate=timeit(fused(False)), gsplat_gate=timeit(gsplat_gate),
           check_median_abs_diff=float(d.median()))
os.makedirs(f"{HERE}/../results", exist_ok=True)
json.dump(res, open(f"{HERE}/../results/bench_display_{TAG}_{W}x{H}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
