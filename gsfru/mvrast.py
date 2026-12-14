"""Forward-only Gaussian rasterizer with warp-level culling, for many low-resolution views (light-field panels).

gsplat's projection, tile binning and depth sort are reused; only the per-pixel blending kernel is replaced.
gsplat: every thread of a 16x16 tile walks every Gaussian binned to the tile. When views are small the Gaussians are
sub-pixel, a tile holds many of them and each pixel touches only a few.
Here: each warp owns an 8x4 sub-tile; per batch of Gaussians a warp ballots which ones reach its sub-tile (exact
extent where alpha >= 1/255, from the conic and opacity) and walks only those, in depth order. Same blending rule
as gsplat (alpha clamp 0.999, skip alpha < 1/255, stop when T <= 1e-4), so the image is the same up to float order.

render(means, quats, scales, opac, colors[N,D], viewmats[C,4,4], Ks[C,3,3], W, H, tile=16) -> (img [C,H,W,D], alpha [C,H,W])
"""
import os, torch
from torch.utils.cpp_extension import load_inline
from gsplat.cuda._wrapper import fully_fused_projection, isect_tiles, isect_offset_encode

CUDA = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

template <int TILE, int D>
__global__ void mv_fwd(int C, int N, int n_isects, int W, int H, int tw, int th,
                       const float2* __restrict__ xy, const float3* __restrict__ conic, const float* __restrict__ opac,
                       const float* __restrict__ colors, const int* __restrict__ offsets, const int* __restrict__ fids,
                       float* __restrict__ out, float* __restrict__ out_a,
                       __half* __restrict__ out16, const float* __restrict__ fb, int up, int fbd, float gs) {
    constexpr int NT = TILE * TILE, SX = TILE / 8;           // warps tile the TILE x TILE block in 8x4 sub-tiles
    const int cam = blockIdx.x, ty = blockIdx.y, tx = blockIdx.z, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int ox = tx * TILE + (warp % SX) * 8, oy = ty * TILE + (warp / SX) * 4;   // sub-tile origin
    const int px_i = ox + (lane & 7), py_i = oy + (lane >> 3);
    const float px = px_i + 0.5f, py = py_i + 0.5f;
    const bool inside = px_i < W && py_i < H;
    bool done = !inside;

    const int gt = (cam * th + ty) * tw + tx;
    const int r0 = offsets[gt], r1 = (gt == C * th * tw - 1) ? n_isects : offsets[gt + 1];

    __shared__ float3 s_xyo[NT];
    __shared__ float3 s_con[NT];
    __shared__ int4 s_box[NT];
    __shared__ int s_id[NT];

    float T = 1.f, acc[D];
#pragma unroll
    for (int k = 0; k < D; ++k) acc[k] = 0.f;

    for (int b0 = r0; b0 < r1; b0 += NT) {
        if (__syncthreads_count(done) >= NT) break;          // whole tile saturated (also a barrier)
        const int i = b0 + tid;
        if (i < r1) {
            const int g = fids[i];
            const float2 m = xy[g]; const float o = opac[g]; const float3 q = conic[g];
            s_xyo[tid] = make_float3(m.x, m.y, o); s_con[tid] = q; s_id[tid] = g % N;
            // pixels whose alpha can reach 1/255: 0.5 d^T Q d <= L, L = ln(255 o); half-widths from Q^-1
            const float L = __logf(255.f * o);
            const float det = q.x * q.z - q.y * q.y;
            int4 bb = make_int4(1, 1, 0, 0);                  // empty
            if (L > 0.f && det > 0.f) {
                const float rx = sqrtf(2.f * L * q.z / det) * 1.001f + 0.01f, ry = sqrtf(2.f * L * q.x / det) * 1.001f + 0.01f;
                bb = make_int4((int)ceilf(m.x - rx - 0.5f), (int)ceilf(m.y - ry - 0.5f), (int)floorf(m.x + rx - 0.5f), (int)floorf(m.y + ry - 0.5f));
            }
            s_box[tid] = bb;
        }
        __syncthreads();
        const int bs = min(NT, r1 - b0);
        for (int base = 0; base < bs; base += 32) {
            const int t = base + lane;
            bool hit = false;
            if (t < bs) { const int4 bb = s_box[t]; hit = bb.x <= ox + 7 && bb.z >= ox && bb.y <= oy + 3 && bb.w >= oy; }
            unsigned msk = __ballot_sync(0xffffffffu, hit);
            while (msk) {
                const int tt = base + __ffs(msk) - 1; msk &= msk - 1;
                if (done) continue;
                const float3 q = s_con[tt], m = s_xyo[tt];
                const float dx = m.x - px, dy = m.y - py;
                const float sig = 0.5f * (q.x * dx * dx + q.z * dy * dy) + q.y * dx * dy;
                const float al = fminf(0.999f, m.z * __expf(-sig));
                if (sig < 0.f || al < 1.f / 255.f) continue;
                const float nT = T * (1.f - al);
                if (nT <= 1e-4f) { done = true; continue; }
                const float* c = colors + (size_t)s_id[tt] * D;
                const float v = al * T;
#pragma unroll
                for (int k = 0; k < D; ++k) acc[k] += c[k] * v;
                T = nT;
            }
            if (__all_sync(0xffffffffu, done)) break;
        }
    }
    if (inside && out16) {                                    // fused display output (fp16, up x up nearest)
        // gate (D == 4: 4th channel = predicted shift in panel px): w = 1 - a x^4 / (1 + x^4), x = shift / (2 * scale)
        float w = 1.f;
        if (D == 4 && fb) { float x = acc[D - 1] * gs; x *= x; x *= x; w = 1.f - (1.f - T) * x / (1.f + x); }
        const int Wo = W * up, Ho = H * up, Wf = Wo / fbd, Hf = Ho / fbd;
        for (int dy = 0; dy < up; ++dy)
            for (int dx = 0; dx < up; ++dx) {
                const int oy = py_i * up + dy, ox = px_i * up + dx;
                const size_t o = (((size_t)cam * Ho + oy) * Wo + ox) * 3;
                const float* f = fb ? fb + (((size_t)cam * Hf + oy / fbd) * Wf + ox / fbd) * 3 : nullptr;
#pragma unroll
                for (int k = 0; k < 3; ++k) out16[o + k] = __float2half(f ? f[k] + (acc[k] - f[k]) * w : acc[k]);
            }
    } else if (inside) {
        const size_t p = ((size_t)cam * H + py_i) * W + px_i;
#pragma unroll
        for (int k = 0; k < D; ++k) out[p * D + k] = acc[k];
        out_a[p] = 1.f - T;
    }
}

std::vector<torch::Tensor> raster(torch::Tensor xy, torch::Tensor conic, torch::Tensor opac, torch::Tensor colors,
                                  torch::Tensor offsets, torch::Tensor fids, int64_t W, int64_t H, int64_t tile,
                                  int64_t up, c10::optional<torch::Tensor> fb, int64_t fbd, double gs) {
    const int C = xy.size(0), N = xy.size(1), D = colors.size(1);
    const int th = offsets.size(1), tw = offsets.size(2);
    const bool fused = up > 0;
    auto out = fused ? torch::empty({0}, xy.options()) : torch::empty({C, H, W, D}, xy.options());
    auto out_a = fused ? torch::empty({0}, xy.options()) : torch::empty({C, H, W}, xy.options());
    auto out16 = fused ? torch::empty({C, H * up, W * up, 3}, xy.options().dtype(torch::kHalf)) : torch::empty({0}, xy.options().dtype(torch::kHalf));
    __half* o16 = fused ? reinterpret_cast<__half*>(out16.data_ptr<at::Half>()) : nullptr;
    const float* fbp = (fused && fb.has_value()) ? fb->data_ptr<float>() : nullptr;
    dim3 grid(C, th, tw);
    auto st = at::cuda::getCurrentCUDAStream();
#define L(T_, D_) mv_fwd<T_, D_><<<grid, T_ * T_, 0, st>>>(C, N, fids.numel(), W, H, tw, th, \
        (const float2*)xy.data_ptr<float>(), (const float3*)conic.data_ptr<float>(), opac.data_ptr<float>(), \
        colors.data_ptr<float>(), offsets.data_ptr<int>(), fids.data_ptr<int>(), out.data_ptr<float>(), out_a.data_ptr<float>(), \
        o16, fbp, (int)up, (int)fbd, (float)gs)
    if (tile == 32 && D == 3) L(32, 3); else if (tile == 32 && D == 4) L(32, 4);
    else if (tile == 16 && D == 3) L(16, 3); else if (tile == 16 && D == 4) L(16, 4);
    else if (tile == 8 && D == 3) L(8, 3); else if (tile == 8 && D == 4) L(8, 4);
    else TORCH_CHECK(false, "tile must be 8, 16 or 32 and D 3 or 4");
    return fused ? std::vector<torch::Tensor>{out16} : std::vector<torch::Tensor>{out, out_a};
}
"""
CPP = "std::vector<torch::Tensor> raster(torch::Tensor xy, torch::Tensor conic, torch::Tensor opac, torch::Tensor colors, " \
      "torch::Tensor offsets, torch::Tensor fids, int64_t W, int64_t H, int64_t tile, " \
      "int64_t up, c10::optional<torch::Tensor> fb, int64_t fbd, double gs);"
_ext = load_inline("mvrast_ext", CPP, cuda_sources=CUDA.replace("#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n#include <ATen/cuda/CUDAContext.h>"),
                   functions=["raster"], extra_cuda_cflags=["-O3", "--use_fast_math"],
                   build_directory=None, verbose=False)


def project(means, quats, scales, opac, viewmats, Ks, W, H):
    return fully_fused_projection(means, None, quats, scales, viewmats, Ks, W, H, eps2d=0.3, packed=False,
                                  near_plane=0.01, far_plane=1e10, radius_clip=0.0, opacities=opac)


def bin_tiles(xy, radii, depths, W, H, tile):
    C = xy.shape[0]; tw, th = (W + tile - 1) // tile, (H + tile - 1) // tile
    _, isect_ids, fids = isect_tiles(xy, radii, depths, tile, tw, th, packed=False, n_cameras=C)
    return isect_offset_encode(isect_ids, C, tw, th).int().contiguous(), fids.int().contiguous()


def raster(xy, conic, opac, colors, bins, W, H, tile, up=0, fb=None, fbd=4, gs=0.0):
    C = xy.shape[0]
    return _ext.raster(xy.contiguous(), conic.contiguous(), opac.expand(C, -1).contiguous(), colors.contiguous(), *bins, W, H, tile,
                       up, None if fb is None else fb.contiguous(), fbd, gs)


def render(means, quats, scales, opac, colors, viewmats, Ks, W, H, tile=16):
    radii, xy, depths, conic, _ = project(means, quats, scales, opac, viewmats, Ks, W, H)
    return raster(xy, conic, opac, colors, bin_tiles(xy, radii, depths, W, H, tile), W, H, tile)


def render_display(means, quats, scales, opac, colors, viewmats, Ks, W, H, tile=16, up=1, fb=None, fbd=4, gs=0.0):
    """Raster at W x H and write the display frame directly: fp16 [C, H*up, W*up, 3], each pixel copied to an up x up
    block. With fb (fallback video [C, H*up/fbd, W*up/fbd, 3], looked up without filtering) and colors[:, 3] = predicted
    shift in display px, the
    gate of evaluate.py is applied per pixel inside the kernel: out = fb + (rgb - fb) * w,
    w = 1 - alpha x^4 / (1 + x^4), x = shift * gs. No pass over the display frame outside the kernel."""
    radii, xy, depths, conic, _ = project(means, quats, scales, opac, viewmats, Ks, W, H)
    return raster(xy, conic, opac, colors, bin_tiles(xy, radii, depths, W, H, tile), W, H, tile, up, fb, fbd, gs)[0]


if __name__ == "__main__":                                   # same image as gsplat, on random Gaussians in 3 views
    from gsplat import rasterization
    torch.manual_seed(0); d = "cuda"; N = 20000
    means = torch.randn(N, 3, device=d) * 0.5 + torch.tensor([0, 0, 3.0], device=d)
    quats = torch.nn.functional.normalize(torch.randn(N, 4, device=d), dim=-1)
    scales = torch.rand(N, 3, device=d) * 0.02 + 0.002; opac = torch.rand(N, device=d); col = torch.rand(N, 4, device=d)
    vms = torch.eye(4, device=d).repeat(3, 1, 1); vms[1, 0, 3] = 0.1; vms[2, 1, 3] = -0.1
    for W, H in [(960, 480), (333, 211)]:
        K = torch.tensor([[W * 0.8, 0, W / 2], [0, W * 0.8, H / 2], [0, 0, 1.0]], device=d)[None].expand(3, 3, 3)
        ref, ra, _ = rasterization(means, quats, scales, opac, col, vms, K, W, H, sh_degree=None, packed=False)
        for tile in (32, 16, 8):
            img, a = render(means, quats, scales, opac, col, vms, K, W, H, tile)
            e = (img - ref).abs().max().item(); ea = (a - ra[..., 0]).abs().max().item()
            print(f"{W}x{H} tile {tile}: max |d| colour {e:.2e}, alpha {ea:.2e}")
            assert e < 1e-3 and ea < 1e-3
        # fused display output: no gate = fp16 of the image; gate = the evaluate.py formula; up = nearest blocks
        fb = torch.rand(3, H * 2 // 4, W * 2 // 4, 3, device=d) if H % 2 == 0 and W % 2 == 0 else None
        for tile in (16, 8):
            o = render_display(means, quats, scales, opac, col[:, :3], vms, K, W, H, tile)
            assert (o.float() - ref[..., :3]).abs().max() < 1e-3
            if fb is not None:
                gs = 0.37
                o = render_display(means, quats, scales, opac, col, vms, K, W, H, tile, up=2, fb=fb, gs=gs)
                x = (ref[..., 3] * gs) ** 4; wg = (1 - ra[..., 0] * x / (1 + x))[..., None]
                fbu = fb.repeat_interleave(4, 1).repeat_interleave(4, 2)
                exp = fbu + (ref[..., :3].repeat_interleave(2, 1).repeat_interleave(2, 2) - fbu) * wg.repeat_interleave(2, 1).repeat_interleave(2, 2)
                e = (o.float() - exp).abs().max().item(); print(f"{W}x{H} tile {tile} fused gate up 2: max |d| {e:.2e}"); assert e < 2e-3
    print("ok")
