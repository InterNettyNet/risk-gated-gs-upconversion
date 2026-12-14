# Receiver-Side Frame-Rate Up-Conversion with a Risk Gate for Tracked Gaussian Splatting Streams

English | [日本語](README.ja.md)

Konosuke Yamasaki. Paper (IEEE conference format, English and Japanese), code, logs and generated tables for a 4-page study: a tracked Gaussian stream is sent at 1/4–1/8 of the display rate, and the
receiver makes the in-between frames itself.

- Each Gaussian moves along a Catmull–Rom curve through the decoded keys (no training, no extra bits).
- A per-Gaussian **risk** (a heuristic estimate of the position error, not a bound, from finite differences of the trajectory) is rendered as an
  extra channel, giving a per-pixel predicted shift Δ.
- A per-pixel **gate** switches to a cheap low-resolution full-rate fallback video only where Δ exceeds the fallback's
  own blur (τ = 2 px): `w = α / (1 + (Δ/τ)^4) + (1 − α)`.

Papers: [English](paper/main_en.pdf) · [日本語](paper/main_ja.pdf)

## Results

Held-out cameras, keys every *m* frames shown at 30 fps, PSNR (dB) on moving pixels of the in-between frames, mean of
6 real multi-view scenes (5 × Neural 3D Video, 1 × ULB ChocoFountainBxl) at 1/4 resolution:

| Method | m = 4 | m = 8 |
|---|---|---|
| Hold last key | 24.84 | 22.82 |
| Linear (per Gaussian) | 27.73 | 26.23 |
| RIFE v4.25 on rendered keys (same received data) | 27.63 | 26.00 |
| Fallback video only | 22.94 | 22.92 |
| Uniform blend (control) | 27.98 | 26.93 |
| **Ours: cubic** | 27.95 | 26.75 |
| **Ours: cubic + gate** | **28.06** | **27.27** |
| Full-rate stream (oracle, *m*× the Gaussian data) | 28.41 | 28.40 |

- Cubic beats RIFE on moving pixels in every scene (+0.37 to +1.14 dB at *m* = 8); the gate adds up to +1.80 dB on
  fast motion and never lowers the mean. Per-scene numbers with 95% CIs: [paper/gen](paper/gen), logs in [results/logs](results/logs).
- Receiver time per displayed frame (RTX 3060 Ti, fused rasteriser with the gate, per-key setup included, N3DV streams):
  6.4–8.7 ms at 1920×1080, 12–14 ms at 3840×2160, 37–38 ms at 7680×4320 (three N3DV streams; key upload included,
  fallback decoding not; [results](results)). 120 Hz is reached on average only for the two smaller streams at 1080p;
  at 4K/8K rendering itself is the bound.
- Bits (Choco, *m* = 4, whole-frame PSNR, gate rate includes the fallback for one viewer): BD-rate −49.0% (cubic) and
  −52.6% (gate) against sending every frame ([results/logs/bits_choco_m4.log](results/logs/bits_choco_m4.log)); the x265 fallback costs
  0.05–0.2 Mbps per viewer.

## Layout

```
gsfru/
  train_stream.py   sender: tracked Gaussian stream (Dynamic 3D Gaussians re-implemented on gsplat)
  evaluate.py       receiver + all baselines at the held-out cameras (the logs in results/logs)
  make_fig.py       Fig. 2 crops and Table III timing
  make_tables.py    LaTeX tables and numbers.json from the logs (no hand-copied numbers)
  bits.py           rate-quality / BD-rate, fallback video included (Choco)
  bench_display.py  receiver time at display resolution
  mvrast.py         forward rasteriser with warp-level culling; gate and fp16 output fused into the kernel
  mvdata.py         N3DV and Choco loaders
  prep_choco.py     Choco YUV -> RGB at 1/4 size, cameras
  rife_ifnet.py     IFNet of Practical-RIFE v4.25 (MIT, see THIRD_PARTY_NOTICES.md)
paper/              LaTeX sources and PDFs (main_en, main_ja), generated tables and numbers.json (gen/),
                    Fig. 2 crops and per-scene timing json (fig/)
results/            evaluation and bits logs (logs/), display-resolution timings (bench_display_*.json)
extra/single_camera/ earlier single-camera experiment behind the rank correlations in Limitations
scripts/reproduce.sh  the whole pipeline, data to PDFs
```

## Reproduce

Tables and numbers only (no GPU, no data; needs NumPy): from the repository root,

```
python -I gsfru/make_tables.py
```

rewrites `paper/gen/*` from `results/logs/` and `paper/fig/*_m8.json`; the output is identical to the committed files.
Papers: in `paper/`, `tectonic -X compile main_en.tex` and `main_ja.tex` (any XeLaTeX; the Japanese paper uses the Windows
fonts Yu Mincho / Yu Gothic).

Everything from the raw data (GPU, a few hours per scene): `bash scripts/reproduce.sh` after the setup below.
`make_fig.py` writes some extra crops (error maps, fallback, weights) that the paper does not use.

## Setup

Python 3.10, CUDA 12.1, `pip install -r requirements.txt` (torch from the PyTorch index first), ffmpeg with libx265.
`mvrast.py` compiles a CUDA kernel on first use (nvcc and a C++ compiler; on Windows run from an MSVC x64 prompt).
Run scripts with `python -I`: they read downloaded files.

Data (not included; put under `data/` or set `DATA`):

- **Neural 3D Video** (Li et al., CVPR 2022; CC BY-NC 4.0): the scene zips from
  <https://github.com/facebookresearch/Neural_3D_Video/releases> as `data/n3dv/<scene>.zip` (unpacked on first use).
- **ULB ChocoFountainBxl** (Bonatto et al.; CC BY 4.0; doi:10.5281/zenodo.5960227; please also cite Schenkel et al.,
  "Natural Scenes Datasets for Exploration in 6DOF Navigation", IC3D 2018, doi:10.1109/IC3D.2018.8657865): `cameras.json`,
  `v12_texture.zip` (camera v12's texture zip, renamed) and `v12_depth_3712x2064_yuv420p16le.zip` in `data/`, the other cameras'
  `v<NN>_texture_3712x2064_yuv420p10le.zip` in `data/mv/`; then `python -I gsfru/prep_choco.py`.
- **RIFE v4.25** weights: `train_log/flownet.pkl` of the v4.25 release linked from
  <https://github.com/hzwer/Practical-RIFE>, as `weights/rife/flownet.pkl` (or set `RIFE_WEIGHTS`).

## Licences

- Code in this repository: MIT License (see `LICENSE`). The licence covers the code only, not the paper.
- The paper (`paper/`: LaTeX sources, figures and PDFs): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- `gsfru/rife_ifnet.py`: Practical-RIFE, MIT License, Copyright (c) 2021 hzwer — see `THIRD_PARTY_NOTICES.md`.
- gsplat (Apache-2.0) is a dependency and is called, not copied.
- Figures in `paper/fig/` are rendered from Neural 3D Video (CC BY-NC 4.0): non-commercial use only.
- No images of ChocoFountainBxl are included (people appear in it); only numbers.
