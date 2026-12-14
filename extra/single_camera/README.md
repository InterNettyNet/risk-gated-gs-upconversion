# Earlier single-camera experiment (risk rank correlation)

This is the code and the log behind the rank correlations in the paper's Limitations section, part of
<https://github.com/InterNettyNet/risk-gated-gs-upconversion>. The quantity is `spearman_unconf_vs_err` of `s3d.py`:
the Spearman correlation between a per-pixel prediction derived from the risk (the risk splatted as a per-pixel shift
and weighted by local image contrast, `1 − cf`) and the per-pixel squared error against the full-rate render of the
same stream, on foreground pixels (synthetic) or on pixels that change since the key (real). With cubic
interpolation, whose risk is the paper's Eq. (2), it is 0.44–0.45 on the real stream (lines 4 and 6) and 0.70 on
synthetic motion (lines 1 and 2). Lines 3 and 5 use linear interpolation and its own risk `a·s(1−s)/2`, not Eq. (2),
so the paper does not quote them. It came before the
multi-view pipeline in `gsfru/` and uses simpler streams. The constants of the paper's gate (τ = 2 px, the fourth
power) and the form of its risk were fixed in this experiment, which scored ChocoFountainBxl from cameras that
include the paper's held-out cameras v11 and v13; they were not tuned again for the paper. The files are copied as
they were run and keep the original folder layout.

- `stream3d/s3d.py`: receiver (hold / linear / cubic interpolation, risk, gate); appends one line per run to
  `stream3d/runs/results.jsonl` with `spearman_unconf_vs_err`
- `freshness/fresh.py`: data loader and gsplat renderer used by `s3d.py`
- `realvideo/make_stream.py`: the real stream. One RGB-D camera (v12) of ULB ChocoFountainBxl, tracked with RAFT
  optical flow (torchvision weights, BSD-3-Clause, downloaded at run time) and lifted with the dataset's depth; scored
  from the neighbouring cameras v11, v13, v02 and v22
- `stream3d/runs/results_rank.jsonl`: the six runs (the paper quotes lines 1, 2, 4 and 6)

| Line | Stream | Interpolation | m | `spearman_unconf_vs_err` |
|---|---|---|---|---|
| 1 | synthetic (`sports`, two animated characters and a ball, Blender) | cubic | 4 | 0.697 |
| 2 | same run repeated with the final settings | cubic | 4 | 0.697 |
| 3 | real (`realvideo`) | linear | 2 | 0.413 |
| 4 | real | cubic | 2 | 0.452 |
| 5 | real | linear | 4 | 0.442 |
| 6 | real | cubic | 4 | 0.440 |

Not included: the ChocoFountainBxl texture and depth of camera v12 (Zenodo, doi:10.5281/zenodo.5960227,
CC BY 4.0), and the synthetic scene and its generator, which use character assets that are not part of this
repository. So the log can be checked against the code, but the runs cannot be repeated from this repository alone.
