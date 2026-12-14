#!/bin/bash
# Everything in the paper, from the raw data to the PDFs. Run from the repository root with the Python environment
# of requirements.txt active. Data layout: see README. About 1-2.5 h of training per scene on an RTX 3060 Ti.
#   DATA (default data/), RUNS (default runs/), RIFE_WEIGHTS (default weights/rife/flownet.pkl), FFMPEG (default ffmpeg)
set -e
cd "$(dirname "$0")/../gsfru"
PY="python -I"
LOGS=../results/logs; mkdir -p $LOGS

# 1. Sender side: tracked Gaussian streams (frame 0: 7000 iterations with densification; then 150 / 300 per frame)
for sc in coffee_martini cook_spinach cut_roasted_beef flame_steak sear_steak; do
  MVDS=n3dv/$sc $PY train_stream.py 7000 150 dens
done
$PY prep_choco.py
MVDS=choco $PY train_stream.py 7000 300 dens

# 2. Receiver side at the held-out cameras, keys every m = 4 and 8 frames (Table I, Table II)
for m in 4 8; do
  for sc in coffee_martini cook_spinach cut_roasted_beef flame_steak sear_steak; do
    MVDS=n3dv/$sc $PY evaluate.py $m stream_n3dv_${sc}_s4_dens > $LOGS/eval_n3dv_${sc}_m$m.log
  done
  MVDS=choco $PY evaluate.py $m stream_mv_dens > $LOGS/eval_choco_m$m.log
done

# 3. Figure 2 and Table III (crops and receiver timing), bits (BD-rate), display-resolution timing
MVDS=n3dv/cook_spinach $PY make_fig.py stream_n3dv_cook_spinach_s4_dens 8
MVDS=n3dv/flame_steak  $PY make_fig.py stream_n3dv_flame_steak_s4_dens 8
MVDS=choco             $PY make_fig.py stream_mv_dens 8          # timing only; its images are not used (faces)
$PY bits.py stream_mv_dens 4 > $LOGS/bits_choco_m4.log
for wh in "1920 1080" "3840 2160" "7680 4320"; do               # mvrast.py builds a CUDA kernel (needs nvcc + a C++ compiler)
  MVDS=n3dv/coffee_martini $PY bench_display.py stream_n3dv_coffee_martini_s4_dens $wh
  MVDS=n3dv/cook_spinach $PY bench_display.py stream_n3dv_cook_spinach_s4_dens $wh
  MVDS=n3dv/flame_steak  $PY bench_display.py stream_n3dv_flame_steak_s4_dens $wh
  MVDS=choco             $PY bench_display.py stream_mv_dens $wh
done

# 4. Tables from the logs, then the papers (any XeLaTeX; we used Tectonic 0.17)
$PY make_tables.py
cd ../paper
for f in main_en main_ja; do tectonic $f.tex; done   # the Japanese PDFs use Yu Mincho / Yu Gothic (Windows fonts)
