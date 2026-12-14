# 追跡つきガウシアン・スプラッティング配信の受信側フレームレート向上と危険度による切り替え

[English](README.md) | 日本語

山崎幸之助。4 ページの研究の論文(IEEE 会議形式、英語版と日本語版)、コード、ログ、生成した表です。追跡つきのガウシアンの流れを表示レートの 1/4–1/8 で送り、その間のフレームを受信側で作ります。

- 各ガウシアンは、復号したキーを通る Catmull–Rom 曲線に沿って動きます(学習なし、追加のビットなし)。
- ガウシアンごとの**危険度**(risk。軌跡の差分から求める位置の誤差の経験的な見積もりで、上限ではない)を追加のチャンネルとして描画し、画素ごとの予測ずれ Δ を得ます。
- 画素ごとの**切り替え**(gate)は、Δ が代替映像自身のぼけ(τ = 2 px)を超える画素でだけ、低解像度で全フレームを持つ安い代替映像に切り替えます:`w = α / (1 + (Δ/τ)^4) + (1 − α)`。

論文: [English](paper/main_en.pdf) · [日本語](paper/main_ja.pdf)

## 結果

評価用カメラで、キーを *m* フレームごとに送って 30 fps で表示したときの、間のフレームの動く画素での PSNR(dB)です。実写の多視点映像 6 場面(Neural 3D Video 5 場面、ULB ChocoFountainBxl 1 場面)、1/4 解像度での平均です。

| 方法 | m = 4 | m = 8 |
|---|---|---|
| キーを保持 | 24.84 | 22.82 |
| 線形補間(ガウシアンごと) | 27.73 | 26.23 |
| 描いたキーに RIFE v4.25(受信データは同じ) | 27.63 | 26.00 |
| 代替映像のみ | 22.94 | 22.92 |
| 一様な混合(対照) | 27.98 | 26.93 |
| **提案:3 次** | 27.95 | 26.75 |
| **提案:3 次+切替** | **28.06** | **27.27** |
| 全フレーム送信(参照、ガウシアンのデータが *m* 倍) | 28.41 | 28.40 |

- 動く画素では、3 次補間はすべての場面で RIFE を上回ります(*m* = 8 で +0.37〜+1.14 dB)。切り替えは速い動きで最大 +1.80 dB を加え、平均を下げることはありません。場面ごとの数値と 95% 信頼区間は [paper/gen](paper/gen) に、ログは [results/logs](results/logs) にあります。
- 表示 1 フレームあたりの受信側の時間(RTX 3060 Ti、切り替えを融合したラスタライザ、キーごとの準備を含む、N3DV の流れ):1920×1080 で 6.4–8.7 ms、3840×2160 で 12–14 ms、7680×4320 で 37–38 ms です(N3DV の 3 本の流れ。キーの転送を含み、代替映像の復号は含みません。[results](results))。平均で 120 Hz に届くのは、1080p の小さい方の 2 本だけです。4K や 8K では描画そのものが律速になります。
- ビット量(Choco、*m* = 4、画面全体の PSNR、切り替えつきのレートには見る人 1 人分の代替映像を含む):全フレームを送る場合に対する BD-rate は −49.0%(3 次)と −52.6%(切り替えつき)です([results/logs/bits_choco_m4.log](results/logs/bits_choco_m4.log))。x265 の代替映像は見る人 1 人あたり 0.05–0.2 Mbps です。

## 構成

```
gsfru/
  train_stream.py   送信側:追跡つきのガウシアンの流れ(Dynamic 3D Gaussians を gsplat で再実装)
  evaluate.py       受信側とすべての比較対象を評価用カメラで評価(results/logs のログ)
  make_fig.py       図 2 の切り出しと表 III の時間
  make_tables.py    ログから LaTeX の表と numbers.json を作る(手で写した数値はない)
  bits.py           レートと画質 / BD-rate、代替映像を含む(Choco)
  bench_display.py  表示解像度での受信側の時間
  mvrast.py         ワープ単位で間引く前向きラスタライザ。切り替えと fp16 出力をカーネルに融合
  mvdata.py         N3DV と Choco の読み込み
  prep_choco.py     Choco の YUV -> 1/4 サイズの RGB、カメラ
  rife_ifnet.py     Practical-RIFE v4.25 の IFNet(MIT、THIRD_PARTY_NOTICES.md を参照)
paper/              LaTeX ソースと PDF(main_en、main_ja)、生成した表と numbers.json(gen/)、
                    図 2 の切り出しと場面ごとの時間の json(fig/)
results/            評価とビット量のログ(logs/)、表示解像度での時間(bench_display_*.json)
extra/single_camera/ 「限界」の節の順位相関のもとになった、以前の 1 台のカメラによる実験
scripts/reproduce.sh  データから PDF までの全工程
```

## 再現

表と数値だけ(GPU もデータも不要、NumPy が必要です):リポジトリのルートで

```
python -I gsfru/make_tables.py
```

を実行すると、`results/logs/` と `paper/fig/*_m8.json` から `paper/gen/*` を書き直します。出力はコミット済みのファイルと同一です。
論文:`paper/` で `tectonic -X compile main_en.tex` と `main_ja.tex` を実行します(XeLaTeX なら何でも構いません。日本語の論文は Windows のフォント Yu Mincho / Yu Gothic を使います)。

生データからすべて(GPU、1 場面あたり数時間):下記のセットアップの後に `bash scripts/reproduce.sh` を実行します。
`make_fig.py` は、論文で使わない追加の切り出し(誤差マップ、代替映像、重み)も書き出します。

## セットアップ

Python 3.10、CUDA 12.1、`pip install -r requirements.txt`(先に PyTorch のインデックスから torch を入れてください)、libx265 つきの ffmpeg。
`mvrast.py` は初回使用時に CUDA カーネルをコンパイルします(nvcc と C++ コンパイラが必要です。Windows では MSVC x64 のプロンプトから実行してください)。
スクリプトは `python -I` で実行してください。ダウンロードしたファイルを読むためです。

データ(同梱していません。`data/` に置くか、`DATA` を設定してください):

- **Neural 3D Video**(Li et al., CVPR 2022、CC BY-NC 4.0):
  <https://github.com/facebookresearch/Neural_3D_Video/releases> の場面ごとの zip を `data/n3dv/<scene>.zip` として置きます(初回使用時に展開されます)。
- **ULB ChocoFountainBxl**(Bonatto et al.、CC BY 4.0、doi:10.5281/zenodo.5960227。あわせて Schenkel et al.,
  "Natural Scenes Datasets for Exploration in 6DOF Navigation", IC3D 2018, doi:10.1109/IC3D.2018.8657865 も引用してください):`cameras.json`、
  `v12_texture.zip`(カメラ v12 のテクスチャの zip を改名したもの)、`v12_depth_3712x2064_yuv420p16le.zip` を `data/` に、ほかのカメラの
  `v<NN>_texture_3712x2064_yuv420p10le.zip` を `data/mv/` に置きます。その後 `python -I gsfru/prep_choco.py` を実行します。
- **RIFE v4.25** の重み:<https://github.com/hzwer/Practical-RIFE> からリンクされている v4.25 のリリースの `train_log/flownet.pkl` を、
  `weights/rife/flownet.pkl` として置きます(または `RIFE_WEIGHTS` を設定してください)。

## ライセンス

- このリポジトリのコード:MIT License(`LICENSE` を参照)。このライセンスはコードだけを対象とし、論文は対象外です。
- 論文(`paper/` の LaTeX ソース、図、PDF):[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。
- `gsfru/rife_ifnet.py`:Practical-RIFE、MIT License、Copyright (c) 2021 hzwer。`THIRD_PARTY_NOTICES.md` を参照してください。
- gsplat(Apache-2.0)は依存先として呼び出しており、コピーはしていません。
- `paper/fig/` の図は Neural 3D Video(CC BY-NC 4.0)から描画したもので、非営利の利用に限ります。
- ChocoFountainBxl の画像は含めていません(人が写っているため)。数値だけです。
