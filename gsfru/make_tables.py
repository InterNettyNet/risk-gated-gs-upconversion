"""LaTeX tables for the paper, read straight from the evaluation logs (no hand-copied numbers).
  python -I make_tables.py  (logs of evaluate.py in ../results/logs) -> ../paper/gen/tab_main_{en,ja}.tex, gen/tab_diff_{en,ja}.tex, gen/tab_time_{en,ja}.tex, gen/numbers.json"""
import json, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.environ.get("LOGS", f"{HERE}/../results/logs"); OUT = f"{HERE}/../paper/gen"; FIG = f"{HERE}/../paper/fig"
os.makedirs(OUT, exist_ok=True)
SCENES = [("coffee_martini", "Coffee", "Coffee"), ("cook_spinach", "Spinach", "Spinach"), ("cut_roasted_beef", "Beef", "Beef"),
          ("flame_steak", "Flame", "Flame"), ("sear_steak", "Sear", "Sear"), ("choco", "Choco", "Choco")]
METHODS = [("hold", "Hold last key", "キーを保持"), ("lin", "Linear (per Gaussian)", "線形補間(ガウシアンごと)"),
           ("rife", "RIFE on rendered keys", "描いたキーに RIFE"), ("fallback", "Fallback video only", "代替映像のみ"),
           ("blend", "Uniform blend (control)", "一様な混合(対照)"), ("cub", "Ours: cubic", "提案:3 次"),
           ("gate", "Ours: cubic + gate", "提案:3 次+切替"), ("full", "Full-rate stream (oracle)", "全フレーム送信(参照)")]


def log(sc, m): return open(f"{RUNS}/eval_{'n3dv_' if sc != 'choco' else ''}{sc}_m{m}.log", encoding="utf-8", errors="replace").read()


def parse(txt):
    r = {k: (float(a), float(b)) for k, a, b in re.findall(r"^\s+(\w+)\s+([\d.]+) /\s+([\d.]+)", txt, re.M)}
    d = {(a, b, w): (float(x), float(ci), int(p)) for a, b, w, x, ci, p in
         re.findall(r"^\s+(\w+) - (\w+) \((\w+)\): ([+-][\d.]+) dB, 95% CI \+-([\d.]+), (\d+)% of frames", txt, re.M)}
    tail = dict(re.findall(r"(\w+) ([\d.]+)", re.search(r"as PSNR\): (.*?) ;", txt).group(1)))
    n = int(re.search(r"(\d+) in-between frames x (\d+)", txt).group(1)) * int(re.search(r"(\d+) in-between frames x (\d+)", txt).group(2))
    return dict(psnr=r, diff=d, tail={k: float(v) for k, v in tail.items()}, n=n)


R = {(sc, m): parse(log(sc, m)) for sc, _, _ in SCENES for m in (4, 8)}
num = {f"{sc}_m{m}": dict(psnr=R[sc, m]["psnr"], diff={f"{a}-{b}-{w}": v for (a, b, w), v in R[sc, m]["diff"].items()}, tail=R[sc, m]["tail"], n=R[sc, m]["n"])
       for sc, _, _ in SCENES for m in (4, 8)}
for m in (4, 8):
    for j, w in ((0, "all"), (1, "moving")):
        num[f"mean_m{m}_{w}"] = {k: float(np.mean([R[sc, m]["psnr"][k][j] for sc, _, _ in SCENES])) for k, _, _ in METHODS}
json.dump(num, open(f"{OUT}/numbers.json", "w"), indent=1)


def main_table(lang):
    L = 1 if lang == "en" else 2
    cols = "l" + "cc" * (len(SCENES) + 1)
    head1 = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{s[L]}}}" for s in SCENES) + " & " + rf"\multicolumn{{2}}{{c}}{{{'Mean' if lang == 'en' else '平均'}}}" + r" \\"
    rule = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SCENES) + 1))
    head2 = (r"Method" if lang == "en" else "方法") + " & " + " & ".join(["$m{=}4$ & $m{=}8$"] * (len(SCENES) + 1)) + r" \\"
    rows = []
    cand = [k for k, _, _ in METHODS if k != "full"]
    for k, *names in METHODS:
        vals = []
        for sc, _, _ in SCENES + [("mean", "", "")]:
            for m in (4, 8):
                v = num[f"mean_m{m}_moving"][k] if sc == "mean" else R[sc, m]["psnr"][k][1]
                best = max(num[f"mean_m{m}_moving"][c] if sc == "mean" else R[sc, m]["psnr"][c][1] for c in cand)
                s = f"{v:.2f}"; vals.append(rf"\textbf{{{s}}}" if k != "full" and round(v, 2) == round(best, 2) else s)
        line = names[L - 1] + " & " + " & ".join(vals) + r" \\"
        if k == "cub": line = r"\midrule " + line
        if k == "full": line = r"\midrule \textcolor{black!60}{" + names[L - 1] + "} & " + " & ".join(rf"\textcolor{{black!60}}{{{x}}}" for x in vals) + r" \\"
        rows.append(line)
    return "\n".join([r"\begin{tabular}{" + cols + "}", r"\toprule", head1, rule, head2, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def diff_table(lang):
    hdr = (r"Scene & Ours$-$RIFE & Gate$-$cubic & Gate$-$blend \\" if lang == "en" else r"場面 & 提案$-$RIFE & 切替$-$3 次 & 切替$-$一様 \\")
    rows = []
    for sc, en, ja in SCENES:
        c = []
        for a, b in (("cub", "rife"), ("gate", "cub"), ("gate", "blend")):
            x, ci, p = R[sc, 8]["diff"][a, b, "moving"]; c.append(f"${x:+.2f}\\pm{ci:.2f}$")
        rows.append((en if lang == "en" else ja) + " & " + " & ".join(c) + r" \\")
    return "\n".join([r"\begin{tabular}{lccc}", r"\toprule", hdr, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def time_table(lang):
    J = {s: json.load(open(f"{FIG}/{s}_m8.json")) for s in ("cook_spinach", "flame_steak", "choco")}
    lab = dict(en=["Scene (view, Gaussians)", "Render key", "Ours: cubic", "+ gate", "RIFE"], ja=["場面(画素数、ガウシアン数)", "キーを描く", "提案:3 次", "+切替", "RIFE"])[lang]
    rows = []
    for s, n in (("cook_spinach", "Spinach"), ("flame_steak", "Flame"), ("choco", "Choco")):
        j = J[s]; t = j["timing_ms"]
        rows.append(f"{n} ({j['W']}$\\times${j['H']}, {j['gaussians'] / 1e3:.0f}k) & {t['render_key']:.2f} & {t['ours_cub']:.2f} & {t['ours_gate']:.2f} & {t['rife']:.2f} \\\\")
    return "\n".join([r"\begin{tabular}{lcccc}", r"\toprule", " & ".join(lab) + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


for lang in ("en", "ja"):
    open(f"{OUT}/tab_main_{lang}.tex", "w", encoding="utf-8").write(main_table(lang) + "\n")
    open(f"{OUT}/tab_diff_{lang}.tex", "w", encoding="utf-8").write(diff_table(lang) + "\n")
    open(f"{OUT}/tab_time_{lang}.tex", "w", encoding="utf-8").write(time_table(lang) + "\n")
for m in (4, 8):
    print(f"m={m} mean moving:", {k: round(v, 2) for k, v in num[f'mean_m{m}_moving'].items()})
    print(f"m={m} mean all:   ", {k: round(v, 2) for k, v in num[f'mean_m{m}_all'].items()})
    print(f"m={m} tail p99 (PSNR):", {sc: R[sc, m]["tail"] for sc, _, _ in SCENES})
