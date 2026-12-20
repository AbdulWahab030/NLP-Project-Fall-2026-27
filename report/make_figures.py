"""Report figures, drawn from the merged results CSVs (no numbers typed by hand except the
# Run from the repository root, e.g.: python report/make_tables.py results/runs_p*.csv results
realized noise levels, which come from run.py's logged output in noise_levels.txt)."""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs_files, out = sys.argv[1:-1], sys.argv[-1]
runs = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"pred": str}) for f in runs_files])
runs["correct"] = runs.correct.astype(int)
short = {"Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
         "qwen/qwen3.8-27b": "Qwen3.8-27B"}
runs["m"] = runs.model.map(short)
acc = pd.read_csv("results/accuracy.csv")
acc["m"] = acc.model.map(short)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"en": "#257de0", "ur": "#f47230", "rur": "#00b894"}
LAB = {"en": "English", "ur": "Urdu script", "rur": "Roman Urdu"}
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

# ---- Figure 1: all models x languages on the SAME 50 questions (the 27B Roman Urdu set)
import sys as _s; _s.path.insert(0, ".")
from analyze import bootstrap_ci
ids = set(runs[(runs.model == "qwen/qwen3.8-27b") & (runs.lang == "rur") & (runs.condition == "zero")].qid)
sub = runs[runs.qid.isin(ids) & (runs.condition == "zero")]
fig, ax = plt.subplots(figsize=(3.45, 2.15))
models = ["Qwen2.5-3B", "Qwen2.5-7B", "Qwen3.8-27B"]
w = 0.26
for j, lang in enumerate(["en", "ur", "rur"]):
    for i, m in enumerate(models):
        g = sub[(sub.m == m) & (sub.lang == lang)]
        x = i + (j - 1) * (w + 0.02)
        a = 100 * g.correct.mean(); lo, hi = bootstrap_ci(g); lo, hi = 100 * lo, 100 * hi
        ax.bar(x, a, w, color=COL[lang], label=LAB[lang] if i == 0 else None, zorder=2)
        ax.errorbar(x, a, yerr=[[a - lo], [hi - a]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=3)
        ax.text(x, hi + 1.5, f"{a:.0f}", ha="center", va="bottom", fontsize=5.8, color=INK)
ax.axhline(25, ls=(0, (3, 2)), lw=0.7, color=INK2, zorder=1)
ax.text(-0.5, 26.5, "chance", fontsize=5.5, color=INK2, ha="left")
ax.set_xticks(range(3)); ax.set_xticklabels(models)
ax.set_ylim(0, 115); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Accuracy (%)")
ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.legend(ncol=3, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.13),
          handlelength=1.0, columnspacing=1.0)
fig.tight_layout(pad=0.3)
fig.savefig(out + "/fig_matched50.png", dpi=300); plt.close(fig)

# ---- Figure 2: robustness, accuracy change vs REALIZED share of changed words (3B)
realized = {("rur", 0.1): 8.8, ("rur", 0.3): 26.2, ("rur", 0.5): 44.8,
            ("en", 0.1): 6.2, ("en", 0.3): 18.2, ("en", 0.5): 29.4}   # from run.py logs
m3 = acc[acc.m == "Qwen2.5-3B"]
fig, ax = plt.subplots(figsize=(3.45, 2.0))
for lang, kind, name in [("rur", "noise", "Roman Urdu + spelling noise"),
                         ("en", "informal", "English + informal text")]:
    base = 100 * m3[(m3.lang == lang) & (m3.condition == "zero")].acc.iloc[0]
    pts = [(0.0, 0.0)] + [(realized[(lang, r)],
                           100 * m3[(m3.lang == lang) & (m3.condition == f"{kind}-{r:g}")].acc.iloc[0] - base)
                          for r in (0.1, 0.3, 0.5)]
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=COL[lang], lw=1.6, marker="o", ms=3.5, zorder=3)
    ax.text(xs[-1] + 1, ys[-1], name, fontsize=6, color=INK, va="center")
floor = 25 - 100 * m3[(m3.lang == "rur") & (m3.condition == "zero")].acc.iloc[0]
ax.axhline(floor, ls=(0, (3, 2)), lw=0.7, color=INK2)
ax.text(1, floor + 0.4, "Roman Urdu at chance (floor)", fontsize=5.5, color=INK2)
ax.axhline(0, lw=0.5, color=INK2)
ax.set_xlim(0, 80); ax.set_ylim(floor - 1.5, 2.5)
ax.set_xlabel("Passage words actually changed (%)"); ax.set_ylabel("Accuracy change (pp)")
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(out + "/fig_noise.png", dpi=300); plt.close(fig)
print("figures written")
