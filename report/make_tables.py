"""Writes the report's LaTeX tables straight from the merged predictions."""
# Run from the repository root, e.g.: python report/make_tables.py results/runs_p*.csv results
import math, sys
import pandas as pd
from scipy.stats import chisquare

files, out = sys.argv[1:-1], sys.argv[-1]
runs = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"pred": str}) for f in files])
runs["correct"] = runs.correct.astype(int)
S = {"Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
     "qwen/qwen3.8-27b": "Qwen3.8-27B"}
runs["m"] = runs.model.map(S)
acc = pd.read_csv("results/accuracy.csv"); acc["m"] = acc.model.map(S)
gaps = pd.read_csv("results/gaps_and_tests.csv"); gaps["m"] = gaps.model.map(S)
MODELS = ["Qwen2.5-3B", "Qwen2.5-7B", "Qwen3.8-27B"]

def fmt_p(p):
    if p < 1e-3:
        e = int(math.floor(math.log10(p)))
        return f"$<10^{{{e+1}}}$"
    return f"{p:.3f}".lstrip("0") if p < 1 else "1.000"

# ---- Table I: zero-shot accuracy, CI, gap, above-chance
L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
     r"Model & Input & Acc.\ (95\% CI) & Gap (pp) & Above chance \\", r"\midrule"]
for m in MODELS:
    for i, (lang, name) in enumerate([("en", "English"), ("ur", "Urdu script"), ("rur", "Roman Urdu")]):
        r = acc[(acc.m == m) & (acc.lang == lang) & (acc.condition == "zero")]
        mname = m if i == 0 else ""
        if r.empty:
            L.append(f"{mname} & {name} & \\multicolumn{{3}}{{c}}{{50 questions only, see Table~\\ref{{tab:m50}}}} \\\\"); continue
        a, lo, hi = 100 * r.acc.iloc[0], 100 * r.ci_low.iloc[0], 100 * r.ci_high.iloc[0]
        g = gaps[(gaps.m == m) & (gaps.lang == lang) & (gaps.condition == "zero")]
        gap = "--" if g.empty else f"{100 * g.gap_vs_en.iloc[0]:.1f}"
        L.append(f"{mname} & {name} & {a:.1f} ({lo:.1f}--{hi:.1f}) & {gap} & {100*(a/100-.25)/.75:.1f} \\\\")
    if m != MODELS[-1]:
        L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{out}/tab_baseline.tex", "w").write("\n".join(L))

# ---- Table II: interventions with flips + Holm p
rows = [("Qwen2.5-7B", "ur", "translate-nllb", "Urdu$\\to$En (NLLB)"),
        ("Qwen2.5-7B", "rur", "translate-qwen-7b", "Roman$\\to$En (field, LLM)"),
        ("Qwen2.5-7B", "rur", "transliterate-qwen-7b", "Roman$\\to$Urdu script (field, LLM)"),
        ("Qwen2.5-3B", "rur", "fewshot-1", "Roman, 1-shot"),
        ("Qwen2.5-3B", "rur", "fewshot-3", "Roman, 3-shot"),
        ("Qwen2.5-3B", "rur", "fewshot-5", "Roman, 5-shot")]
L = [r"\begin{tabular}{@{}llrrrrc@{}}", r"\toprule",
     r"Model & Strategy & Base & After & $\Delta$ & R$\to$W/W$\to$R & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
for m, lang, c, name in rows:
    g = gaps[(gaps.m == m) & (gaps.lang == lang) & (gaps.condition == c)].iloc[0]
    base = runs[(runs.m == m) & (runs.lang == lang) & (runs.condition == "zero")]
    it = runs[(runs.m == m) & (runs.lang == lang) & (runs.condition == c)]
    mm = base.merge(it, on="qid", suffixes=("_b", "_i"))
    rw = ((mm.correct_b == 1) & (mm.correct_i == 0)).sum(); wr = ((mm.correct_b == 0) & (mm.correct_i == 1)).sum()
    delta = f"{100*g.delta_vs_baseline:+.1f}".replace("-", "$-$")
    L.append(f"{m.replace('Qwen2.5-','')} & {name} & {100*g.acc_baseline:.1f} & {100*g.acc:.1f} & "
             f"{delta} & {rw}/{wr} & {fmt_p(g.p_vs_baseline_holm)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{out}/tab_interventions.tex", "w").write("\n".join(L))

# ---- Table III: diagnostics (letter bias, consistency, error overlap)
z = runs[runs.condition == "zero"]
L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
     r"Model & Input & Top letter (\%) & Bias $p$ & Same ans.\ as EN \\", r"\midrule"]
for m in MODELS:
    en = z[(z.m == m) & (z.lang == "en")].set_index("qid").pred
    for lang, name in [("ur", "Urdu script"), ("rur", "Roman Urdu")]:
        g = z[(z.m == m) & (z.lang == lang)]
        if g.empty:
            continue
        pred = g.pred.value_counts().reindex(list("ABCD"), fill_value=0)
        gold = g.gold.value_counts().reindex(list("ABCD"), fill_value=0)
        p = chisquare(pred, gold / gold.sum() * pred.sum()).pvalue
        same = (g.set_index("qid").pred == en.reindex(g.qid).values).mean()
        top = pred.idxmax()
        L.append(f"{m.replace('Qwen2.5-','').replace('Qwen3.8-','')} & {name}{' (n=50)' if len(g) == 50 else ''} & {top} ({100*pred[top]/pred.sum():.1f}) & "
                 f"{fmt_p(p)} & {100*same:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{out}/tab_diagnostics.tex", "w").write("\n".join(L))
print(open(f"{out}/tab_baseline.tex").read()); print(open(f"{out}/tab_interventions.tex").read()); print(open(f"{out}/tab_diagnostics.tex").read())

# ---- Table: matched 50 questions (all models x languages), gaps + 27B transliteration
import sys as _s; _s.path.insert(0, ".")
from analyze import mcnemar_exact
ids = set(runs[(runs.model == "qwen/qwen3.8-27b") & (runs.lang == "rur") & (runs.condition == "zero")].qid)
sub = runs[runs.qid.isin(ids) & (runs.condition == "zero")]
L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
     r"Model & English & Urdu & Roman & Gap Urdu & Gap Roman \\", r"\midrule"]
for m in MODELS:
    a = {l: 100 * sub[(sub.m == m) & (sub.lang == l)].correct.mean() for l in ("en", "ur", "rur")}
    L.append(f"{m} & {a['en']:.0f} & {a['ur']:.0f} & {a['rur']:.0f} & {a['en']-a['ur']:.0f} & {a['en']-a['rur']:.0f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{out}/tab_matched50.tex", "w").write("\n".join(L))
print(open(f"{out}/tab_matched50.tex").read())

# add the 27B item-level transliteration row to the interventions table
z = runs[(runs.model == "qwen/qwen3.8-27b") & (runs.lang == "rur") & (runs.condition == "zero")].set_index("qid").correct
tr = runs[(runs.model == "qwen/qwen3.8-27b") & (runs.lang == "rur") &
          (runs.condition == "transliterate-joint-groq-large")].set_index("qid").correct.reindex(z.index)
rw = int(((z == 1) & (tr == 0)).sum()); wr = int(((z == 0) & (tr == 1)).sum())
_, _, p = mcnemar_exact(z.tolist(), tr.tolist())
row = (f"27B$^\\dagger$ & Roman$\\to$Urdu script (item, LLM) & {100*z.mean():.1f} & {100*tr.mean():.1f} & "
       + f"{100*(tr.mean()-z.mean()):+.1f}".replace("-", "$-$") + f" & {rw}/{wr} & {fmt_p(p)} \\\\")
tab = open(f"{out}/tab_interventions.tex").read().replace(r"\bottomrule", row + "\n" + r"\bottomrule")
open(f"{out}/tab_interventions.tex", "w").write(tab)
print(tab)
