"""Extra analyses computed only from the saved predictions (no model runs needed)."""
import math, sys
import pandas as pd
from scipy.stats import chisquare

files = sys.argv[1:]
runs = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"pred": str}) for f in files])
runs["correct"] = runs.correct.astype(int)
runs["short"] = runs.model.map({"Qwen/Qwen2.5-3B-Instruct": "3B", "Qwen/Qwen2.5-7B-Instruct": "7B",
                                "qwen/qwen3.8-27b": "27B"})
z = runs[runs.condition == "zero"]

print("== 1. Above-chance accuracy: (acc - 0.25) / 0.75 ==")
for (m, l), g in z.groupby(["short", "lang"]):
    a = g.correct.mean()
    print(f"{m:>4} {l:>3}  acc={100*a:5.1f}  above-chance={100*(a-.25)/.75:5.1f}")

print("\n== 2. Answer-letter bias (zero-shot): share of each predicted letter, chi-square vs gold ==")
for (m, l), g in z.groupby(["short", "lang"]):
    pred = g.pred.value_counts().reindex(list("ABCD"), fill_value=0)
    gold = g.gold.value_counts().reindex(list("ABCD"), fill_value=0)
    exp = gold / gold.sum() * pred.sum()
    p = chisquare(pred, exp).pvalue
    top = pred.idxmax()
    print(f"{m:>4} {l:>3}  pred%={dict((k, round(100*v/pred.sum(),1)) for k,v in pred.items())} "
          f"gold%={dict((k, round(100*v/gold.sum(),1)) for k,v in gold.items())}  top={top}  chi2 p={p:.2g}")

print("\n== 3. Error overlap between Urdu script and Roman Urdu (zero-shot) ==")
for m, g in z.groupby("short"):
    piv = g.pivot_table(index="qid", columns="lang", values="correct", aggfunc="first")
    if not {"ur", "rur", "en"} <= set(piv.columns):
        continue
    piv = piv.dropna()
    ur_wrong, rur_wrong = piv.ur == 0, piv.rur == 0
    both = (ur_wrong & rur_wrong).sum()
    print(f"{m:>4} n={len(piv)}  wrong-ur={ur_wrong.sum()}  wrong-rur={rur_wrong.sum()}  both-wrong={both}  "
          f"P(rur wrong | ur wrong)={both/ur_wrong.sum():.2f}  "
          f"rur-only errors={(rur_wrong & ~ur_wrong).sum()}  ur-only errors={(ur_wrong & ~rur_wrong).sum()}  "
          f"right-in-EN-wrong-in-RUR={((piv.en==1)&rur_wrong).sum()}")

print("\n== 4. Accuracy by passage source (zero-shot) ==")
z = z.assign(source=z.passage_id.str.extract(r"https://en\.(wiki\w+)\.org")[0])
tab = z.groupby(["short", "source", "lang"]).correct.agg(["mean", "size"]).reset_index()
tab["mean"] = (100 * tab["mean"]).round(1)
print(tab.pivot_table(index=["short", "source"], columns="lang", values=["mean", "size"]).to_string())

print("\n== 5. Item flips for interventions (right->wrong / wrong->right vs same-language zero-shot) ==")
for (m, l, c), g in runs[runs.condition != "zero"].groupby(["short", "lang", "condition"]):
    base = runs[(runs.short == m) & (runs.lang == l) & (runs.condition == "zero")]
    mm = base.merge(g, on="qid", suffixes=("_b", "_i"))
    rw = ((mm.correct_b == 1) & (mm.correct_i == 0)).sum()
    wr = ((mm.correct_b == 0) & (mm.correct_i == 1)).sum()
    same_pred = (mm.pred_b == mm.pred_i).mean()
    print(f"{m:>4} {l:>3} {c:<24} n={len(mm):3d}  right->wrong={rw:3d}  wrong->right={wr:3d}  "
          f"same letter as baseline={100*same_pred:.1f}%")
