"""All models x languages on the exact 50 question ids of the 27B Roman Urdu runs."""
# Run from the repository root, e.g.: python report/make_tables.py results/runs_p*.csv results
import math, sys
import pandas as pd
sys.path.insert(0, ".")
from analyze import mcnemar_exact, bootstrap_ci

files = sys.argv[1:]
runs = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"pred": str}) for f in files])
runs = runs.drop_duplicates(["model", "lang", "condition", "qid"], keep="last")
runs["correct"] = runs.correct.astype(int)
ids = set(runs[(runs.model == "qwen/qwen3.8-27b") & (runs.lang == "rur") & (runs.condition == "zero")].qid)
print("matched ids:", len(ids), "| sources:", runs[runs.qid.isin(ids)].passage_id.str.extract(r"en\.(wiki\w+)")[0].value_counts().to_dict())
sub = runs[runs.qid.isin(ids)]
print("\n== accuracy on the 50 (zero-shot unless noted) ==")
for (m, l, c), g in sub.groupby(["model", "lang", "condition"]):
    if len(g) != 50: continue
    lo, hi = bootstrap_ci(g)
    print(f"{m:28s} {l:3s} {c:32s} n={len(g)} acc={100*g.correct.mean():5.1f} CI={100*lo:.1f}-{100*hi:.1f}")
print("\n== 27B paired tests on the 50 ==")
def vec(m, l, c):
    g = sub[(sub.model == m) & (sub.lang == l) & (sub.condition == c)].set_index("qid").correct
    return g
M = "qwen/qwen3.8-27b"
pairs = [(("en","zero"),("rur","zero")), (("ur","zero"),("rur","zero")), (("en","zero"),("ur","zero")),
         (("rur","zero"),("rur","transliterate-joint-groq-large")), (("ur","zero"),("rur","transliterate-joint-groq-large")),
         (("en","zero"),("rur","transliterate-joint-groq-large"))]
for (la, ca), (lb, cb) in pairs:
    a, b = vec(M, la, ca), vec(M, lb, cb)
    common = a.index.intersection(b.index)
    bb, cc, p = mcnemar_exact(a[common].tolist(), b[common].tolist())
    print(f"{la}/{ca} vs {lb}/{cb}: n={len(common)} {100*a[common].mean():.1f} -> {100*b[common].mean():.1f}  "
          f"A-right-B-wrong={bb} A-wrong-B-right={cc} p={p:.3g}")
print("\n== 27B error overlap on the 50 ==")
piv = sub[(sub.model == M) & (sub.condition == "zero")].pivot_table(index="qid", columns="lang", values="correct")
print("wrong ur:", int((piv.ur==0).sum()), " wrong rur:", int((piv.rur==0).sum()),
      " both:", int(((piv.ur==0)&(piv.rur==0)).sum()), " rur-only:", int(((piv.rur==0)&(piv.ur==1)).sum()),
      " ur-only:", int(((piv.ur==0)&(piv.rur==1)).sum()))
pp = sub[(sub.model == M) & (sub.condition == "zero")].pivot_table(index="qid", columns="lang", values="pred", aggfunc="first")
print("same answer en/ur/rur:", round(100*(pp.nunique(axis=1)==1).mean(),1), "| en=rur:", round(100*(pp.en==pp.rur).mean(),1))
tl = vec(M, "rur", "transliterate-joint-groq-large")
print("translit fixes rur-only errors:", int(((piv.rur==0)&(piv.ur==1)&(tl.reindex(piv.index)==1)).sum()))
