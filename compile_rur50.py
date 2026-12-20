"""Compile the 50-item Qwen3 27B Roman Urdu runs (person B) into compiled_results/.

Reuses analyze.py's bootstrap CI and exact McNemar test. Writes only to compiled_results/,
so it never touches the group's merged outputs in results/.

    python compile_rur50.py
"""
import json
from pathlib import Path

import pandas as pd

import analyze
import config

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "compiled_results"
FILES = [config.RESULTS_DIR / "runs_p4_rur50_zero.csv",
         config.RESULTS_DIR / "runs_p4_rur50_translit.csv"]
CACHE = config.CACHE_DIR / "transliterate-joint_rur_groq-large.json"


def main():
    OUT.mkdir(exist_ok=True)
    runs = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"pred": str}) for f in FILES])
    runs = runs.drop_duplicates(["model", "lang", "condition", "qid"], keep="last")
    runs["correct"] = runs["correct"].astype(int)
    runs.to_csv(OUT / "all_rows.csv", index=False)

    acc = analyze.accuracy_table(runs)
    acc.to_csv(OUT / "accuracy.csv", index=False)

    rows = []
    for model in runs["model"].unique():
        for cond in sorted(set(runs["condition"]) - {"zero"}):
            base, x = analyze.paired(runs, model, "rur", "zero", "rur", cond)
            if not base:
                continue
            b, c, p = analyze.mcnemar_exact(base, x)
            rows.append({"model": model, "comparison": f"rur zero vs rur {cond}",
                         "n_paired": len(base), "acc_zero": sum(base) / len(base),
                         "acc_intervention": sum(x) / len(x),
                         "delta": sum(x) / len(x) - sum(base) / len(base),
                         "zero_right_int_wrong": b, "zero_wrong_int_right": c, "p_mcnemar": p})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparison.csv", index=False)

    pd.set_option("display.width", 200)
    print(acc.to_string(index=False), "\n")
    print(comp.to_string(index=False))
    if CACHE.exists():
        print("cache entries:", len(json.loads(CACHE.read_text(encoding="utf-8"))))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
