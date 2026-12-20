"""Turn results/runs.csv into tables, significance tests and charts for the report.

  python analyze.py                       # all tables + charts into results/
  python analyze.py --errors qwen-3b      # also export 40 error cases for manual labelling
"""
import argparse
import math
import random

import pandas as pd

import config

LANG_ORDER = ["en", "ur", "rur", "hi", "rhi"]
LANG_LABEL = {"en": "English", "ur": "Urdu script", "rur": "Roman Urdu",
              "hi": "Hindi", "rhi": "Rom. Hindi"}


# ---------------------------------------------------------------- statistics
def bootstrap_ci(df, n_boot=1000, seed=0):
    """95% CI for accuracy, resampling whole passages (questions share passages)."""
    rng = random.Random(seed)
    by_passage = df.groupby("passage_id")["correct"].agg(["sum", "count"]).values.tolist()
    if len(by_passage) < 2:
        return float("nan"), float("nan")
    accs = []
    for _ in range(n_boot):
        sample = [by_passage[rng.randrange(len(by_passage))] for _ in by_passage]
        accs.append(sum(s for s, _ in sample) / sum(c for _, c in sample))
    accs.sort()
    return accs[int(0.025 * n_boot)], accs[int(0.975 * n_boot) - 1]


def mcnemar_exact(a_correct, b_correct):
    """Exact McNemar test on paired 0/1 outcomes. Returns (b, c, p)."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_correct, b_correct) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls false positives across a family of tests)."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- tables
def accuracy_table(runs):
    rows = []
    for (model, lang, cond), g in runs.groupby(["model", "lang", "condition"]):
        lo, hi = bootstrap_ci(g)
        rows.append({"model": model, "lang": lang, "condition": cond, "n": len(g),
                     "acc": g["correct"].mean(), "ci_low": lo, "ci_high": hi,
                     "parse_fail": (g["pred"].fillna("") == "").mean()})
    return pd.DataFrame(rows).sort_values(["model", "condition", "lang"])


def paired(runs, model, lang_a, cond_a, lang_b, cond_b):
    """Correctness of two conditions on the questions both have answered."""
    a = runs[(runs.model == model) & (runs.lang == lang_a) & (runs.condition == cond_a)]
    b = runs[(runs.model == model) & (runs.lang == lang_b) & (runs.condition == cond_b)]
    m = a.merge(b, on="qid", suffixes=("_a", "_b"))
    return m["correct_a"].tolist(), m["correct_b"].tolist()


def gap_and_tests(runs):
    """For every non-English condition: gap to English zero-shot, recovery, McNemar."""
    rows = []
    for (model, lang, cond), _ in runs.groupby(["model", "lang", "condition"]):
        if lang == "en" and cond == "zero":
            continue
        en, x = paired(runs, model, "en", "zero", lang, cond)
        if not en:
            continue
        row = {"model": model, "lang": lang, "condition": cond, "n_paired": len(en),
               "acc_en": sum(en) / len(en), "acc": sum(x) / len(x)}
        row["gap_vs_en"] = row["acc_en"] - row["acc"]
        _, _, row["p_vs_en"] = mcnemar_exact(en, x)

        if cond != "zero":   # an intervention: compare with the same language's zero-shot
            base, x2 = paired(runs, model, lang, "zero", lang, cond)
            if base:
                en3, base3 = paired(runs, model, "en", "zero", lang, "zero")
                acc_base, acc_int = sum(base) / len(base), sum(x2) / len(x2)
                acc_en = sum(en3) / len(en3) if en3 else float("nan")
                row["acc_baseline"] = acc_base
                row["delta_vs_baseline"] = acc_int - acc_base
                row["recovery"] = ((acc_int - acc_base) / (acc_en - acc_base)
                                   if acc_en - acc_base > 1e-9 else float("nan"))
                row["p_vs_baseline"] = mcnemar_exact(base, x2)[2]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Holm correction within each model: one family for the gaps to English, one for the
    # intervention-vs-baseline comparisons.
    df["p_vs_en_holm"] = float("nan")
    df["p_vs_baseline_holm"] = float("nan")
    for model, g in df.groupby("model"):
        df.loc[g.index, "p_vs_en_holm"] = holm(g["p_vs_en"].tolist())
        if "p_vs_baseline" in g:
            gi = g[g["p_vs_baseline"].notna()]
            if len(gi):
                df.loc[gi.index, "p_vs_baseline_holm"] = holm(gi["p_vs_baseline"].tolist())
    return df


def consistency(runs):
    """Share of questions answered identically (and correctly) in en, ur and rur."""
    rows = []
    z = runs[runs.condition == "zero"]
    for model, g in z.groupby("model"):
        piv = g.pivot_table(index="qid", columns="lang", values=["pred", "correct"], aggfunc="first")
        langs = [l for l in ("en", "ur", "rur") if ("pred", l) in piv.columns]
        if len(langs) < 2:
            continue
        piv = piv.dropna()
        same = (piv["pred"][langs].nunique(axis=1) == 1).mean()
        all_ok = (piv["correct"][langs].astype(int).sum(axis=1) == len(langs)).mean()
        rows.append({"model": model, "langs": "/".join(langs), "n": len(piv),
                     "same_answer": same, "all_correct": all_ok})
    return pd.DataFrame(rows)


def baseline_latex(acc):
    """Zero-shot accuracy table (models x languages) ready to paste into the report."""
    z = acc[acc.condition == "zero"]
    langs = [l for l in LANG_ORDER if l in set(z.lang)]
    lines = [r"\begin{tabular}{l" + "c" * len(langs) + "}", r"\toprule",
             "Model & " + " & ".join(LANG_LABEL[l] for l in langs) + r" \\", r"\midrule"]
    for model, g in z.groupby("model"):
        cells = []
        for l in langs:
            r = g[g.lang == l]
            cells.append(f"{100 * r.acc.iloc[0]:.1f}" if len(r) else "--")
        lines.append(model.split("/")[-1].replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def realized_noise_levels(acc):
    """Recompute the REAL share of passage words changed by each noise/informal condition.

    The perturbations are seeded and deterministic, so this reproduces exactly what the runs
    saw, including runs made before this function existed. Comparing Roman Urdu noise with
    informal English at the same realized level is the fair (matched) comparison for H3.
    """
    conds = sorted({(l, c) for l, c in zip(acc.lang, acc.condition)
                    if c.startswith(("noise-", "informal-"))})
    if not conds:
        return pd.DataFrame()
    import data
    import transforms
    try:
        aligned = data.load_aligned(sorted({l for l, _ in conds} | {"en"}))
    except Exception as e:  # no network / no data: fall back to configured rates
        print(f"[noise] could not load data ({e}); using configured rates")
        return pd.DataFrame([{"lang": l, "condition": c, "rate": float(c.split("-")[1]),
                              "realized_pct": float("nan")} for l, c in conds])
    ids = data.get_splits(aligned)["eval_subset"]
    rows = []
    for lang, cond in conds:
        kind, rate = cond.split("-")[0], float(cond.split("-")[1])
        items = [aligned[lang][i] for i in ids]
        out = transforms.perturb_items(items, kind, rate)
        frac = sum(transforms.changed_fraction(a["passage"], b["passage"])
                   for a, b in zip(items, out)) / len(items)
        rows.append({"lang": lang, "condition": cond, "rate": rate, "realized_pct": 100 * frac})
    return pd.DataFrame(rows)


PRETTY = {"translate-nllb": "Translate (NLLB)", "pivot": "Pivot: translit.+NLLB",
          "translate-joint": "Translate (item-level)", "transliterate-joint": "Translit. (item-level)",
          "translate": "Translate (field-level)", "transliterate": "Translit. (field-level)",
          "fewshot": "Few-shot", "reasoning": "Reasoning"}


def pretty_condition(cond):
    if cond == "translate-nllb":
        return PRETTY[cond]
    for key in ("translate-joint", "transliterate-joint", "pivot", "translate", "transliterate"):
        if cond.startswith(key + "-"):
            return f"{PRETTY[key]} [{cond[len(key) + 1:]}]"
    if cond.startswith("fewshot-"):
        return f"Few-shot ({cond.split('-')[1]})"
    if cond.startswith("reasoning-"):
        return f"Reasoning in {'English' if cond.endswith('en') else 'Urdu'}"
    return cond


def interventions_latex(gaps):
    """Intervention results table (vs. the same language's zero-shot), ready for the report."""
    keep = ("translate", "transliterate", "pivot", "fewshot", "reasoning")
    g = gaps[gaps.condition.str.startswith(keep)] if len(gaps) else gaps
    if g is None or g.empty or "acc_baseline" not in g:
        return ""
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Strategy & Base & After & $\Delta$ & Rec. & $p_{\mathrm{Holm}}$ \\",
             r"\midrule"]
    for _, r in g.sort_values(["model", "lang", "condition"]).iterrows():
        rec = "--" if pd.isna(r.get("recovery")) else f"{100 * r.recovery:.0f}\\%"
        name = r.model.split("/")[-1].replace("_", "\\_")   # no backslash inside f-string (py<3.12)
        lines.append(f"{name} & {LANG_LABEL[r.lang]}: "
                     f"{pretty_condition(r.condition)} & {100 * r.acc_baseline:.1f} & "
                     f"{100 * r.acc:.1f} & {100 * r.delta_vs_baseline:+.1f} & {rec} & "
                     f"{r.p_vs_baseline_holm:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- charts
def charts(acc, out, noise_levels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = acc[acc.condition == "zero"]
    if len(z):
        langs = [l for l in LANG_ORDER if l in set(z.lang)]
        models = sorted(z.model.unique())
        width = 0.8 / len(langs)
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for j, l in enumerate(langs):
            ys, errs = [], [[], []]
            for m in models:
                r = z[(z.model == m) & (z.lang == l)]
                a = r.acc.iloc[0] * 100 if len(r) else 0
                ys.append(a)
                errs[0].append(a - r.ci_low.iloc[0] * 100 if len(r) else 0)
                errs[1].append(r.ci_high.iloc[0] * 100 - a if len(r) else 0)
            xs = [i + (j - (len(langs) - 1) / 2) * width for i in range(len(models))]
            ax.bar(xs, ys, width, yerr=errs, capsize=2, label=LANG_LABEL[l])
        ax.axhline(25, ls="--", lw=0.8, color="gray")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.split("/")[-1] for m in models], fontsize=7)
        ax.set_ylabel("Accuracy (%)", fontsize=8)
        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=6, ncol=len(langs), loc="upper center", frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_baseline.png", dpi=300)
        plt.close(fig)

    # Accuracy vs. few-shot count / noise rate, one line per model and language.
    for prefix, xlabel, fname in [("fewshot-", "Number of examples", "fig_fewshot.png"),
                                  ("noise-", "Passage words actually changed (%)", "fig_noise.png")]:
        sub = acc[acc.condition.str.startswith(prefix)]
        if prefix == "noise-":
            sub = pd.concat([sub, acc[acc.condition.str.startswith("informal-")]])
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for (m, l, kind), g in sub.assign(kind=sub.condition.str.split("-").str[0]).groupby(
                ["model", "lang", "kind"]):
            base = acc[(acc.model == m) & (acc.lang == l) & (acc.condition == "zero")]
            def xval(c):
                if prefix == "noise-" and noise_levels is not None and len(noise_levels):
                    hit = noise_levels[(noise_levels.lang == l) & (noise_levels.condition == c)]
                    if len(hit) and not pd.isna(hit.realized_pct.iloc[0]):
                        return float(hit.realized_pct.iloc[0])
                return float(c.split("-")[1])
            pts = [(xval(c), a * 100) for c, a in zip(g.condition, g.acc)]
            if len(base):
                pts.append((0.0, base.acc.iloc[0] * 100))
            pts.sort()
            label = f"{m.split('/')[-1]} {LANG_LABEL[l]}" + (" (informal)" if kind == "informal" else "")
            ax.plot(*zip(*pts), marker="o", ms=3, label=label)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Accuracy (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=300)
        plt.close(fig)


# ---------------------------------------------------------------- error cases
def export_errors(runs, model, out, n=40):
    """Questions right in English but wrong in Roman Urdu, for manual labelling."""
    import data
    en, rur = (runs[(runs.model == model) & (runs.lang == l) & (runs.condition == "zero")]
               for l in ("en", "rur"))
    m = en.merge(rur, on="qid", suffixes=("_en", "_rur"))
    cases = m[(m.correct_en == 1) & (m.correct_rur == 0)]
    cases = cases.sample(min(n, len(cases)), random_state=config.SEED)
    items = data.load_aligned(["en", "rur"])
    rows = [{"qid": q, "gold": r.gold_en, "pred_rur": r.pred_rur, "raw_rur": r.raw_rur,
             "question_en": items["en"][q]["question"], "question_rur": items["rur"][q]["question"],
             "options_rur": " | ".join(items["rur"][q]["options"]),
             "passage_rur": items["rur"][q]["passage"], "category": "", "notes": ""}
            for q, r in zip(cases.qid, cases.itertuples())]
    pd.DataFrame(rows).to_csv(out / f"errors_{model.split('/')[-1]}.csv", index=False)
    print(f"[errors] {len(rows)} cases exported")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[str(config.RUNS_CSV)],
                   help="one or more runs CSVs; they are merged (duplicates dropped)")
    p.add_argument("--errors", metavar="MODEL", help="export error cases for this model name")
    a = p.parse_args()

    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"pred": str}) for f in a.runs])
    before = len(runs)
    runs = runs.drop_duplicates(["model", "lang", "condition", "qid"], keep="last")
    if before != len(runs):
        print(f"[merge] dropped {before - len(runs)} duplicate rows")
    runs["correct"] = runs["correct"].astype(int)
    runs.to_csv(out / "runs_merged.csv", index=False)

    acc = accuracy_table(runs)
    acc.to_csv(out / "accuracy.csv", index=False)
    gaps = gap_and_tests(runs)
    gaps.to_csv(out / "gaps_and_tests.csv", index=False)
    cons = consistency(runs)
    cons.to_csv(out / "consistency.csv", index=False)
    (out / "table_baseline.tex").write_text(baseline_latex(acc))
    (out / "table_interventions.tex").write_text(interventions_latex(gaps))
    noise = realized_noise_levels(acc)
    if len(noise):
        noise = noise.merge(acc[["model", "lang", "condition", "acc"]], on=["lang", "condition"])
        base = acc[acc.condition == "zero"][["model", "lang", "acc"]].rename(columns={"acc": "acc_zero"})
        noise = noise.merge(base, on=["model", "lang"], how="left")
        noise["drop_pts"] = 100 * (noise.acc_zero - noise.acc)
        noise.to_csv(out / "noise_levels.csv", index=False)
    charts(acc, out, noise)

    pd.set_option("display.width", 200, "display.precision", 3)
    print("\n== Accuracy ==\n", acc.to_string(index=False))
    print("\n== Gap vs English, recovery, McNemar ==\n", gaps.to_string(index=False))
    print("\n== Cross-lingual consistency ==\n", cons.to_string(index=False))
    if len(noise):
        print("\n== Noise: realized level vs accuracy drop ==\n", noise.round(3).to_string(index=False))
    print(f"\nSaved tables, table_baseline.tex and charts to {out}")

    if a.errors:
        export_errors(runs, a.errors, out)


if __name__ == "__main__":
    main()
