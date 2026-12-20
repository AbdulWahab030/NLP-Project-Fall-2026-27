"""Translation quality, measured against Belebele's own English version of each passage.

Belebele is parallel, so every Urdu / Roman Urdu passage has a human English reference.
This script scores every cached translation into English with chrF (character n-gram
F-score, the standard MT metric that works well for morphologically rich languages) and
exports a sample for manual checking.

  python translation_quality.py                    # score every translate*/pivot* cache
  python translation_quality.py --sample 50        # also export 50 passages per cache to rate

Outputs (in RESULTS_DIR): translation_quality.csv, table_translation.tex,
translation_check_<cache>.csv (with empty 'adequacy_1to5' and 'notes' columns to fill in).
"""
import argparse
import json
import random
from collections import Counter

import pandas as pd

import config
import data


def chrf(hyp, ref, n=6, beta=2.0):
    """Sentence-level chrF (Popovic 2015). Spaces are ignored, as in the standard metric."""
    hyp, ref = hyp.replace(" ", ""), ref.replace(" ", "")
    precs, recs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precs.append(overlap / sum(h.values()))
        recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def corpus_chrf(hyps, refs):
    """Corpus chrF via sacrebleu when installed (the reference implementation)."""
    try:
        import sacrebleu
        return sacrebleu.corpus_chrf(hyps, [refs]).score, "sacrebleu"
    except ImportError:
        return sum(chrf(h, r) for h, r in zip(hyps, refs)) / len(hyps), "built-in (mean sentence)"


def describe(tag):
    """Readable description of a cache file name, e.g. translate-joint_rur_groq-large."""
    if tag.startswith("pivot_nllb_via_"):
        return "rur", f"Pivot: translit. ({tag[len('pivot_nllb_via_'):]}) + NLLB"
    kind, lang, who = tag.split("_", 2)
    how = "item-level" if kind.endswith("-joint") else "field-level"
    return lang, f"Translate {how} ({who})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=0, help="passages per cache to export for manual rating")
    a = p.parse_args()

    files = sorted(f for f in config.CACHE_DIR.glob("*.json")
                   if (f.stem.startswith(("translate_", "translate-joint_", "pivot_nllb_via_"))
                       and not f.stem.endswith("_fallback")))
    if not files:
        raise SystemExit(f"No translation caches found in {config.CACHE_DIR}")
    en = data.load_lang("en")

    rows = []
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for f in files:
        cache = json.loads(f.read_text(encoding="utf-8"))
        lang, label = describe(f.stem)
        ids = sorted({k.split("|")[0] for k in cache if k.endswith("|passage")} & set(en))
        if not ids:
            continue
        hyps = [cache[f"{i}|passage"] for i in ids]
        refs = [en[i]["passage"] for i in ids]
        score, impl = corpus_chrf(hyps, refs)
        q_h = [cache.get(f"{i}|question", "") for i in ids]
        q_score, _ = corpus_chrf(q_h, [en[i]["question"] for i in ids])
        empty = sum(not h.strip() for h in hyps)
        rows.append({"cache": f.stem, "lang": lang, "method": label, "items": len(ids),
                     "chrF_passage": round(score, 1), "chrF_question": round(q_score, 1),
                     "empty_passages": empty,
                     "fallback_items": len(cache.get("_fallback_ids", [])), "chrF_impl": impl})
        if a.sample:
            pick = random.Random(config.SEED).sample(ids, min(a.sample, len(ids)))
            src = data.load_lang(lang)
            pd.DataFrame([{"qid": i, "source": src[i]["passage"], "translation": cache[f"{i}|passage"],
                           "reference_english": en[i]["passage"],
                           "sentence_chrF": round(chrf(cache[f"{i}|passage"], en[i]["passage"]), 1),
                           "adequacy_1to5": "", "notes": ""} for i in pick]).to_csv(
                config.RESULTS_DIR / f"translation_check_{f.stem}.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "translation_quality.csv", index=False)
    label = {"ur": "Urdu", "rur": "Roman Urdu", "hi": "Hindi", "rhi": "Rom. Hindi"}
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Source & Method & chrF (passage) & chrF (question) \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{label.get(r.lang, r.lang)} & {r.method} & {r.chrF_passage:.1f} & "
                     f"{r.chrF_question:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.RESULTS_DIR / "table_translation.tex").write_text("\n".join(lines))
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print(f"\nSaved translation_quality.csv and table_translation.tex to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
