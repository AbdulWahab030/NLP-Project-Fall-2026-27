"""Tokenizer fertility: how many tokens each language needs for the SAME content.

  python tokenizer_stats.py --tokenizers Qwen/Qwen2.5-3B-Instruct

Reports, per tokenizer and language:
  tokens_per_word     average tokens per whitespace word
  tokens_per_passage  average tokens for one passage
  ratio_vs_english    tokens_per_passage / English tokens_per_passage
Because Belebele passages are parallel, ratio_vs_english is the fairest comparison:
it says how many times more tokens the model must read for identical content.
Writes results/tokenizer_fertility.csv and results/table_tokenizer.tex.
"""
import argparse

import pandas as pd

import config
import data

LABEL = {"en": "English", "ur": "Urdu script", "rur": "Roman Urdu",
         "hi": "Hindi", "rhi": "Rom. Hindi"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", required=True, help="comma-separated Hugging Face model IDs")
    p.add_argument("--langs", default="en,ur,rur")
    a = p.parse_args()

    from transformers import AutoTokenizer
    langs = a.langs.split(",")
    if "en" not in langs:
        langs = ["en"] + langs
    aligned = data.load_aligned(langs)
    ids = data.get_splits(aligned)["eval_subset"]
    # One entry per passage (several questions share a passage).
    passage_ids = list(dict.fromkeys(aligned["en"][i]["passage_id"] for i in ids))
    first_q = {}
    for i in ids:
        first_q.setdefault(aligned["en"][i]["passage_id"], i)

    rows = []
    for name in a.tokenizers.split(","):
        tok = AutoTokenizer.from_pretrained(name)
        for lang in langs:
            texts = [aligned[lang][first_q[pid]]["passage"] for pid in passage_ids]
            words = sum(len(t.split()) for t in texts)
            tokens = sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)
            rows.append({"tokenizer": name, "lang": lang, "passages": len(texts),
                         "tokens_per_word": tokens / words,
                         "tokens_per_passage": tokens / len(texts)})

    df = pd.DataFrame(rows)
    en = df[df.lang == "en"].set_index("tokenizer")["tokens_per_passage"]
    df["ratio_vs_english"] = df.apply(lambda r: r.tokens_per_passage / en[r.tokenizer], axis=1)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / "tokenizer_fertility.csv", index=False)

    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Language & Tokens/word & Tokens/passage & $\times$ English \\", r"\midrule"]
    for tok_name, g in df.groupby("tokenizer"):
        if df.tokenizer.nunique() > 1:
            lines.append(r"\multicolumn{4}{l}{\emph{" + tok_name.split("/")[-1] + r"}} \\")
        for _, r in g.set_index("lang").loc[langs].iterrows():
            lines.append(f"{LABEL[r.name]} & {r.tokens_per_word:.2f} & "
                         f"{r.tokens_per_passage:.0f} & {r.ratio_vs_english:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.RESULTS_DIR / "table_tokenizer.tex").write_text("\n".join(lines))

    pd.set_option("display.width", 160)
    print(df.round(2).to_string(index=False))
    print(f"\nSaved tokenizer_fertility.csv and table_tokenizer.tex to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
