"""Load Belebele, align languages by question ID, and make the fixed splits."""
import json
import random
from pathlib import Path

import config

LETTERS = "ABCD"


def _normalize(row):
    """Turn one raw Belebele row into the item format used everywhere else."""
    gold = int(row["correct_answer_num"])  # stored as "1".."4"
    return {
        "id": f'{row["link"]}#{row["question_number"]}',
        "passage_id": row["link"],
        "passage": row["flores_passage"],
        "question": row["question"],
        "options": [row[f"mc_answer{i}"] for i in range(1, 5)],
        "gold": LETTERS[gold - 1],
    }


def _raw_rows(config_name):
    if config.BELEBELE_DIR:
        path = Path(config.BELEBELE_DIR) / f"{config_name}.jsonl"
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset
    return list(load_dataset("facebook/belebele", config_name, split="test"))


def load_lang(lang):
    """Return {item_id: item} for one short language name (e.g. 'rur')."""
    items = [_normalize(r) for r in _raw_rows(config.LANGS[lang])]
    return {it["id"]: it for it in items}


def load_aligned(langs):
    """Load several languages and keep only IDs present in all of them."""
    data = {lang: load_lang(lang) for lang in langs}
    common = set.intersection(*(set(d) for d in data.values()))
    for lang, d in data.items():
        if len(common) < len(d):
            print(f"[data] {lang}: dropped {len(d) - len(common)} unaligned items")
    return {lang: {i: d[i] for i in common} for lang, d in data.items()}


def make_splits(item_ids, passage_of):
    """Deterministic split: few-shot pool passages, then a fixed eval subset.

    Depends only on IDs, so every language and every teammate gets the same split.
    """
    rng = random.Random(config.SEED)
    passages = sorted({passage_of[i] for i in item_ids})
    rng.shuffle(passages)
    pool_passages = set(passages[:config.FEWSHOT_POOL_PASSAGES])

    pool = sorted(i for i in item_ids if passage_of[i] in pool_passages)
    rest = sorted(i for i in item_ids if passage_of[i] not in pool_passages)
    subset = sorted(rng.sample(rest, min(config.SUBSET_SIZE, len(rest))))
    return {"fewshot_pool": pool, "eval_full": rest, "eval_subset": subset}


def get_splits(aligned):
    """Splits computed from the first language's IDs (all languages share IDs)."""
    any_lang = next(iter(aligned.values()))
    passage_of = {i: it["passage_id"] for i, it in any_lang.items()}
    return make_splits(list(any_lang), passage_of)
