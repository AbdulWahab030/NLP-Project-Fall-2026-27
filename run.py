"""Run one experiment condition and append results to results/runs.csv.

Examples
  python run.py --model qwen-3b --langs en,ur,rur                      # zero-shot baselines
  python run.py --model qwen-3b --langs rur --condition fewshot --shots 3
  python run.py --model qwen-3b --langs ur --condition translate --translator nllb
  python run.py --model qwen-3b --langs rur --condition translate --translator llm:groq-llama-70b
  python run.py --model qwen-3b --langs rur --condition transliterate --translator llm:groq-llama-70b
  python run.py --model qwen-3b --langs rur --condition noise --rate 0.3
  python run.py --model qwen-3b --langs en --condition informal --rate 0.3
  python run.py --model qwen-3b --langs rur --condition reasoning --reason-lang en
  python run.py --model qwen-3b --langs rur --condition translate --joint --translator llm:groq-large
  python run.py --model qwen-3b --langs rur --condition pivot --translator llm:groq-large
Add --limit 10 for a quick smoke test.
"""
import argparse
import csv
from pathlib import Path

import config
import data
import transforms
from models import LazyBackend, get_backend
from prompts import build_messages, parse_answer

COLUMNS = ["model", "lang", "condition", "qid", "passage_id", "gold", "pred", "correct", "raw"]


def condition_name(a):
    if a.condition == "zero":
        return "zero"
    if a.condition == "fewshot":
        return f"fewshot-{a.shots}"
    if a.condition in ("translate", "transliterate"):
        joint = "-joint" if a.joint else ""
        return f"{a.condition}{joint}-{a.translator.replace('llm:', '')}"
    if a.condition == "pivot":
        return f"pivot-{a.translator.replace('llm:', '')}"
    if a.condition in ("noise", "informal"):
        return f"{a.condition}-{a.rate:g}"
    return f"reasoning-{a.reason_lang}"


def already_done(path):
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["model"], r["lang"], r["condition"], r["qid"]) for r in csv.DictReader(f)}


def pick_shots(lang_items, pool_ids, k):
    """First k pool questions, one per passage, so examples cover different passages."""
    shots, seen = [], set()
    for i in pool_ids:
        it = lang_items[i]
        if it["passage_id"] not in seen:
            shots.append(it); seen.add(it["passage_id"])
        if len(shots) == k:
            break
    return shots


def prepare_inputs(a, lang, items, translator_backend):
    """Apply the condition's transformation to the test items."""
    tname = a.translator.replace("llm:", "")
    if a.condition in ("transliterate", "pivot") and lang != "rur":
        raise SystemExit(f"{a.condition} only applies to --langs rur")
    if a.condition in ("transliterate", "pivot") and a.translator == "nllb":
        raise SystemExit(f"{a.condition} needs an LLM: use --translator llm:<preset>")
    if a.condition == "translate" and a.joint:
        if a.translator == "nllb":
            raise SystemExit("--joint needs an LLM translator (NLLB translates field by field)")
        return transforms.joint_rewrite_items(items, lang, translator_backend, tname, "translate")
    if a.condition == "translate":
        tr = "nllb" if a.translator == "nllb" else translator_backend
        return transforms.translate_items(items, lang, tr, tname)
    if a.condition == "transliterate" and a.joint:
        return transforms.joint_rewrite_items(items, lang, translator_backend, tname, "transliterate")
    if a.condition == "transliterate":
        return transforms.transliterate_items(items, translator_backend, tname)
    if a.condition == "pivot":
        return transforms.pivot_items(items, translator_backend, tname)
    if a.condition == "noise":
        if lang != "rur":
            raise SystemExit("noise only applies to --langs rur")
        return transforms.perturb_items(items, "noise", a.rate)
    if a.condition == "informal":
        if lang != "en":
            raise SystemExit("informal only applies to --langs en")
        return transforms.perturb_items(items, "informal", a.rate)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="preset in config.py or hf:<model_id> (not needed with --prepare-only)")
    p.add_argument("--langs", default="en,ur,rur")
    p.add_argument("--condition", default="zero",
                   choices=["zero", "fewshot", "translate", "transliterate", "pivot", "noise",
                            "informal", "reasoning"])
    p.add_argument("--joint", action="store_true",
                   help="translate/transliterate each question as ONE unit (LLM translators only)")
    p.add_argument("--shots", type=int, default=3)
    p.add_argument("--translator", default="nllb", help="'nllb' or 'llm:<preset>'")
    p.add_argument("--rate", type=float, default=0.3, help="noise / informality rate")
    p.add_argument("--reason-lang", default="en", choices=["en", "ur"])
    p.add_argument("--full", action="store_true", help="use all items instead of the fixed subset")
    p.add_argument("--limit", type=int, help="only the first N items (smoke test)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default=str(config.RUNS_CSV))
    p.add_argument("--prepare-only", action="store_true",
                   help="only create the translated/transliterated inputs (cache); answer nothing")
    a = p.parse_args()

    if not a.model and not a.prepare_only:
        p.error("--model is required (unless --prepare-only)")
    langs = a.langs.split(",")
    cond = condition_name(a)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    aligned = data.load_aligned(sorted(set(langs) | {"en"}))
    splits = data.get_splits(aligned)
    ids = splits["eval_full" if a.full else "eval_subset"][: a.limit]
    print(f"[run] {len(ids)} test items, few-shot pool {len(splits['fewshot_pool'])} items")

    translator_backend = None
    if a.condition in ("translate", "transliterate", "pivot") and a.translator != "nllb":
        tname = a.translator.replace("llm:", "")
        # Reuse the loaded model if it is also the translator (avoids two copies on one GPU);
        # otherwise load the translator only if some outputs are not cached yet.
        translator_backend = LazyBackend(tname)

    if a.prepare_only:
        for lang in langs:
            prepare_inputs(a, lang, [aligned[lang][i] for i in ids], translator_backend)
        print(f"[run] inputs prepared in {config.CACHE_DIR}; nothing was evaluated")
        return

    backend = get_backend(a.model)
    if translator_backend is not None and a.translator.replace("llm:", "") == a.model:
        translator_backend = backend   # one model loaded once, not twice on the same GPU

    done = already_done(out_path)
    new_file = not out_path.exists()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()

        for lang in langs:
            todo = [i for i in ids if (backend.name, lang, cond, i) not in done]
            if not todo:
                print(f"[run] {lang}/{cond}: already complete"); continue
            items = prepare_inputs(a, lang, [aligned[lang][i] for i in todo], translator_backend)

            shots = pick_shots(aligned[lang], splits["fewshot_pool"], a.shots) \
                if a.condition == "fewshot" else []
            reasoning = a.reason_lang if a.condition == "reasoning" else None
            max_tokens = 512 if reasoning else 16

            correct = 0
            for start in range(0, len(items), a.batch_size):
                chunk = items[start:start + a.batch_size]
                replies = backend.generate_batch(
                    [build_messages(it, shots, reasoning) for it in chunk], max_tokens)
                for it, raw in zip(chunk, replies):
                    pred = parse_answer(raw)
                    ok = int(pred == it["gold"])
                    correct += ok
                    writer.writerow({"model": backend.name, "lang": lang, "condition": cond,
                                     "qid": it["id"], "passage_id": it["passage_id"],
                                     "gold": it["gold"], "pred": pred or "", "correct": ok,
                                     "raw": (raw or "").replace("\n", " ")[:300]})
                f.flush()
                n = start + len(chunk)
                print(f"[run] {backend.name} {lang} {cond}: {n}/{len(items)}  acc={correct / n:.3f}")


if __name__ == "__main__":
    main()
