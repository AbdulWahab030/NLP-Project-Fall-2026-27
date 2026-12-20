"""The novelty: input-level fixes and controlled text perturbations.

- translate (NLLB or an LLM) and transliterate (LLM) are cached on disk, because they
  are slow and every model reuses the same transformed inputs.
- spelling noise and informal English are rule-based and seeded, so they are
  reproducible and need no caching.
"""
import json
import random
import re

import config

FIELDS = ("passage", "question", "opt0", "opt1", "opt2", "opt3")


# ---------------------------------------------------------------- helpers
def _get(item, field):
    return item["options"][int(field[3])] if field.startswith("opt") else item[field]


def _with_fields(item, values):
    new = dict(item)
    new["passage"], new["question"] = values["passage"], values["question"]
    new["options"] = [values[f"opt{i}"] for i in range(4)]
    return new


class Cache:
    """A JSON file mapping 'item_id|field' -> transformed text."""

    def __init__(self, tag):
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = config.CACHE_DIR / f"{tag}.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self):
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=0), encoding="utf-8")


def _apply_cached(items, tag, make_fn, batch_size=16):
    """Transform every field of every item, reusing cached results.

    make_fn builds the transformer only if something is missing from the cache.
    """
    cache = Cache(tag)
    todo = [(it["id"], f, _get(it, f)) for it in items for f in FIELDS
            if f"{it['id']}|{f}" not in cache.data]
    if todo:
        print(f"[{tag}] {len(todo)} fields not cached; translating now")
        transform_texts = make_fn()
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        outputs = transform_texts([t for _, _, t in chunk])
        for (iid, f, _), out in zip(chunk, outputs):
            cache.data[f"{iid}|{f}"] = out.strip()
        cache.save()
        print(f"[{tag}] {min(start + batch_size, len(todo))}/{len(todo)} fields")
    return [_with_fields(it, {f: cache.data[f"{it['id']}|{f}"] for f in FIELDS}) for it in items]


# ---------------------------------------------------------------- translation
_SENT_SPLIT = re.compile(r"(?<=[۔.!?؟])\s+")
NLLB_MODEL = "facebook/nllb-200-distilled-600M"


class NLLBTranslator:
    """NLLB supports Urdu script (urd_Arab) but not Roman Urdu."""

    def __init__(self, src_code):
        if src_code.endswith("_Latn"):
            raise ValueError("NLLB has no romanized Urdu/Hindi. Use --translator llm:<preset>.")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang=src_code)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(
            "cuda" if torch.cuda.is_available() else "cpu").eval()

    def _sentences(self, sents):
        enc = self.tok(sents, return_tensors="pt", padding=True, truncation=True,
                       max_length=256).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=256,
                forced_bos_token_id=self.tok.convert_tokens_to_ids("eng_Latn"))
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def __call__(self, texts):
        # NLLB is trained on sentences, so translate passages sentence by sentence.
        split = [_SENT_SPLIT.split(t.strip()) or [t] for t in texts]
        flat = [s for parts in split for s in parts]
        translated = self._sentences(flat)
        out, i = [], 0
        for parts in split:
            out.append(" ".join(translated[i:i + len(parts)]))
            i += len(parts)
        return out


class LLMRewriter:
    """Use an LLM as a translator or transliterator (one text per call)."""

    PROMPTS = {
        "translate": ("Translate the following {src} text into English. Output only the "
                      "English translation, with no explanation.\n\n{text}"),
        "transliterate": ("Convert the following Roman Urdu text into Urdu script. Do not "
                          "translate or change any words; only change the script. Output only "
                          "the converted text.\n\n{text}"),
    }

    def __init__(self, backend, mode, src="Roman Urdu"):
        self.backend, self.mode, self.src = backend, mode, src

    def __call__(self, texts):
        batch = [[{"role": "user", "content": self.PROMPTS[self.mode].format(src=self.src, text=t)}]
                 for t in texts]
        # Fields are at most a short paragraph, so 512 new tokens is plenty and bounds run time.
        return [clean_llm_output(o) for o in self.backend.generate_batch(batch, max_tokens=512)]


_PREAMBLE = re.compile(
    r"^\s*(?:sure[,!.]?\s*)?(?:here(?:'s| is)[^\n:]*:|(?:english\s+)?translation\s*:|"
    r"translated text\s*:|urdu script\s*:|converted text\s*:)\s*", re.IGNORECASE)


def clean_llm_output(text):
    """Strip chatty wrappers small models add ("Here is the translation:", quotes)."""
    text = (text or "").strip()
    text = _PREAMBLE.sub("", text, count=1).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    if text.startswith("“") and text.endswith("”"):
        text = text[1:-1].strip()
    return text


SRC_NAME = {"ur": "Urdu", "rur": "Roman Urdu", "hi": "Hindi", "rhi": "Romanized Hindi"}


def translate_items(items, lang, translator, translator_name, tag=None):
    """Field-by-field translation (NLLB, or an LLM one field at a time)."""
    if translator == "nllb":
        make_fn = lambda: NLLBTranslator(config.LANGS[lang])
    else:
        make_fn = lambda: LLMRewriter(translator, "translate", SRC_NAME[lang])
    return _apply_cached(items, tag or f"translate_{lang}_{translator_name}", make_fn)


def transliterate_items(items, backend, backend_name):
    return _apply_cached(items, f"translit_rur_{backend_name}",
                         lambda: LLMRewriter(backend, "transliterate"))


# ---------------------------------------------------------------- joint (item-level) rewriting
# Translating the passage, question and options SEPARATELY lets their wording drift apart
# (the passage says "harbour", the right option says "port"), which breaks the word overlap
# reading-comprehension questions rely on. Joint mode rewrites the whole item in ONE call,
# so terms stay consistent, and needs 1 call per question instead of 6 (matters on free APIs).

JOINT_PROMPTS = {
    "translate": (
        "Translate this {src} reading-comprehension item into English. Translate the passage, "
        "the question and all four options. Use the SAME English word for the same {src} word "
        "everywhere, so the options still match the passage. Keep names and numbers unchanged. "
        "Do not answer the question.\n"
        "Return ONLY valid JSON with exactly these keys: "
        '{{"passage": "...", "question": "...", "options": ["...", "...", "...", "..."]}}\n\n'
        "{item}"),
    "transliterate": (
        "Convert this Roman Urdu reading-comprehension item into Urdu script. Do NOT translate or "
        "change any words; only change the script. Write the same word the same way everywhere. "
        "Keep names and numbers unchanged. Do not answer the question.\n"
        "Return ONLY valid JSON with exactly these keys: "
        '{{"passage": "...", "question": "...", "options": ["...", "...", "...", "..."]}}\n\n'
        "{item}"),
}


def _item_json(item):
    return json.dumps({"passage": item["passage"], "question": item["question"],
                       "options": item["options"]}, ensure_ascii=False, indent=1)


def parse_joint(text):
    """Pull {'passage','question','options'[4]} out of an LLM reply, or return None."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    opts = obj.get("options")
    if (not isinstance(obj.get("passage"), str) or not isinstance(obj.get("question"), str)
            or not isinstance(opts, list) or len(opts) != 4):
        return None
    values = {"passage": obj["passage"].strip(), "question": obj["question"].strip()}
    values.update({f"opt{i}": str(o).strip() for i, o in enumerate(opts)})
    return values if all(values.values()) else None


def joint_rewrite_items(items, lang, backend, backend_name, mode, batch_size=8):
    """Rewrite whole items in one LLM call each. Items whose reply is not valid JSON fall back
    to field-by-field rewriting, and the number of fallbacks is printed (report it)."""
    tag = f"{mode}-joint_{lang}_{backend_name}"
    cache = Cache(tag)
    todo = [it for it in items if f"{it['id']}|passage" not in cache.data]
    failed = []
    if todo:
        print(f"[{tag}] {len(todo)} items not cached; rewriting now")
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        prompts = [[{"role": "user", "content": JOINT_PROMPTS[mode].format(
            src=SRC_NAME[lang], item=_item_json(it))}] for it in chunk]
        replies = backend.generate_batch(prompts, max_tokens=1500)
        for it, reply in zip(chunk, replies):
            values = parse_joint(reply)
            if values is None:
                failed.append(it)
                continue
            for f in FIELDS:
                cache.data[f"{it['id']}|{f}"] = values[f]
        cache.save()
        print(f"[{tag}] {min(start + batch_size, len(todo))}/{len(todo)} items")

    if failed:
        print(f"[{tag}] {len(failed)} items had invalid JSON; rewriting them field by field")
        fixed = _apply_cached(failed, tag + "_fallback",
                              lambda: LLMRewriter(backend, mode, SRC_NAME[lang]))
        for it in fixed:
            for f in FIELDS:
                cache.data[f"{it['id']}|{f}"] = _get(it, f)
        cache.data.setdefault("_fallback_ids", [])
        cache.data["_fallback_ids"] = sorted(set(cache.data["_fallback_ids"]) |
                                             {it["id"] for it in failed})
        cache.save()
    n_fb = len(cache.data.get("_fallback_ids", []))
    print(f"[{tag}] done; {n_fb} item(s) in total used the field-by-field fallback")
    return [_with_fields(it, {f: cache.data[f"{it['id']}|{f}"] for f in FIELDS}) for it in items]


def pivot_items(items, translit_backend, translit_name):
    """Roman Urdu -> Urdu script (LLM, joint) -> English (NLLB).
    NLLB is a dedicated translation model that handles Urdu script well but has no Roman
    Urdu, so the LLM only has to change the script, the easier of the two jobs."""
    urdu = joint_rewrite_items(items, "rur", translit_backend, translit_name, "transliterate")
    return translate_items(urdu, "ur", "nllb", "nllb", tag=f"pivot_nllb_via_{translit_name}")


# ---------------------------------------------------------------- spelling noise
# Common real-world Roman Urdu spelling variants.
ROMAN_URDU_VARIANTS = {
    "hai": ["hay", "he", "h"], "hain": ["hen", "hn"], "kya": ["kia", "kiya"],
    "nahi": ["nahin", "nai", "nhi"], "nahin": ["nahi", "nhi"], "mein": ["main", "me", "mai"],
    "main": ["mein", "me"], "se": ["say"], "ke": ["k", "kay"], "ki": ["ky"],
    "ko": ["ku"], "ye": ["yeh", "yah"], "yeh": ["ye", "yah"], "wo": ["woh", "vo"],
    "woh": ["wo", "vo"], "aur": ["or", "aor"], "bhi": ["b", "bi"], "tha": ["thaa"],
    "thi": ["thee"], "the": ["thay"], "kar": ["kr"], "kiya": ["kia", "kya"],
    "liye": ["liay", "lye"], "sath": ["saath", "sat"], "saath": ["sath"],
    "bohat": ["bohot", "bht", "bahut"], "bahut": ["bohat", "bht"], "kuch": ["kch", "kuchh"],
    "jo": ["jow"], "par": ["pr", "per"], "pe": ["py"], "ab": ["abb"], "sab": ["sb"],
    "hota": ["hotaa"], "hoti": ["hotee"], "gaya": ["gya"], "gayi": ["gai", "gyi"],
}
_WORD = re.compile(r"[A-Za-z]+")


def _generic_variant(word, rng):
    """For words not in the table: collapse/expand double vowels or drop inner vowels."""
    if re.search(r"(aa|ee|oo)", word):
        return re.sub(r"(aa|ee|oo)", lambda m: m.group(0)[0], word, count=1)
    if len(word) >= 5 and rng.random() < 0.5:
        inner = re.sub(r"[aeiou]", "", word[1:-1])
        return word[0] + inner + word[-1] if inner else word
    for v in "aeo":
        if v in word:
            i = word.index(v)
            return word[:i] + v + word[i:]   # expand one vowel (e.g. "sab" -> "saab")
    return word


def roman_urdu_noise(text, rate, seed):
    """Replace about `rate` of eligible words with a realistic spelling variant.

    Capitalized words (mostly names) and numbers are left alone so meaning is kept.
    """
    rng = random.Random(f"{seed}|{text}")

    def swap(m):
        w = m.group(0)
        if w[0].isupper() or len(w) < 2 or rng.random() >= rate:
            return w
        low = w.lower()
        if low in ROMAN_URDU_VARIANTS:
            return rng.choice(ROMAN_URDU_VARIANTS[low])
        return _generic_variant(low, rng)

    return _WORD.sub(swap, text)


# ---------------------------------------------------------------- informal English
# Number-like substitutions (to -> 2, for -> 4) are excluded: passages contain numbers.
ENGLISH_TEXTSPEAK = {
    "you": "u", "your": "ur", "are": "r", "because": "bc", "people": "ppl",
    "please": "pls", "though": "tho", "with": "w/", "without": "w/o", "about": "abt",
    "really": "rly", "probably": "prob", "something": "smth", "and": "&",
    "information": "info", "government": "govt", "between": "btwn", "message": "msg",
    "tomorrow": "tmrw", "today": "tdy", "thanks": "thx", "know": "kno", "what": "wat",
    "that": "dat", "the": "da", "is": "iz", "very": "v", "years": "yrs", "year": "yr",
    "minutes": "mins", "approximately": "approx", "they": "dey", "their": "der",
}


def informal_english(text, rate, seed):
    """Text-speak substitutions, lowercased sentence starts and dropped final punctuation."""
    rng = random.Random(f"{seed}|{text}")

    def swap(m):
        w = m.group(0)
        if w[0].isupper() and w.lower() not in ("the", "they", "you", "your", "what", "that"):
            return w   # keep names; sentence-initial function words may still change
        if rng.random() >= rate:
            return w
        rep = ENGLISH_TEXTSPEAK.get(w.lower())
        if rep:
            return rep
        if len(w) >= 5 and w.islower():   # texting-style vowel dropping: "government" -> "gvrnmnt"
            inner = re.sub(r"[aeiou]", "", w[1:-1])
            return w[0] + inner + w[-1]
        return w

    text = _WORD.sub(swap, text)
    text = re.sub(r"(^|[.!?]\s+)([A-Z])(?=[a-z])",
                  lambda m: m.group(1) + (m.group(2).lower() if rng.random() < rate else m.group(2)),
                  text)
    text = re.sub(r"[.!?](?=\s|$)", lambda m: "" if rng.random() < rate else m.group(0), text)
    return text.replace("'", "") if rng.random() < rate else text


def changed_fraction(before, after):
    """Share of words that differ after perturbation (report this as the real noise level)."""
    b, a = before.split(), after.split()
    return sum(x != y for x, y in zip(b, a)) / max(len(b), 1)


def perturb_items(items, kind, rate, seed=config.SEED):
    fn = roman_urdu_noise if kind == "noise" else informal_english
    out = [_with_fields(it, {f: fn(_get(it, f), rate, seed) for f in FIELDS}) for it in items]
    frac = sum(changed_fraction(a["passage"], b["passage"]) for a, b in zip(items, out)) / len(items)
    print(f"[{kind}] rate={rate}: {100 * frac:.1f}% of passage words actually changed")
    return out
