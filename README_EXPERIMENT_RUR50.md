# Experiment: Qwen3 27B on Roman Urdu, baseline vs item-level transliteration (50 items)

Run by Groq person B, 2026-12-20. Every number here comes from the CSVs listed below.

## What was run

| | |
|---|---|
| Model | `qwen/qwen3.8-27b` on Groq (`groq-large` preset in `config.py`, `rpm` 18) |
| Data | Belebele, Roman Urdu (`rur`), the **first 50 items** of the fixed evaluation subset (`--limit 50`) |
| Prompt | Zero-shot, English instructions, answer with one letter (A–D) |
| Intervention | Item-level transliteration Roman Urdu → Urdu script (`--joint`: passage, question and four options rewritten together as one item), done by the same 27B model |

The runs were cut from 300 to 50 items to fit Groq's free-tier rate limits.

## Results

| Condition | n | Accuracy | 95% CI (bootstrap) | Parse failures |
|---|---|---|---|---|
| Roman Urdu, zero-shot | 50 | **72.0%** | 58.7–84.0 | 0% |
| Roman Urdu → Urdu script (item-level, 27B) | 50 | **76.0%** | 63.0–88.0 | 0% |

Paired comparison on the same 50 questions:
- Change: **+4.0 pp** (72.0 → 76.0)
- Right before, wrong after: **1**. Wrong before, right after: **3**.
- Exact McNemar **p = 0.625**: not significant.
- 0 of 50 items needed the field-by-field fallback, so there is no `_fallback.json`.

**Suggested wording for the report:**

> On a 50-item subset, Qwen3 27B reached 72.0% (95% CI 58.7–84.0) on zero-shot Roman Urdu.
> Item-level transliteration into Urdu script, done by the same model, raised accuracy to
> 76.0% (+4.0 pp; 3 questions gained, 1 lost; exact McNemar p = 0.625). The direction is
> consistent with part of the gap coming from the script, but the difference is not
> significant at this sample size.

## Files

| File | Contents |
|---|---|
| `results/runs_p4_rur50_zero.csv` | Baseline: 50 rows (`condition` = `zero`) |
| `results/runs_p4_rur50_translit.csv` | Transliterated input: 50 rows (`condition` = `transliterate-joint-groq-large`) |
| `cache/transliterate-joint_rur_groq-large.json` | The transliterations themselves (300 entries = 50 items × 6 fields: passage, question, 4 options). In `.gitignore`, so share it via **Drive**, not GitHub. |
| `compiled_results/all_rows.csv` | Both runs merged (100 rows), including each raw model reply |
| `compiled_results/accuracy.csv` | Accuracy, CI and parse-failure rate per condition |
| `compiled_results/comparison.csv` | The paired comparison and McNemar test above |
| `compile_rur50.py` | Regenerates the three `compiled_results/*.csv` files |

The CSVs use the same columns as every other `runs_*.csv`
(`model, lang, condition, qid, passage_id, gold, pred, correct, raw`), so they can go
straight into the group merge:

```bash
python analyze.py --runs results/runs_*.csv
```

`analyze.py` drops duplicate (model, lang, condition, qid) rows, so overlap with person A's
300-item 27B baseline is harmless.

## Scope: the GPU experiments (persons C and D) were not run

The group decided to skip the final Colab runs on Qwen2.5-3B and Qwen2.5-7B
(`notebooks/final_gpu_experiments.ipynb`). The report keeps every **intermediate**
3B/7B result (docs/RUN_PLAN.md, section 2) and adds the 27B results in this file.

**Not run, so the report must not claim results for them:**

| Planned run | Model(s) | What the report loses |
|---|---|---|
| Hindi + romanized Hindi controls | 3B, 7B | The control separating script from training-data effects (H2) |
| Item-level translate / transliterate / pivot | 3B, 7B | The improved interventions on the smaller models; the field-level (naive) results from the intermediate report stay as they are |
| Roman Urdu noise + informal English | 7B | H3 on a model above the floor; H3 rests on the intermediate 3B noise runs only |
| Reasoning language (English vs Urdu) | 7B | Extra analysis |
| Tokenizer fertility | 3B, 7B tokenizers | Token-count explanation of the gap |
| Translation check (50 adequacy ratings) | — | Needs translations from the skipped runs |

**Still possible without a GPU:** the error analysis (40 questions the 7B gets right in English
and wrong in Roman Urdu) only needs the intermediate 7B results file:

```bash
python analyze.py --runs results/runs_p2.csv --errors Qwen/Qwen2.5-7B-Instruct
```

(Use whichever intermediate CSV holds the 7B English and Roman Urdu rows.) Then fill in the
`category` column of `results/errors_Qwen2.5-7B-Instruct.csv` as described in RUN_PLAN.md.

**Suggested report sentence:**
> Due to compute and time limits, the final GPU runs (Hindi controls, item-level interventions
> and matched noise on Qwen2.5-3B/7B) were not carried out; results for those models are from
> the intermediate experiments.

The notebook still works if anyone runs it later. Its Cell 5 has `--limit 50` so it matches
the 50-question transliteration cache. Without that limit, it would ask Colab for a Groq key.

## How to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install datasets pandas requests matplotlib sacrebleu   # no torch needed for Groq
$env:GROQ_API_KEY="..."           # Mac/Linux: export GROQ_API_KEY=...

# 1. Smoke test (10 items; check that replies are single letters)
python run.py --model groq-large --langs rur --limit 10 --out results/smoke.csv

# 2. Baseline
python run.py --model groq-large --langs rur --limit 50 --out results/runs_p4_rur50_zero.csv

# 3. Item-level transliteration (writes the cache only, nothing is scored)
python run.py --langs rur --condition transliterate --joint --translator llm:groq-large --prepare-only --limit 50

# 4. 27B on the transliterated input (reads the cache)
python run.py --model groq-large --langs rur --condition transliterate --joint --translator llm:groq-large --limit 50 --out results/runs_p4_rur50_translit.csv

# 5. Compile
python compile_rur50.py
```

Every `run.py` command resumes if it is stopped, for example by a Groq rate limit; just run it again.

## Limits to state in the report

1. **n = 50, not 300.** The CIs are about ±13 pp wide, so only large effects can be detected.
2. **Don't compare directly with the 300-item numbers.** The intermediate 27B English (98.0%) and
   Urdu-script (88.0%) results (docs/RUN_PLAN.md) are on 300 items. Compute any gap on the same
   50 question ids only.
3. **The translator is the test model.** The 27B transliterated its own input, so this measures
   "rewrite, then answer" with one model, not an independent transliteration system.
4. **Two Groq keys.** The first key hit its daily limit after 40 of the 50 transliterations, and
   a second key finished the last 10. Same model and settings, so the outputs are unaffected.
