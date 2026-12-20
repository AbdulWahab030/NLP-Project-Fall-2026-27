# Same Content, Different Script: the Roman Urdu comprehension gap in LLMs

**CS 5316 NLP: Theory and Applications, LUMS, Fall 2026. Group 9:** Najiullah Qureshi,
Abdullah Faisal, Abdul Wahab Butt, Huzaifa Iqbal.

LLMs understand Urdu worse than English, and prior work (Dey et al., 2024) showed this
only for Urdu in its native script. Most Pakistanis, however, type Urdu in the Latin
alphabet (**Roman Urdu**), which has no standard spelling. This project measures how large
the comprehension gap is for Roman Urdu, tests **why** it exists, and tests which cheap,
inference-time fixes close it.

We use **Belebele** (Bandarkar et al., ACL 2024): 900 multiple-choice reading-comprehension
questions that are **identical** across languages. Because the content is the same, any
accuracy difference between English, Urdu script and Roman Urdu comes from language or
script alone.

## Hypotheses

| | Hypothesis |
|---|---|
| **H1** (gap) | Accuracy: English > Urdu script > Roman Urdu; scaling narrows but does not close the gap |
| **H2** (cause) | Translating the input to English recovers more of the gap than converting Roman Urdu to Urdu script, so the bottleneck is language rather than script |
| **H3** (robustness) | Roman Urdu spelling noise hurts more than informal English at the *same* share of changed words |

## What the pipeline does

1. **Baselines:** each model reads passage + question + 4 options and answers with one
   letter. Instructions are always in English; only the content language changes.
2. **Interventions** (each changes one factor):
   - *Translate-test:* Urdu script → English with NLLB-200; Roman Urdu → English with an
     LLM, either field by field or **item-level** (the whole question in one call, so the
     wording of the passage and the options stays consistent).
   - *Transliterate-test:* Roman Urdu → Urdu script (field- or item-level).
   - *Pivot:* Roman Urdu → Urdu script (LLM) → English (NLLB).
   - *Few-shot* (1/3/5 examples) and *reasoning language* (think in English vs Urdu).
3. **Robustness:** seeded, rule-based Roman Urdu spelling noise (*hai → hay*) and informal
   English (*because → bc*), compared at the **realized** share of changed words.
4. **Controls and explanations:** Hindi and romanized Hindi baselines, tokenizer fertility,
   translation quality (chrF against Belebele's own English), error analysis.
5. **Statistics:** passage-level bootstrap 95% CIs, exact McNemar tests on paired items,
   Holm correction, cross-lingual answer consistency.

## Repository layout

| File | Responsibility |
|---|---|
| `config.py` | Languages, fixed split (seed 42, 300-question subset, 10 few-shot passages), model presets |
| `data.py` | Loads Belebele, aligns languages by question ID, deterministic splits |
| `prompts.py` | Prompt construction and answer-letter parsing |
| `models.py` | Backends: local Hugging Face models, OpenAI-compatible APIs (Groq), a test dummy |
| `transforms.py` | Interventions: translation, transliteration, item-level rewriting, pivot, noise |
| `run.py` | Runs one condition and appends to a results CSV (resumable) |
| `analyze.py` | Accuracy, CIs, gaps, recovery, McNemar + Holm, consistency, noise levels, tables, figures |
| `translation_quality.py` | chrF of every translation against the Belebele English reference |
| `tokenizer_stats.py` | Tokens needed per language for the same passage |
| `notebooks/` | Colab/Kaggle notebook for the GPU experiments |
| `results/` | Result CSVs, LaTeX tables and figures used in the report |
| `compile_rur50.py`, `compiled_results/` | 50-item Qwen3 27B Roman Urdu baseline vs item-level transliteration (see `README_EXPERIMENT_RUR50.md`) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
- **GPU models** (Qwen2.5-3B/7B) run on a free Colab or Kaggle T4: see `notebooks/`.
- **API models** use Groq's free tier: `export GROQ_API_KEY=...` (never commit keys). Set
  the `groq-large` preset in `config.py` to the model ID you use.
- Without a GPU or key, `--model dummy` exercises the whole pipeline.

## Reproducing the experiments

```bash
# Baselines (English, Urdu script, Roman Urdu, Hindi controls)
python run.py --model qwen-7b --langs en,ur,rur,hi,rhi

# Translation (Urdu script, NLLB) and item-level LLM translation / transliteration of Roman Urdu
python run.py --model qwen-7b --langs ur  --condition translate --translator nllb
python run.py --langs rur --condition translate     --joint --translator llm:groq-large --prepare-only
python run.py --langs rur --condition transliterate --joint --translator llm:groq-large --prepare-only
python run.py --model qwen-7b --langs rur --condition translate     --joint --translator llm:groq-large
python run.py --model qwen-7b --langs rur --condition transliterate --joint --translator llm:groq-large
python run.py --model qwen-7b --langs rur --condition pivot --translator llm:groq-large

# Few-shot, reasoning language, robustness
python run.py --model qwen-7b --langs rur --condition fewshot --shots 3
python run.py --model qwen-7b --langs rur --condition reasoning --reason-lang en
python run.py --model qwen-7b --langs rur --condition noise --rate 0.3
python run.py --model qwen-7b --langs en  --condition informal --rate 0.3

# Analysis (several result files are merged automatically)
python analyze.py --runs results/runs_*.csv --errors Qwen/Qwen2.5-7B-Instruct
python translation_quality.py --sample 50
python tokenizer_stats.py --tokenizers Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-7B-Instruct
```
- `--prepare-only` creates translations without evaluating a model, and translations are
  cached in `cache/`, so every model reuses identical inputs.
- `--limit 10` gives a quick smoke test.
- Runs are resumable: rerunning a command skips questions already answered.

## Results

See the final report. `results/` holds every prediction (`runs_*.csv`) and the derived
tables (`accuracy.csv`, `gaps_and_tests.csv`, `noise_levels.csv`,
`translation_quality.csv`, `tokenizer_fertility.csv`) and figures.

The 50-item Qwen3 27B Roman Urdu experiment (baseline vs item-level transliteration) is
documented, with commands and results, in `README_EXPERIMENT_RUR50.md`.

## References

- K. Dey et al., *Better to Ask in English: Evaluation of LLMs on English, Low-resource and
  Cross-Lingual Settings*, arXiv:2410.13153, 2024.
- L. Bandarkar et al., *The Belebele Benchmark*, ACL 2024.
- NLLB Team, *No Language Left Behind*, arXiv:2207.04672, 2022.
- Qwen Team, *Qwen2.5 Technical Report*, arXiv:2412.15115, 2024.
- M. Popović, *chrF: character n-gram F-score for automatic MT evaluation*, WMT 2015.

## License

MIT
