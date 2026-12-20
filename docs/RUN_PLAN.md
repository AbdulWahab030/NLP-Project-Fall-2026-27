# Group 9: final submission run plan

## 1. What depends on the new results?

| Deliverable | Can be written now | Must wait for the final runs |
|---|---|---|
| **Report** | Introduction, Methodology, the H1 part of Results (from the intermediate runs) | Abstract (headline numbers), Results & Discussion for H2/H3/controls, Conclusion |
| **Slides** (max 10) | Introduction, Literature review, Methodology | Results, Conclusion |
| **Video** (max 10 min) | Script for the first half | Recorded last, once the slides are final |
| **GitHub** | Code + README (ready now) | Upload final `results/` CSVs and figures |

So: start writing and making slides **now**, in parallel with the runs.

## 2. Intermediate results we keep (all valid; they come from `runs_p1..p4.csv`)

Zero-shot accuracy (%), 300 aligned questions:

| Model | English | Urdu script | Roman Urdu |
|---|---|---|---|
| Qwen2.5-3B | 88.33 | 49.33 | 35.67 |
| Qwen2.5-7B | 95.00 | 65.00 | 45.33 |
| Qwen3 27B (API) | 98.00 | 88.00 | *(run now)* |

- English–Urdu gap: 39.0 → 30.0 → 10.0 pp; English–Roman Urdu gap: 52.67 → 49.67 pp (3B → 7B). All baseline gaps p < 1e-6.
- Same answer in all 3 languages: 25.67% (3B), 35.00% (7B). All three correct: 23.33%, 34.00%.
- Qwen2.5-7B interventions, **field-level** (the "naive" version):
  - Urdu → English (NLLB): 65.00 → 70.00 (+5.00, p = .151)
  - Roman Urdu → English (Qwen-7B translator): 45.33 → 38.00 (−7.33, p = .047)
  - Roman Urdu → Urdu script (Qwen-7B): 45.33 → 40.00 (−5.33, p = .129)
  - Holm-corrected: .258 / .141 / .258, so none is significant.
  - Translation produced 6 unparseable answers.
- Few-shot, 3B Roman Urdu: 35.67 → 36.33 / 37.67 / 40.00 (1/3/5 shots), 5-shot p = .124.
- Noise, 3B: Roman Urdu 33.33 / 34.67 / 34.00; informal English 88.00 / 86.67 / 83.33 at rates 0.1 / 0.3 / 0.5. Realized word changes: Roman Urdu 8.8 / 26.2 / 44.8%, English 6.2 / 18.2 / 29.4% (not matched).

The final report keeps all of these. The new runs **add to** them: the naive field-level translation becomes the comparison point for the improved item-level and pivot versions.

## 3. What to run, and who runs it

New code (already in this zip):
- item-level translation (`--joint`)
- the pivot route (`--condition pivot`)
- `--prepare-only`
- chrF translation quality (`translation_quality.py`)
- matched-noise analysis
- Holm correction
- merging several result files in `analyze.py`

### Groq person A: 27B baseline + item-level translations (start FIRST, others depend on it)
1. In `config.py`, set the `groq-large` preset's `"model"` to **exactly** the value in the `model` column of the intermediate 27B results (`runs_p3.csv`), so new rows match the old ones. `export GROQ_API_KEY=...`
2. Smoke test: `python run.py --model groq-large --langs rur --limit 10 --out results/smoke.csv`
3. 27B Roman Urdu baseline (completes H1):
   `python run.py --model groq-large --langs rur --out results/runs_p3_final.csv`
4. Item-level translations (300 calls, nothing evaluated):
   `python run.py --langs rur --condition translate --joint --translator llm:groq-large --prepare-only`
5. Share `cache/translate-joint_rur_groq-large.json` immediately (Drive), plus `..._fallback.json` if it exists.

### Groq person B (own key): item-level transliteration
1. Same `config.py` preset as person A.
2. `python run.py --langs rur --condition transliterate --joint --translator llm:groq-large --prepare-only`
3. Share `cache/transliterate-joint_rur_groq-large.json` (+ `_fallback` if any).
4. If the key still has room: 27B on the translated inputs (optional, 300 calls each):
   `python run.py --model groq-large --langs rur --condition translate --joint --translator llm:groq-large --out results/runs_p4_final.csv`

**If Groq's daily limit blocks the translations:** use another strong free model as the translator (e.g. a Gemini Flash preset; check the current model ID) and name the preset consistently everywhere. Say in the report which translator was used.

### GPU person 1 (Colab/Kaggle, Qwen2.5-3B): `notebooks/final_gpu_experiments.ipynb`
- `MODEL="qwen-3b"`, `PERSON="p1"`. Turn **off** `noise` and `reasoning` (the floor effect makes them uninformative on the 3B).
- Runs: Hindi controls, NLLB Urdu (skip if already done in the intermediate), item-level translation / transliteration / pivot (once the cache arrives), tokenizer fertility.

### GPU person 2 (Kaggle/Colab, Qwen2.5-7B): same notebook
- `MODEL="qwen-7b"`, `PERSON="p2"`. Turn **off** `nllb_urdu` (already in the intermediate) and `tokenizer` (person 1 does it).
- Runs: Hindi controls, item-level translation / transliteration / pivot, noise + informal English (H3 on a model above the floor), reasoning language.
- Whoever runs the pivot first shares `cache/pivot_nllb_via_groq-large.json`.

### Report writer: merge + analysis (after everyone uploads)
Put every `runs_*.csv` (intermediate and final) in `results/` and all cache files in `cache/`, then:
```bash
python analyze.py --runs results/runs_*.csv --errors Qwen/Qwen2.5-7B-Instruct
python translation_quality.py --sample 50
```
Outputs for the report:
- `table_baseline.tex`, `table_interventions.tex` (Δ, recovery, Holm p), `table_translation.tex` (chrF)
- `noise_levels.csv` + `fig_noise.png` (matched-noise comparison)
- `table_tokenizer.tex`, `fig_baseline.png`, `consistency.csv`

### Manual work (anyone, about 1–2 h total)
1. **Error analysis:** open `results/errors_Qwen2.5-7B-Instruct.csv` (40 questions right in English, wrong in Roman Urdu). Fill `category` with one of:
   - spelling variant
   - named entity
   - number/date
   - negation
   - long passage / multi-sentence reasoning
   - vocabulary (rare word)
   - dataset artifact
   - other

   Then count the categories.
2. **Translation check:** in `results/translation_check_*.csv`, rate `adequacy_1to5` for 50 passages:
   - 5 = same meaning
   - 3 = partly
   - 1 = wrong

   Report the mean next to chrF.

## 4. Suggested order and timing

| When | Who | What |
|---|---|---|
| Day 1, first | Groq A + B | Steps 1–5 above (the translations unblock everyone) |
| Day 1 | GPU 1 + 2 | Notebook cells 1–4, 6–8 (no cache needed) |
| Day 1 | Writer | Report Introduction + Methodology; slides 1–5 |
| Day 2 | GPU 1 + 2 | Cell 5 (item-level / pivot) once the cache is shared |
| Day 2 | Writer | Merge, analysis, Results & Discussion, Conclusion, slides 6–10 |
| Day 2–3 | Everyone | Manual labelling, record the video, GitHub upload |

## 5. GitHub
1. Create a public repository, e.g. `roman-urdu-llm-gap`.
2. Upload this folder: all `.py` files, `notebooks/`, `docs/`, `README.md`, `requirements.txt`, `LICENSE`, `.gitignore`.
3. Add `results/` with the final CSVs, tables and figures. `cache/` is ignored on purpose (large, re-creatable).
4. **Never commit an API key.** Check `config.py` contains only the env-variable *name*.
5. Put the repository link in the report (end of the Introduction or the Methodology) and on the last slide.
