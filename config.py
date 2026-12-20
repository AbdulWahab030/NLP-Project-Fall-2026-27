"""Shared settings: languages, split sizes, paths and model presets."""
import os
from pathlib import Path

# Short names used on the command line -> Belebele configuration names.
LANGS = {
    "en": "eng_Latn",    # English (reference ceiling)
    "ur": "urd_Arab",    # Urdu, native script
    "rur": "urd_Latn",   # Roman Urdu
    "hi": "hin_Deva",    # Hindi, native script (final report)
    "rhi": "hin_Latn",   # Romanized Hindi (final report)
}

SEED = 42
FEWSHOT_POOL_PASSAGES = 10   # passages held out as the few-shot example pool
SUBSET_SIZE = 300            # fixed evaluation subset shared by every condition

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", ROOT / "cache"))
RUNS_CSV = RESULTS_DIR / "runs.csv"

# Optional: folder of Belebele .jsonl files (e.g. a Kaggle dataset upload).
# If unset, data is downloaded from Hugging Face.
BELEBELE_DIR = os.environ.get("BELEBELE_DIR")

# Model presets. "hf:" = run locally with transformers (Kaggle/Colab GPU).
# "api:" = any OpenAI-compatible endpoint (Groq, Gemini, OpenRouter free tiers).
# Model names on free APIs change often: check the provider's model list first.
MODEL_PRESETS = {
    "qwen-3b":   {"type": "hf", "model": "Qwen/Qwen2.5-3B-Instruct"},
    "qwen-7b":   {"type": "hf", "model": "Qwen/Qwen2.5-7B-Instruct", "load_4bit": True},
    "llama-3b":  {"type": "hf", "model": "meta-llama/Llama-3.2-3B-Instruct"},
    "llama-8b":  {"type": "hf", "model": "meta-llama/Llama-3.1-8B-Instruct", "load_4bit": True},
    "gemma-9b":  {"type": "hf", "model": "google/gemma-2-9b-it", "load_4bit": True},
    "groq-llama-70b": {"type": "api", "base_url": "https://api.groq.com/openai/v1",
                       "key_env": "GROQ_API_KEY", "model": "llama-3.3-70b-versatile", "rpm": 25},
    "groq-llama-8b":  {"type": "api", "base_url": "https://api.groq.com/openai/v1",
                       "key_env": "GROQ_API_KEY", "model": "llama-3.1-8b-instant", "rpm": 25},
    # The large model used in the intermediate report. Set "model" to EXACTLY the value in the
    # 'model' column of the intermediate 27B results (runs_p3.csv), so new rows merge with old ones.
    "groq-large":     {"type": "api", "base_url": "https://api.groq.com/openai/v1",
                       "key_env": "GROQ_API_KEY", "model": "qwen/qwen3.8-27b", "rpm": 18},
    "gemini-flash":   {"type": "api", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                       "key_env": "GEMINI_API_KEY", "model": "gemini-2.0-flash", "rpm": 12},
    "dummy": {"type": "dummy"},   # random answers, for testing the pipeline only
}
