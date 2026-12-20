"""Model backends. Every backend exposes generate_batch(list_of_messages, max_tokens)."""
import hashlib
import os
import time

import config


class DummyBackend:
    """Deterministic pseudo-random answers. Only for testing the pipeline."""
    name = "dummy"

    def generate_batch(self, batch, max_tokens):
        out = []
        for msgs in batch:
            content = msgs[-1]["content"]
            h = int(hashlib.md5(content.encode()).hexdigest(), 16)
            if "Return ONLY valid JSON" in content:
                # Imitate a translator: echo the item back as JSON, but break ~1 in 4 replies
                # so the fallback path gets tested too.
                out.append("Sure! " + content.split("\n\n", 1)[1] if h % 4 else "{not json")
            else:
                out.append("ABCD"[h % 4])
        return out


class HFBackend:
    """Local transformers model (Kaggle/Colab GPU). Greedy decoding."""

    def __init__(self, model_id, load_4bit=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        kwargs = {"device_map": "auto"}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            # T4 GPUs do not support bfloat16 well, so use float16.
            kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.torch = torch

    def _render(self, msgs):
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Some templates (e.g. Gemma) reject a system role: merge it into the first user turn.
            sys_text = msgs[0]["content"]
            merged = [dict(m) for m in msgs[1:]]
            merged[0]["content"] = sys_text + "\n\n" + merged[0]["content"]
            return self.tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)

    def generate_batch(self, batch, max_tokens):
        prompts = [self._render(m) for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(new_tokens, skip_special_tokens=True)


class APIBackend:
    """Any OpenAI-compatible chat endpoint, with rate limiting and retries."""

    def __init__(self, base_url, key_env, model, rpm=20):
        import requests
        self.requests = requests
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get(key_env)
        if not self.key:
            raise RuntimeError(f"Set the {key_env} environment variable first.")
        self.name = model
        self.model = model
        self.min_interval = 60.0 / rpm
        self._last = 0.0

    def _one(self, msgs, max_tokens):
        body = {"model": self.model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens}
        headers = {"Authorization": f"Bearer {self.key}"}
        delay = 5
        for attempt in range(8):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.requests.post(self.url, json=body, headers=headers, timeout=120)
            except self.requests.RequestException as e:
                print(f"[api] network error: {e}; retrying in {delay}s")
                time.sleep(delay); delay = min(delay * 2, 120)
                continue
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"].get("content")
                return content or ""
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("retry-after")
                sleep_for = float(retry_after) if retry_after else delay
                print(f"[api] HTTP {r.status_code}; waiting {sleep_for:.0f}s")
                time.sleep(sleep_for); delay = min(delay * 2, 120)
                continue
            raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
        raise RuntimeError("API failed after repeated retries (daily limit reached?)")

    def generate_batch(self, batch, max_tokens):
        return [self._one(m, max_tokens) for m in batch]


def get_backend(name):
    """Build a backend from a preset name in config.MODEL_PRESETS, or 'hf:<model_id>'."""
    if name.startswith("hf:"):
        return HFBackend(name[3:])
    spec = config.MODEL_PRESETS[name]
    if spec["type"] == "dummy":
        return DummyBackend()
    if spec["type"] == "hf":
        return HFBackend(spec["model"], spec.get("load_4bit", False))
    return APIBackend(spec["base_url"], spec["key_env"], spec["model"], spec.get("rpm", 20))


class LazyBackend:
    """Builds the real backend only when first used (e.g. a translator whose outputs are
    already cached never needs to be loaded)."""

    def __init__(self, name):
        self.name, self._backend = name, None

    def generate_batch(self, batch, max_tokens):
        if self._backend is None:
            self._backend = get_backend(self.name)
        return self._backend.generate_batch(batch, max_tokens)
