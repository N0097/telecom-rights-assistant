"""Step 5 - the generator. One small client that speaks the OpenAI-style
`/chat/completions` API, which Gemini, Groq and OpenAI all support.

Set ONE key (env var or Streamlit secret):
  GEMINI_API_KEY  (free at aistudio.google.com)   -> default model gemini-flash-latest
  GROQ_API_KEY    (free at console.groq.com)      -> default model llama-3.3-70b-versatile
  OPENAI_API_KEY                                  -> default model gpt-4o-mini
Optional: LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL to override.
"""
import os
import time

import requests

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", ["GEMINI_API_KEY", "GOOGLE_API_KEY"], "gemini-flash-latest"),
    "groq": ("https://api.groq.com/openai/v1", ["GROQ_API_KEY"], "llama-3.3-70b-versatile"),
    "openai": ("https://api.openai.com/v1", ["OPENAI_API_KEY"], "gpt-4o-mini"),
}


class LLMError(Exception):
    """Carries a message that is safe and useful to show to the user."""


def get_setting(name, default=None):
    """Environment variable first, then Streamlit secrets (used on Streamlit Cloud)."""
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


class LLMClient:
    def __init__(self, provider, api_key, model, base_url):
        self.provider, self.api_key, self.model, self.base_url = provider, api_key, model, base_url.rstrip("/")

    @property
    def label(self):
        return f"{self.provider} / {self.model}"

    @classmethod
    def from_env(cls):
        """Return a client, or None if no API key is configured."""
        forced = (get_setting("LLM_PROVIDER") or "").lower()
        names = [forced] if forced in PROVIDERS else list(PROVIDERS)
        for p in names:
            base, key_names, default_model = PROVIDERS[p]
            key = next((get_setting(k) for k in key_names if get_setting(k)), None)
            if key:
                return cls(p, key, get_setting("LLM_MODEL", default_model), get_setting("LLM_BASE_URL", base))
        return None

    def chat(self, system: str, user: str, max_tokens: int = 500) -> str:
        if self.provider == "gemini":
            return self._gemini_native(system, user, max_tokens)
        return self._openai_style(system, user, max_tokens)

    # Gemini's native API. New AI Studio keys (starting "AQ.") only work here,
    # not on the OpenAI-compatible endpoint.
    GEMINI_FALLBACK_MODELS = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-lite-latest"]

    def _gemini_native(self, system, user, max_tokens):
        models = [self.model] + [m for m in self.GEMINI_FALLBACK_MODELS if m != self.model]
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            # thinking models spend output tokens on reasoning, so leave headroom
            "generationConfig": {"temperature": 0, "maxOutputTokens": max(max_tokens, 1024) * 4},
        }
        last = None
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            for attempt in range(4):
                try:
                    r = requests.post(url, headers=headers, json=body, timeout=60)
                except requests.exceptions.RequestException as e:
                    last = f"Network problem reaching Gemini ({type(e).__name__}). Check the internet connection."
                    time.sleep(2 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    if model != self.model:
                        self.model = model                      # remember the model that works
                    try:
                        parts = r.json()["candidates"][0]["content"].get("parts", [])
                        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    except Exception:
                        raise LLMError("Gemini returned an empty or blocked response. Try rephrasing.")
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"Gemini is busy or rate-limited (HTTP {r.status_code}). Wait a few seconds and try again."
                    time.sleep(6 * (attempt + 1))
                    continue
                if r.status_code in (401, 403):
                    raise LLMError(f"Gemini rejected the API key (HTTP {r.status_code}). Check GEMINI_API_KEY.")
                if r.status_code in (400, 404):
                    last = f"Model '{model}' unavailable (HTTP {r.status_code}): {r.text[:160]}"
                    break                                       # try the next model
                raise LLMError(f"Gemini error (HTTP {r.status_code}): {r.text[:200]}")
        raise LLMError(last or "Gemini could not be reached.")

    def _openai_style(self, system, user, max_tokens):
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        last = None
        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=45)
            except requests.exceptions.RequestException as e:
                last = f"Network problem reaching the language model ({type(e).__name__}). Check the internet connection."
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code == 200:
                try:
                    return (r.json()["choices"][0]["message"]["content"] or "").strip()
                except Exception:
                    raise LLMError("The language model returned an unexpected response format.")
            if r.status_code == 400 and "reasoning_effort" in body:
                body.pop("reasoning_effort")           # model does not support it -> retry once without
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"The language model is busy or rate-limited (HTTP {r.status_code}). Wait a few seconds and try again."
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise LLMError("The API key was rejected (HTTP %d). Check the key in your secrets/environment." % r.status_code)
            if r.status_code == 404:
                raise LLMError(f"Model '{self.model}' was not found. Set LLM_MODEL to a model your key can use.")
            raise LLMError(f"Language model error (HTTP {r.status_code}): {r.text[:200]}")
        raise LLMError(last or "The language model could not be reached.")
