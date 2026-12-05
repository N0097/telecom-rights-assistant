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

PROVIDERS = {                             # order = preference when several keys are set
    "groq": ("https://api.groq.com/openai/v1", ["GROQ_API_KEY"], "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", ["GEMINI_API_KEY", "GOOGLE_API_KEY"], "gemini-flash-latest"),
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
    GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "meta-llama/llama-4-maverick-17b-128e-instruct",
                   "openai/gpt-oss-20b", "meta-llama/llama-4-scout-17b-16e-instruct", "llama-3.1-8b-instant"]

    # order tried when a model hits its free rate limit (smaller models last)
    GROQ_ROTATION = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b",
                     "meta-llama/llama-4-scout-17b-16e-instruct", "llama-3.1-8b-instant"]

    def __init__(self, provider, api_key, model, base_url):
        self.provider, self.api_key, self.model, self.base_url = provider, api_key, model, base_url.rstrip("/")

    @property
    def label(self):
        return f"{self.provider} / {self.model}"

    @classmethod
    def from_env(cls):
        """Return a client (a fallback chain if several keys are set), or None if no key is configured."""
        forced = (get_setting("LLM_PROVIDER") or "").lower()
        names = [forced] if forced in PROVIDERS else list(PROVIDERS)
        clients = []
        for p in names:
            base, key_names, default_model = PROVIDERS[p]
            key = next((get_setting(k) for k in key_names if get_setting(k)), None)
            if key:
                model = get_setting("LLM_MODEL") if (get_setting("LLM_MODEL") and (forced == p or not clients)) else default_model
                clients.append(cls(p, key, model, get_setting("LLM_BASE_URL", base) if forced == p else base))
        if not clients:
            return None
        return clients[0] if len(clients) == 1 else FallbackLLM(clients)

    def chat(self, system: str, user: str, max_tokens: int = 500) -> str:
        if self.provider == "gemini":
            return self._gemini_native(system, user, max_tokens)
        return self._openai_style(system, user, max_tokens)

    # Gemini's native API. New AI Studio keys (starting "AQ.") only work here,
    # not on the OpenAI-compatible endpoint.
    GEMINI_FALLBACK_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash"]

    # ways to switch thinking off (it only slows answers that come from given passages);
    # models reject the ones they don't support with HTTP 400, so we fall through to the next
    THINKING_VARIANTS = [{"thinkingBudget": 0}, {"thinkingLevel": "minimal"}, None]

    def _gemini_native(self, system, user, max_tokens):
        """On a rate limit we move straight to the next model instead of waiting."""
        models = [self.model] + [m for m in self.GEMINI_FALLBACK_MODELS if m != self.model]
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        if not hasattr(self, "_variant"):
            self._variant = {}
        seen = {}
        for rnd in range(2):                                    # 2 passes over the model list
            for model in models:
                tries = 0
                while tries < 4:
                    tries += 1
                    v = self._variant.get(model, 0)
                    gen = {"temperature": 0, "maxOutputTokens": max(max_tokens, 1024) * 2}
                    if self.THINKING_VARIANTS[v]:
                        gen["thinkingConfig"] = self.THINKING_VARIANTS[v]
                    body = {"systemInstruction": {"parts": [{"text": system}]},
                            "contents": [{"role": "user", "parts": [{"text": user}]}],
                            "generationConfig": gen}
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    try:
                        r = requests.post(url, headers=headers, json=body, timeout=40)
                    except requests.exceptions.RequestException as e:
                        seen[model] = f"network {type(e).__name__}"
                        time.sleep(1.5)
                        continue
                    if r.status_code == 200:
                        if model != self.model:
                            self.model = model                  # remember the model that works
                        try:
                            parts = r.json()["candidates"][0]["content"].get("parts", [])
                            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                        except Exception:
                            raise LLMError("Gemini returned an empty or blocked response. Try rephrasing.")
                        if text:
                            return text
                        seen[model] = "empty answer"
                        break
                    if r.status_code == 400 and v < len(self.THINKING_VARIANTS) - 1:
                        self._variant[model] = v + 1            # this model rejects that setting: try the next
                        continue
                    if r.status_code in (401, 403):
                        raise LLMError(f"Gemini rejected the API key (HTTP {r.status_code}). Check GEMINI_API_KEY.")
                    seen[model] = f"HTTP {r.status_code}"
                    if r.status_code in (500, 502, 503, 504):
                        time.sleep(1.5)
                        continue
                    break                                       # 400/404/429: try the next model now
            if rnd == 0:
                time.sleep(4)                                   # every model failed: short pause, one more pass
        busy = any("429" in x for x in seen.values())
        detail = ", ".join(f"{m}: {x}" for m, x in seen.items())
        if busy:
            raise LLMError(f"The free Gemini quota is used up or busy right now ({detail}). Wait a minute and try again.")
        raise LLMError(f"Gemini could not answer ({detail}).")

    def _openai_style(self, system, user, max_tokens):
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if "gpt-oss" in self.model:                 # reasoning model: keep thinking short, leave room for the answer
            body["reasoning_effort"], body["max_tokens"] = "low", max_tokens * 3
        if self.provider == "groq" and getattr(self, "_limited", None):
            for m in self.GROQ_ROTATION:                # go back to the best model as soon as its limit has reset
                if time.time() - self._limited.get(m, 0) > 60 and m not in getattr(self, "_dead", set()):
                    if m != self.model:
                        self.model = body["model"] = m
                        body.pop("reasoning_effort", None)
                        body["max_tokens"] = max_tokens
                        if "gpt-oss" in m:
                            body["reasoning_effort"], body["max_tokens"] = "low", max_tokens * 3
                    break
        last = None
        for attempt in range(6):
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
                if self.provider == "groq":
                    # each Groq model has its own free quota: move to the next model instead of waiting
                    limited = getattr(self, "_limited", {})
                    limited[self.model] = time.time()
                    self._limited = limited
                    order = [m for m in self.GROQ_ROTATION if m not in getattr(self, "_dead", set())]
                    fresh = [m for m in order if time.time() - limited.get(m, 0) > 60]
                    if fresh:
                        self.model = body["model"] = fresh[0]
                        body.pop("reasoning_effort", None)
                        body["max_tokens"] = max_tokens
                        if "gpt-oss" in self.model:
                            body["reasoning_effort"], body["max_tokens"] = "low", max_tokens * 3
                        continue
                    break
                if attempt >= 1:
                    break                               # give the next provider a chance instead of waiting
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise LLMError("The API key was rejected (HTTP %d). Check the key in your secrets/environment." % r.status_code)
            if r.status_code in (400, 404) and self.provider == "groq" and "model" in r.text.lower():
                nxt = [m for m in self.GROQ_MODELS if m != self.model and m not in getattr(self, "_dead", set())]
                self._dead = getattr(self, "_dead", set()) | {self.model}
                if nxt:                                 # model retired or unknown -> try the next Groq model
                    self.model = body["model"] = nxt[0]
                    if "gpt-oss" in self.model:
                        body["reasoning_effort"], body["max_tokens"] = "low", max_tokens * 3
                    continue
            if r.status_code == 404:
                raise LLMError(f"Model '{self.model}' was not found. Set LLM_MODEL to a model your key can use.")
            raise LLMError(f"Language model error (HTTP {r.status_code}): {r.text[:200]}")
        raise LLMError(last or "The language model could not be reached.")


class FallbackLLM:
    """Tries each configured provider in order (e.g. Groq, then Gemini) so one busy API never stops the bot."""

    def __init__(self, clients):
        self.clients, self.current = clients, clients[0]

    @property
    def label(self):
        return self.current.label

    def chat(self, system, user, max_tokens=500):
        errors = []
        for c in self.clients:
            try:
                out = c.chat(system, user, max_tokens)
                self.current = c
                return out
            except LLMError as e:
                errors.append(f"{c.provider}: {e}")
        raise LLMError(" | ".join(errors))
