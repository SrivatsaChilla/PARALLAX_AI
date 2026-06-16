"""LLM clients, unified generate(), JSON parsing, and the debate agents."""
import os
import re
import json
import time
import random
from collections import OrderedDict

from google import genai
from google.genai import types
from google.genai import errors as genai_errors
from groq import Groq

import config  # noqa: F401  (bootstrap: load_dotenv + safe print)

# ─── MODELS & CLIENTS ───
GROQ_MODEL        = "meta-llama/llama-4-scout-17b-16e-instruct"
GEMINI_MODEL      = "gemini-2.0-flash"
GEMINI_DEBATE_MODEL = "gemini-2.5-flash"

_gemini_key = os.environ.get("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=_gemini_key) if _gemini_key else None
_groq_key = os.environ.get("GROQ_API_KEY")
groq_client = Groq(api_key=_groq_key) if _groq_key else None
# Bounded LLM response cache (FIFO eviction) — avoids unbounded memory growth.
_response_cache: "OrderedDict[str, str]" = OrderedDict()
_RESPONSE_CACHE_MAX = 256


def _cache_get(key: str):
    return _response_cache.get(key)


def _cache_put(key: str, value: str) -> None:
    _response_cache[key] = value
    while len(_response_cache) > _RESPONSE_CACHE_MAX:
        _response_cache.popitem(last=False)


# ─── LLM ABSTRACTION ───
def _call_groq(prompt, max_tokens, temperature):
    resp = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens, temperature=temperature,
    )
    return resp.choices[0].message.content


def _call_gemini(prompt, max_tokens, temperature):
    for attempt in range(3):
        try:
            return gemini_client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature, max_output_tokens=max_tokens),
            )
        except genai_errors.ClientError as e:
            if e.code == 429 and attempt < 2:
                wait = 15 * (2 ** attempt) * (1 + random.uniform(-0.2, 0.2))
                print(f"   ⚠️ Gemini 429. Retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise


def generate(prompt: str, max_tokens: int = 400, temperature: float = 0.4) -> str:
    """Unified LLM: cache → Groq (primary) → Gemini (fallback).

    Raises RuntimeError only if every provider fails — callers handle that
    gracefully rather than letting it crash the run."""
    cached = _cache_get(prompt)
    if cached is not None:
        print("   💾 Cache hit — skipping API call.")
        return cached

    if groq_client:
        try:
            print("   ⚡ Using Groq (primary)...")
            text = _call_groq(prompt, max_tokens, temperature)
            _cache_put(prompt, text)
            return text
        except Exception as e:
            print(f"   ⚠️ Groq error ({e}) — falling back to Gemini...")

    if gemini_client:
        try:
            print("   🔵 Using Gemini (fallback)...")
            text = _call_gemini(prompt, max_tokens, temperature).text
            _cache_put(prompt, text)
            return text
        except Exception as e:
            print(f"   ⚠️ Gemini fallback failed ({e}).")

    raise RuntimeError("All LLM providers unavailable (Groq + Gemini).")


def _parse_llm_json(text: str) -> dict:
    """Extract JSON object from LLM response."""
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    m = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError("No JSON found in LLM response")
# ─── DEBATE AGENTS (Gemini 2.5 Flash → Groq fallback) ───
def _is_judge_label(label: str) -> bool:
    return "judge" in label.lower()


def _complete_sentences(text: str, max_sentences: int = 2) -> str:
    """Keep complete sentences only so token cutoffs do not show half-thoughts."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return cleaned

    decimal_token = "<DECIMAL>"
    protected = re.sub(r"(?<=\d)\.(?=\d)", decimal_token, cleaned)
    sentences = re.findall(r"[^.!?]+[.!?](?:[\"')\]]+)?", protected)
    if sentences:
        return " ".join(s.strip() for s in sentences[:max_sentences]).replace(decimal_token, ".").strip()

    words = cleaned.split()
    if len(words) <= 70:
        return cleaned
    return " ".join(words[:70]).rstrip(",;:") + "."


def _prepare_debate_prompt(prompt: str, depth_mode: str, is_judge: bool) -> tuple[str, int, float]:
    if is_judge:
        return prompt, 350, 0.5
    if depth_mode == "deep":
        return (
            prompt + "\n\nHard limit: finish cleanly within 3 short paragraphs. Do not stop mid-sentence.",
            2200,
            0.6,
        )
    return (
        prompt + "\n\nHard limit: exactly 2 concise sentences, 80 words maximum total. "
        "No markdown, no greeting, no setup phrase, and do not stop mid-sentence.",
        240,
        0.35,
    )


def call_debate_agent(prompt: str, label: str, max_tokens: int = 512,
                      depth_mode: str = "regular") -> str:
    """Fire a debate-agent prompt. Tries Gemini 2.5 Flash first for quality,
    falls back to Groq (Llama 4) if Gemini is rate-limited."""
    is_judge = _is_judge_label(label)
    prepared_prompt, suggested_tokens, temp = _prepare_debate_prompt(prompt, depth_mode, is_judge)
    if is_judge:
        max_tokens = max(max_tokens, suggested_tokens)
    elif depth_mode == "deep":
        max_tokens = max(max_tokens, suggested_tokens)
    else:
        max_tokens = min(max_tokens, suggested_tokens)

    # ── Try Gemini 2.5 Flash (preferred for debate quality) ──
    for attempt in range(2 if gemini_client else 0):
        try:
            # Disable thinking — Gemini 2.5 counts thinking tokens against
            # max_output_tokens, which truncated short debate replies mid-sentence.
            resp = gemini_client.models.generate_content(
                model=GEMINI_DEBATE_MODEL, contents=prepared_prompt,
                config=types.GenerateContentConfig(
                    temperature=temp, max_output_tokens=max_tokens,
                    thinking_config=types.ThinkingConfig(thinking_budget=0)),
            )
            text = resp.text
            print(f"   ✅ {label} responded via Gemini ({depth_mode}, {max_tokens}tok).")
            return text if is_judge or depth_mode == "deep" else _complete_sentences(text, 2)
        except genai_errors.ClientError as e:
            if e.code == 429:
                if attempt == 0:
                    print(f"   ⚠️ {label} Gemini 429 — falling back to Groq...")
                    break  # fall through to Groq
                else:
                    break
            else:
                raise

    # ── Fallback: Groq (Llama 4) ──
    if groq_client:
        try:
            print(f"   🔄 {label} using Groq fallback...")
            resp = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prepared_prompt}],
                max_tokens=max_tokens, temperature=temp,
            )
            text = resp.choices[0].message.content
            print(f"   ✅ {label} responded via Groq ({depth_mode}, {max_tokens}tok).")
            return text if is_judge or depth_mode == "deep" else _complete_sentences(text, 2)
        except Exception as e:
            print(f"   ⚠️ {label} Groq also failed: {e}")

    # ── Last resort: Gemini 2.0 Flash (different model, different quota) ──
    if gemini_client:
        try:
            print(f"   🔄 {label} trying Gemini 2.0 Flash as last resort...")
            resp = gemini_client.models.generate_content(
                model=GEMINI_MODEL, contents=prepared_prompt,
                config=types.GenerateContentConfig(
                    temperature=temp, max_output_tokens=max_tokens),
            )
            text = resp.text
            print(f"   ✅ {label} responded via Gemini 2.0 Flash.")
            return text if is_judge or depth_mode == "deep" else _complete_sentences(text, 2)
        except Exception as e:
            print(f"   ❌ {label} all providers failed: {e}")

    return f"[{label} unavailable — all API providers exhausted]"

