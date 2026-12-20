"""
LLM client: provider env variables se chuno. Koi key nahi -> "extractive" mode
(best source sentences hi jawab), taaki project bina paise / internet ke bhi chale.

    GEOASK_LLM=anthropic   ANTHROPIC_API_KEY=...   (model: GEOASK_MODEL, default claude-haiku-4-5)
    GEOASK_LLM=openai      OPENAI_API_KEY=...      OPENAI_BASE_URL=... (Groq / Ollama / OpenAI-compatible)
    GEOASK_LLM=none        extractive fallback
"""

from __future__ import annotations

import os
import re

import requests

from .index import Hit, tokenize

NOT_FOUND = "I could not find this in my sources."

SYSTEM = (
    "You answer geoscience questions using ONLY the numbered sources given. "
    "Cite sources inline like [1] or [2]. If the sources do not contain the answer, reply exactly: "
    f"'{NOT_FOUND}' Keep answers under 120 words."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i}] ({h.chunk.title}) {h.chunk.text}" for i, h in enumerate(hits, 1))
    return f"Sources:\n{ctx}\n\nQuestion: {question}\nAnswer:"


class LLM:
    def __init__(self, provider: str | None = None) -> None:
        self.provider = (provider or os.getenv("GEOASK_LLM", "auto")).lower()
        if self.provider == "auto":
            self.provider = ("anthropic" if os.getenv("ANTHROPIC_API_KEY")
                             else "openai" if os.getenv("OPENAI_API_KEY") else "none")
        self.model = os.getenv("GEOASK_MODEL", {"anthropic": "claude-haiku-4-5",
                                                "openai": "gpt-4o-mini"}.get(self.provider, ""))

    def answer(self, question: str, hits: list[Hit]) -> str:
        if self.provider == "none":
            return self._extractive(question, hits)
        prompt = build_prompt(question, hits)
        if self.provider == "anthropic":
            r = requests.post("https://api.anthropic.com/v1/messages", timeout=60, headers={
                "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                "content-type": "application/json"}, json={
                "model": self.model, "max_tokens": 400, "system": SYSTEM,
                "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            return r.json()["content"][0]["text"].strip()
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        r = requests.post(f"{base}/chat/completions", timeout=60,
                          headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"},
                          json={"model": self.model, "temperature": 0, "messages": [
                              {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _extractive(question: str, hits: list[Hit], n: int = 2) -> str:
        """Top chunks ke sentences ko question ke words se score karo, best 2 sentences + citation."""
        q = set(tokenize(question))
        scored = []
        for i, h in enumerate(hits[:3], 1):
            for s in re.split(r"(?<=[.!?])\s+", h.chunk.text):
                overlap = len(q & set(tokenize(s)))
                scored.append((overlap - 0.1 * i, s.strip(), i))   # pehle source ko halka bonus
        ranked = sorted(scored, key=lambda x: -x[0])
        best = [x for x in ranked[:n] if x[0] > 0] or ranked[:1]      # sirf relevant sentences
        best.sort(key=lambda x: (x[2], scored.index(x)))
        return " ".join(f"{s} [{i}]" for _, s, i in best)
