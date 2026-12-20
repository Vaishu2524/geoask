"""
Assistant: poora flow ek jagah.

    question
       |-- cache hit? -> turant jawab
       |-- data question? -> SQL tool (earthquake DB)
       |-- warna RAG: retrieve top-k -> (abstain agar best source weak) -> LLM answer + citations
       '-- cache mein save
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .cache import AnswerCache
from .corpus import load_corpus
from .index import Index
from .llm import LLM, NOT_FOUND
from .tools import is_data_question, run_quake_tool

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    mode: str = "hybrid"           # dense | bm25 | hybrid
    k: int = 5
    abstain: bool = True
    threshold: float = float(os.getenv("GEOASK_THRESHOLD", "0.26"))   # eval/run_eval.py dev split pe tune
    use_tool: bool = True

    def key(self) -> str:
        return f"{self.mode}|{self.k}|{self.abstain}|{self.threshold:.3f}|{self.use_tool}"


@dataclass
class Answer:
    question: str
    answer: str
    route: str                     # rag | tool | abstain
    sources: list = field(default_factory=list)
    sql: str | None = None
    cached: bool = False
    latency_ms: float = 0.0


class Assistant:
    def __init__(self, corpus_dir: str | Path = ROOT / "corpus", config: Config | None = None,
                 llm: LLM | None = None, cache: AnswerCache | None = None) -> None:
        self.config = config or Config()
        self.index = Index(load_corpus(corpus_dir))
        self.llm = llm or LLM()
        self.cache = cache if cache is not None else AnswerCache()

    def retrieve(self, question: str):
        return self.index.search(question, k=self.config.k, mode=self.config.mode)

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        ck = self.cache.key(question, self.config.key() + "|" + self.llm.provider)
        if (hit := self.cache.get(ck)) is not None:
            a = Answer(**{**hit, "cached": True})
            a.latency_ms = (time.perf_counter() - t0) * 1000
            return a

        if self.config.use_tool and is_data_question(question):
            res = run_quake_tool(question)
            a = Answer(question, res.answer, "tool", sql=res.sql)
        else:
            hits = self.retrieve(question)
            support = self.index.support(question, hits)
            if self.config.abstain and support < self.config.threshold:
                a = Answer(question, NOT_FOUND, "abstain")
            else:
                text = self.llm.answer(question, hits)
                route = "abstain" if text.startswith(NOT_FOUND) else "rag"
                a = Answer(question, text, route, sources=[
                    {"n": i, "id": h.chunk.id, "title": h.chunk.title, "score": round(h.dense, 3)}
                    for i, h in enumerate(hits, 1)])

        a.latency_ms = (time.perf_counter() - t0) * 1000
        self.cache.set(ck, {k: v for k, v in asdict(a).items() if k not in ("cached", "latency_ms")})
        return a
