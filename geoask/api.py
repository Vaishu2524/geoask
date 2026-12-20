"""
REST API (FastAPI).   Run:  uvicorn geoask.api:app --port 8000
Docs apne aap:        http://localhost:8000/docs

POST /ask      {"question": "..."}  -> answer, route, sources, sql, cached, latency_ms
POST /feedback {"question": "...", "helpful": true}
GET  /health
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .assistant import Assistant

app = FastAPI(title="GeoAsk", version="1.0")
_assistant: Assistant | None = None
FEEDBACK = Path(__file__).resolve().parents[1] / "feedback.jsonl"


def assistant() -> Assistant:
    global _assistant
    if _assistant is None:            # lazy: index pehli request pe ek baar banta hai
        _assistant = Assistant()
    return _assistant


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class FeedbackIn(BaseModel):
    question: str
    helpful: bool


@app.get("/health")
def health():
    a = assistant()
    return {"status": "ok", "chunks": len(a.index.chunks), "embeddings": a.index.embedder.backend,
            "llm": a.llm.provider, "cache": a.cache.enabled}


@app.post("/ask")
def ask(body: AskIn):
    try:
        return assistant().ask(body.question.strip()).__dict__
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


@app.post("/feedback")
def feedback(body: FeedbackIn):
    with FEEDBACK.open("a") as f:
        f.write(json.dumps({"t": time.time(), **body.model_dump()}) + "\n")
    return {"ok": True}
