import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoask import api  # noqa: E402
from geoask.assistant import Assistant, Config  # noqa: E402
from geoask.cache import AnswerCache  # noqa: E402
from geoask.corpus import chunk_text, load_corpus  # noqa: E402
from geoask.index import Index, tokenize  # noqa: E402
from geoask.llm import LLM, NOT_FOUND, build_prompt  # noqa: E402
from geoask.tools import is_data_question, run_quake_tool  # noqa: E402


class NoCache(AnswerCache):
    def __init__(self):
        self.enabled = False


@pytest.fixture(scope="module")
def assistant():
    return Assistant(config=Config(use_tool=False), llm=LLM("none"), cache=NoCache())


# ---------------------------------------------------------------- corpus / chunking
def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has some words." for i in range(60))
    chunks = chunk_text(text, max_words=40, overlap_sentences=1)
    assert len(chunks) > 3
    assert all(len(c.split()) <= 46 for c in chunks)
    assert chunks[0].split(".")[-2].strip() in chunks[1]       # last sentence repeats (overlap)


def test_corpus_loads_titles():
    chunks = load_corpus(ROOT / "corpus")
    assert len({c.doc for c in chunks}) == 20
    assert any(c.title == "Aftershocks and Omori's law" for c in chunks)


# ---------------------------------------------------------------- retrieval
@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retrieval_finds_right_doc(assistant, mode):
    hits = assistant.index.search("Who discovered the inner core of the Earth?", k=5, mode=mode)
    assert hits[0].chunk.doc == "earth_interior"


def test_support_low_for_off_topic(assistant):
    q_in, q_out = "What is the Moho discontinuity?", "Who discovered penicillin?"
    s_in = assistant.index.support(q_in, assistant.retrieve(q_in))
    s_out = assistant.index.support(q_out, assistant.retrieve(q_out))
    assert s_in > 0.8 and s_out < s_in


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Moho?") == ["moho"]


# ---------------------------------------------------------------- answering
def test_answer_has_citation_and_sources(assistant):
    a = assistant.ask("Which seismic waves cannot pass through liquids?")
    assert a.route == "rag" and "[1]" in a.answer and a.sources
    assert "shear" in a.answer.lower() or "s-wave" in a.answer.lower()


def test_abstains_off_topic(assistant):
    a = assistant.ask("What is the capital of Peru?")
    assert a.route == "abstain" and a.answer == NOT_FOUND


def test_prompt_numbers_sources(assistant):
    p = build_prompt("q?", assistant.retrieve("tsunami warning"))
    assert "[1]" in p and "[5]" in p and "Question: q?" in p


# ---------------------------------------------------------------- tool
def test_router():
    assert is_data_question("How many earthquakes in Japan last week?")
    assert is_data_question("What was the strongest quake in India last month?")
    assert not is_data_question("Why do earthquakes happen?")


@pytest.fixture
def quake_data(tmp_path):
    import pandas as pd
    now = pd.Timestamp("2026-12-20T12:00:00Z")
    df = pd.DataFrame({
        "id": ["a", "b", "c", "d"], "time": [now, now - pd.Timedelta(days=2), now - pd.Timedelta(days=20), now],
        "latitude": [35.0, 36.0, 35.5, 28.0], "longitude": [139.0, 140.0, 139.5, 84.0],
        "depth": [10.0, 30.0, 50.0, 15.0], "mag": [4.6, 5.9, 6.5, 4.0],
        "magType": "mb", "place": ["Tokyo", "Chiba", "Ibaraki", "Nepal"], "type": "earthquake"})
    df.to_parquet(tmp_path / "2026-12.parquet")
    return str(tmp_path / "*.parquet")


def test_tool_count_and_max(quake_data):
    assert run_quake_tool("How many earthquakes in Japan last week?", quake_data).rows == [[2]]
    assert run_quake_tool("How many earthquakes in Japan last month?", quake_data).rows == [[3]]
    r = run_quake_tool("Strongest earthquake in Japan last week?", quake_data)
    assert "M5.9" in r.answer and "Chiba" in r.answer
    assert run_quake_tool("How many M5 earthquakes in Japan last month?", quake_data).rows == [[2]]


def test_tool_route_in_assistant(quake_data, monkeypatch):
    monkeypatch.setenv("QUAKE_DATA", quake_data)
    a = Assistant(config=Config(use_tool=True), llm=LLM("none"), cache=NoCache())
    res = a.ask("How many earthquakes in Nepal last week?")
    assert res.route == "tool" and res.answer.startswith("1 earthquakes") and "FROM q" in res.sql


# ---------------------------------------------------------------- cache (uses mini-redis if present)
MINI_REDIS = ROOT.parent / "mini-redis"


@pytest.fixture
def mini_redis():
    if not (MINI_REDIS / "mini_redis").exists():
        pytest.skip("mini-redis repo not next to geoask")
    p = subprocess.Popen([sys.executable, "-m", "mini_redis", "--port", "6411"], cwd=MINI_REDIS,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    yield "redis://localhost:6411/0"
    p.kill()


def test_cache_hit_is_faster(mini_redis):
    a = Assistant(config=Config(use_tool=False), llm=LLM("none"), cache=AnswerCache(mini_redis))
    assert a.cache.enabled
    a.cache.r.flushall()
    first = a.ask("How does liquefaction damage buildings?")
    second = a.ask("how does LIQUEFACTION damage buildings")      # normalised key: same entry
    assert not first.cached and second.cached
    assert second.answer == first.answer


def test_cache_down_is_graceful():
    c = AnswerCache("redis://localhost:1/0")
    assert not c.enabled and c.get("x") is None
    c.set("x", {"a": 1})                                           # no exception


# ---------------------------------------------------------------- API
def test_api(monkeypatch, assistant, tmp_path):
    monkeypatch.setattr(api, "_assistant", assistant)
    monkeypatch.setattr(api, "FEEDBACK", tmp_path / "fb.jsonl")
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/ask", json={"question": "What is the Mohs scale used for?"})
    assert r.status_code == 200 and r.json()["route"] == "rag"
    assert c.post("/ask", json={"question": "x"}).status_code == 422   # validation
    c.post("/feedback", json={"question": "q", "helpful": True})
    assert json.loads((tmp_path / "fb.jsonl").read_text())["helpful"] is True
