# GeoAsk

GeoAsk is a geoscience question-answering assistant that cites its sources and says when its sources do not cover a question. It also answers questions about recent earthquakes by running SQL on a daily-updated USGS dataset ([quake-pipeline](https://github.com/Vaishu2524/quake-pipeline)), and it caches answers in a Redis-compatible server I wrote ([mini-redis](https://github.com/Vaishu2524/mini-redis)).

![tests](https://github.com/Vaishu2524/geoask/actions/workflows/ci.yml/badge.svg)

```text
Q: Why do aftershocks become less frequent over time?
A: The rate of aftershocks decreases with time following Omori's law ... [1]
   route: rag · sources: [1] Aftershocks and Omori's law

Q: How many earthquakes in Japan last week?
A: 10 earthquakes in japan, M2.5+, last 7 days.          route: tool (SQL on the live USGS data)

Q: Who discovered penicillin?
A: I could not find this in my sources.                   route: abstain
```

## Architecture

```mermaid
flowchart TD
    Q[question] --> C{Redis cache<br/>mini-redis}
    C -->|hit| OUT[answer]
    C -->|miss| R{router}
    R -->|"how many / strongest + time period"| T[SQL tool<br/>DuckDB on quake-pipeline Parquet]
    R -->|knowledge question| S[hybrid retrieval<br/>BM25 + embeddings, RRF]
    S --> G{support score<br/>above threshold?}
    G -->|no| AB[abstain]
    G -->|yes| L[LLM with numbered sources<br/>or extractive fallback]
    T --> OUT
    L --> OUT
    AB --> OUT
    OUT --> C
```

All three of my projects run together with `docker compose up`: mini-redis, the GeoAsk API, the UI, and the quake-pipeline data mounted read-only.

## Evaluation

The eval set has 44 questions: 34 that the corpus can answer and 10 it cannot. The cannot-answer questions include tricky geology-adjacent ones such as glaciers and kimberlite. The abstain threshold is tuned on a dev half and results are reported on the test half. Run `python eval/run_eval.py` to reproduce this table.

| Config | recall@5 | MRR | answer accuracy | hallucination rate | false abstain | overall |
| --- | --- | --- | --- | --- | --- | --- |
| 1. dense only | 100% | 0.97 | 100% | 100% | 0% | 77% |
| 2. hybrid (BM25 + dense, RRF) | 100% | 0.97 | 100% | 100% | 0% | 77% |
| 3. hybrid + abstain | 100% | 0.97 | 100% | **60%** | 0% | **86%** |

Offline run: LSA embeddings and extractive answers, with no paid API. The same script runs with an LLM key or sentence-transformers.

**What I learned from the numbers:**
- My first abstain signal was the cosine similarity of the best chunk, and it **did not work**: "How do glaciers carve U-shaped valleys?" scored 0.98 because a few common words matched. I replaced it with an **IDF-weighted coverage score**, which asks what share of the question's important words appear in the best source. That cut hallucinations on off-topic questions from 100% to 60% without blocking any answerable question.
- Retrieval is already saturated on this small corpus (recall@5 = 100% for both modes), so dense vs hybrid only separates on a larger corpus of real papers (see "Add your own papers").
- Abstention is still the weak spot: 2 of the 5 test unanswerables slip through. An LLM adds a second layer, because the prompt tells it to reply "I could not find this" when the sources do not contain the answer.

**Cache:** for the 44 questions asked twice through mini-redis, the median latency was **1.21 ms on a miss and 0.12 ms on a hit (10x)** in offline mode. With an LLM, a miss also includes the model call, which typically takes about a second, so the saving grows accordingly. Run `python eval/cache_bench.py` to measure it.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q                       # 16 tests
python eval/run_eval.py                   # eval table
uvicorn geoask.api:app --port 8000        # API, docs at /docs
streamlit run ui.py                       # UI
docker compose up --build                 # all 3 projects (folders: ../mini-redis, ../quake-pipeline)
```

**LLM (optional):** set `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` together with `OPENAI_BASE_URL` for any OpenAI-compatible server such as Groq, Ollama or OpenAI. Without a key it runs in **extractive mode**: the two best-matching source sentences with citations. It costs nothing and works offline.

**Better embeddings (optional):** `pip install sentence-transformers` and it switches to `all-MiniLM-L6-v2` automatically.

**Add your own papers:** put `.pdf`, `.md` or `.txt` files in `corpus/`, add questions to `eval/questions.jsonl`, and re-run the eval.

## Design decisions

- **Hybrid retrieval with Reciprocal Rank Fusion.** BM25 catches exact rare terms (Moho, Omori, Latur), while embeddings catch paraphrases. RRF combines the two rankings without having to calibrate their score scales.
- **SQL templates instead of LLM-generated SQL for the data tool.** The answers are exact and the queries are safe, with no injection and no `DROP TABLE`. The trade-off is that only the question shapes the router knows are supported.
- **Abstention as a first-class output.** "I don't know" is measured (hallucination rate and false-abstain rate) instead of hoped for.
- **Graceful degradation.** If Redis is down the cache turns off, and if there is no LLM key the extractive mode answers. The app never crashes because of an optional dependency.

## Known limitations

- The corpus is 20 short explainer notes that I wrote. Swap in real open-access papers for a harder test.
- The eval set is small (44 questions), so one question moves a metric by about 5 points.
- The router is rule-based and supports only count and strongest-event questions with a time period.
