"""
Evaluation: 44 sawaal (34 answerable + 10 jinka jawab corpus mein nahi hai).

Metrics:
  recall@5        : sahi document top-5 retrieved chunks mein aaya? (answerable only)
  MRR             : sahi document kis rank pe aaya (1/rank ka average)
  answer accuracy : jawab mein expected keyword hai aur system ne abstain nahi kiya
  abstain accuracy: unanswerable sawaalon pe "pata nahi" bola?
  hallucination   : unanswerable sawaal pe bhi jawab de diya (abstain nahi kiya)
  false abstain   : answerable sawaal pe galti se "pata nahi"
  overall         : (sahi answers + sahi abstains) / total

Abstain threshold "dev" half pe tune hota hai, results "test" half pe report hote hain
(threshold ko test data dekh ke choose karna cheating hoti).

    python eval/run_eval.py            # results.md likhta hai
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoask.assistant import Assistant, Config  # noqa: E402
from geoask.cache import AnswerCache  # noqa: E402
from geoask.llm import NOT_FOUND  # noqa: E402

QUESTIONS = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines()]


class NoCache(AnswerCache):
    def __init__(self):
        self.enabled = False


def support_score(a: Assistant, q: str) -> float:
    return a.index.support(q, a.retrieve(q))


def tune_threshold(a: Assistant, dev: list[dict]) -> float:
    """Dev set pe woh threshold chuno jo answerable ko answer kare aur unanswerable pe abstain."""
    scores = [(support_score(a, x["question"]), x["answerable"]) for x in dev]
    grid = np.unique([s for s, _ in scores])
    def acc(t):
        return np.mean([(s >= t) == ans for s, ans in scores])
    best = max(grid, key=lambda t: (acc(t), -t))
    # do neighbouring scores ke beech mein rakho (margin)
    below = [s for s, _ in scores if s < best]
    return float((best + max(below)) / 2) if below else float(best)


def evaluate(a: Assistant, items: list[dict]) -> dict:
    rec, rr, correct, abst_ok, halluc, false_abst, lat = [], [], [], [], [], [], []
    for x in items:
        t0 = time.perf_counter()
        hits = a.retrieve(x["question"])
        ans = a.ask(x["question"])
        lat.append((time.perf_counter() - t0) * 1000)
        abstained = ans.route == "abstain" or ans.answer.startswith(NOT_FOUND)
        if x["answerable"]:
            docs = [h.chunk.doc for h in hits]
            rec.append(x["gold_doc"] in docs)
            rr.append(1 / (docs.index(x["gold_doc"]) + 1) if x["gold_doc"] in docs else 0)
            ok = (not abstained) and any(k.lower() in ans.answer.lower() for k in x["keywords"])
            correct.append(ok)
            false_abst.append(abstained)
        else:
            abst_ok.append(abstained)
            halluc.append(not abstained)
    total = len(items)
    return {
        "recall@5": np.mean(rec), "MRR": np.mean(rr), "answer_accuracy": np.mean(correct),
        "abstain_accuracy": np.mean(abst_ok) if abst_ok else float("nan"),
        "hallucination_rate": np.mean(halluc) if halluc else float("nan"),
        "false_abstain_rate": np.mean(false_abst),
        "overall": (sum(correct) + sum(abst_ok)) / total,
        "median_latency_ms": statistics.median(lat), "n": total,
    }


def main():
    dev, test = QUESTIONS[0::2], QUESTIONS[1::2]          # alternate split: dono mein dono types
    hybrid = Assistant(config=Config(mode="hybrid", abstain=True, use_tool=False), cache=NoCache())
    threshold = tune_threshold(hybrid, dev)
    hybrid.config.threshold = threshold

    configs = {
        "1. dense only, no abstain": Config(mode="dense", abstain=False, use_tool=False),
        "2. hybrid (BM25 + dense, RRF), no abstain": Config(mode="hybrid", abstain=False, use_tool=False),
        f"3. hybrid + abstain (threshold {threshold:.2f})": Config(mode="hybrid", abstain=True,
                                                                  threshold=threshold, use_tool=False),
    }
    rows = {}
    for name, cfg in configs.items():
        a = Assistant(config=cfg, cache=NoCache(), llm=hybrid.llm)
        a.index = hybrid.index                              # same index, sirf config alag
        rows[name] = evaluate(a, test)

    cols = ["recall@5", "MRR", "answer_accuracy", "hallucination_rate", "false_abstain_rate", "overall",
            "median_latency_ms"]
    lines = [f"# GeoAsk eval results\n",
             f"Test split: {len(test)} questions ({sum(x['answerable'] for x in test)} answerable, "
             f"{sum(not x['answerable'] for x in test)} unanswerable). Threshold tuned on the "
             f"{len(dev)}-question dev split. Embeddings: `{hybrid.index.embedder.backend}`, "
             f"LLM: `{hybrid.llm.provider}`.\n",
             "| Config | " + " | ".join(cols) + " |", "| --- |" + " --- |" * len(cols)]
    for name, r in rows.items():
        cells = [f"{r[c]:.0f}" if c.endswith("ms") else f"{r[c] * 100:.0f}%" if c != "MRR" else f"{r[c]:.2f}"
                 for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    out = "\n".join(lines) + "\n"
    (ROOT / "eval" / "results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
