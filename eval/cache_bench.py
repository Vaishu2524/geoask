"""
Cache benchmark: same 34 answerable sawaal do baar poochho.
Pehli baar = cache miss (retrieve + LLM), doosri baar = cache hit (Redis se).

    REDIS_URL=redis://localhost:6380/0 python eval/cache_bench.py
(mini-redis chalu hona chahiye:  cd ../mini-redis && python -m mini_redis --port 6380)
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoask.assistant import Assistant, Config  # noqa: E402

qs = [json.loads(l)["question"] for l in (ROOT / "eval" / "questions.jsonl").read_text().splitlines()]
a = Assistant(config=Config(use_tool=False))
if not a.cache.enabled:
    sys.exit("Redis not reachable at REDIS_URL; start mini-redis first")
a.cache.r.flushall()
miss = [a.ask(q).latency_ms for q in qs]
hit = [a.ask(q).latency_ms for q in qs]
print(f"LLM: {a.llm.provider} | questions: {len(qs)}")
print(f"median latency  miss: {statistics.median(miss):.2f} ms   hit: {statistics.median(hit):.2f} ms   "
      f"speedup: {statistics.median(miss) / statistics.median(hit):.1f}x")
