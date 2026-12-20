# GeoAsk eval results

Test split: 22 questions (17 answerable, 5 unanswerable). Threshold tuned on the 22-question dev split. Embeddings: `lsa`, LLM: `none`.

| Config | recall@5 | MRR | answer_accuracy | hallucination_rate | false_abstain_rate | overall | median_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. dense only, no abstain | 100% | 0.97 | 100% | 100% | 0% | 77% | 2 |
| 2. hybrid (BM25 + dense, RRF), no abstain | 100% | 0.97 | 100% | 100% | 0% | 77% | 2 |
| 3. hybrid + abstain (threshold 0.26) | 100% | 0.97 | 100% | 60% | 0% | 86% | 2 |
