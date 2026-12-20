# LEARN.md: GeoAsk ko poora samjho

Order: `corpus.py`, `index.py`, `llm.py`, `tools.py`, `cache.py`, `assistant.py`, `api.py`, `eval/run_eval.py`.

## 1. RAG kya hai (1 line)

LLM ko sawaal ke saath sahi documents ke tukde bhi do, aur kaho "sirf inse jawab do, citation ke saath". Isse LLM apni yaad pe nahi chalta, isliye hallucination kam hota hai, aur jawab check karne layak hota hai.

## 2. `corpus.py`: chunking

- Documents ko ~120 words ke chunks mein toda, sentence boundary pe, aur 1 sentence ka overlap rakha.
- Chunk chhota rakhne se search precise hoti hai par context kam milta hai. Bada chunk rakhne se context zyada milta hai par search noisy ho jaati hai. Ye ek trade-off hai, aur interview mein zaroor poochha jaata hai.

## 3. `index.py`: retrieval

| Method | Kaise kaam karta hai | Strength | Weakness |
| --- | --- | --- | --- |
| BM25 | word match, rare words (IDF) ko zyada weight | exact terms: "Moho", "Latur" | synonyms nahi pakadta |
| Dense (embeddings) | text ko vector banao, cosine similarity nikalo | meaning: "kam hote hain" ~ "decreases" | rare names miss kar sakta hai |
| Hybrid (RRF) | `1/(60 + rank)` dono rankings se jodo | dono ki strength | thoda slow |

- **Cosine similarity** = dono vectors ke beech ke angle ka cos. 1 ka matlab same direction, 0 ka matlab unrelated.
- **LSA** (offline embeddings): TF-IDF matrix pe SVD lagake 128 "topics" mein compress kiya. sentence-transformers neural model hai, jo aur better hai.
- **IDF** = log(total docs / jitne docs mein word hai). "earthquake" har jagah hai to uski IDF kam hai, "penicillin" kahin nahi hai to uski IDF zyada hai.

## 4. Abstention (sabse achhi interview story)

1. Pehla try: best chunk ki cosine similarity < threshold ho to abstain. Fail hua: glaciers wale sawaal ka score 0.98 aaya.
2. Kyun fail hua? LSA mein kuch common words match hone se vector paas aa jaata hai.
3. Fix: **support score**. Ye dekhta hai ki question ke important (IDF-weighted) words ka kitna hissa source mein hai.
4. Threshold **dev split** pe chuna, aur report **test split** pe kiya (test data pe tune karna cheating hai).
5. Result: hallucination 100% se 60% hua, aur false abstain 0% raha.

Interview line: *"Maine measure kiya, pehla idea fail hua, data dekh ke samjha kyun, aur fix kiya."* Ye exactly wahi hai jo AI teams dhoondhti hain.

## 5. `tools.py`: tool use

- Router regex se dekhta hai: "how many / strongest" + "earthquake" + koi time period (week/month).
- LLM se SQL kyun nahi banwaya? LLM galat SQL ya khatarnak SQL (DROP) likh sakta hai. Templates + `?` parameters (prepared statements) safe hain, aur SQL injection ka chance nahi.
- DuckDB seedha Project 1 ki Parquet files padhta hai. Isi tarah teeno projects jude hain.

## 6. `cache.py`

- Key = sha256(config + normalised question). Normalise karne ka matlab hai lowercase aur punctuation hatana, taaki "What is X?" aur "what is x" ek hi entry banein.
- TTL 1 din, taaki data badle to purana jawab apne aap hat jaaye.
- Redis band ho to cache off ho jaata hai, crash nahi hota (graceful degradation).
- Cache invalidation computer science ki mashhoor mushkil problem hai. Interview mein bolo: "TTL + config ko key mein daala, taaki config badle to purana cache use na ho."

## 7. `api.py` (FastAPI)

- Pydantic model `AskIn` input validate karta hai: 3 characters se chhota question aaye to 422 error.
- `/docs` pe automatic Swagger UI milta hai.
- Index lazy banta hai: pehli request pe ek baar.
- REST basics: GET data padhne ke liye, POST naya kaam ya data bhejne ke liye. Status codes: 200 OK, 422 validation error, 502 upstream (LLM) fail.

## 8. Eval metrics yaad rakho

- **recall@5:** sahi doc top 5 mein aaya ya nahi.
- **MRR:** sahi doc kitna upar aaya (rank 1 pe = 1.0, rank 2 pe = 0.5).
- **Hallucination rate:** jo sawaal corpus mein nahi tha, uska bhi jawab de diya.
- **False abstain:** jawab corpus mein tha, phir bhi "pata nahi" bola.

## 9. Interview sawaal

1. "RAG vs fine-tuning?" RAG naya data turant use kar leta hai, citation de sakta hai aur sasta hai. Fine-tuning style ya format sikhane ke liye better hai, facts ke liye nahi.
2. "Hallucination kaise kam kiya?" Abstain gate, "sirf sources se jawab do" wala prompt, citations, aur eval se measure kiya.
3. "Scale kaise karoge (10 lakh documents)?" Vector database (FAISS/HNSW), batch embedding, aur cache.
4. "Agar eval set chhota hai?" Haan, ye ek limitation hai. Ek sawaal ~5 points ka farak daalta hai, isliye real papers + 200 sawaal aage ka plan hai.

## 10. Tumhare notes

- Hardest bug: `[likho]`. Example: redis-py RESP3 `HELLO` bhejta tha, mini-redis use nahi samajhta tha, isliye `protocol=2` set kiya.
- Dobara banati to: `[likho]`

## 11. Deploy pe data kahan se aata hai

Local machine pe tool `../quake-pipeline/data/events/*.parquet` padhta hai. Streamlit Cloud pe ye files nahi hoti, isliye `tools._remote_frame` GitHub se (`raw.githubusercontent.com/Vaishu2524/quake-pipeline/...`) sirf zaroori mahino ki files download karta hai. Jo file nahi milti use skip karta hai. Daily Action roz naya data commit karta hai, isliye GeoAsk ka jawab bhi roz update hota hai.
