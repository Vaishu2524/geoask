"""
Retrieval: keyword search (BM25) + semantic search (embeddings), aur dono ka mix (hybrid).

BM25      : exact words match karta hai ("Omori", "Moho"). Rare words ko zyada weight.
Dense     : meaning match karta hai ("aftershocks kab kam hote hain" ~ "rate decreases with time").
Hybrid    : Reciprocal Rank Fusion (RRF) se dono rankings jodo:
                score(d) = sum over rankers of 1 / (60 + rank_of_d)
            Scores ko normalise nahi karna padta, sirf rank chahiye. Simple aur robust.

Embeddings backend:
  * "sentence-transformers" (all-MiniLM-L6-v2) agar install hai: asli neural embeddings.
  * warna "lsa": TF-IDF + TruncatedSVD (Latent Semantic Analysis). Bina download ke chalta hai.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("""a an the of and or in on at to for is are was were be been by with as from that this it its
which what how why when where who does do did can could into than then there their about over under
not no so such these those also most more many much very per""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def stem(t: str) -> str:
    """Bahut simple stemmer: 'earthquakes' -> 'earthquake', 'formed' -> 'form'."""
    for suf in ("ing", "es", "ed", "s"):
        if t.endswith(suf) and len(t) > len(suf) + 2:
            return t[: -len(suf)]
    return t


@dataclass
class Hit:
    chunk: Chunk
    score: float        # final ranking score (RRF ya single-ranker)
    dense: float        # cosine similarity: abstain decision isi pe


class Embedder:
    def __init__(self, backend: str | None = None, dims: int = 128) -> None:
        self.backend = backend or os.getenv("GEOASK_EMBEDDINGS", "auto")
        self.dims = dims
        self._st = None
        if self.backend in ("auto", "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer("all-MiniLM-L6-v2")
                self.backend = "sentence-transformers"
            except Exception:  # noqa: BLE001  (not installed / no internet)
                if self.backend == "sentence-transformers":
                    raise
                self.backend = "lsa"

    def fit(self, texts: list[str]) -> np.ndarray:
        if self._st is not None:
            return self._st.encode(texts, normalize_embeddings=True)
        self._tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, sublinear_tf=True,
                                      ngram_range=(1, 2), token_pattern=None)
        X = self._tfidf.fit_transform(texts)
        k = max(2, min(self.dims, X.shape[0] - 1, X.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=0)
        return self._norm(self._svd.fit_transform(X))

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._st is not None:
            return self._st.encode(texts, normalize_embeddings=True)
        return self._norm(self._svd.transform(self._tfidf.transform(texts)))

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = chunks
        texts = [f"{c.title}. {c.text}" for c in chunks]
        self.bm25 = BM25Okapi([[stem(w) for w in tokenize(t)] for t in texts])
        self.embedder = embedder or Embedder()
        self.vectors = self.embedder.fit(texts)          # (n_chunks, dims), unit length

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query])[0]
        return self.vectors @ q                          # unit vectors: dot product = cosine

    def support(self, query: str, hits: list[Hit]) -> float:
        """
        Abstain signal: query ke "important" words ka kitna hissa best source mein hai?
        Weight = IDF (rare word = zyada important). Corpus mein na ho aisa word = max weight.
            "Who discovered penicillin?" -> 'penicillin' kahin nahi -> support kam -> abstain
        Cosine similarity is kaam ke liye weak nikla (eval/results.md dekho): ek-do common
        words match hone pe bhi high aata hai.
        """
        idf = self.bm25.idf
        top = max(idf.values()) if idf else 1.0
        q = {stem(t) for t in tokenize(query)}
        if not q:
            return 0.0
        total = sum(idf.get(t, top) for t in q)
        best = 0.0
        for h in hits:
            c = {stem(t) for t in tokenize(f"{h.chunk.title} {h.chunk.text}")}
            best = max(best, sum(idf.get(t, top) for t in q & c) / total)
        return best

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        dense = self._dense_scores(query)
        if mode == "dense":
            order = np.argsort(-dense)[:k]
            return [Hit(self.chunks[i], float(dense[i]), float(dense[i])) for i in order]
        bm = self.bm25.get_scores([stem(w) for w in tokenize(query)])
        if mode == "bm25":
            order = np.argsort(-bm)[:k]
            return [Hit(self.chunks[i], float(bm[i]), float(dense[i])) for i in order]
        # hybrid: Reciprocal Rank Fusion
        rrf = np.zeros(len(self.chunks))
        for scores in (dense, bm):
            ranks = np.empty(len(scores), dtype=int)
            ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
            rrf += 1.0 / (60 + ranks)
        order = np.argsort(-rrf)[:k]
        return [Hit(self.chunks[i], float(rrf[i]), float(dense[i])) for i in order]
