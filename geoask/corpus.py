"""
Corpus loading + chunking.

Documents (.md / .txt / .pdf) -> chunks of ~N words with overlap.
Overlap kyun? Agar jawab do chunks ki boundary pe ho, to overlap ki wajah se
poora sentence kam se kam ek chunk mein rahega.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str          # "<doc>#<n>"
    doc: str         # file stem, e.g. "aftershocks_omori"
    title: str
    text: str


def _read(path: Path) -> tuple[str, str]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        return path.stem.replace("_", " "), text
    raw = path.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"#\s+(.+)\n", raw)
    title = m.group(1).strip() if m else path.stem.replace("_", " ")
    return title, raw[m.end():] if m else raw


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def chunk_text(text: str, max_words: int = 120, overlap_sentences: int = 1) -> list[str]:
    """Sentence boundaries pe todo (beech mein sentence nahi katega), ~max_words per chunk."""
    sents = _sentences(text)
    chunks, cur = [], []
    for s in sents:
        if cur and sum(len(x.split()) for x in cur) + len(s.split()) > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def load_corpus(folder: str | Path, max_words: int = 120) -> list[Chunk]:
    out = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() not in (".md", ".txt", ".pdf"):
            continue
        title, text = _read(path)
        for i, c in enumerate(chunk_text(text, max_words)):
            out.append(Chunk(f"{path.stem}#{i}", path.stem, title, c))
    return out
