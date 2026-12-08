"""Hybrid retrieval: BM25 keyword search + vector search, fused with RRF.

Why hybrid? Legal questions mix exact terms ("Annex III", "Article 22") that
keyword search nails, with paraphrases ("can a bot reject job applicants
automatically?") that only semantic search finds. Reciprocal Rank Fusion
combines both rankings without having to tune score scales.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from rank_bm25 import BM25Okapi

from .ingest import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    "a an and are as at be by can do does for from has have how i in is it of on or "
    "our that the this to we what when which who will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        self.bm25 = BM25Okapi([tokenize(c.title + " " + c.text) for c in self.chunks])

    def search(self, query: str, k: int = 10) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i].id for i in order[:k] if scores[i] > 0]


class VectorIndex:
    """Chroma collection using its default local embedding model (no API key needed)."""

    def __init__(self, chunks: Sequence[Chunk], persist_dir: str | None = None, name: str = "policypilot"):
        import chromadb

        client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        self.col = client.get_or_create_collection(name)
        wanted = {c.id for c in chunks}
        if set(self.col.get()["ids"]) != wanted:  # rebuild when the corpus changed
            client.delete_collection(name)
            self.col = client.create_collection(name)
            for i in range(0, len(chunks), 256):
                batch = list(chunks[i : i + 256])
                self.col.add(
                    ids=[c.id for c in batch],
                    documents=[c.title + "\n" + c.text for c in batch],
                    metadatas=[{"source": c.source, "ref": c.ref} for c in batch],
                )

    def search(self, query: str, k: int = 10) -> list[str]:
        return self.col.query(query_texts=[query], n_results=k)["ids"][0]


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk], vector_search: Callable[[str, int], list[str]] | None = None):
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.vector_search = vector_search  # None => keyword-only (tests / offline)

    def search(self, query: str, k: int = 6, candidates: int = 20, mode: str = "hybrid") -> list[Chunk]:
        rankings = []
        if mode in ("hybrid", "bm25"):
            rankings.append(self.bm25.search(query, candidates))
        if mode in ("hybrid", "vector") and self.vector_search is not None:
            rankings.append(self.vector_search(query, candidates))
        fused = reciprocal_rank_fusion(rankings)
        return [self.by_id[d] for d, _ in fused[:k] if d in self.by_id]
