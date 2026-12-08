"""End-to-end pipeline: retrieve -> check evidence -> (re-retrieve) -> cited answer."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import llm
from .ingest import Chunk, load_corpus
from .retrieve import HybridRetriever, VectorIndex

DATA_DIR = Path(os.getenv("POLICYPILOT_DATA", "data/raw"))
INDEX_DIR = os.getenv("POLICYPILOT_INDEX", ".index")


@dataclass
class Result:
    answer: llm.Answer
    chunks: list[Chunk]
    rewritten_query: str | None = None
    evidence_note: str = ""
    trace: list[str] = field(default_factory=list)


class PolicyPilot:
    def __init__(self, data_dir: Path = DATA_DIR, use_vectors: bool = True, client=None):
        self.chunks = load_corpus(data_dir)
        if not self.chunks:
            raise SystemExit(f"No documents in {data_dir}. Run: python scripts/fetch_sources.py")
        vector = VectorIndex(self.chunks, persist_dir=INDEX_DIR).search if use_vectors else None
        self.retriever = HybridRetriever(self.chunks, vector_search=vector)
        self.client = client

    def ask(self, question: str, k: int = 6, corrective: bool = True) -> Result:
        trace = [f"hybrid search: {question!r}"]
        chunks = self.retriever.search(question, k=k)
        trace.append("retrieved: " + ", ".join(c.title for c in chunks))
        rewritten, note = None, ""

        if corrective:
            check = llm.check_evidence(question, chunks, client=self.client)
            if not check.sufficient and check.better_query:
                rewritten = check.better_query
                trace.append(f"evidence weak ({check.missing}); re-searching: {rewritten!r}")
                extra = self.retriever.search(rewritten, k=k)
                seen = {c.id for c in chunks}
                chunks = chunks + [c for c in extra if c.id not in seen]
                note = check.missing
            else:
                trace.append("evidence sufficient")

        ans = llm.answer(question, chunks, client=self.client)
        trace.append(f"answered by {ans.model} with {len(ans.citations)} citations")
        return Result(ans, chunks, rewritten, note, trace)

    def triage(self, use_case: str) -> llm.RiskAssessment | None:
        query = use_case + " high-risk Annex III prohibited practices transparency obligations"
        return llm.assess_risk(use_case, self.retriever.search(query, k=8), client=self.client)
