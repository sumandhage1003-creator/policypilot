"""Retrieval evaluation: does the right article show up in the top-k?

Compares BM25-only, vector-only and hybrid (RRF) retrieval on the gold set.
Runs fully offline (no Claude API calls), so anyone can reproduce it.

    python eval/run_eval.py            # writes eval/results.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from policypilot.ingest import load_corpus  # noqa: E402
from policypilot.retrieve import HybridRetriever, VectorIndex  # noqa: E402


def hit(results, expected) -> bool:
    titles = {c.title for c in results}
    return any(e in titles for e in expected)


def reciprocal_rank(results, expected) -> float:
    for i, c in enumerate(results, start=1):
        if c.title in expected:
            return 1.0 / i
    return 0.0


def main(k: int = 5) -> None:
    gold = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line.strip()]
    chunks = load_corpus(ROOT / "data" / "raw")
    vec = VectorIndex(chunks, persist_dir=str(ROOT / ".index"))
    retriever = HybridRetriever(chunks, vector_search=vec.search)

    rows = []
    for mode in ("bm25", "vector", "hybrid"):
        hits, mrr = 0, 0.0
        for item in gold:
            res = retriever.search(item["q"], k=k, mode=mode)
            hits += hit(res, item["expect"])
            mrr += reciprocal_rank(res, item["expect"])
        rows.append((mode, hits / len(gold), mrr / len(gold)))

    lines = [
        f"# Retrieval results ({len(gold)} questions, {len(chunks)} chunks, k={k})",
        "",
        f"| Retriever | Hit@{k} | MRR |",
        "|---|---|---|",
        *[f"| {m} | {h:.0%} | {r:.2f} |" for m, h, r in rows],
    ]
    out = "\n".join(lines) + "\n"
    (ROOT / "eval" / "results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
