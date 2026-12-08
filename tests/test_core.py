"""Offline tests: chunking, fusion, keyword retrieval, and the answer parser (mocked client)."""

from types import SimpleNamespace

from policypilot import llm
from policypilot.ingest import chunk_document
from policypilot.retrieve import HybridRetriever, reciprocal_rank_fusion

SAMPLE = """Regulation text preamble.

Article 5
Prohibited AI practices
The following practices shall be prohibited: inferring emotions of a natural person in the workplace.

Article 6
Classification rules for high-risk AI systems
AI systems referred to in Annex III shall be considered high-risk, including employment and recruitment.

Article 50
Transparency obligations
Providers shall ensure that people are informed they are interacting with an AI system such as a chatbot.
"""


def test_chunks_follow_article_headings():
    chunks = chunk_document(SAMPLE, "EU AI Act")
    assert [c.ref for c in chunks] == ["Article 5", "Article 6", "Article 50"]
    assert chunks[1].title == "EU AI Act, Article 6"
    assert len({c.id for c in chunks}) == 3


def test_long_article_is_split_with_unique_ids():
    long_text = "Article 9\n\n" + "\n\n".join("Risk paragraph " + str(i) + " " + "x" * 200 for i in range(40))
    chunks = chunk_document(long_text, "EU AI Act", max_chars=1000, overlap=50)
    assert len(chunks) > 1
    assert all(c.ref == "Article 9" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(len(c.text) <= 1000 for c in chunks)


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"] > fused["c"] > 0
    assert fused["d"] < fused["a"]


def test_keyword_retrieval_finds_right_article():
    chunks = chunk_document(SAMPLE, "EU AI Act")
    r = HybridRetriever(chunks)  # no vectors: BM25 only
    assert r.search("chatbot transparency", k=1)[0].ref == "Article 50"
    assert r.search("recruitment high-risk annex", k=1)[0].ref == "Article 6"


def test_hybrid_merges_vector_ranking():
    chunks = chunk_document(SAMPLE, "EU AI Act")
    fake_vectors = lambda q, k: [chunks[2].id, chunks[0].id]  # noqa: E731
    r = HybridRetriever(chunks, vector_search=fake_vectors)
    ids = [c.id for c in r.search("emotions workplace", k=3)]
    assert chunks[0].id == ids[0]  # top in both lists
    assert chunks[2].id in ids  # vector-only hit still included


class FakeClient:
    def __init__(self, response):
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: response))


def test_answer_collects_citations():
    cite = SimpleNamespace(document_title="EU AI Act, Article 50", cited_text="informed they are interacting")
    resp = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text="Yes, disclose it.", citations=[cite])],
    )
    ans = llm.answer("Must we disclose chatbots?", chunk_document(SAMPLE, "EU AI Act"), client=FakeClient(resp))
    assert ans.text == "Yes, disclose it."
    assert ans.citations[0].source_title == "EU AI Act, Article 50"


def test_answer_handles_refusal():
    resp = SimpleNamespace(stop_reason="refusal", model="claude-opus-5-5", content=[])
    ans = llm.answer("q", [], client=FakeClient(resp))
    assert ans.refused
