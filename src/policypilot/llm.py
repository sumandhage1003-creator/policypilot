"""Claude calls: cited answers, an evidence check, and risk-tier triage.

Model and effort come from env vars so the demo can run cheaper if needed:
POLICYPILOT_MODEL (default claude-opus-5-5), POLICYPILOT_EFFORT (default medium).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from .ingest import Chunk

MODEL = os.getenv("POLICYPILOT_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("POLICYPILOT_EFFORT", "medium")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

ANSWER_SYSTEM = """You are PolicyPilot, a compliance research assistant for AI product teams.
Answer only from the provided source documents (EU AI Act, GDPR, NIST AI RMF excerpts).
Cite the specific article or section for every legal claim.
If the documents do not cover the question, say what is missing instead of guessing.
Keep answers practical: what the obligation is, who it applies to, and what to do next.
End with one line: "This is research support, not legal advice."
"""


@dataclass
class Citation:
    source_title: str
    quote: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    model: str = MODEL


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile


def _documents(chunks: list[Chunk]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": c.text},
            "title": c.title,
            "citations": {"enabled": True},
        }
        for c in chunks
    ]


def answer(question: str, chunks: list[Chunk], client: anthropic.Anthropic | None = None) -> Answer:
    """Ask Claude to answer from the retrieved chunks, with native citations."""
    client = client or _client()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=ANSWER_SYSTEM,
        output_config={"effort": EFFORT},
        betas=[FALLBACK_BETA],
        fallbacks="default",  # if a safety classifier declines, retry on Anthropic's recommended model
        messages=[{"role": "user", "content": [*_documents(chunks), {"type": "text", "text": question}]}],
    )
    if response.stop_reason == "refusal":
        return Answer("The model declined to answer this question.", refused=True, model=response.model)

    parts, cites = [], []
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for c in getattr(block, "citations", None) or []:
            cites.append(Citation(c.document_title, c.cited_text))
    return Answer("".join(parts).strip(), cites, model=response.model)


# ---------- corrective step: is the retrieved evidence good enough? ----------

class EvidenceCheck(BaseModel):
    sufficient: bool = Field(description="True if the excerpts contain enough to answer the question")
    missing: str = Field(description="What information is missing, or empty string")
    better_query: str = Field(description="A rewritten search query that could find the missing info, or empty")


def check_evidence(question: str, chunks: list[Chunk], client: anthropic.Anthropic | None = None) -> EvidenceCheck:
    client = client or _client()
    excerpts = "\n\n".join(f"[{c.title}]\n{c.text[:1500]}" for c in chunks)
    response = client.messages.parse(
        model=MODEL,
        max_tokens=4000,
        output_config={"effort": "low"},
        output_format=EvidenceCheck,
        messages=[{
            "role": "user",
            "content": f"Question: {question}\n\nRetrieved excerpts:\n{excerpts}\n\n"
                       "Judge whether these excerpts are enough to answer the question accurately.",
        }],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return EvidenceCheck(sufficient=True, missing="", better_query="")
    return response.parsed_output


# ---------- risk-tier triage for an AI use case ----------

class RiskAssessment(BaseModel):
    tier: Literal["prohibited", "high-risk", "limited-risk (transparency)", "minimal-risk", "unclear"]
    reasoning: str = Field(description="Why this tier applies, referencing articles/annexes")
    key_articles: list[str] = Field(description="e.g. ['Article 6', 'Annex III point 4']")
    obligations: list[str] = Field(description="Concrete things the provider must do")
    questions_to_clarify: list[str] = Field(description="Facts that could change the tier")


def assess_risk(use_case: str, chunks: list[Chunk], client: anthropic.Anthropic | None = None) -> RiskAssessment | None:
    client = client or _client()
    excerpts = "\n\n".join(f"[{c.title}]\n{c.text[:2000]}" for c in chunks)
    response = client.messages.parse(
        model=MODEL,
        max_tokens=8000,
        output_config={"effort": EFFORT},
        output_format=RiskAssessment,
        messages=[{
            "role": "user",
            "content": "Classify this AI system under the EU AI Act risk tiers using ONLY these excerpts.\n\n"
                       f"Use case:\n{use_case}\n\nExcerpts:\n{excerpts}",
        }],
    )
    if response.stop_reason == "refusal":
        return None
    return response.parsed_output
