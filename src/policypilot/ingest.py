"""Load legal / policy texts and split them into article-level chunks.

Legal texts are already organised by "Article N" (EU AI Act, GDPR) or by
numbered sections (NIST AI RMF). Chunking on those headings keeps each chunk
self-contained and lets us cite "EU AI Act, Article 6" instead of "chunk 412".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ARTICLE_RE = re.compile(
    r"^\s*(Article\s+\d+[a-z]?|ANNEX\s+[IVXLC]+)\s*$", re.IGNORECASE | re.MULTILINE
)


def _format_ref(raw: str) -> str:
    kind, num = raw.split(maxsplit=1)
    return f"Annex {num.upper()}" if kind.lower() == "annex" else f"Article {num}"
SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{3,80})$", re.MULTILINE)


@dataclass
class Chunk:
    id: str
    source: str  # e.g. "EU AI Act"
    ref: str  # e.g. "Article 6" or "Section 3.2"
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def title(self) -> str:
        return f"{self.source}, {self.ref}"


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries so no piece exceeds max_chars."""
    if len(text) <= max_chars:
        return [text]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current.strip())
            current = current[-overlap:] if overlap else ""
        current += para + "\n\n"
    if current.strip():
        parts.append(current.strip())
    out = []
    for p in parts:  # a single paragraph longer than max_chars: hard-wrap it
        while len(p) > max_chars:
            out.append(p[:max_chars])
            p = p[max_chars - overlap :]
        out.append(p)
    return out


def chunk_document(text: str, source: str, max_chars: int = 3000, overlap: int = 200) -> list[Chunk]:
    """Split a document on 'Article N' headings, falling back to numbered sections."""
    pattern = ARTICLE_RE if ARTICLE_RE.search(text) else SECTION_RE
    matches = list(pattern.finditer(text))
    slug = re.sub(r"\W+", "-", source.lower()).strip("-")
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}

    if not matches:
        for i, piece in enumerate(_split_long(text, max_chars, overlap)):
            chunks.append(Chunk(f"{slug}-p{i}", source, f"Part {i + 1}", piece))
        return chunks

    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[m.start() : end].strip()
        ref = _format_ref(m.group(1)) if pattern is ARTICLE_RE else f"Section {m.group(1)}"
        ref_slug = re.sub(r"\W+", "", ref.lower())
        base = f"{slug}-{ref_slug}"
        for piece in _split_long(body, max_chars, overlap):
            n = seen.get(base, 0)  # ids must stay unique even if a heading repeats
            seen[base] = n + 1
            chunks.append(Chunk(f"{base}-{n}" if n else base, source, ref, piece))
    return chunks


def load_text(path: Path) -> str:
    """Read .txt / .md / .html / .pdf into plain text."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if suffix in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        return soup.get_text("\n")
    return path.read_text(encoding="utf-8", errors="ignore")


SOURCE_NAMES = {
    "eu_ai_act": "EU AI Act",
    "gdpr": "GDPR",
    "nist_ai_rmf": "NIST AI RMF 1.0",
}


def load_corpus(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".html", ".htm", ".pdf"}:
            continue
        source = SOURCE_NAMES.get(path.stem, path.stem.replace("_", " "))
        chunks.extend(chunk_document(load_text(path), source))
    return chunks
