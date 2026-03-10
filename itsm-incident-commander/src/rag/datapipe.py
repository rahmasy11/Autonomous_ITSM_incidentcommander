"""
datapipe.py — Semantic document chunking pipeline.

Why semantic chunking instead of fixed-size splitting?
------------------------------------------------------
Fixed-size splitters (e.g., RecursiveCharacterTextSplitter with chunk_size=500)
blindly cut at character boundaries, often severing procedural steps mid-sentence.
SOP documents are structured around logical paragraphs: each paragraph typically
describes one discrete action or policy. Preserving paragraph boundaries means:
  • Retrieval returns complete, self-contained procedure steps.
  • The LLM sees coherent context — reducing hallucination risk.
  • Overlap is needed only when consecutive paragraphs are co-dependent.

Implementation approach:
  1. Split on double-newline (paragraph marker) first.
  2. Merge tiny paragraphs (< MIN_PARA_TOKENS) with their successor.
  3. Split oversized paragraphs (> chunk_size) with a fallback word-splitter.
  4. Apply sliding overlap between adjacent chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
MIN_PARA_TOKENS: int = 40        # Paragraphs shorter than this are merged forward
MAX_CHUNK_CHARS: int = 2048      # Hard cap before fallback splitter kicks in
DEFAULT_CHUNK_SIZE: int = 512    # Approximate target chunk size in characters
DEFAULT_OVERLAP: int = 64        # Overlap between consecutive chunks


@dataclass
class SemanticChunker:
    """
    Two-phase semantic chunker:
      Phase 1 — Paragraph-aware splitting that respects SOP structure.
      Phase 2 — Fallback to recursive splitting for over-length paragraphs.
    """

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_OVERLAP

    # Internal fallback splitter for pathologically long paragraphs
    _fallback: RecursiveCharacterTextSplitter = field(init=False)

    def __post_init__(self) -> None:
        self._fallback = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Process a list of LangChain Document objects and return a new list
        of chunked Document objects with inherited metadata.
        """
        result: List[Document] = []
        for doc in documents:
            chunks = self._split_text(doc.page_content)
            for i, chunk_text in enumerate(chunks):
                # Clone metadata and add chunk-level provenance
                meta = dict(doc.metadata)
                meta["chunk_index"] = i
                meta["chunk_total"] = len(chunks)
                result.append(Document(page_content=chunk_text, metadata=meta))
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_text(self, text: str) -> List[str]:
        """
        Phase 1: paragraph-aware split.
        Phase 2: fallback for oversized paragraphs.
        """
        # Normalise whitespace — convert Windows line endings, collapse 3+ blank lines
        text = text.replace("\r\n", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Phase 1 — split on paragraph boundary (double newline)
        raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        # Merge tiny paragraphs with the next one (headers, single-line labels, etc.)
        merged: List[str] = []
        buffer = ""
        for para in raw_paragraphs:
            if len(para) < MIN_PARA_TOKENS and buffer:
                buffer += " " + para
            else:
                if buffer:
                    merged.append(buffer)
                buffer = para
        if buffer:
            merged.append(buffer)

        # Phase 2 — split any remaining oversized paragraphs
        chunks: List[str] = []
        for para in merged:
            if len(para) > MAX_CHUNK_CHARS:
                # Delegate to RecursiveCharacterTextSplitter
                sub_chunks = self._fallback.split_text(para)
                chunks.extend(sub_chunks)
            else:
                chunks.append(para)

        # Apply sliding overlap: append the last `chunk_overlap` chars of chunk[i]
        # to the beginning of chunk[i+1] so the model doesn't lose cross-boundary context.
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped: List[str] = [chunks[0]]
            for i in range(1, len(chunks)):
                prefix = chunks[i - 1][-self.chunk_overlap:]
                overlapped.append(prefix + " " + chunks[i])
            return overlapped

        return chunks


# ---------------------------------------------------------------------------
# Standalone utility — convert plain text to Document objects
# ---------------------------------------------------------------------------

def text_to_documents(
    text: str, metadata: dict | None = None, source: str = "manual"
) -> List[Document]:
    """
    Convenience helper: wrap raw text as a Document and chunk it.
    Useful for unit tests and ad-hoc SOP ingestion from string inputs.
    """
    meta = metadata or {}
    meta.setdefault("source", source)
    doc = Document(page_content=text, metadata=meta)
    chunker = SemanticChunker()
    return chunker.split_documents([doc])
