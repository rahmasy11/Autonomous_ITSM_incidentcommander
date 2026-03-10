"""
retriever.py — ChromaDB-backed SOP retriever.

Design decisions:
  • top_k=5: Empirically chosen for SOP retrieval — enough context to cover
    multi-step procedures without flooding the LLM context window.
  • MMR (Maximal Marginal Relevance) is offered as an alternative fetch strategy.
    MMR balances relevance vs. diversity, reducing redundant chunks when multiple
    SOP sections cover the same topic.
  • Metadata filtering allows scoping retrieval to a specific SOP category
    (e.g., "network_outage" vs "data_breach") for precision.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from langchain.schema import BaseRetriever, Document
from langchain_community.vectorstores import Chroma

from src.rag.ingest import get_embedding_model, load_existing_store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOP_K: int = int(os.getenv("RETRIEVER_TOP_K", "5"))
MMR_FETCH_K: int = int(os.getenv("RETRIEVER_FETCH_K", "20"))   # Candidates before MMR re-rank
MMR_LAMBDA: float = float(os.getenv("RETRIEVER_MMR_LAMBDA", "0.5"))  # 0=diversity, 1=similarity


class SOPRetriever:
    """
    Wraps a ChromaDB vector store and exposes:
      • retrieve(query)         — standard top-k similarity search
      • retrieve_mmr(query)     — MMR-diversified retrieval
      • retrieve_with_filter()  — metadata-constrained retrieval
    """

    def __init__(self, vector_store: Optional[Chroma] = None) -> None:
        """
        If *vector_store* is not provided, load the persisted collection.
        Lazy-loading pattern allows the retriever to be instantiated cheaply
        and defer expensive I/O until the first query.
        """
        self._store: Optional[Chroma] = vector_store
        self._top_k = TOP_K

    @property
    def store(self) -> Chroma:
        """Lazy-load the vector store on first access."""
        if self._store is None:
            logger.info("Lazy-loading ChromaDB vector store.")
            self._store = load_existing_store()
        return self._store

    # ------------------------------------------------------------------
    # Public retrieval methods
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[dict] = None,
    ) -> List[Document]:
        """
        Standard cosine-similarity retrieval.

        Args:
            query:           Natural language query (typically the incident description).
            top_k:           Override the default TOP_K constant.
            filter_metadata: ChromaDB metadata filter dict, e.g. {"sop_id": "P001"}.

        Returns:
            List of Document objects ordered by descending relevance.
        """
        k = top_k or self._top_k
        kwargs: dict = {"k": k}
        if filter_metadata:
            kwargs["filter"] = filter_metadata

        docs = self.store.similarity_search(query, **kwargs)
        logger.debug("Retrieved %d chunks for query: '%s'", len(docs), query[:80])
        return docs

    def retrieve_mmr(
        self,
        query: str,
        top_k: Optional[int] = None,
        fetch_k: Optional[int] = None,
        lambda_mult: Optional[float] = None,
    ) -> List[Document]:
        """
        Maximal Marginal Relevance retrieval.

        MMR iteratively selects the document that maximises:
            λ * sim(doc, query) − (1−λ) * max_sim(doc, already_selected)

        This penalises redundant chunks — useful when multiple SOP sections
        use similar language for related procedures.

        lambda_mult=1.0  → pure similarity (identical to standard search)
        lambda_mult=0.0  → pure diversity (maximally different chunks)
        lambda_mult=0.5  → balanced (default)
        """
        k = top_k or self._top_k
        fk = fetch_k or MMR_FETCH_K
        lm = lambda_mult if lambda_mult is not None else MMR_LAMBDA

        docs = self.store.max_marginal_relevance_search(
            query, k=k, fetch_k=fk, lambda_mult=lm
        )
        logger.debug("MMR retrieved %d diverse chunks for query: '%s'", len(docs), query[:80])
        return docs

    def retrieve_with_scores(self, query: str, top_k: Optional[int] = None) -> List[tuple]:
        """
        Return (Document, cosine_score) pairs.
        Useful for monitoring pipelines that want to log retrieval confidence.
        """
        k = top_k or self._top_k
        return self.store.similarity_search_with_score(query, k=k)

    def as_langchain_retriever(self, use_mmr: bool = False) -> BaseRetriever:
        """
        Convert to a LangChain BaseRetriever interface so this class can be
        plugged directly into LangChain chains and agents.
        """
        search_type = "mmr" if use_mmr else "similarity"
        search_kwargs: dict = {"k": self._top_k}
        if use_mmr:
            search_kwargs.update({"fetch_k": MMR_FETCH_K, "lambda_mult": MMR_LAMBDA})

        return self.store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def format_context(self, docs: List[Document]) -> str:
        """
        Concatenate retrieved chunks into a single context string for the LLM.
        Each chunk is prefixed with its source SOP so the agent can cite it.
        """
        parts: List[str] = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "Unknown SOP")
            sop_id = doc.metadata.get("sop_id", "")
            header = f"[SOP {i}: {source} (ID: {sop_id})]"
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)
