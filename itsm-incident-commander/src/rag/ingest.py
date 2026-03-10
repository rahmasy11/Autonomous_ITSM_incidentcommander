"""
ingest.py — SOP document ingestion into ChromaDB vector store.

Design rationale:
  - PDFs are loaded with PyMuPDF (fitz) for robust text extraction.
  - Semantic chunking is preferred over fixed-size splitting because SOP
    documents contain procedural paragraphs whose boundaries carry meaning.
  - Embeddings are generated with sentence-transformers/all-MiniLM-L6-v2,
    a lightweight model with strong semantic quality for enterprise text.
  - ChromaDB persists to disk so the vector store survives container restarts.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings
from langchain.schema import Document
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from src.rag.datapipe import SemanticChunker

# ---------------------------------------------------------------------------
# Constants — override via environment variables for different environments.
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION", "sop_documents")
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
SOP_DIR: str = os.getenv("SOP_DIR", "./data/sops")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding model — loaded once at module level to avoid repeated GPU init.
# ---------------------------------------------------------------------------
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Return a HuggingFace embedding model.

    We use HuggingFace locally instead of OpenAI embeddings to:
      1. Eliminate per-call API cost for bulk ingestion.
      2. Keep embeddings reproducible regardless of external API changes.
      3. Support air-gapped enterprise deployments.
    """
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},          # Switch to "cuda" for GPU hosts
        encode_kwargs={"normalize_embeddings": True},  # L2-norm for cosine similarity
    )


# ---------------------------------------------------------------------------
# Core ingestion function
# ---------------------------------------------------------------------------
def ingest_sops(sop_dir: str = SOP_DIR) -> Chroma:
    """
    Load all PDF SOPs from *sop_dir*, chunk them semantically, embed them,
    and upsert into a ChromaDB collection.

    Returns the Chroma vector store object so callers can immediately query.
    """
    sop_path = Path(sop_dir)
    if not sop_path.exists():
        raise FileNotFoundError(f"SOP directory not found: {sop_path.resolve()}")

    pdf_files: List[Path] = list(sop_path.glob("**/*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s — vector store will be empty.", sop_path)

    # ---------- Load documents ----------
    all_docs: List[Document] = []
    for pdf in pdf_files:
        logger.info("Loading PDF: %s", pdf.name)
        loader = PyMuPDFLoader(str(pdf))
        pages = loader.load()

        # Attach source metadata so retrieved chunks are traceable back to the
        # originating SOP file — critical for audit trails in enterprise ITSM.
        for page in pages:
            page.metadata["source"] = pdf.name
            page.metadata["sop_id"] = pdf.stem

        all_docs.extend(pages)

    logger.info("Loaded %d pages from %d PDFs.", len(all_docs), len(pdf_files))

    # ---------- Semantic chunking ----------
    chunker = SemanticChunker(chunk_size=512, chunk_overlap=64)
    chunks: List[Document] = chunker.split_documents(all_docs)
    logger.info("Created %d semantic chunks.", len(chunks))

    # ---------- Embed & persist ----------
    embeddings = get_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},  # Cosine distance for semantic search
    )
    vector_store.persist()
    logger.info(
        "Persisted %d chunks to ChromaDB collection '%s' at %s.",
        len(chunks),
        COLLECTION_NAME,
        CHROMA_PERSIST_DIR,
    )
    return vector_store


def load_existing_store() -> Chroma:
    """
    Load an already-persisted ChromaDB collection without re-ingesting.
    Called by the retriever at runtime to avoid re-embedding on every start.
    """
    embeddings = get_embedding_model()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


if __name__ == "__main__":
    # Quick smoke-test: ingest sample SOPs and print chunk count.
    store = ingest_sops()
    print(f"Vector store ready — {store._collection.count()} chunks indexed.")
