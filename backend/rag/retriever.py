"""
rag/retriever.py
----------------
Loads the pre-built FAISS index and pickled text corpus, then retrieves
the top-k most relevant passages for a given query.
"""

from __future__ import annotations

import logging
import pickle
from functools import lru_cache
from pathlib import Path
from typing import List

import faiss
import numpy as np

from backend.utils.embedding import embed_text

logger = logging.getLogger(__name__)

# ── Paths (relative to the project root / where uvicorn is launched from) ──
_DATA_DIR   = Path(__file__).resolve().parents[2] / "data"
_INDEX_PATH = _DATA_DIR / "fitness_index.faiss"
_TEXTS_PATH = _DATA_DIR / "texts.pkl"


# ── Singleton loaders ──────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_index() -> faiss.IndexFlatL2:
    """Read the FAISS index from disk exactly once."""
    if not _INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found at {_INDEX_PATH}")
    logger.info("Loading FAISS index from %s", _INDEX_PATH)
    index = faiss.read_index(str(_INDEX_PATH))
    logger.info("FAISS index loaded — %d vectors, dim=%d", index.ntotal, index.d)
    return index


@lru_cache(maxsize=1)
def _load_texts() -> List[str]:
    """Read the pickled list of text chunks from disk exactly once."""
    if not _TEXTS_PATH.exists():
        raise FileNotFoundError(f"Text corpus not found at {_TEXTS_PATH}")
    logger.info("Loading text corpus from %s", _TEXTS_PATH)
    with open(_TEXTS_PATH, "rb") as fh:
        texts: List[str] = pickle.load(fh)
    logger.info("Text corpus loaded — %d chunks", len(texts))
    return texts


# ── Public API ─────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = 5) -> List[str]:
    """
    Embed *query* and return the top-k most similar text chunks.

    Args:
        query:  The natural-language question from the user.
        top_k:  Number of passages to return (default 5).

    Returns:
        List of text passages ordered by relevance (closest first).

    Raises:
        FileNotFoundError: If the FAISS index or text corpus is missing.
        ValueError:        If top_k is out of range.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    index = _load_index()
    texts = _load_texts()

    # Clamp to corpus size so we never ask for more than exists
    k = min(top_k, index.ntotal)

    # Embed query → (1, dim) float32 matrix
    query_vector = embed_text(query).reshape(1, -1)

    distances, indices = index.search(query_vector, k)

    retrieved: List[str] = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx == -1:           # FAISS sentinel for "not found"
            continue
        retrieved.append(texts[idx])
        logger.debug("Retrieved chunk #%d  distance=%.4f", idx, dist)

    return retrieved
