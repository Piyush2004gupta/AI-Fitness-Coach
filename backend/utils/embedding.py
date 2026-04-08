"""
utils/embedding.py
------------------
Handles text → vector embedding using SentenceTransformers.
Uses a module-level singleton so the heavy model is loaded only once.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# The model that was used to build the FAISS index.
# Keep this consistent with whatever was used during indexing.
_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load (and cache) the SentenceTransformer model exactly once."""
    logger.info("Loading SentenceTransformer model: %s", _MODEL_NAME)
    model = SentenceTransformer(_MODEL_NAME)
    logger.info("Model loaded successfully.")
    return model


def embed_text(text: str) -> np.ndarray:
    """
    Embed a single string into a float32 numpy vector.

    Args:
        text: The input string to embed.

    Returns:
        1-D float32 numpy array of shape (embedding_dim,).
    """
    model = _get_model()
    vector: np.ndarray = model.encode(text, convert_to_numpy=True)
    return vector.astype(np.float32)


def embed_batch(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of strings in batches.

    Args:
        texts:      List of input strings.
        batch_size: Number of strings processed per forward pass.

    Returns:
        2-D float32 numpy array of shape (len(texts), embedding_dim).
    """
    model = _get_model()
    vectors: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)
