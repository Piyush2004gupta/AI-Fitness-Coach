"""
backend/main.py
---------------
FastAPI application entry point for the Fitness RAG backend.

Run with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load .env before importing modules that read env variables
load_dotenv()

from backend.rag.retriever import retrieve, _load_index, _load_texts
from backend.rag.generator import generate_answer

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan: warm up heavy resources at startup ───────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("⚙️  Warming up FAISS index and text corpus...")
    _load_index()
    _load_texts()
    logger.info("✅  Resources ready — server is live.")
    yield
    logger.info("🛑  Shutting down.")


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Fitness RAG API",
    description=(
        "Ask any fitness or nutrition question and get a grounded answer "
        "powered by a FAISS knowledge base and Ollama."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS (allow the React frontend) ───────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schemas ───────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        example="How many sets should I do for hypertrophy?",
    )
    top_k: Optional[int] = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of context passages to retrieve.",
    )
    model: Optional[str] = Field(
        default="tinyllama",
        description="Ollama chat model to use for generation.",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    context_chunks: List[str]
    elapsed_ms: float


class HealthResponse(BaseModel):
    status: str
    index_vectors: int
    corpus_size: int


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    """Welcome message."""
    return {
        "message": "Fitness RAG API is running 🏋️",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """
    Check service health and report knowledge-base stats.
    Returns 503 if the FAISS index is unavailable.
    """
    try:
        index = _load_index()
        texts = _load_texts()
        return HealthResponse(
            status="ok",
            index_vectors=index.ntotal,
            corpus_size=len(texts),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
async def ask(body: AskRequest):
    """
    **Main RAG endpoint.**

    1. Embeds the question with SentenceTransformers.
    2. Retrieves the top-k closest passages from the FAISS index.
    3. Sends those passages + the question to Ollama.
    4. Returns the grounded answer together with the source passages.
    """
    t0 = time.perf_counter()

    try:
        chunks = retrieve(body.question, top_k=body.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Knowledge base unavailable: {exc}")
    except Exception as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}")

    try:
        answer = generate_answer(
            question=body.question,
            context_chunks=chunks,
            model=body.model,
        )
    except EnvironmentError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.exception("Generation failed")
        error_str = str(exc)
        if "insufficient_quota" in error_str:
            detail_msg = "Your Ollama API failed."
        else:
            detail_msg = f"Generation error: {error_str}"
        raise HTTPException(status_code=500, detail=detail_msg)

    elapsed = (time.perf_counter() - t0) * 1000

    return AskResponse(
        question=body.question,
        answer=answer,
        context_chunks=chunks,
        elapsed_ms=round(elapsed, 2),
    )


@app.get("/search", tags=["RAG"])
async def search(
    q: str = Query(..., min_length=3, description="Search query"),
    top_k: int = Query(default=5, ge=1, le=20),
):
    """
    **Retrieval-only endpoint** — returns raw context passages without calling GPT.
    Useful for debugging or building custom frontends.
    """
    try:
        chunks = retrieve(q, top_k=top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return {"query": q, "results": chunks, "count": len(chunks)}
