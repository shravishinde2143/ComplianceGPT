"""
ComplianceGPT — Backend API
=============================

Stage 10: FastAPI wrapper around the RAG pipeline.

Endpoints:
  GET  /health          service + index status
  GET  /categories      document categories in the index
  POST /search          retrieval only (no LLM call) — debug what the index returns
  POST /query           full answer as one JSON response
  POST /query/stream    answer streamed as NDJSON events (one JSON object per line):
                        sources -> text... -> done | error  (see rag/pipeline.py)

Run (from the project root):
    python api/main.py                 # host/port from API_HOST/API_PORT in .env (default 127.0.0.1:8010)

Note: local embedded Qdrant locks data/vectorstore, so only one process
can open it at a time — stop any running `vectorstore/load.py` before
starting the API, and run a single uvicorn worker.
"""

import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from embeddings.embedder import get_default_embedder
from rag.pipeline import active_model, answer, source_for_display, stream_answer
from rag.retriever import get_shared_client, retrieve
from vectorstore.load import COLLECTION_NAME

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("api")

CATEGORIES = [
    "acts",
    "circulars",
    "consolidated_gazette_notified_regulations",
    "guidelines",
    "notifications",
    "rules",
    "updated_regulations",
    "warnings-and-penalties",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model and open Qdrant at startup, so the first
    # user request doesn't pay the ~10s model load.
    get_default_embedder()
    get_shared_client()
    log.info("ComplianceGPT API ready")
    yield


app = FastAPI(
    lifespan=lifespan,
    title="ComplianceGPT API",
    description="Grounded Q&A over IRDAI regulatory documents, with citations.",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    category: str | None = None
    binding_only: bool = False


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(8, ge=1, le=50)
    category: str | None = None
    binding_only: bool = False


def _validate_category(category: str | None) -> None:
    if category and category not in CATEGORIES:
        raise HTTPException(400, f"Unknown category '{category}'. Valid: {', '.join(CATEGORIES)}")


@app.get("/health")
def health() -> dict:
    try:
        points = get_shared_client().count(COLLECTION_NAME).count
    except Exception as e:
        return {"status": "degraded", "vectorstore_error": str(e)}
    return {"status": "ok", "indexed_chunks": points, "model": active_model()}


@app.get("/categories")
def categories() -> list[str]:
    return CATEGORIES


@app.post("/search")
def search_endpoint(req: SearchRequest) -> dict:
    _validate_category(req.category)
    chunks = retrieve(
        req.query,
        top_k=req.top_k,
        category=req.category,
        binding_status="binding" if req.binding_only else None,
    )
    return {"results": [source_for_display(i, c) for i, c in enumerate(chunks, start=1)]}


@app.post("/query")
def query(req: QueryRequest) -> dict:
    _validate_category(req.category)
    result = answer(
        req.question,
        top_k=req.top_k,
        category=req.category,
        binding_status="binding" if req.binding_only else None,
    )
    if "error" in result:
        raise HTTPException(502, result["error"])
    return result


@app.post("/query/stream")
def query_stream(req: QueryRequest) -> StreamingResponse:
    _validate_category(req.category)
    events = stream_answer(
        req.question,
        top_k=req.top_k,
        category=req.category,
        binding_status="binding" if req.binding_only else None,
    )
    return StreamingResponse(
        (json.dumps(e, ensure_ascii=False) + "\n" for e in events),
        media_type="application/x-ndjson",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
