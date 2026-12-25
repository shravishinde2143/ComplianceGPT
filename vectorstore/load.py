"""
ComplianceGPT — Vector Store (Qdrant)
========================================

Stage 5 of the pipeline: embed chunks and load them into Qdrant with
full metadata as filterable payload fields.

WHY QDRANT (recap from earlier discussion):
Payload-aware filtering (category, binding_status, date range) and room
to grow past prototype scale — important once RBI and SEBI documents get
added alongside IRDAI's.

WHY METADATA AS PAYLOAD, NOT JUST IN THE VECTOR:
Every chunk's category, binding_status, date, reference_no, and page
numbers are stored as Qdrant "payload" (structured metadata attached to
each point). This is what lets the retriever later do things like "only
search binding documents, not exposure drafts" or "only circulars from
2025 onward" as a pre-filter BEFORE vector similarity search — much
cheaper and more precise than filtering after the fact.

WHAT GETS EMBEDDED:
The vector is computed from embedding_text(chunk) — the chunk text with a
short "document title | section" header (see ingestion/chunking/chunk.py).
The payload keeps the plain chunk text, which is what the LLM is shown.

Usage:
    python load.py --category circulars
    python load.py --category all                      # every category, model loaded once
    python load.py --category circulars --force        # re-embed + re-upsert everything
    python load.py --category circulars --qdrant-path ./data/vectorstore  # local, no server needed
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from embeddings.embedder import get_default_embedder
from ingestion.chunking.chunk import embedding_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("vectorstore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"
DEFAULT_QDRANT_PATH = settings.vectorstore_dir
COLLECTION_NAME = settings.vectorstore_collection

UPSERT_BATCH_SIZE = 64


def get_client(qdrant_path: str | None = None, qdrant_url: str | None = None) -> QdrantClient:
    """
    Local embedded mode (qdrant_path) needs no server — great for a
    prototype. Pass qdrant_url (or set QDRANT_URL in .env) to talk to a
    real Qdrant server/Docker container for production use.
    """
    qdrant_url = qdrant_url or settings.qdrant_url
    if qdrant_url:
        return QdrantClient(url=qdrant_url)
    return QdrantClient(path=qdrant_path or DEFAULT_QDRANT_PATH)


def ensure_collection(client: QdrantClient, dimension: int) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        size = client.get_collection(COLLECTION_NAME).config.params.vectors.size
        if size != dimension:
            raise ValueError(
                f"Collection '{COLLECTION_NAME}' holds {size}-dim vectors but the embedding model "
                f"produces {dimension}-dim ones. Set VECTORSTORE_COLLECTION to a new name in .env "
                f"when switching embedding models."
            )
        return
    log.info("Creating collection '%s' (dim=%d, cosine distance)", COLLECTION_NAME, dimension)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )


def chunk_point_id(chunk_id: str) -> int:
    """
    Qdrant point IDs must be int or UUID, not arbitrary strings. Derive a
    stable integer from our own chunk_id so re-running upserts the same
    point rather than duplicating it (Qdrant upsert is idempotent by ID).
    """
    import hashlib
    return int(hashlib.sha1(chunk_id.encode()).hexdigest()[:15], 16)


def loaded_state(client: QdrantClient) -> tuple[set[str], set[str]]:
    """chunk_ids and text_hashes already in the collection (one scroll pass)."""
    chunk_ids, hashes = set(), set()
    offset = None
    while True:
        points, offset = client.scroll(
            COLLECTION_NAME, limit=2048, offset=offset,
            with_payload=["chunk_id", "text_hash"], with_vectors=False,
        )
        for p in points:
            chunk_ids.add(p.payload.get("chunk_id", ""))
            if p.payload.get("text_hash"):
                hashes.add(p.payload["text_hash"])
        if offset is None:
            return chunk_ids, hashes


def load_category(category: str, force: bool, qdrant_path: str | None = None,
                   qdrant_url: str | None = None, client: QdrantClient | None = None) -> dict:
    src_dir = CHUNKS_DIR / category
    if not src_dir.exists():
        raise FileNotFoundError(f"{src_dir} not found — run chunking for this category first.")

    embedder = get_default_embedder()
    client = client or get_client(qdrant_path, qdrant_url)
    ensure_collection(client, embedder.dimension)

    # Resume per chunk rather than per document, so a run interrupted
    # mid-document finishes that document next time. text_hashes also
    # skip exact duplicates — the same annexure or regulation text
    # published in several documents is embedded once.
    loaded_ids, loaded_hashes = (set(), set()) if force else loaded_state(client)

    stats = {"chunks_upserted": 0, "documents_processed": 0, "duplicates_skipped": 0}
    chunk_files = sorted(src_dir.glob("*_chunks.json"))
    log.info("Found %d chunked document(s) in category '%s'", len(chunk_files), category)

    for chunk_file in chunk_files:
        chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
        todo = []
        for c in chunks:
            if c["chunk_id"] in loaded_ids:
                continue
            if c.get("text_hash") in loaded_hashes:
                stats["duplicates_skipped"] += 1
                continue
            loaded_hashes.add(c.get("text_hash"))
            todo.append(c)
        if not todo:
            continue
        chunks = todo

        texts = [embedding_text(c) for c in chunks]
        vectors = embedder.embed_texts(texts, is_query=False)

        points = []
        for chunk, vector in zip(chunks, vectors):
            payload = {k: v for k, v in chunk.items() if k != "text"}
            payload["text"] = chunk["text"]  # keep text in payload too — needed to show the actual passage at answer time
            points.append(PointStruct(
                id=chunk_point_id(chunk["chunk_id"]),
                vector=vector.tolist(),
                payload=payload,
            ))

        for i in range(0, len(points), UPSERT_BATCH_SIZE):
            client.upsert(collection_name=COLLECTION_NAME, points=points[i:i + UPSERT_BATCH_SIZE])

        stats["chunks_upserted"] += len(points)
        stats["documents_processed"] += 1
        log.info("Loaded %d chunks from '%s'", len(points), chunk_file.stem)

    log.info(
        "Done [%s]. documents_processed=%d chunks_upserted=%d duplicates_skipped=%d",
        category, stats["documents_processed"], stats["chunks_upserted"], stats["duplicates_skipped"],
    )
    return stats


def search(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    binding_status: str | None = None,
    qdrant_path: str | None = None,
    qdrant_url: str | None = None,
    client: QdrantClient | None = None,
) -> list[dict]:
    """
    Semantic search with optional metadata pre-filtering — e.g. restrict
    to binding_status="binding" to exclude exposure drafts, or a specific
    category. This is the function rag/retriever.py will build on top of.

    Pass an existing `client` to reuse one connection — local embedded
    Qdrant locks its storage folder, so a long-running process (the API)
    must hold a single client rather than opening one per query.
    """
    embedder = get_default_embedder()
    client = client or get_client(qdrant_path, qdrant_url)
    query_vector = embedder.embed_query(query)

    must_conditions = []
    if category:
        must_conditions.append(FieldCondition(key="category", match=MatchValue(value=category)))
    if binding_status:
        must_conditions.append(FieldCondition(key="binding_status", match=MatchValue(value=binding_status)))
    query_filter = Filter(must=must_conditions) if must_conditions else None

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        query_filter=query_filter,
        limit=top_k,
    ).points

    return [
        {
            "score": r.score,
            "text": r.payload.get("text", ""),
            "title": r.payload.get("title", ""),
            "reference_no": r.payload.get("reference_no", ""),
            "section_label": r.payload.get("section_label", ""),
            "page_numbers": r.payload.get("page_numbers", []),
            "category": r.payload.get("category", ""),
            "binding_status": r.payload.get("binding_status", ""),
            "date": r.payload.get("date", ""),
            "pdf_url": r.payload.get("pdf_url", ""),
            "doc_id": r.payload.get("doc_id", ""),
            "chunk_id": r.payload.get("chunk_id", ""),
        }
        for r in results
    ]


def main():
    parser = argparse.ArgumentParser(description="Embed chunks and load them into Qdrant")
    parser.add_argument("--category", required=True, help='A category name, or "all" for every chunked category')
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--qdrant-path", default=None, help="Local embedded Qdrant storage path")
    parser.add_argument("--qdrant-url", default=None, help="Remote Qdrant server URL, e.g. http://localhost:6333")
    args = parser.parse_args()

    if args.category == "all":
        # Smaller categories first, so the index becomes useful early.
        categories = sorted(
            (p.name for p in CHUNKS_DIR.iterdir() if p.is_dir()),
            key=lambda c: len(list((CHUNKS_DIR / c).glob("*_chunks.json"))),
        )
    else:
        categories = [args.category]

    client = get_client(args.qdrant_path, args.qdrant_url)
    for category in categories:
        load_category(category, args.force, client=client)


if __name__ == "__main__":
    main()
