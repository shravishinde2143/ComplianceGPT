"""
ComplianceGPT — Retriever
===========================

Stage 6 of the pipeline: question -> the most relevant chunks.

Built on vectorstore.load.search(), adding two things the raw vector
search doesn't do:

1. OVER-FETCH + DEDUPE. IRDAI re-issues the same text in several places
   (a master circular repeats annexures, a regulation is published both
   as gazette and as "updated"), so plain top-k often returns the same
   passage two or three times. We fetch more than needed, drop
   near-identical passages, then cut to top_k — so the LLM sees k
   *distinct* pieces of evidence.

2. ONE SHARED CLIENT. Local embedded Qdrant locks its storage folder.
   The retriever opens a single client per process and reuses it,
   serialising searches with a lock since the API calls in from
   worker threads and the local client isn't built for concurrent use.
"""

import logging
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vectorstore.load import get_client, search

log = logging.getLogger("retriever")

OVERFETCH_FACTOR = 3
DEDUPE_PREFIX_CHARS = 300

_search_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_shared_client():
    return get_client()


def _fingerprint(text: str) -> str:
    """Whitespace/case-insensitive prefix, so trivially different copies match."""
    return re.sub(r"\s+", " ", text).strip().lower()[:DEDUPE_PREFIX_CHARS]


def retrieve(
    query: str,
    top_k: int = 6,
    category: str | None = None,
    binding_status: str | None = None,
    min_score: float = 0.0,
) -> list[dict]:
    """
    Return up to top_k distinct chunks for `query`, best first.

    min_score drops weak matches, which lets the pipeline say "not found"
    instead of answering from irrelevant text. The scale depends on the
    embedding model: with arctic-embed-m, off-topic questions top out
    around 0.37 and on-topic ones start around 0.5 (settings default 0.42).
    """
    with _search_lock:
        raw = search(
            query,
            top_k=top_k * OVERFETCH_FACTOR,
            category=category,
            binding_status=binding_status,
            client=get_shared_client(),
        )

    seen: set[str] = set()
    results = []
    for r in raw:
        if r["score"] < min_score:
            continue
        fp = _fingerprint(r["text"])
        if fp in seen:
            continue
        seen.add(fp)
        results.append(r)
        if len(results) == top_k:
            break

    log.info("Retrieved %d distinct chunks (from %d raw) for: %s", len(results), len(raw), query[:80])
    return results
