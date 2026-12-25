"""
ComplianceGPT — Embeddings
============================

Stage 4 of the pipeline: turn chunk text into vectors.

WHY SELF-HOSTED EMBEDDINGS:
Using sentence-transformers locally (rather than an embedding API like
OpenAI's) means regulatory document text never leaves your own
infrastructure just to be embedded. For a compliance tool handling
IRDAI/RBI/SEBI content, that's a meaningful data-governance win even
though it costs some setup convenience (needs a GPU or patience on CPU,
and a model download).

MODEL CHOICE:
Default is Snowflake/snowflake-arctic-embed-m-v1.5 (110M params, 768-dim),
chosen by a retrieval test on this corpus (30 compliance questions, v2
chunks, laptop CPU, 2026-10-08):

    model                 hit@1  hit@5  MRR@10  embed speed
    bge-small-en-v1.5      0.73   0.90   0.806  0.18 s/chunk
    bge-base-en-v1.5       0.70   0.97   0.822  0.56 s/chunk
    arctic-embed-m-v1.5    0.77   0.97   0.864  0.56 s/chunk
    bge-large-en-v1.5        (not finished)     1.97 s/chunk

bge-large is ~3.5x slower to embed, and public benchmarks put it about
level with arctic-embed-m on retrieval. All four share the same BERT
tokenizer and 512-token limit, which the chunker sizes chunks against.
Changing EMBEDDING_MODEL changes the vector size, so also set a new
VECTORSTORE_COLLECTION and re-run vectorstore/load.py.

This module is a thin, dependency-injectable wrapper — vectorstore/load.py
imports Embedder rather than duplicating model-loading logic.
"""

import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("embedder")

DEFAULT_MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5"
DEFAULT_BATCH_SIZE = 32

# Retrieval models trained with an instruction on the query side only.
# Leaving it off (or using the wrong one) silently lowers retrieval quality.
QUERY_PREFIXES = {
    "bge-": "Represent this sentence for searching relevant passages: ",
    "snowflake-arctic-embed": "Represent this sentence for searching relevant passages: ",
}


def query_prefix(model_name: str) -> str:
    name = model_name.lower()
    return next((p for key, p in QUERY_PREFIXES.items() if key in name), "")


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = DEFAULT_BATCH_SIZE):
        self.model_name = model_name
        self.batch_size = batch_size
        log.info("Loading embedding model '%s' (first run downloads it — can take a while)...", model_name)
        self.model = SentenceTransformer(model_name)
        # sentence-transformers renamed this method; support old and new versions.
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = get_dim()
        log.info("Model loaded. Embedding dimension: %d", self.dimension)

    def embed_texts(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """
        Embed a list of texts, returning an (n, dimension) float32 array,
        L2-normalized so cosine similarity == dot product (what Qdrant's
        default distance metric expects when configured for cosine).

        BGE and Arctic-embed models are trained with an instruction prefix
        for queries specifically (not for the documents being indexed) —
        using it measurably improves retrieval quality, so the model's
        prefix (QUERY_PREFIXES) is applied automatically when is_query=True.
        """
        prefix = query_prefix(self.model_name) if is_query else ""
        if prefix:
            texts = [f"{prefix}{t}" for t in texts]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Convenience method for embedding a single search query."""
        return self.embed_texts([query], is_query=True)[0]


@lru_cache(maxsize=1)
def get_default_embedder() -> Embedder:
    """
    Cached singleton so the (potentially large) model is only loaded once
    per process, even if multiple modules import and call this.
    """
    try:
        from config.settings import settings
        model_name = settings.embedding_model
    except Exception:
        model_name = DEFAULT_MODEL
    return Embedder(model_name=model_name)
