"""
Central settings loader. Every module (embeddings, vectorstore, rag, api)
should import from here instead of calling os.environ directly, so config
stays in one place.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    # LLM — which model writes the answers: "anthropic" (Claude API) or
    # "ollama" (a local model; free, slower, lower quality)
    llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()

    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    claude_model: str = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
    claude_effort: str = os.getenv("CLAUDE_EFFORT", "medium")  # low | medium | high | xhigh | max

    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    # Fewer sources than Claude gets: a small model on CPU slows down a lot
    # with long prompts, and follows them less reliably.
    ollama_top_k: int = int(os.getenv("OLLAMA_TOP_K", "5"))

    # Embeddings
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "Snowflake/snowflake-arctic-embed-m-v1.5")

    # Vector store
    # Relative paths resolve against the project root, not the current
    # directory, so scripts behave the same wherever they're launched from.
    vectorstore_dir: str = str(PROJECT_ROOT / os.getenv("VECTORSTORE_DIR", "data/vectorstore"))
    vectorstore_collection: str = os.getenv("VECTORSTORE_COLLECTION", "irdai_chunks_v2")
    # Set to use a Qdrant server (e.g. http://localhost:6333) instead of the
    # local embedded store — needed when more than one process uses the index.
    qdrant_url: str = os.getenv("QDRANT_URL", "")

    # Retrieval
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "8"))
    rag_min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.42"))  # calibrated for arctic-embed-m; re-check if the model changes

    # Metadata DB
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'data' / 'compliancegpt.db'}")

    # API
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8010"))

    # Data paths
    pdf_dir: Path = PROJECT_ROOT / "data" / "pdfs"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"


settings = Settings()
