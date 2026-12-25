# ComplianceGPT

**AI assistant for Indian insurance regulations (IRDAI): ask in plain English and get answers that cite the exact document and page.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C)
![LLM](https://img.shields.io/badge/LLM-Claude%20%7C%20Ollama-6B4FBB)

## Overview

Compliance teams must follow thousands of IRDAI documents, and general chatbots answer without
sources. ComplianceGPT is a **RAG system** over **1,361 official IRDAI PDFs (16,272 chunks)**.
It answers **only from the retrieved passages**, with `[n]` citations linking to the source PDF.

## Key Features

- **Incremental scraper** for 8 IRDAI document categories
- **Clean extraction:** OCR fallback, Hindi and header removal, token-sized chunks
- **Semantic search** with category and binding-status filters
- **Grounded, cited answers,** streamed live
- **Claude** (best quality) or a **free local model** through Ollama
- **FastAPI** backend and **Streamlit** chat UI

## Tech Stack

Python · BeautifulSoup · PyMuPDF · sentence-transformers · Qdrant · Claude API / Ollama · FastAPI · Streamlit · pytest

## Architecture

```mermaid
flowchart LR
    A[IRDAI website] -->|scrape| B[PDFs] -->|extract + chunk| C[Chunks] -->|embed| D[(Qdrant)]
    U[User] --> UI[Streamlit] --> API[FastAPI]
    API -->|search| D
    API -->|sources + question| L{Claude / Ollama}
    L -->|cited answer| UI
```

## Folder Structure

```
scraper/      ingestion/    embeddings/   vectorstore/
rag/          api/          frontend/     config/
scripts/      tests/        data/ (generated, not in git)
```

## Installation

**Prerequisites:** Python 3.12+, plus an [Anthropic API key](https://console.anthropic.com)
or [Ollama](https://ollama.com) with `ollama pull gemma3:4b`.

```bash
git clone https://github.com/shravishinde2143/ComplianceGPT.git
cd ComplianceGPT
python -m venv venv && venv\Scripts\activate     # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                            # then set LLM_PROVIDER and the API key
```

Build the index (repeat per category or use `all`):

```bash
python scraper/irdai_scraper.py --category circulars
python ingestion/extraction/extract.py --category circulars
python ingestion/chunking/chunk.py --category circulars
python vectorstore/load.py --category all
```

## Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `ollama` |
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `OLLAMA_MODEL` | `gemma3:4b` | Local model |
| `API_PORT` | `8010` | API port |

The full list is in `.env.example`.

## How to Run

```bash
python api/main.py              # API → http://127.0.0.1:8010/docs
streamlit run frontend/app.py   # UI  → http://localhost:8501
```

On Windows, `scripts\start_app.ps1` starts both.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Status and index size |
| POST | `/search` | Retrieval only |
| POST | `/query` | Answer with sources |
| POST | `/query/stream` | Streamed answer |

## Models

- **Embeddings:** `snowflake-arctic-embed-m-v1.5` (benchmark: hit@5 0.97, MRR 0.864)
- **Answers:** Claude Opus 5.5, or `gemma3:4b` via Ollama (free, offline)
- **RAGAS:** faithfulness 0.92, context recall 1.00

## Testing

```bash
pytest tests/      # 34 unit tests
```

## Challenges and Solutions

- **Text lost to the model's 512-token limit:** chunks are now sized in model tokens.
- **Bilingual and scanned PDFs:** Hindi lines are filtered; OCR fallback for scanned pages.
- **LLM inventing rules:** strict sources-only prompt with citations.

## Future Improvements

**Status:** prototype ~95% done, production readiness ~30%.

- [ ] Hybrid search (vector + keyword) and a reranker
- [ ] OCR for scanned PDFs
- [ ] Docker deployment with a Qdrant server

<details>
<summary>Progress log</summary>

- **2026-12-25:** pushed to GitHub; README restructured.
- **2026-12-07:** fixed the venv Python version mismatch.
- **2026-11-28:** first RAGAS evaluation.
- **2026-10-14:** local LLM option (Ollama).
- **2026-10-08:** chunking v2, embedding benchmark, full index loaded.
- **2026-10-07:** RAG pipeline, API and UI built.

</details>

## Author

**shravishinde2143** · [GitHub](https://github.com/shravishinde2143) · [Repository](https://github.com/shravishinde2143/ComplianceGPT)

## License

No license chosen yet.

> **Disclaimer:** this is not legal advice. Check answers against the cited IRDAI documents.
