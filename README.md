# ComplianceGPT — Project Setup

## Folder structure

```
compliancegpt/
├── scraper/                     # Stage 1: pull PDFs from regulator sites
│   ├── irdai_scraper.py         #   ✅ built — plain HTTP + BeautifulSoup
│   ├── irdai_scraper_playwright.py  #   ✅ built — JS-rendered fallback
│   ├── scheduler.py             #   ✅ built — daily/weekly incremental crawl
│   ├── run_scraper.sh           #   ✅ built — cron wrapper
│   ├── crontab.example
│   └── requirements.txt
│
├── ingestion/                   # Stage 2-3: turn PDFs into retrievable chunks
│   ├── extraction/extract.py    #   ✅ PDF -> page-tagged text (PyMuPDF; OCR fallback needs Tesseract)
│   └── chunking/chunk.py        #   ✅ v2: cleaned, token-sized, section-aware chunks + metadata
│
├── embeddings/                  # Stage 4: text chunks -> vectors
│   └── embedder.py              #   ✅ sentence-transformers wrapper (snowflake-arctic-embed-m-v1.5)
│
├── vectorstore/                 # Stage 5: store + search vectors
│   └── load.py                  #   ✅ Qdrant (local embedded) loader + filtered search
│
├── rag/                         # Stage 6-8: retrieval + prompting + citations
│   ├── retriever.py             #   ✅ vector retrieval + dedupe + metadata filters
│   ├── prompt_templates.py      #   ✅ grounded-answer prompt with numbered sources
│   └── pipeline.py              #   ✅ query -> retrieve -> Claude -> cite (streaming)
│
├── api/                         # Stage 10: FastAPI backend
│   └── main.py                  #   ✅ /health /search /query /query/stream
│
├── frontend/                    # Stage 12: chat UI
│   └── app.py                   #   ✅ Streamlit chat UI (talks to the API)
│
├── config/                      # Shared settings loader (reads .env)
│
├── data/                        # All generated data — gitignored
│   ├── pdfs/                    #   raw downloaded PDFs, by category
│   │   ├── circulars/
│   │   ├── notifications/
│   │   └── ...
│   ├── processed/               #   extracted text (per category) + chunks/ + extraction_manifest.csv
│   ├── vectorstore/             #   Qdrant's on-disk index
│   ├── manifest.csv             #   scraper's document/version tracker
│   ├── run_log.jsonl            #   scheduler run history (created by scheduler.py)
│   └── compliancegpt.db         #   SQLite metadata DB (planned — not created yet)
│
├── scripts/                     # diagnostics: index coverage, embedder check, retrieval eval
├── tests/                       # ✅ pytest suite (30 unit tests)
│
├── requirements.txt             # full dependency list (all stages)
├── .env.example                 # copy to .env and fill in secrets
└── README.md
```

## Project status

**Last updated: 2026-12-07.** Legend: ✅ done · ⏳ in progress · ⬜ not started

**Working prototype: ~95% done.** Every stage from scraping to the chat UI is built, the full
index is loaded, and questions are answered end to end with a free local model (Ollama). What's
left for the prototype is a run with Claude (needs API credit) and a click-through of the UI.
**Answer quality** is the next focus (hybrid search, reranker, evaluation).
**Production readiness: ~30%.** See "Pending" below.

### Done

| Stage | Status | Detail |
|---|---|---|
| 1. Scraper | ✅ | 1,361 PDFs across 8 IRDAI categories; incremental (hash/version manifest); scheduler + cron wrapper |
| 2. Extraction | ✅ | 1,236 documents fully extracted, 32 partly (some scanned pages), 79 failed (scanned, no text layer — need OCR) |
| 3. Chunking (v2) | ✅ | 1,267 documents → 17,974 chunks, all within the embedding model's 512-token limit (v1 lost 41% of text to truncation); Hindi/garbage/headers removed; section labels; dedupe hashes |
| 4. Embedding model | ✅ | `snowflake-arctic-embed-m-v1.5`, picked by a 30-question retrieval test (hit@5 0.97, MRR 0.864) over bge-small/base |
| 5. Vector store | ✅ | Qdrant collection `irdai_chunks_v2`: all 8 categories, 16,272 chunks (1,702 duplicates skipped). Min-score threshold recalibrated for the new model (0.42) |
| 6. Retriever | ✅ | Vector search, category / binding-only filters, over-fetch + dedupe, minimum score |
| 7. Prompt + pipeline | ✅ | Answers only from sources with `[n]` citations, streaming. Two providers (`LLM_PROVIDER`): Claude Opus 5.5 (refusal fallback, prompt caching) or a local Ollama model (default `gemma3:4b`, free; ~1.5 min per answer on this laptop's CPU) |
| 8. API | ✅ | FastAPI: `/health`, `/categories`, `/search`, `/query`, `/query/stream` |
| 9. Chat UI | ✅ | Streamlit: filters, streaming answers, sources with PDF links |
| 10. Tests | ✅ | 34 pytest unit tests (chunking, retriever, prompts, pipeline incl. Ollama, API); retrieval eval script |

### Pending

| # | Task | Priority | Notes |
|---|---|---|---|
| 1 | End-to-end run with Claude | High | Needs `ANTHROPIC_API_KEY` + API credit (pay-as-you-go, ~$0.025/question on Opus 5.5) or company access via AWS Bedrock / Google Vertex / Azure. Works today with Ollama |
| 2 | Check the chat UI in a browser | High | ⏳ Loads in the browser and reaches the API; next: ask questions through it and check answers/citations |
| 3 | Hybrid search (vector + keyword) | High | Confirmed needed: searching a circular number (`IRDAI/HLT/GDL/CIR/122/07/2019`) doesn't find it |
| 4 | Reranker | High | Some questions rank penalty orders above the governing regulation (e.g. corporate agent tie-ups) |
| 5 | Answer-quality evaluation | Medium | ⏳ RAGAS eval runs (`scripts/eval_ragas.py`, 3 questions, gemma3:4b judge). Next: more questions, fix outdated reference answers, a stronger judge (local 4B judge is slow and noisy) |
| 6 | OCR for scanned PDFs | Medium | 79 failed + 32 partial documents; install Tesseract, re-run extraction with `--ocr-fallback` |
| 7 | Superseded versions + date filter | Medium | Old versions of updated documents stay in the index; dates are `DD-MM-YYYY` strings, not filterable |
| 8 | One-command pipeline | Medium | Scrape → extract → chunk → load for new documents, scheduled |
| 9 | Qdrant server (Docker) | Low (prototype) / High (production) | Local mode allows only one process; set `QDRANT_URL` once a server runs |
| 10 | `/upload` and `/scrape` endpoints | Low | Upload a PDF to ask about it; trigger a crawl from the API |
| 11 | Metadata DB | Low | SQLite configured but unused; CSV manifests do the job today — build or remove |
| 12 | Clean-up | Low | Delete unused `ingestion/chunking/venv/` and `.venv/`, old v1 index (`irdai_documents`) and `data/processed/chunks_v1_backup/` |

### Progress log

- **2026-12-25** — Code pushed to GitHub (`shravishinde2143/ComplianceGPT`, branch `main`). Not in
  the repo, by `.gitignore`: `.env`, virtualenvs, and generated data (PDFs, extracted text, chunks,
  Qdrant index, manifests, eval cache); rebuild them with the setup steps below.

- **2026-12-07** — Fixed the app failing to start: `venv` had been re-created with Python 3.13
  while every installed package was built for 3.14 (`No module named
  'pydantic_core._pydantic_core'`). Repointed it with `py -3.14 -m venv venv` (packages kept).
  API and UI start again via `scripts\start_app.ps1`; `/health` reports 16,272 chunks.

- **2026-11-28** — First RAGAS run (`scripts/eval_ragas.py`, gemma3:4b answering + judging, 3
  questions): faithfulness 0.92 (2/3 scored), answer relevancy 0.83 (2/3), context precision 0.55,
  context recall 1.00. Fixed the script: scores against full chunk text instead of 400-char
  excerpts, ragas 0.2 column names, judge `num_ctx=8192`, one job at a time, cached answers in
  `data/ragas_answers.json`. Q3's judge calls timed out (900 s); the 4B judge is a bottleneck.

- **2026-10-15** — Fixed the chat UI failing to load answers: port 8000 was taken by another local
  app. The API now runs on `API_PORT` from `.env` (default 8010, localhost only) and the UI reads the
  same setting; the UI now says when a different app answers on that port. Added
  `scripts/start_app.ps1` to start the API and UI in their own windows.
- **2026-10-14** — Added a local LLM option: `LLM_PROVIDER=ollama` answers with a model running in
  Ollama (default `gemma3:4b`) — free and fully local. Verified end to end on the real index
  (correct "30 days" free-look answer with citations; ~1.5 min per answer on CPU). Small-model
  answers are weaker on harder questions, as expected. `/health` and the UI show which model answers.
  34 tests passing.
- **2026-10-08 (evening)** — Vector store fully loaded (16,272 chunks, arctic-embed-m). Recalibrated
  `RAG_MIN_SCORE` to 0.42 for the new model. Search check found two answer-quality gaps: exact
  reference numbers aren't matched, and penalty orders sometimes outrank regulations.
- **2026-10-08** — Chunking v2 (token-sized, cleaned, deduped). Embedding model test; switched to
  arctic-embed-m-v1.5. Started full re-embed into `irdai_chunks_v2`. Added 30 unit tests,
  `scripts/` diagnostics and retrieval eval; settings wired to `.env`.
- **2026-10-07** — Installed dependencies (fixed `requirements.txt`: Qdrant, not Chroma). Built
  RAG pipeline, FastAPI backend and Streamlit UI. Loaded v1 chunks with bge-large.
- **2026-09-28** — Scraper working; extraction and v1 chunking done.

## Setup

### 1. Clone / unzip the project, then create a virtual environment

```bash
cd compliancegpt
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium       # only needed for the JS-rendered scraper fallback
```

If you're on Linux and plan to use OCR for scanned PDFs later:
```bash
sudo apt-get install tesseract-ocr
```

### 3. Configure environment variables

```bash
cp .env.example .env              # Windows PowerShell: Copy-Item .env.example .env
```

Then choose who writes the answers, in `.env`:

- **Claude (best quality):** `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY=sk-ant-...`
  (create a key at console.anthropic.com → API Keys; the API is pay-as-you-go credit, separate
  from a claude.ai subscription).
- **Local model, free:** `LLM_PROVIDER=ollama`. Install [Ollama](https://ollama.com), then
  `ollama pull gemma3:4b` (or set `OLLAMA_MODEL` to another model you've pulled). Answers stay on
  your machine but are slower and less reliable than Claude's — good for trying the app, not for
  judging answer quality.

### 4. Build the index (scrape → extract → chunk → embed)

```bash
python scraper/irdai_scraper.py --category circulars           # see scraper/README.md
python ingestion/extraction/extract.py --category circulars
python ingestion/chunking/chunk.py --category circulars
python vectorstore/load.py --category circulars                # slow on CPU; resumable
python vectorstore/load.py --category all                      # or every category in one go
```

Repeat for each category: `acts`, `circulars`, `consolidated_gazette_notified_regulations`,
`guidelines`, `notifications`, `rules`, `updated_regulations`, `warnings-and-penalties`.

**Chunking (v2)** sizes chunks in the embedding model's own tokens (400 + 60 overlap, so a chunk
plus its "title | section" header fits BGE's 512-token limit). Before splitting it strips
page headers/footers and page numbers, Hindi lines (the English text is in the same bilingual
PDF), and legacy-font/OCR garbage. Each chunk carries its pages, its clause/annexure label and
a `text_hash` that the loader uses to skip duplicate text. See the docstring in
`ingestion/chunking/chunk.py` for the reasoning.

> **Windows tip:** a loader started in the background gets throttled to about one CPU core.
> Run it in a visible terminal, or raise its priority in Task Manager.

### 5. Ask questions

From the command line:

```bash
python rag/pipeline.py "What is the free look period for life insurance policies?"
python rag/pipeline.py "KYC requirements" --category circulars --binding-only
```

Or run the API and the chat UI. On Windows, one command opens both in their own windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_app.ps1
```

Or start them yourself in two terminals, from the project root:

```bash
python api/main.py                        # API on API_PORT from .env (default 8010); docs at /docs
streamlit run frontend/app.py             # chat UI at http://localhost:8501
```

The chat UI finds the API through the same `API_PORT` setting. If another app already uses that
port, the UI says so — pick a free port in `.env` and restart both.

**Only one process can open the local Qdrant index at a time.** Stop any running
`vectorstore/load.py` before starting the API, and don't run `pipeline.py` from the
command line while the API is up. The chat UI goes through the API, so it doesn't
open the index itself.

Model and retrieval settings live in `.env`: `LLM_PROVIDER`, `CLAUDE_MODEL` (default
`claude-opus-5-5`), `CLAUDE_EFFORT`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_TOP_K` (sources
given to the local model; default 5), `RAG_TOP_K` (sources given to Claude; default 8),
`RAG_MIN_SCORE`.

## Testing

```bash
pytest tests/
```

(Diagnostic scripts live in `scripts/`, e.g.
`python scripts/check_all_categories_vectorstore.py` reports how much of each category is loaded.)
