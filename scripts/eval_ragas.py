"""
Run a RAGAS evaluation of the RAG pipeline against the running ComplianceGPT API.

Metrics (judged by a local Ollama model):
  faithfulness       is every claim in the answer supported by the retrieved contexts?
  answer_relevancy   does the answer address the question?
  context_precision  are the relevant contexts ranked near the top?
  context_recall     do the contexts contain what the reference answer needs?

Contexts: the API returns only a 400-char excerpt per source, but the LLM saw
the full chunk. Each excerpt is mapped back to its full chunk text from
data/processed/chunks so the judge scores against what the model actually saw.

Answers are cached in data/ragas_answers.json; pass --regenerate to ask the
API again (each answer takes ~1.5 min with the local model on CPU).

Usage (from the project root, API running, Ollama running):
    .venv-ragas\\Scripts\\python.exe scripts/eval_ragas.py
    .venv-ragas\\Scripts\\python.exe scripts/eval_ragas.py --regenerate
"""

import argparse
import json
import math
from pathlib import Path

import requests
from datasets import Dataset
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import RunConfig, evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_URL = "http://127.0.0.1:8010"
OLLAMA_URL = "http://localhost:11434"
JUDGE_MODEL = "gemma3:4b"
EMBED_MODEL = "nomic-embed-text"
ANSWERS_JSON = PROJECT_ROOT / "data" / "ragas_answers.json"
OUTPUT_CSV = PROJECT_ROOT / "data" / "ragas_results.csv"
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

EVALUATION_SET = [
    {
        "question": "What is the free look period for life insurance policies?",
        "reference": "The free look period is 30 days for life insurance policies with a term of one year or more, starting from receipt of the policy document.",
    },
    {
        "question": "Within how many days must an insurer resolve a policyholder grievance?",
        "reference": "An insurer must resolve a policyholder grievance within 14 days, or within 30 days for certain complex cases as stated in the applicable regulation or master circular.",
    },
    {
        "question": "What is the free look period for individual health insurance policies?",
        "reference": "An individual health insurance policy generally has a free look period of at least 15 days from receipt of the policy document, subject to the applicable regulations.",
    },
]


def load_full_texts() -> dict[str, str]:
    """Map each chunk's first 400 chars (what the API returns) to its full text."""
    index = {}
    for f in (PROJECT_ROOT / "data" / "processed" / "chunks").glob("*/*_chunks.json"):
        for chunk in json.loads(f.read_text(encoding="utf-8")):
            text = chunk.get("text", "")
            index.setdefault(text[:400], text)
    return index


def run_pipeline(question: str) -> dict:
    response = requests.post(f"{API_URL}/query", json={"question": question, "top_k": 5}, timeout=900)
    response.raise_for_status()
    return response.json()


def generate_answers() -> list[dict]:
    rows = []
    for i, item in enumerate(EVALUATION_SET, start=1):
        print(f"[{i}/{len(EVALUATION_SET)}] asking: {item['question']}", flush=True)
        payload = run_pipeline(item["question"])
        rows.append({**item, "answer": payload.get("answer", ""), "sources": payload.get("sources", [])})
    ANSWERS_JSON.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true", help="ask the API again instead of using cached answers")
    args = parser.parse_args()

    if ANSWERS_JSON.exists() and not args.regenerate:
        print(f"Using cached answers from {ANSWERS_JSON.relative_to(PROJECT_ROOT)}")
        answered = json.loads(ANSWERS_JSON.read_text(encoding="utf-8"))
    else:
        answered = generate_answers()

    full_texts = load_full_texts()
    rows, unmatched = [], 0
    for item in answered:
        contexts = []
        for source in item["sources"]:
            excerpt = source.get("excerpt") or ""
            if not excerpt:
                continue
            full = full_texts.get(excerpt[:400])
            unmatched += full is None
            contexts.append(full or excerpt)
        rows.append({
            "user_input": item["question"],
            "response": item["answer"],
            "retrieved_contexts": contexts,
            "reference": item["reference"],
        })
    if unmatched:
        print(f"warning: {unmatched} source excerpt(s) not found in chunk files; using the 400-char excerpt")

    judge = ChatOllama(model=JUDGE_MODEL, base_url=OLLAMA_URL, temperature=0, num_ctx=8192)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)

    results = evaluate(
        dataset=Dataset.from_list(rows),
        metrics=METRICS,
        llm=judge,
        embeddings=embeddings,
        # One job at a time: a CPU-only Ollama queues parallel calls and they time out.
        run_config=RunConfig(max_workers=1, timeout=900, max_retries=2),
    )

    frame = results.to_pandas()
    frame.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("\nPer question:")
    names = [m.name for m in METRICS]
    for _, r in frame.iterrows():
        scores = "  ".join(f"{n}={r[n]:.2f}" if not math.isnan(r[n]) else f"{n}=NaN" for n in names)
        print(f"  {r['user_input'][:60]:<60}  {scores}")
    print("\nMean:")
    for n in names:
        print(f"  {n:<18} {frame[n].mean():.3f}  ({frame[n].notna().sum()}/{len(frame)} scored)")
    print(f"\nSaved detailed results to {OUTPUT_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
