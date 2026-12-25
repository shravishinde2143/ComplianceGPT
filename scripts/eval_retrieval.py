"""
Retrieval quality check: how well do embedding models find the right document
for 30 realistic compliance questions, using ComplianceGPT's own chunks?

Used to pick the embedding model (results in embeddings/embedder.py). Re-run
it after changing chunking or the embedding model to see whether retrieval
improved. Embeds ~1,550 chunks per model, so expect minutes per model on CPU.

Each question lists a regex over document titles; any chunk from a matching
document counts as a hit (document-level relevance). The search pool is the
chunks of all relevant documents (capped per document) plus random distractor
chunks, identical for every model.
Metrics: hit@1, hit@5, MRR@10.

Usage (from the project root):
    python scripts/eval_retrieval.py                       # the configured model
    python scripts/eval_retrieval.py BAAI/bge-base-en-v1.5 BAAI/bge-small-en-v1.5
"""
import json, random, re, sys, time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from sentence_transformers import SentenceTransformer
from config.settings import settings
from embeddings.embedder import query_prefix
from ingestion.chunking.chunk import embedding_text

MODELS = sys.argv[1:] or [settings.embedding_model]

QUESTIONS = [
    ("What is the free look period for a life insurance policy and how is the premium refunded?",
     r"Policyholders' interests|Saral|Standard Individual|Standardization of General Terms"),
    ("Within how many days must an insurer resolve a policyholder grievance?",
     r"Policyholders' interests|Handling of Complaints|Grievance"),
    ("What records must insurers keep for anti-money laundering compliance and for how long?",
     r"AML|Money Laundering|KYC"),
    ("Can Aadhaar be accepted as an identity document for customer due diligence?",
     r"Aadhaar|KYC|AML|Money Laundering"),
    ("How quickly must an insurer report a cyber attack to the regulator?",
     r"Cyber"),
    ("How many independent directors must sit on an insurer's board?",
     r"Corporate Governance"),
    ("What is the overall limit on expenses of management, including commission, for life insurers?",
     r"Expenses of Management|commission"),
    ("What happens to policyholder money that remains unclaimed for more than ten years?",
     r"Unclaimed"),
    ("What practical training must a surveyor and loss assessor complete before getting a licence?",
     r"Surveyor"),
    ("What third party premium applies to e-rickshaws and e-carts?",
     r"Motor Third Party|e-rickshaw|e-carts"),
    ("Can a health insurance customer switch to another insurer without losing waiting period credit?",
     r"Portability|Migration"),
    ("Which core functions is an insurer not allowed to outsource?",
     r"Outsourcing"),
    ("Is it mandatory for insurers to issue policies in electronic form?",
     r"Electronic Polic|e-Insurance|Repositor"),
    ("What rules apply to benefit illustrations shown in life insurance advertisements?",
     r"Advertisement"),
    ("What is the insurance electronic marketplace and who may participate in it?",
     r"Bima Sugam"),
    ("What fee is payable for registering a change of nominee on a policy?",
     r"nomination"),
    ("What are the features of the standard immediate annuity product?",
     r"Saral Pension|Annuity"),
    ("Which products can be sold through micro insurance agents?",
     r"Micro Insurance"),
    ("What can an online insurance comparison website display and how is it paid?",
     r"Web Aggregator"),
    ("What qualifications and training does a point of sales person need?",
     r"Point of Sales|POS"),
    ("What is the minimum paid-up capital to register a new life insurance company?",
     r"Registration|Capital Structure|Indian Insurance Compan"),
    ("What are the exposure limits for an insurer's investment in a single investee company?",
     r"Investment"),
    ("For what violations has IRDAI levied penalties under Section 102 of the Insurance Act?",
     r"Levy of penalty|Section 102|penalty"),
    ("Which periodic returns must insurers file with IRDAI and by when?",
     r"Submission of Returns|Returns"),
    ("How fast must a health insurer decide a cashless authorisation request from a hospital?",
     r"cashless|Policyholders' interests|Health Insurance Business"),
    ("What does the Insurance Act say about nomination by a policyholder?",
     r"Insurance Act|Insurance Laws"),
    ("Which exclusions are insurers allowed to use in health insurance contracts?",
     r"Standardization of Exclusions|Standardization in Health|Exclusions"),
    ("Can a corporate agent tie up with more than one life insurer?",
     r"Corporate Agen"),
    ("What solvency margin must an insurer maintain?",
     r"Solvency"),
    ("Is an agent allowed to share his commission with the customer as a rebate?",
     r"Insurance Act|Insurance Laws|Rebate|commission"),
]

CAP_PER_DOC = 40
DISTRACTORS = 450

random.seed(0)
files = sorted((PROJECT_ROOT / "data" / "processed" / "chunks").glob("*/*_chunks.json"))
docs = {}
for f in files:
    chunks = json.load(open(f, encoding="utf-8"))
    docs[chunks[0]["doc_id"]] = chunks

gold = []
pool_ids = set()
for q, pattern in QUESTIONS:
    rx = re.compile(pattern, re.IGNORECASE)
    ids = {d for d, ch in docs.items() if rx.search(ch[0]["title"])}
    assert ids, f"no gold doc for: {q}"
    gold.append(ids)
    for d in sorted(ids):  # sorted: set order varies between runs
        ch = docs[d]
        sample = ch if len(ch) <= CAP_PER_DOC else random.sample(ch, CAP_PER_DOC)
        pool_ids.update(c["chunk_id"] for c in sample)

# The gold docs of broad patterns (penalties, investment, returns) can be many;
# cap the gold pool at ~1,100 chunks so the run stays under an hour.
by_id = {c["chunk_id"]: c for ch in docs.values() for c in ch}
pool_ids = sorted(pool_ids)
random.shuffle(pool_ids)
pool_ids = set(pool_ids[:1100])
others = [cid for cid in by_id if cid not in pool_ids]
pool_ids |= set(random.sample(others, DISTRACTORS))
pool = [by_id[cid] for cid in sorted(pool_ids)]
# Gold docs must still be represented after capping.
present = {c["doc_id"] for c in pool}
gold = [g & present for g in gold]
assert all(gold), "a question lost all of its gold documents to the cap"
print(f"pool: {len(pool)} chunks from {len(present)} docs; questions: {len(QUESTIONS)}", flush=True)

texts = [embedding_text(c) for c in pool]
pool_docs = np.array([c["doc_id"] for c in pool])

for name in MODELS:
    m = SentenceTransformer(name)
    m.max_seq_length = 512
    t = time.time()
    P = m.encode(texts, batch_size=16, normalize_embeddings=True)
    Q = m.encode([query_prefix(name) + q for q, _ in QUESTIONS], normalize_embeddings=True)
    elapsed = time.time() - t
    hit1 = hit5 = hit10 = mrr = 0.0
    recall1 = recall5 = recall10 = 0.0
    context_precision = 0.0
    context_recall = 0.0
    misses = []
    for qi, g in enumerate(gold):
        gold_chunk_ids = {
            c["chunk_id"] for c in pool
            if c["doc_id"] in g
        }
        order = np.argsort(-(P @ Q[qi]))[:10]
        ranks = [r for r, idx in enumerate(order)
                 if pool_docs[idx] in g]

        if ranks:
            hit1 += ranks[0] == 0
            hit5 += ranks[0] < 5
            hit10 += ranks[0] < 10
            mrr += 1 / (ranks[0] + 1)

        retrieved_ids = [pool[int(idx)]["chunk_id"] for idx in order]

        for k in (1, 5, 10):
            relevant_at_k = {
                cid for cid in retrieved_ids[:k]
                if cid in gold_chunk_ids
            }
            recall = len(relevant_at_k) / len(gold_chunk_ids) if gold_chunk_ids else 0.0
            if k == 1:
                recall1 += recall
            elif k == 5:
                recall5 += recall
            else:
                recall10 += recall

        precision_at_10 = sum(
            1 for cid in retrieved_ids[:10]
            if cid in gold_chunk_ids
        ) / len(retrieved_ids[:10])
        context_precision += precision_at_10
        context_recall += len({
            cid for cid in retrieved_ids[:10]
            if cid in gold_chunk_ids
        }) / len(gold_chunk_ids) if gold_chunk_ids else 0.0

        if not ranks or ranks[0] >= 5:
            misses.append(qi + 1)

    n = len(QUESTIONS)
    print(f"{name}: hit@1={hit1 / n:.2f} hit@5={hit5 / n:.2f} "
          f"hit@10={hit10 / n:.2f} MRR@10={mrr / n:.3f} "
          f"Recall@1={recall1 / n:.3f} Recall@5={recall5 / n:.3f} "
          f"Recall@10={recall10 / n:.3f} "
          f"ContextPrecision@10={context_precision / n:.3f} "
          f"ContextRecall@10={context_recall / n:.3f} "
          f"({elapsed / 60:.1f} min) misses@5={misses}", flush=True)
