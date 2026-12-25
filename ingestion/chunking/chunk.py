"""
ComplianceGPT — Chunking (v2)
===============================

Stage 3 of the pipeline: split extracted document text (from
ingestion/extraction/extract.py output) into retrievable chunks.

WHY v2 — SIZE CHUNKS IN THE EMBEDDING MODEL'S TOKENS:
v1 sized chunks at 3,200 characters, assuming ~4 chars/token. On this
corpus the BGE tokenizer averages far fewer chars per token (legal
citations, numbers, OCR noise, Hindi), so the median v1 chunk was ~620
tokens and 70% of chunks exceeded BGE's 512-token input limit. Everything
past token 512 is silently dropped by the embedder — 42% of the corpus
text was never searchable. v2 measures chunk size with the embedding
model's own tokenizer, leaving room for the contextual header (below).

PIPELINE PER DOCUMENT:
1. CLEAN PAGES
   - Strip page furniture: lines repeated at the top/bottom of most pages
     (letterheads, "THE GAZETTE OF INDIA", addresses) and page-number
     lines ("Page 3 of 12", "- 4 -"). Only edge lines are considered, so
     a word like "Decision:" that legitimately repeats in the body stays.
   - Drop Hindi lines. IRDAI publishes bilingual PDFs with the English
     text alongside; the embedding model is English-only, so Hindi lines
     only add noise and embedding time. Devanagari fragments inside an
     English line (bilingual titles) are removed, the English kept.
   - Drop legacy-font garbage: Hindi typed in pre-Unicode fonts (Kruti
     Dev etc.) extracts as Latin-looking noise ("Hkkjr dk jkti=k",
     "~%~~"), and badly scanned pages OCR into similar junk. Detected by
     the share of unusual characters, and by how few of a line's words
     exist in the embedding model's English vocabulary.
2. SPLIT with RecursiveCharacterTextSplitter, separators tuned for
   regulatory text (largest structural break first):
     Annexure/Schedule/Appendix headers -> numbered clauses -> paragraphs
     -> lines -> sentences -> words
   so a chunk is only cut mid-sentence as a last resort.
   Chunks left with little real text (e.g. only the clause numbers that
   survived Hindi removal) are dropped.
3. MAP each chunk back to its page number(s) via character offsets, for
   citations like "Page 4".
4. LABEL each chunk with its section: the clause number it starts with,
   or else the nearest preceding dotted clause ("4.2") / Annexure /
   Chapter heading — so a chunk from the middle of clause 4.2 still
   cites "Clause 4.2".
5. HASH the normalized text (`text_hash`) so the loader can skip exact
   duplicates (the same annexure or regulation text published in several
   documents).

CONTEXTUAL HEADER:
A chunk like "The insurer shall refund the premium within 15 days" says
nothing about which regulation it comes from. embedding_text() prefixes
the document title and section label before embedding, which measurably
helps retrieval on this kind of text. The header is only used for the
vector; the stored `text` is the clean passage shown to the LLM.

Usage:
    python chunk.py --category circulars
    python chunk.py --category circulars --force
"""

import argparse
import hashlib
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("chunker")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"

CHUNKER_VERSION = "v2"

# --- Tunable chunking parameters (in embedding-model tokens) --------------
CHUNK_SIZE_TOKENS = 400      # + header (<= ~60) + 2 special tokens stays
                             # under BGE's 512-token limit
CHUNK_OVERLAP_TOKENS = 60    # ~15% — keeps a sentence that straddles a
                             # boundary retrievable from either side
MIN_CHUNK_WORDS = 12         # drop scraps ("Yours faithfully,") and number-
                             # only leftovers, unless it's the only chunk
MIN_ALPHA_WORD_SHARE = 0.4   # share of a chunk's tokens that must be words
MAX_HEADER_TITLE_CHARS = 160
# ---------------------------------------------------------------------------

# Matches the start of a numbered clause like "3.2 ", "3.2.1 ", or the
# top-level form "1. " (a bare number followed by a period) — both are
# common in IRDAI circulars, regulations, and guidelines.
CLAUSE_PATTERN = re.compile(r"(?m)^(\d{1,2}(?:\.\d{1,2}){0,3})\.?[ \t]+\S")

# Matches "Annexure A", "Schedule I", etc. — major section headers.
MAJOR_SECTION_PATTERN = re.compile(
    r"(?m)^((?:Annexure|Schedule|Appendix)\s*[-:]?\s*[A-Z0-9]+)", re.IGNORECASE
)

# Headings that are safe to carry forward to later chunks. Only dotted
# clause numbers ("4.2 Disclosure") qualify — bare "1. " is too often a
# list item inside a clause to be trusted as the section of later text.
CARRY_FORWARD_PATTERN = re.compile(
    r"(?m)^(?:(\d{1,2}(?:\.\d{1,2}){1,3})\.?[ \t]+[A-Z(]"
    r"|((?:Annexure|Schedule|Appendix|Chapter)\s*[-:]?\s*[A-Z0-9IVXL]+)\b)",
    re.IGNORECASE,
)

SEPARATORS = [
    r"\n\n(?:Annexure|Schedule|Appendix)\s*[-:]?\s*[A-Z0-9]+",  # major sections
    r"\n\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+\S",                      # numbered clauses (top-level "1. " and sub "3.2 ")
    "\n\n",   # paragraphs
    "\n",     # lines
    ". ",     # sentences
    " ",      # words (last resort)
    "",
]

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_RUN = re.compile(r"[\u0900-\u097F]+(?:[\s/|,:-]*[\u0900-\u097F]+)*")
# Residue Hindi fonts leave behind once Devanagari is removed: Latin
# Extended letters and spacing/combining modifiers ("ʿ / Background").
FONT_RESIDUE = re.compile(r"[\u0100-\u036F]")
ALPHA_WORD = re.compile(r"[A-Za-z]{3,}")
# A line holding only a list marker — clause number, roman numeral, single
# letter ("5.", "XII", "(iii)", "a)") — or only punctuation/control chars.
BARE_NUMBER_LINE = re.compile(r"^\W*(?:\d{1,3}|[IVXLCivxlc]{1,6}|[A-Za-z])?\W*$")
# Characters normal English regulatory text is made of; legacy-font Hindi
# extracts as text with a high share of characters outside this set.
NORMAL_CHARS = re.compile(r"[A-Za-z0-9\s.,;:()\[\]'\"/&%₹\-–—_|*+=#@!?’‘“”•<>$]")
PAGE_NUMBER_LINE = re.compile(r"^\W*(?:page\s*)?#(?:\s*(?:of|/)\s*#)?\W*$", re.IGNORECASE)
EDGE_LINES = 3  # how many lines at the top and bottom of a page count as header/footer
# A line seen at a page edge on this share of pages is page furniture.
# Below 0.5 because Gazette headers alternate English/Hindi page by page.
REPEATED_EDGE_SHARE = 0.4


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    char_count: int
    token_count: int
    page_numbers: list       # pages this chunk spans, e.g. [3] or [3, 4]
    section_label: str       # e.g. "Clause 3.2" or "Annexure A", "" if none detected
    text_hash: str           # of normalized text — for cross-document dedupe
    # Document-level metadata, duplicated onto every chunk so the vector
    # store / retriever never needs a separate join back to the source doc.
    title: str
    reference_no: str
    date: str
    category: str
    binding_status: str
    pdf_url: str
    version: str
    chunker_version: str = CHUNKER_VERSION


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_tokenizer():
    """The embedding model's tokenizer (the BGE and Arctic-embed models share one)."""
    from transformers import AutoTokenizer
    from config.settings import settings
    return AutoTokenizer.from_pretrained(settings.embedding_model)


@lru_cache(maxsize=1)
def get_vocab() -> frozenset[str]:
    # tokenizer.vocab rebuilds a 30k-entry dict on every access — cache it.
    return frozenset(get_tokenizer().get_vocab())


def count_tokens(text: str) -> int:
    return len(get_tokenizer().tokenize(text))


# ---------------------------------------------------------------------------
# Page cleaning
# ---------------------------------------------------------------------------

def _normalize_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def find_repeated_edge_lines(pages: list[dict]) -> set[str]:
    """
    Normalized lines that appear in the top/bottom EDGE_LINES lines of at
    least REPEATED_EDGE_SHARE of pages — letterheads, running headers, footers.
    """
    if len(pages) < 3:
        return set()
    counts: Counter = Counter()
    for page in pages:
        lines = [l for l in page["text"].split("\n") if l.strip()]
        edges = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
        counts.update({_normalize_line(l) for l in edges})
    threshold = max(3, len(pages) * REPEATED_EDGE_SHARE)
    return {line for line, n in counts.items() if n >= threshold}


def is_hindi_line(line: str) -> bool:
    letters = [ch for ch in line if ch.isalpha()]
    if not letters:
        return False
    return sum(1 for ch in letters if DEVANAGARI.match(ch)) / len(letters) >= 0.5


def is_garbled_line(line: str) -> bool:
    stripped = line.strip()
    if len(stripped) < 4:
        return False
    if stripped.count("~") >= 2 or "�" in stripped:
        return True
    if len(NORMAL_CHARS.findall(stripped)) / len(stripped) < 0.85:
        return True
    # Legacy-font Hindi and OCR junk are mostly made of "words" that aren't
    # English. ALL-CAPS acronyms are left out of the test so reference
    # numbers ("IRDAI/HLT/GDL/CIR/122") survive; legacy-font words are
    # mixed case ("Hkkjr", "jkti=k"). Needs 4+ words so short lines of
    # names survive too.
    words = [w for w in ALPHA_WORD.findall(stripped) if not w.isupper()]
    if len(words) >= 4:
        vocab = get_vocab()
        known = sum(1 for w in words if w.lower() in vocab)
        if known / len(words) < 0.3:
            return True
    return False


def has_enough_text(text: str) -> bool:
    tokens = text.split()
    words = [t for t in tokens if ALPHA_WORD.search(t)]
    return len(words) >= MIN_CHUNK_WORDS and len(words) / max(1, len(tokens)) >= MIN_ALPHA_WORD_SHARE


def drop_bare_number_runs(lines: list[str]) -> list[str]:
    """
    Remove runs of 2+ consecutive bare-number lines. Bilingual pages leave
    these behind once the Hindi beside them is removed ("5.\n5.\n6.\n6.").
    A single numbered line (a clause number on its own line) is kept.
    """
    nonblank = [i for i, l in enumerate(lines) if l.strip()]
    bare = {i for i in nonblank if BARE_NUMBER_LINE.match(lines[i])}
    drop = set()
    for a, b in zip(nonblank, nonblank[1:]):
        if a in bare and b in bare:
            drop.update((a, b))
    return [l for i, l in enumerate(lines) if i not in drop]


def clean_page_text(text: str, repeated_edge_lines: set[str]) -> str:
    lines = text.split("\n")
    nonblank = [i for i, l in enumerate(lines) if l.strip()]
    edge_idx = set(nonblank[:EDGE_LINES] + nonblank[-EDGE_LINES:])

    kept = []
    for i, line in enumerate(lines):
        if not line.strip():
            kept.append("")
            continue
        if i in edge_idx:
            norm = _normalize_line(line)
            if norm in repeated_edge_lines or PAGE_NUMBER_LINE.match(norm):
                continue
        if is_hindi_line(line):
            continue
        line = DEVANAGARI_RUN.sub("", line)  # bilingual line: keep the English part
        line = FONT_RESIDUE.sub("", line)
        if not line.strip() or is_garbled_line(line):
            continue
        kept.append(line.rstrip())

    cleaned = "\n".join(drop_bare_number_runs(kept))
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Offsets, pages, section labels
# ---------------------------------------------------------------------------

def build_offset_to_page_map(pages: list[dict]) -> tuple[str, list[tuple[int, int, int]]]:
    """
    Concatenate a document's pages into one string (joined by a page-break
    marker), and return a list of (start_offset, end_offset, page_number)
    ranges so any character offset in the joined text can be mapped back
    to its source page.
    """
    joined_parts = []
    ranges = []
    offset = 0
    for page in pages:
        text = page["text"]
        start = offset
        joined_parts.append(text)
        offset += len(text)
        ranges.append((start, offset, page["page_number"]))
        # Add a small separator between pages so clause detection doesn't
        # accidentally merge the last word of one page with the first
        # word of the next.
        joined_parts.append("\n\n")
        offset += 2

    return "".join(joined_parts), ranges


def pages_for_offset_range(start: int, end: int, ranges: list[tuple[int, int, int]]) -> list[int]:
    """Which page number(s) does the [start, end) character range overlap?"""
    if not ranges:
        return []
    pages = [page_num for range_start, range_end, page_num in ranges
             if start < range_end and end > range_start]
    return pages or [ranges[0][2]]


def detect_section_label(chunk_text: str) -> str:
    """Look at the start of a chunk for a clause number or major section header."""
    clause_match = CLAUSE_PATTERN.match(chunk_text.strip())
    if clause_match:
        return f"Clause {clause_match.group(1)}"
    section_match = MAJOR_SECTION_PATTERN.match(chunk_text.strip())
    if section_match:
        return section_match.group(1).strip()
    return ""


def find_headings(full_text: str) -> list[tuple[int, str]]:
    """(offset, label) of every carry-forward heading, in document order."""
    headings = []
    for m in CARRY_FORWARD_PATTERN.finditer(full_text):
        label = f"Clause {m.group(1)}" if m.group(1) else m.group(2).strip()
        headings.append((m.start(), label))
    return headings


def section_label_at(offset: int, chunk_text: str, headings: list[tuple[int, str]]) -> str:
    label = detect_section_label(chunk_text)
    if label:
        return label
    preceding = [lbl for pos, lbl in headings if pos <= offset]
    return preceding[-1] if preceding else ""


def text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def embedding_text(chunk: dict) -> str:
    """Text actually embedded: a short contextual header + the chunk text."""
    header = chunk.get("title", "").strip()[:MAX_HEADER_TITLE_CHARS]
    if chunk.get("section_label"):
        header = f"{header} | {chunk['section_label']}" if header else chunk["section_label"]
    return f"{header}\n\n{chunk['text']}" if header else chunk["text"]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_tokenizer(),
        separators=SEPARATORS,
        is_separator_regex=True,
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        keep_separator="start",  # keep clause numbers attached to their own chunk
    )


def chunk_document(doc_json: dict) -> list[Chunk]:
    raw_pages = doc_json.get("pages", [])
    if not raw_pages:
        return []

    repeated = find_repeated_edge_lines(raw_pages)
    pages = [
        {"page_number": p["page_number"], "text": clean_page_text(p["text"], repeated)}
        for p in raw_pages
    ]
    pages = [p for p in pages if p["text"]]
    if not pages:
        return []

    full_text, offset_ranges = build_offset_to_page_map(pages)
    headings = find_headings(full_text)
    raw_chunks = get_splitter().split_text(full_text)

    # The splitter doesn't return offsets. Chunks come back in document
    # order and each starts after the previous one's start, so searching
    # forward from there finds the right occurrence even when the same
    # text repeats elsewhere in the document.
    located = []
    prev_start = -1
    for chunk_text in raw_chunks:
        start = full_text.find(chunk_text, prev_start + 1)
        if start == -1:
            start = full_text.find(chunk_text[:50], prev_start + 1)
        if start == -1:
            start = max(prev_start, 0)
        prev_start = start
        located.append((start, chunk_text.strip()))

    if len(located) > 1:
        located = [(s, t) for s, t in located if has_enough_text(t)] or located[:1]

    chunks: list[Chunk] = []
    for i, (start, chunk_text) in enumerate(located):
        chunks.append(Chunk(
            chunk_id=f"{doc_json['doc_id']}_c{i:04d}",
            doc_id=doc_json["doc_id"],
            chunk_index=i,
            text=chunk_text,
            char_count=len(chunk_text),
            token_count=count_tokens(chunk_text),
            page_numbers=pages_for_offset_range(start, start + len(chunk_text), offset_ranges),
            section_label=section_label_at(start, chunk_text, headings),
            text_hash=text_hash(chunk_text),
            title=doc_json["title"],
            reference_no=doc_json["reference_no"],
            date=doc_json["date"],
            category=doc_json["category"],
            binding_status=doc_json.get("binding_status", "informational"),
            pdf_url=doc_json["pdf_url"],
            version=doc_json["version"],
        ))

    return chunks


def process_category(category: str, force: bool) -> dict:
    src_dir = PROCESSED_DIR / category
    if not src_dir.exists():
        raise FileNotFoundError(
            f"{src_dir} not found — run extraction for this category first."
        )

    out_dir = CHUNKS_DIR / category
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"documents_chunked": 0, "documents_skipped": 0, "documents_empty": 0, "total_chunks": 0}

    for doc_path in sorted(src_dir.glob("*.json")):
        doc_json = json.loads(doc_path.read_text(encoding="utf-8"))

        if doc_json.get("status") == "failed":
            log.info("Skipping failed extraction: %s", doc_json.get("title", doc_path.name))
            stats["documents_skipped"] += 1
            continue

        out_path = out_dir / f"{doc_json['doc_id']}_chunks.json"
        if out_path.exists() and not force:
            stats["documents_skipped"] += 1
            continue

        chunks = chunk_document(doc_json)
        if not chunks:
            # Typically a Hindi-only or fully garbled document. Remove any
            # chunks a previous run wrote so the index doesn't keep them.
            log.warning("No usable text after cleaning: %s", doc_json.get("title", doc_path.name)[:70])
            out_path.unlink(missing_ok=True)
            stats["documents_empty"] += 1
            continue

        out_path.write_text(
            json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info("Chunked '%s' -> %d chunks", doc_json["title"][:60], len(chunks))
        stats["documents_chunked"] += 1
        stats["total_chunks"] += len(chunks)

    log.info(
        "Done [%s]. documents_chunked=%d skipped=%d empty=%d total_chunks=%d. Output: %s",
        category, stats["documents_chunked"], stats["documents_skipped"],
        stats["documents_empty"], stats["total_chunks"], out_dir,
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description="Chunk extracted IRDAI documents")
    parser.add_argument("--category", required=True, help="Category name matching data/processed/<category>/")
    parser.add_argument("--force", action="store_true", help="Re-chunk even if already processed")
    args = parser.parse_args()
    process_category(args.category, args.force)


if __name__ == "__main__":
    main()
