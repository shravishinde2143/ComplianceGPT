"""
ComplianceGPT — PDF Text Extraction
=====================================

Stage 2 of the pipeline: turn downloaded PDFs (from scraper/manifest.csv)
into clean, page-tagged text ready for chunking.

WHY PAGE-LEVEL GRANULARITY MATTERS HERE:
Every extracted page keeps its page number attached. This is what lets a
later citation say "IRDAI Circular XYZ, Page 4" instead of just "some
circular" — accurate sourcing is the whole point of ComplianceGPT, so we
preserve this metadata from the very first extraction step rather than
trying to reconstruct it later from a flattened blob of text.

STRATEGY PER PAGE:
1. Try native text extraction (PyMuPDF / fitz) — fast, accurate, works for
   any digitally-generated PDF (which most circulars are).
2. If a page comes back near-empty, it's likely a scanned image (common
   for older circulars, signed orders, or annexures that are photographs
   of paper documents) — fall back to OCR (Tesseract via pytesseract).
3. Record which method was used per page, so downstream stages/humans can
   tell "this text is OCR'd, double-check it against the source PDF" from
   text that came from clean native extraction.

INCREMENTAL BY DESIGN:
Keeps its own extraction_manifest.csv, keyed by (pdf_url, version) from
the scraper's manifest.csv. Re-running only extracts PDFs that are new or
whose version changed — same incremental philosophy as the scraper.

Usage:
    python extract.py --category circulars
    python extract.py --category circulars --force        # re-extract everything
    python extract.py --category circulars --ocr-fallback  # enable OCR (slower)
"""

import argparse
import csv
import hashlib
import json
import logging
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pdf_extractor")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRAPER_MANIFEST = PROJECT_ROOT / "data" / "manifest.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXTRACTION_MANIFEST = PROCESSED_DIR / "extraction_manifest.csv"

# Legal weight of each category, decided per the compliance-relevance
# review: Acts/Regulations/Circulars/Guidelines are binding; Exposure
# Drafts are explicitly NOT binding yet; everything else defaults to
# "informational" unless set otherwise. This flag flows into every
# document's JSON so the RAG prompt can warn "this is a draft, not yet
# in force" instead of presenting all sources with equal authority.
BINDING_STATUS_BY_CATEGORY = {
    "acts": "binding",
    "regulations": "binding",
    "consolidated_gazette_notified_regulations": "binding",
    "updated_regulations": "binding",
    "circulars": "binding",
    "guidelines": "binding",
    "notifications": "binding",
    "orders": "binding",            # enforcement orders — binding on the named party
    "cic_orders": "informational",  # RTI appeal rulings, not insurance-compliance rulings
    "notices": "informational",
    "exposure_drafts": "draft",     # NOT yet in force — must be flagged distinctly
    "rules": "binding",
}

# A page is treated as "likely scanned" if native extraction yields less
# than this many non-whitespace characters. Real circular pages typically
# have hundreds of characters even if short, so this threshold is
# deliberately low to avoid false positives on genuinely short pages
# (e.g. a cover page with just a title).
MIN_CHARS_FOR_NATIVE_TEXT = 20


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class PageResult:
    page_number: int          
    text: str
    extraction_method: str    
    char_count: int


@dataclass
class ExtractionRecord:
    doc_id: str                
    title: str
    reference_no: str
    date: str
    category: str
    binding_status: str         
    pdf_url: str
    version: str
    source_pdf_path: str
    processed_json_path: str
    page_count: int
    total_chars: int
    ocr_pages_count: int
    status: str                 # "success", "failed", "partial"
    error: str
    extracted_at: str


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(raw: str) -> str:
    
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)          # collapse repeated spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)        # collapse 3+ blank lines to 1
    return text.strip()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_page_native(page: "fitz.Page") -> str:
    return page.get_text("text")


def extract_page_ocr(page: "fitz.Page") -> str:
    """
    Render the page to an image and run Tesseract OCR on it.
    Only called when native extraction looks like it failed (scanned page).
    Requires: pip install pytesseract pillow, and the tesseract-ocr system
    binary installed (apt-get install tesseract-ocr / brew install tesseract).
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        log.warning(
            "pytesseract/Pillow not installed — skipping OCR for this page. "
            "Run: pip install pytesseract pillow (and install the tesseract-ocr binary)"
        )
        return ""

    # Render at 2x zoom for better OCR accuracy on small text
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    try:
        return pytesseract.image_to_string(img)
    except Exception as exc:
        log.warning("OCR failed on a page: %s", exc)
        return ""


def extract_pdf(pdf_path: Path, ocr_fallback: bool) -> tuple[list[PageResult], str]:
    """Returns (list of PageResult, error message or empty string)."""
    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        return [], f"Failed to open PDF: {exc}"

    results: list[PageResult] = []
    for i, page in enumerate(doc, start=1):
        native_text = clean_text(extract_page_native(page))

        if len(native_text.replace(" ", "").replace("\n", "")) >= MIN_CHARS_FOR_NATIVE_TEXT:
            results.append(PageResult(
                page_number=i, text=native_text,
                extraction_method="native", char_count=len(native_text),
            ))
            continue

        # Native extraction looks empty/near-empty — likely a scanned page
        if ocr_fallback:
            ocr_text = clean_text(extract_page_ocr(page))
            results.append(PageResult(
                page_number=i, text=ocr_text,
                extraction_method="ocr", char_count=len(ocr_text),
            ))
        else:
            results.append(PageResult(
                page_number=i, text=native_text,   # keep whatever little text exists
                extraction_method="native_sparse",  # flag: likely needs OCR, wasn't run
                char_count=len(native_text),
            ))

    doc.close()
    return results, ""


# ---------------------------------------------------------------------------
# Manifest handling
# ---------------------------------------------------------------------------

def load_scraper_manifest(category: str) -> list[dict]:
    """
    Read the scraper's manifest.csv and return only the CURRENT (non-
    superseded) version of each document in the given category, with a
    local_path that actually exists on disk.
    """
    if not SCRAPER_MANIFEST.exists():
        raise FileNotFoundError(
            f"{SCRAPER_MANIFEST} not found — run the scraper first."
        )

    rows = []
    with open(SCRAPER_MANIFEST, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["category"] != category:
                continue
            if str(row.get("superseded", "")).strip().lower() == "true":
                continue
            local_path = row.get("local_path", "")
            resolved = Path(local_path)
            if not resolved.is_absolute():
                resolved = PROJECT_ROOT / local_path
            if not local_path or not resolved.exists():
                log.warning("Skipping '%s' — no local PDF file found on disk (%s)",
                            row.get("title", "?"), resolved)
                continue
            row["local_path"] = str(resolved)
            rows.append(row)
    return rows


def make_doc_id(pdf_url: str, version: str) -> str:
    return hashlib.sha1(f"{pdf_url}::v{version}".encode()).hexdigest()[:16]


def load_extraction_manifest() -> dict[str, ExtractionRecord]:
    if not EXTRACTION_MANIFEST.exists():
        return {}
    out = {}
    with open(EXTRACTION_MANIFEST, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["doc_id"]] = ExtractionRecord(**row)
    return out


def save_extraction_manifest(records: dict[str, ExtractionRecord]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXTRACTION_MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ExtractionRecord.__annotations__.keys()))
        writer.writeheader()
        for rec in records.values():
            writer.writerow(asdict(rec))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def process_category(category: str, force: bool, ocr_fallback: bool) -> dict:
    source_rows = load_scraper_manifest(category)
    log.info("Found %d current document(s) in category '%s'", len(source_rows), category)

    extraction_manifest = load_extraction_manifest()
    out_dir = PROCESSED_DIR / category
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"extracted": 0, "skipped": 0, "failed": 0}

    for row in source_rows:
        doc_id = make_doc_id(row["pdf_url"], row["version"])
        pdf_path = Path(row["local_path"])

        if not force and doc_id in extraction_manifest and extraction_manifest[doc_id].status == "success":
            stats["skipped"] += 1
            continue

        log.info("Extracting: %s", row["title"][:70])
        pages, error = extract_pdf(pdf_path, ocr_fallback)

        json_path = out_dir / f"{doc_id}.json"
        ocr_pages = sum(1 for p in pages if p.extraction_method == "ocr")
        sparse_pages = sum(1 for p in pages if p.extraction_method == "native_sparse")
        total_chars = sum(p.char_count for p in pages)

        if error:
            status = "failed"
            log.error("Failed: %s — %s", row["title"][:70], error)
        elif total_chars == 0:
            status = "failed"
            error = "Extraction produced no text at all"
        elif sparse_pages > 0 and not ocr_fallback:
            status = "partial"
            log.warning(
                "%d page(s) in '%s' look scanned and were NOT OCR'd "
                "(run with --ocr-fallback to handle these)",
                sparse_pages, row["title"][:70],
            )
        else:
            status = "success"

        binding_status = BINDING_STATUS_BY_CATEGORY.get(category, "informational")

        # Write the per-document JSON regardless of partial/failed status,
        # so nothing is silently lost — downstream stages can decide how
        # to handle partial documents.
        doc_json = {
            "doc_id": doc_id,
            "title": row["title"],
            "reference_no": row["reference_no"],
            "date": row["date"],
            "category": category,
            "binding_status": binding_status,
            "pdf_url": row["pdf_url"],
            "version": row["version"],
            "source_pdf_path": str(pdf_path),
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "pages": [asdict(p) for p in pages],
        }
        json_path.write_text(json.dumps(doc_json, ensure_ascii=False, indent=2), encoding="utf-8")

        extraction_manifest[doc_id] = ExtractionRecord(
            doc_id=doc_id,
            title=row["title"],
            reference_no=row["reference_no"],
            date=row["date"],
            category=category,
            binding_status=binding_status,
            pdf_url=row["pdf_url"],
            version=row["version"],
            source_pdf_path=str(pdf_path),
            processed_json_path=str(json_path),
            page_count=len(pages),
            total_chars=total_chars,
            ocr_pages_count=ocr_pages,
            status=status,
            error=error,
            extracted_at=datetime.now(timezone.utc).isoformat(),
        )

        if status == "failed":
            stats["failed"] += 1
        else:
            stats["extracted"] += 1

    save_extraction_manifest(extraction_manifest)
    log.info(
        "Done [%s]. extracted=%d skipped=%d failed=%d. Output: %s",
        category, stats["extracted"], stats["skipped"], stats["failed"], out_dir,
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description="Extract text from scraped IRDAI PDFs")
    parser.add_argument("--category", required=True, help="Category name matching scraper's manifest.csv")
    parser.add_argument("--force", action="store_true", help="Re-extract even if already processed")
    parser.add_argument("--ocr-fallback", action="store_true",
                         help="Run OCR on pages that look scanned (slower, requires tesseract-ocr)")
    args = parser.parse_args()
    process_category(args.category, args.force, args.ocr_fallback)


if __name__ == "__main__":
    main()
