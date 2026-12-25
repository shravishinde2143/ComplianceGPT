import argparse
import csv
import hashlib
import logging
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

from urllib.parse import (
    urljoin,
    urlparse,
    urlencode,
    parse_qs,
)

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://irdai.gov.in"

CATEGORY_URLS = {
    
    "acts": f"{BASE_URL}/acts",
    "circulars": f"{BASE_URL}/circulars",
    "guidelines": f"{BASE_URL}/guidelines",
    "consolidated_gazette_notified_regulations": f"{BASE_URL}/consolidated-gazette-notified-regulations",
    "updated_regulations": f"{BASE_URL}/updated-regulations",
    "notifications": f"{BASE_URL}/notifications",
    "orders": f"{BASE_URL}/orders",
    "warnings-and-penalties": f"{BASE_URL}/warnings-and-penalties",
    "rules": f"{BASE_URL}/rules",                    
    "regulations": f"{BASE_URL}/regulations",      
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PDF_DIR = DATA_DIR / "pdfs"
MANIFEST_PATH = DATA_DIR / "manifest.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

REQUEST_TIMEOUT = 30
RETRY_COUNT = 3
RETRY_BACKOFF_SECONDS = 2
POLITE_DELAY_SECONDS = 1.5 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("irdai_scraper")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DocRecord:
    title: str
    reference_no: str
    date: str
    category: str
    pdf_url: str
    local_path: str
    scraped_at: str
    sha256: str = ""            # content hash — lets us detect silent edits
    version: int = 1            # increments if content at this URL changes
    superseded: bool = False    # True once a newer version has replaced it
    http_etag: str = ""         # cached for cheap change checks next run
    http_last_modified: str = ""


# ---------------------------------------------------------------------------
# Networking helpers
# ---------------------------------------------------------------------------

def has_remote_changed(url: str, session: requests.Session, prior: DocRecord) -> bool:
    """
    Cheap check: does this URL's content look different from what we last
    downloaded? Uses a HEAD request to compare ETag / Last-Modified /
    Content-Length before spending bandwidth on a full re-download.

    Returns True if we can't tell (missing headers) — safer to re-check
    than to silently miss an update on a compliance-sensitive document.
    """
    try:
        resp = session.head(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, allow_redirects=True)
    except requests.RequestException:
        return True  # can't verify — err on the side of re-downloading

    etag = resp.headers.get("ETag", "")
    last_modified = resp.headers.get("Last-Modified", "")

    if etag and prior.http_etag:
        return etag != prior.http_etag
    if last_modified and prior.http_last_modified:
        return last_modified != prior.http_last_modified

    # Server gives us nothing reliable to compare — fall back to re-downloading
    # and comparing the SHA-256 hash directly.
    return True


def fetch(url: str, session: requests.Session) -> requests.Response | None:
    """GET a URL with retries + backoff. Returns None on final failure."""
    for attempt in range(1, RETRY_COUNT + 1):
        try:
            resp = session.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return resp
            log.warning("GET %s -> HTTP %s (attempt %d/%d)",
                        url, resp.status_code, attempt, RETRY_COUNT)
        except requests.RequestException as exc:
            log.warning("GET %s failed: %s (attempt %d/%d)",
                        url, exc, attempt, RETRY_COUNT)
        time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    log.error("Giving up on %s after %d attempts", url, RETRY_COUNT)
    return None


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def is_pdf_like(href: str) -> bool:
    """Heuristic for 'this link points to a document worth downloading'."""
    if not href:
        return False
    href_lower = href.lower()
    return (
        href_lower.endswith(".pdf")
        or "/documents/" in href_lower  # Liferay document-repository path
        or "download=true" in href_lower
    )


def parse_listing_page(html: str, page_url: str, category: str) -> list[DocRecord]:
    """
    Parse a listing page's HTML table into DocRecord entries.

    Table rows on IRDAI listing pages typically look like:
        [Archive/Non-Archive] | Title | Date | Description | Reference No | [links]
    Exact column order varies by category, so we extract generously:
    - title: first substantial text cell, or the link's own text
    - date: first cell matching DD-MM-YYYY
    - reference_no: cell containing "F.No" / "Ref" / alphanumeric circular codes
    - pdf_url: any <a> whose href looks like a document link
    """
    import re

    soup = BeautifulSoup(html, "html.parser")
    date_pattern = re.compile(r"\d{1,2}-\d{1,2}-\d{4}")

    records: list[DocRecord] = []
    rows = soup.find_all("tr")

    for row in rows:
        cells = row.find_all(["td", "th"])
        if not cells:
            continue

        row_text_cells = [c.get_text(strip=True) for c in cells]
        pdf_links = [
            urljoin(page_url, a["href"])
            for a in row.find_all("a", href=True)
            if is_pdf_like(a["href"])
        ]
        if not pdf_links:
            continue  # not a document row (e.g. header row)

        date_match = next(
            (t for t in row_text_cells if date_pattern.search(t)), ""
        )
        # Title heuristic: longest text cell that isn't the date/archive flag
        candidates = [
            t for t in row_text_cells
            if t and t != date_match and t.lower() not in ("archived", "non-archived")
        ]
        title = max(candidates, key=len) if candidates else "Untitled"
        reference_no = next(
            (t for t in row_text_cells
             if t != title and t != date_match
             and any(k in t for k in ("F.No", "F. No", "Ref", "IRDAI/", "G.S.R"))),
            ""
        )

        for pdf_url in pdf_links:
            records.append(DocRecord(
                title=title,
                reference_no=reference_no,
                date=date_match,
                category=category,
                pdf_url=pdf_url,
                local_path="",  # filled in after download
                scraped_at=datetime.utcnow().isoformat(),
            ))

    return records


def find_next_page_url(html: str, page_url: str) -> str | None:
    """Look for a 'Next' pagination link. Returns absolute URL or None."""
    soup = BeautifulSoup(html, "html.parser")
    candidates = soup.find_all("a", href=True)
    for a in candidates:
        text = a.get_text(strip=True).lower()
        rel = (a.get("rel") or [""])[0].lower()
        if text in ("next", "»", ">") or "next" in rel:
            return urljoin(page_url, a["href"])
    return None


# ---------------------------------------------------------------------------
# Download + manifest
# ---------------------------------------------------------------------------

def _row_to_record(row: dict) -> DocRecord:
    row = dict(row)
    row["version"] = int(row.get("version") or 1)
    row["superseded"] = str(row.get("superseded", "")).strip().lower() == "true"
    return DocRecord(**row)


def load_manifest() -> dict[str, list[DocRecord]]:
    """
    Load existing manifest keyed by pdf_url -> list of DocRecord versions,
    newest last. A single URL can have multiple rows over time if its
    content changed (see download_pdf's versioning logic).
    """
    if not MANIFEST_PATH.exists():
        return {}
    existing: dict[str, list[DocRecord]] = {}
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            existing.setdefault(row["pdf_url"], []).append(_row_to_record(row))
    for versions in existing.values():
        versions.sort(key=lambda r: r.version)
    return existing


def save_manifest(records: dict[str, list[DocRecord]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(DocRecord.__annotations__.keys())
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for versions in records.values():
            for rec in versions:
                writer.writerow(asdict(rec))


def safe_filename(record: DocRecord) -> str:
    """Build a filesystem-safe, collision-resistant, version-tagged filename."""
    import re
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", record.title)[:80].strip("_")
    url_hash = hashlib.sha1(record.pdf_url.encode()).hexdigest()[:8]
    return f"{record.category}_{slug}_{url_hash}_v{record.version}.pdf"


def download_pdf(
    record: DocRecord,
    session: requests.Session,
    dry_run: bool,
    prior: DocRecord | None = None,
) -> DocRecord:
    """
    Download a PDF and hash its contents.

    If `prior` is given (we've seen this URL before), this is a change
    check, not a first download:
      - if the content hash matches the prior version -> nothing changed,
        return the prior record untouched (no wasted disk/embeddings work)
      - if the hash differs -> this is a real content update; bump the
        version number and mark the prior record as superseded, keeping
        both files on disk for audit purposes
    """
    dest = PDF_DIR / record.category
    dest.mkdir(parents=True, exist_ok=True)

    if dry_run:
        filepath = dest / safe_filename(record)
        log.info("[DRY RUN] Would download: %s -> %s", record.pdf_url, filepath)
        record.local_path = str(filepath)
        return record

    resp = fetch(record.pdf_url, session)
    if resp is None:
        log.error("Failed to download %s", record.pdf_url)
        return prior if prior else record

    content_type = resp.headers.get("Content-Type", "")
    if "pdf" not in content_type.lower() and resp.content[:4] != b"%PDF":
        log.warning(
            "URL %s did not return a PDF (Content-Type: %s) — skipping. "
            "This usually means the link needs JS rendering or auth.",
            record.pdf_url, content_type,
        )
        return prior if prior else record

    content_hash = hashlib.sha256(resp.content).hexdigest()
    record.http_etag = resp.headers.get("ETag", "")
    record.http_last_modified = resp.headers.get("Last-Modified", "")
    record.sha256 = content_hash

    if prior and prior.sha256 == content_hash:
        # Same bytes as last time — no real change, just refresh HTTP cache
        # fields so future HEAD-based checks stay cheap.
        prior.http_etag = record.http_etag
        prior.http_last_modified = record.http_last_modified
        log.info("No content change: %s", record.title[:60])
        return prior

    if prior:
        record.version = prior.version + 1
        prior.superseded = True
        log.info(
            "Content CHANGED: '%s' -> new version v%d (prior kept for audit trail)",
            record.title[:60], record.version,
        )

    filepath = dest / safe_filename(record)
    filepath.write_bytes(resp.content)
    record.local_path = str(filepath)
    log.info("Downloaded: %s (%.1f KB)", filepath.name, len(resp.content) / 1024)
    return record


def build_listing_page_url(base_url: str, page: int) -> str:
    """
    Build an IRDAI listing URL for any page.

    Example

    Page 21

    https://irdai.gov.in/circulars
        ?p_p_id=com_irdai_document_media_IRDAIDocumentMediaPortlet
        &p_p_lifecycle=0
        &p_p_state=normal
        &p_p_mode=view
        &_com_irdai_document_media_IRDAIDocumentMediaPortlet_delta=20
        &_com_irdai_document_media_IRDAIDocumentMediaPortlet_resetCur=false
        &_com_irdai_document_media_IRDAIDocumentMediaPortlet_cur=21
    """

    if page == 1:
        return base_url

    parsed = urlparse(base_url)

    query = parse_qs(parsed.query)

    query["p_p_id"] = [
        "com_irdai_document_media_IRDAIDocumentMediaPortlet"
    ]

    query["p_p_lifecycle"] = ["0"]
    query["p_p_state"] = ["normal"]
    query["p_p_mode"] = ["view"]

    query[
        "_com_irdai_document_media_IRDAIDocumentMediaPortlet_delta"
    ] = ["20"]

    query[
        "_com_irdai_document_media_IRDAIDocumentMediaPortlet_resetCur"
    ] = ["false"]

    query[
        "_com_irdai_document_media_IRDAIDocumentMediaPortlet_cur"
    ] = [str(page)]

    return parsed._replace(
        query=urlencode(query, doseq=True)
    ).geturl()
# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def scrape_category(
    category: str,
    max_pages: int | None,
    dry_run: bool,
    start_page: int = 1,
    end_page: int | None = None,
):
    """
    Crawl one category's listing pages and download new/changed PDFs.

    For URLs already in the manifest, does a cheap HEAD-based check first
    (has_remote_changed) before spending bandwidth on a full re-download —
    this is what makes frequent scheduled runs cheap.

    Returns a small stats dict so a scheduler can log a run summary.
    """
    if category not in CATEGORY_URLS:
        raise ValueError(f"Unknown category '{category}'. Options: {list(CATEGORY_URLS)}")

    manifest = load_manifest()
    session = requests.Session()

    stats = {
        "new": 0,
        "updated": 0,
        "unchanged": 0,
        "errors": 0,
    }

    base_url = CATEGORY_URLS[category]

    if end_page is None:
        if max_pages is None:
            end_page = start_page
        else:
            end_page = start_page + max_pages - 1

    for page_num in range(start_page, end_page + 1):

        url = build_listing_page_url(base_url, page_num)

        log.info("=" * 70)
        log.info("Page %d", page_num)
        log.info(url)

        log.info("Fetching %s page %d: %s", category, page_num, url)

        resp = fetch(url, session)

        if resp is None:
            stats["errors"] += 1
            continue
        
        records = parse_listing_page(resp.text, url, category)
        log.info("Found %d document link(s) on this page", len(records))

        if not records and page_num == 1:
            log.warning(
                "No PDF links found on the first page. The table is likely "
                "rendered client-side via JavaScript — try "
                "irdai_scraper_playwright.py instead."
            )

        for record in records:
            versions = manifest.get(record.pdf_url)
            latest = versions[-1] if versions else None

            if latest is None:
                # Never seen this URL — first download
                record = download_pdf(record, session, dry_run)
                manifest.setdefault(record.pdf_url, []).append(record)
                stats["new"] += 1
            elif dry_run or has_remote_changed(record.pdf_url, session, latest):
                # Seen before, and either forcing a check (dry-run) or the
                # cheap HEAD check suggests it *might* have changed —
                # download and hash-compare to confirm.
                result = download_pdf(record, session, dry_run, prior=latest)
                if result is latest:
                    stats["unchanged"] += 1
                else:
                    manifest[record.pdf_url].append(result)
                    stats["updated"] += 1
            else:
                stats["unchanged"] += 1

            time.sleep(POLITE_DELAY_SECONDS)

    save_manifest(manifest)
    log.info(
        "Done [%s]. new=%d updated=%d unchanged=%d errors=%d. Manifest: %s",
        category, stats["new"], stats["updated"], stats["unchanged"],
        stats["errors"], MANIFEST_PATH,
    )
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Scrape PDFs from the IRDAI website"
    )

    parser.add_argument(
        "--category",
        required=True,
        choices=list(CATEGORY_URLS.keys()),
    )

    parser.add_argument(
        "--pages",
        type=int,
        default=None,
        help="Number of pages to scrape",
    )

    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
        help="First page to scrape",
    )

    parser.add_argument(
        "--end-page",
        type=int,
        default=None,
        help="Last page to scrape",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    scrape_category(
        category=args.category,
        max_pages=args.pages,
        dry_run=args.dry_run,
        start_page=args.start_page,
        end_page=args.end_page,
    )

if __name__ == "__main__":
    main()
