"""
IRDAI PDF Scraper (Playwright fallback)
=========================================

Use this instead of irdai_scraper.py if the requests-based version finds
0 documents — that means the listing table is populated by JavaScript
after page load (common for Liferay portlets), and a plain HTTP GET only
sees the empty page shell.

This version drives a real headless browser, waits for the table to
render, then hands the fully-rendered HTML to the SAME parsing logic
used in irdai_scraper.py (imported directly, so both scripts stay in sync).

Setup:
    pip install playwright beautifulsoup4 requests
    playwright install chromium

Usage:
    python irdai_scraper_playwright.py --category circulars --pages 3
"""

import argparse
import logging
import time

from playwright.sync_api import sync_playwright

from irdai_scraper import (
    CATEGORY_URLS, DATA_DIR, PDF_DIR, MANIFEST_PATH,
    load_manifest, save_manifest, parse_listing_page,
    find_next_page_url, download_pdf, POLITE_DELAY_SECONDS,
)
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("irdai_scraper_playwright")


def render_page(page, url: str, wait_selector: str = "table") -> str:
    """Navigate to url and return fully-rendered HTML once the table appears."""
    page.goto(url, timeout=45000, wait_until="networkidle")
    try:
        page.wait_for_selector(wait_selector, timeout=15000)
    except Exception:
        log.warning("No <table> appeared within timeout on %s — page may use "
                     "a different structure. Grabbing HTML anyway.", url)
    # Small extra settle time for any lazy-loaded rows
    page.wait_for_timeout(1000)
    return page.content()


def click_next_if_present(page) -> bool:
    """
    Some Liferay portlets paginate via client-side 'Next' buttons rather
    than distinct URLs. Try clicking one; return True if navigation happened.
    """
    for text in ("Next", "»", ">"):
        locator = page.get_by_text(text, exact=True)
        if locator.count() > 0:
            try:
                locator.first.click(timeout=5000)
                page.wait_for_load_state("networkidle", timeout=15000)
                return True
            except Exception:
                continue
    return False


def scrape_category(category: str, max_pages: int, dry_run: bool) -> None:
    if category not in CATEGORY_URLS:
        raise ValueError(f"Unknown category '{category}'. Options: {list(CATEGORY_URLS)}")

    manifest = load_manifest()
    session = requests.Session()  # still used for the actual PDF downloads
    url = CATEGORY_URLS[category]
    new_count = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        html = render_page(page, url)

        for page_num in range(1, max_pages + 1):
            log.info("Processing %s page %d", category, page_num)
            records = parse_listing_page(html, url, category)
            log.info("Found %d document link(s) on this page", len(records))

            for record in records:
                if record.pdf_url in manifest:
                    continue
                record = download_pdf(record, session, dry_run)
                manifest[record.pdf_url] = record
                new_count += 1
                time.sleep(POLITE_DELAY_SECONDS)

            if page_num == max_pages:
                break

            # Try URL-based pagination first, then fall back to clicking Next
            next_url = find_next_page_url(html, url)
            if next_url and next_url != url:
                url = next_url
                html = render_page(page, url)
            elif click_next_if_present(page):
                html = page.content()
            else:
                log.info("No further pages found.")
                break

        browser.close()

    save_manifest(manifest)
    log.info("Done. %d new document(s) recorded. Manifest: %s", new_count, MANIFEST_PATH)


def main():
    parser = argparse.ArgumentParser(description="Scrape PDFs from IRDAI (JS-rendered fallback)")
    parser.add_argument("--category", required=True, choices=list(CATEGORY_URLS.keys()))
    parser.add_argument("--pages", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scrape_category(args.category, args.pages, args.dry_run)


if __name__ == "__main__":
    main()
