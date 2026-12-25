# ComplianceGPT — IRDAI PDF Scraper

Step 1 of the ComplianceGPT pipeline: pull circulars, notifications, and
guidelines from irdai.gov.in and download the linked PDFs, with a manifest
so re-runs only fetch what's new.

## Setup

```bash
pip install -r requirements.txt
playwright install chromium   # only needed if you use the fallback scraper
```

## Try the plain HTTP scraper first

```bash
python irdai_scraper.py --category notifications --pages 1 --dry-run
```

Then inspect `../data/manifest.csv`. Check that titles, dates, and PDF URLs
look sensible.

- **If it finds documents** → drop `--dry-run` to actually download:
  ```bash
  python irdai_scraper.py --category circulars --pages 5
  ```
- **If it finds 0 documents** → the table is being rendered by JavaScript
  after page load, and a plain GET request only sees the empty shell. Use
  the Playwright version instead:
  ```bash
  python irdai_scraper_playwright.py --category circulars --pages 5
  ```

## Categories

| Category key | URL | Confidence |
|---|---|---|
| `acts` | irdai.gov.in/acts | ✅ Verified |
| `circulars` | irdai.gov.in/circulars | ✅ Verified |
| `guidelines` | irdai.gov.in/guidelines | ✅ Verified |
| `consolidated_gazette_notified_regulations` | irdai.gov.in/consolidated-gazette-notified-regulations | ✅ Verified |
| `updated_regulations` | **new.irdai.gov.in**/updated-regulations | ✅ Verified — different domain! |
| `notifications` | irdai.gov.in/notifications | ⚠️ Inferred pattern |
| `orders` | irdai.gov.in/orders | ⚠️ Inferred pattern |
| `cic_orders` | irdai.gov.in/cic-orders | ⚠️ Unverified guess |
| `notices` | irdai.gov.in/notices | ⚠️ Inferred pattern |
| `exposure_drafts` | irdai.gov.in/exposure-drafts | ⚠️ Inferred pattern |
| `rules` | irdai.gov.in/rules | ⚠️ Unverified guess |
| `regulations` | irdai.gov.in/regulations | ⚠️ Unverified guess |

**Before a production run:** open each ⚠️ URL in a browser and confirm it
resolves to the right page. IRDAI appears to be mid-migration between
`irdai.gov.in` and `new.irdai.gov.in` — confirmed by `updated_regulations`
only working on the new domain — so other categories may have silently
moved too. If a category returns 0 documents even on a real page, check
whether it's actually on `new.irdai.gov.in` instead.

If IRDAI renames or moves a path, update `CATEGORY_URLS` in
`irdai_scraper.py` — both scraper scripts share this dict.

## Output

```
data/
  manifest.csv          <- one row per document (title, date, ref no, url, local path)
  pdfs/
    circulars/*.pdf
    notifications/*.pdf
    ...
```

`manifest.csv` is the dedup key — re-running the scraper skips any `pdf_url`
already present, so it's safe to run on a schedule (e.g. daily cron) to pick
up newly published circulars.

## Known limitations / things to verify on first run

1. **Table structure assumptions.** The parser looks for `<tr>` rows
   containing a link to a `.pdf` or a Liferay `/documents/` path, and
   guesses title/date/reference-number by cell content patterns. If IRDAI's
   table layout differs from what was inspected, some titles or dates may
   come through as empty/wrong — check `manifest.csv` after the first run
   and adjust `parse_listing_page()` if needed.
2. **Pagination.** Handles both classic "Next page" links and (in the
   Playwright version) client-side "Next" buttons. If IRDAI uses infinite
   scroll instead, that would need a small addition (scroll-and-wait loop).
3. **Rate limiting.** A 1.5s delay is added between downloads to be
   respectful of a government server. Increase `POLITE_DELAY_SECONDS` if you
   see 429/503 responses.
4. **robots.txt.** Before running at scale, check `https://irdai.gov.in/robots.txt`
   and IRDAI's terms of use to confirm automated access is permitted for
   your use case.

## Incremental extraction & change detection

Government sites change in three ways, and the manifest now tracks all of them:

| Change | How it's detected |
|---|---|
| New document published | New `pdf_url` seen on a listing page |
| Existing PDF silently edited at the same URL | HEAD request compares ETag/Last-Modified; if those look different (or are missing), the file is re-downloaded and SHA-256-compared against the last known hash |
| Document content actually changed | New version saved as `..._v2.pdf`, old one kept on disk and marked `superseded=True` in the manifest — nothing is deleted, so you always have an audit trail of what a rule said at a point in time |

Re-running `irdai_scraper.py` is always safe and incremental — it will
never re-download unchanged files, but it will catch real edits.

## Scheduling

Pick **one** of these two approaches — don't run both.

### Option A: `scheduler.py` (in-process, cross-platform)

```bash
pip install apscheduler
python scheduler.py --run-now   # starts the scheduler, also runs once immediately
```

Runs in the foreground (use `nohup`, `systemd`, `pm2`, or a Docker
`CMD` to keep it alive). Default cadence:
- **Daily 07:00** — shallow crawl (2 pages/category) — catches new + edited docs
- **Weekly Sun 03:00** — deep crawl (20 pages/category) — full backfill sweep

Every run appends a line to `data/run_log.jsonl` with counts of
new/updated/unchanged/errors per category — useful for monitoring.

### Option B: OS-level cron (Linux servers)

```bash
chmod +x run_scraper.sh
crontab -e   # paste entries from crontab.example, fixing the paths
```

Simpler and more robust for a server you already manage — cron survives
reboots without needing a supervisor process, and logs go straight to
`data/cron.log`.

### Which to pick

- Deploying to your own Linux server / VM → **cron** (Option B)
- Deploying inside Docker, or on Windows, or want run history in one
  place without touching crontab → **scheduler.py** (Option A)

## Next step in the pipeline

Once PDFs are landing in `data/pdfs/`, the next stage is text extraction +
chunking (PyMuPDF) feeding into the embedding/vector-store step. Say the
word when you're ready and I'll build that on top of this manifest.
