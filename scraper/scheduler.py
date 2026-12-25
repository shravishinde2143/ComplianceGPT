"""
Scheduler for the IRDAI scraper
==================================

Runs the scraper automatically on two cadences:

  - DAILY SHALLOW CRAWL (pages=2, all categories): cheap, catches new
    circulars/notifications as soon as they're published, and catches
    silent content edits to recently-published documents (via the
    HEAD-based change check added to download_pdf).

  - WEEKLY DEEP CRAWL (all pages, all categories): catches anything the
    shallow crawl might have missed — e.g. a backfilled document inserted
    lower in the list, or IRDAI reordering a listing page.

WHY TWO CADENCES INSTEAD OF ONE:
A full deep crawl every day would be wasteful — most pages beyond the
first 1-2 haven't changed, and hitting a government server harder than
necessary is bad practice. A shallow-daily / deep-weekly split gets near
real-time freshness for new content at a fraction of the request volume.

This uses APScheduler (in-process, cross-platform — works the same on
Windows/Mac/Linux and inside a Docker container). If you're deploying to
a Linux server you control, OS-level cron is usually simpler and more
robust for long-running jobs — see crontab.example in this folder for
the equivalent cron-based setup. Use ONE approach, not both.

Setup:
    pip install apscheduler

Usage:
    python scheduler.py            # runs in the foreground, Ctrl+C to stop
    python scheduler.py --run-now  # also fires the shallow crawl immediately on start
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from irdai_scraper import CATEGORY_URLS, DATA_DIR, scrape_category

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("scheduler")

RUN_LOG_PATH = DATA_DIR / "run_log.jsonl"

# --- Tune these for your environment -----------------------------------
SHALLOW_PAGES = 2         # daily: just enough to catch new/changed top items
DEEP_PAGES = 20           # weekly: full backfill sweep
DAILY_HOUR = 7            # 07:00 server time
WEEKLY_DAY = "sun"        # day-of-week for the deep crawl
WEEKLY_HOUR = 3           # run deep crawl at a quiet hour
# -------------------------------------------------------------------------


def _log_run(run_type: str, results: dict) -> None:
    """Append a JSON line per run so you have an audit trail of scrape history."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "run_type": run_type,
        "timestamp": datetime.utcnow().isoformat(),
        "results": results,
    }
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_all_categories(max_pages: int, run_type: str) -> None:
    log.info("=== Starting %s crawl (max_pages=%d) ===", run_type, max_pages)
    results = {}
    for category in CATEGORY_URLS:
        try:
            stats = scrape_category(category, max_pages=max_pages, dry_run=False)
            results[category] = stats
        except Exception:
            log.exception("Category '%s' failed during %s crawl", category, run_type)
            results[category] = {"error": True}

    _log_run(run_type, results)

    totals = {"new": 0, "updated": 0, "unchanged": 0, "errors": 0}
    for stats in results.values():
        for k in totals:
            totals[k] += stats.get(k, 0)
    log.info(
        "=== %s crawl complete: new=%d updated=%d unchanged=%d errors=%d ===",
        run_type, totals["new"], totals["updated"], totals["unchanged"], totals["errors"],
    )

    # Hook point: if new/updated > 0, this is where you'd trigger the next
    # pipeline stage (text extraction + re-embedding) automatically, or
    # push a Slack/email alert. Left as a stub for now:
    if totals["new"] or totals["updated"]:
        log.info(
            "%d new + %d updated document(s) ready for downstream processing "
            "(extraction/embedding stage not yet wired up).",
            totals["new"], totals["updated"],
        )


def shallow_job():
    run_all_categories(SHALLOW_PAGES, "daily_shallow")


def deep_job():
    run_all_categories(DEEP_PAGES, "weekly_deep")


def main():
    parser = argparse.ArgumentParser(description="Run the IRDAI scraper on a schedule")
    parser.add_argument("--run-now", action="store_true",
                         help="Also run a shallow crawl immediately on startup")
    args = parser.parse_args()

    scheduler = BlockingScheduler()
    scheduler.add_job(
        shallow_job, CronTrigger(hour=DAILY_HOUR, minute=0),
        id="daily_shallow", name="Daily shallow crawl (new + changed docs)",
    )
    scheduler.add_job(
        deep_job, CronTrigger(day_of_week=WEEKLY_DAY, hour=WEEKLY_HOUR, minute=0),
        id="weekly_deep", name="Weekly deep crawl (full backfill)",
    )

    log.info(
        "Scheduler started. Daily shallow crawl at %02d:00, weekly deep crawl "
        "on %s at %02d:00. Press Ctrl+C to stop.",
        DAILY_HOUR, WEEKLY_DAY, WEEKLY_HOUR,
    )

    if args.run_now:
        shallow_job()

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
