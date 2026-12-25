#!/usr/bin/env bash
# Wrapper script for cron. Usage: ./run_scraper.sh [shallow|deep]
#
# shallow -> 2 pages per category (daily use)
# deep    -> 20 pages per category (weekly use)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-shallow}"
if [ "$MODE" = "shallow" ]; then
  PAGES=2
elif [ "$MODE" = "deep" ]; then
  PAGES=20
else
  echo "Unknown mode '$MODE'. Use 'shallow' or 'deep'." >&2
  exit 1
fi

CATEGORIES=(circulars notifications guidelines orders notices exposure_drafts)

echo "=== $(date -u +%FT%TZ) — starting $MODE crawl (pages=$PAGES) ==="
for CATEGORY in "${CATEGORIES[@]}"; do
  echo "--- Category: $CATEGORY ---"
  python irdai_scraper.py --category "$CATEGORY" --pages "$PAGES" || \
    echo "WARNING: $CATEGORY crawl failed, continuing with next category"
done
echo "=== $(date -u +%FT%TZ) — $MODE crawl complete ==="
