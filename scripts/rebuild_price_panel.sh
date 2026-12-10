#!/usr/bin/env bash
# rebuild_price_panel.sh -- rebuild the price panel and the feature panel after a
# change to config/price_source_overrides.csv or config/split_overrides.csv,
# ahead of a full chain re-run (scripts/run_v3_full_chain.sh --reset).
#
# Needs the X9 drive (per-ticker price caches and the 1-minute store).
#
#   bash scripts/rebuild_price_panel.sh TAG           # TAG names the archive, e.g. pre_price_fix_20261209
#   bash scripts/rebuild_price_panel.sh TAG --from N  # resume at step N (2-5) after a failure;
#                                                     # the TAG archive must already exist
#
# Steps, each a gate for the next:
#   0. archive the current panel, features, universe CSVs, manifest and the
#      1-minute caches about to be rebuilt (X9, with SHA256SUMS);
#   1. rebuild the 1-minute series of every ticker the two override files name;
#   2. re-assemble the price panel and its coverage tables;
#   3. compare with the archived panel: only the named tickers may change;
#   4. re-run the cross-source check on the new panel: no identity mismatch may
#      remain;
#   5. rebuild the Tier 1 features and targets, then the feature panel, and run
#      the universe gate.

set -euo pipefail
cd "$HOME/ML_Paper"

usage() { echo "usage: $0 TAG [--from N]   (TAG: archive folder suffix, e.g. pre_price_fix_20261209)" >&2; exit 2; }
TAG="${1:-}"; [ -n "$TAG" ] || usage
FROM=0
if [ $# -gt 1 ]; then
    [ $# -eq 3 ] && [ "$2" = "--from" ] || usage
    FROM="$3"
    case "$FROM" in 2|3|4|5) ;; *) echo "--from takes 2, 3, 4 or 5" >&2; exit 2 ;; esac
fi
X9_ROOT="/Volumes/Crucial X9/Research Projects/ML_Paper"
ARCHIVE="$X9_ROOT/archive/panel_$TAG"
CACHE="$X9_ROOT/cache/finnhub_daily"
say() { echo "[$(date +%H:%M:%S)] $*"; }

[ -d "$X9_ROOT" ] || { echo "X9 not mounted: $X9_ROOT" >&2; exit 1; }
if [ "$FROM" -eq 0 ]; then
    [ -e "$ARCHIVE" ] && { echo "archive exists, choose another TAG: $ARCHIVE" >&2; exit 1; }
else
    # Resuming: steps 0 and 1 ran; the archive is the diff baseline for step 3.
    [ -f "$ARCHIVE/SHA256SUMS" ] || { echo "no archive to resume from: $ARCHIVE" >&2; exit 1; }
    (cd "$ARCHIVE" && shasum -a 256 -c --quiet SHA256SUMS) || { echo "archive checksum mismatch" >&2; exit 1; }
fi

TICKERS=$(python3 - <<'EOF'
import pandas as pd
splits = pd.read_csv("config/split_overrides.csv")
src = pd.read_csv("config/price_source_overrides.csv")
names = set(splits["ticker"]) | set(src.loc[src["action"] == "minute_store", "ticker"])
print(",".join(sorted(names)))
EOF
)
CHANGED=$(python3 - <<'EOF'
import pandas as pd
splits = pd.read_csv("config/split_overrides.csv")
src = pd.read_csv("config/price_source_overrides.csv")
print(",".join(sorted(set(splits["ticker"]) | set(src["ticker"]))))
EOF
)
say "1-minute rebuild: $TICKERS"
say "tickers allowed to change: $CHANGED"

run_step() { [ "$FROM" -le "$1" ]; }

if run_step 0; then
say "=== 0. archive -> $ARCHIVE"
mkdir -p "$ARCHIVE"
cp data/processed/daily_ohlcv_v3.parquet data/processed/features_all.parquet "$ARCHIVE/"
for f in coverage_by_year unrecoverable splits_adjusted recovered_from_1min; do
    cp "results/universe_v3/$f.csv" "$ARCHIVE/"
done
cp results/manifest/manifest.json "$ARCHIVE/manifest.json"
cp results/manifest/manifest.json "results/staging/manifest_$TAG.json"
IFS=',' read -r -a TICKER_LIST <<< "$TICKERS"
for t in "${TICKER_LIST[@]}"; do
    if [ -f "$CACHE/$t.parquet" ]; then cp "$CACHE/$t.parquet" "$ARCHIVE/finnhub_$t.parquet"; fi
done
(cd "$ARCHIVE" && shasum -a 256 -- * > SHA256SUMS)
fi

if run_step 1; then
say "=== 1. 1-minute series"
python3 -u -m src.data.recover_delisted_prices --tickers "$TICKERS" --refresh
fi

if run_step 2; then
say "=== 2. assemble + coverage"
python3 -u -m src.data.build_daily_pit --stages assemble,coverage --refresh
fi

if run_step 3; then
say "=== 3. panel diff against the archive"
python3 tools/compare_price_panels.py "$ARCHIVE/daily_ohlcv_v3.parquet" \
    data/processed/daily_ohlcv_v3.parquet --allowed "$CHANGED"
fi

if run_step 4; then
say "=== 4. cross-source check on the new panel"
python3 -u src/data/record_price_panel.py --refresh
python3 - <<'EOF'
import json
m = json.load(open("results/manifest/manifest.json"))
entries = m.get("entries", m)
n = entries["data.cross_source.n_identity_ticker_years"]
n = n["value"] if isinstance(n, dict) else n
if n != 0:
    raise SystemExit(f"cross-source check still finds {n} identity ticker-years")
print("cross-source check: no identity mismatch remains")
EOF
fi

say "=== 5. Tier 1 features + targets, feature panel, universe gate"
python3 -u src/features/build_features.py
python3 -u src/features/build_features_all.py
python3 -u scripts/check_panel_universe.py

say "=== done; next: bash scripts/run_v3_full_chain.sh --reset"
