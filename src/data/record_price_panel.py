"""Record the price panel's provenance facts and check it against a second source.

The data section of the paper states how much of the daily price panel comes
from each source, how member-day coverage evolves, how many symbols stay
unrecoverable, and how closely the two price sources agree. Those facts were
typed into the text by hand; one of them, a range of overlap correlations,
matched no stored artefact. This stage computes each of them from the data on
disk and records it.

Cross-source check. Recovered tickers are by construction the ones yfinance no
longer serves, so the sources are compared on the tickers both serve. For every
yfinance ticker of the panel, the 1-minute store is aggregated to daily bars
with the same session filter and split detector that produced the recovered
series (``src.data.recover_delisted_prices``), and its daily close-to-close
returns are compared with yfinance's, ticker by ticker and year by year. Two
restrictions make the comparison the one the recovered series face:

* only the symbol's index member-days count, because recovered series are
  pulled on member-days only, and a reused symbol (WTW was Weight Watchers
  before it was Willis Towers Watson) names another company outside them;
* only one-day returns count (``MAX_GAP_DAYS``), so a gap in either source
  cannot pair a multi-day return with a one-day one.

Each ticker-year falls in one of three classes:

* **agree**: returns match;
* **outlier days**: returns match except on a few days, which are splits the
  volume-corroborated detector missed or spin-offs yfinance back-adjusts;
* **identity**: returns disagree on most days. The two sources hold different
  companies under one symbol: yfinance serves the legal successor's history
  under a surviving symbol (before 2016, JCI's series is Tyco's) and another
  security under some retired ones, while the 1-minute store keys each symbol
  as it traded at the time, so it holds the index member.

The ticker-year table is cached in
``results/universe_v3/minute_overlap_by_ticker_year.csv``; the 1-minute store
(an external drive) is read only when that file is missing or ``--refresh`` is
given.

Run:
    python3 -u src/data/record_price_panel.py [--refresh]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402

PANEL = ROOT / "data" / "processed" / "daily_ohlcv_v3.parquet"
MEMBERSHIP = ROOT / "datasets" / "sp500_daily_pit" / "membership_daily.parquet"
UNIVERSE_DIR = ROOT / "results" / "universe_v3"
COVERAGE = UNIVERSE_DIR / "coverage_by_year.csv"
UNRECOVERABLE = UNIVERSE_DIR / "unrecoverable.csv"
SPLITS = UNIVERSE_DIR / "splits_adjusted.csv"
CROSS_SOURCE_CACHE = UNIVERSE_DIR / "minute_overlap_by_ticker_year.csv"

MINUTE_SOURCE = "finnhub_1m_session"
YEARS = tuple(range(2010, 2026))
MAX_GAP_DAYS = 5          # calendar days; a long weekend plus a holiday is 4
MIN_YEAR_DAYS = 40        # ticker-years with fewer common returns are not classed
AGREE_TOL = 0.005         # a day agrees if the two returns differ by < 50 bp
OUTLIER_TOL = 0.10        # a day is an outlier if they differ by > 10%
# A ticker-year is an identity mismatch if fewer than 80% of its days agree and
# the return correlation is below 0.95. Both are needed: low-priced names fail
# the 50 bp rule on tick rounding alone while correlating above 0.99.
IDENTITY_MAX_AGREE = 0.80
IDENTITY_MAX_CORR = 0.95
STAGE = "price_panel"


def source_counts(panel: pd.DataFrame) -> dict[str, float]:
    """Stock-days and tickers by source, and the secondary source's share."""
    rows = panel["source"].value_counts()
    tickers = panel.groupby("source")["ticker"].nunique()
    n_minute = int(rows.get(MINUTE_SOURCE, 0))
    return {
        "n_stock_days": int(len(panel)),
        "n_stock_days_minute": n_minute,
        "n_stock_days_yfinance": int(len(panel) - n_minute),
        "minute_share_pct": 100.0 * n_minute / len(panel),
        "n_tickers_minute": int(tickers.get(MINUTE_SOURCE, 0)),
    }


def coverage_facts(coverage: pd.DataFrame, first: int, last: int) -> dict[str, float]:
    """Member-day coverage (daily membership) in the first and last year quoted."""
    by_year = coverage.set_index("year")["new_coverage_pct"]
    return {
        f"coverage_{first}_pct": float(by_year.loc[first]),
        f"coverage_{last}_pct": float(by_year.loc[last]),
    }


def on_member_days(bars: pd.DataFrame, member_days: pd.DataFrame) -> pd.DataFrame:
    """Keep the (ticker, date) rows on which the symbol was an index member."""
    return bars.merge(member_days[["ticker", "date"]], on=["ticker", "date"])


def paired_returns(minute: pd.DataFrame, primary: pd.DataFrame,
                   max_gap_days: int = MAX_GAP_DAYS) -> pd.DataFrame:
    """One-day close-to-close returns that both sources hold for the same interval.

    Returns are taken within each source's own series before alignment, so a
    gap in one source does not create a spurious multi-day return in the other;
    a return enters only if both sources hold that day and the day before it,
    and the two are at most ``max_gap_days`` calendar days apart.
    """
    def returns(df: pd.DataFrame) -> pd.DataFrame:
        d = df.sort_values(["ticker", "date"]).copy()
        d["prev_date"] = d.groupby("ticker")["date"].shift(1)
        d["ret"] = d.groupby("ticker")["close"].pct_change()
        d = d[(d["date"] - d["prev_date"]).dt.days <= max_gap_days]
        return d.dropna(subset=["ret"])[["ticker", "date", "prev_date", "ret"]]

    return returns(minute).merge(returns(primary), on=["ticker", "date", "prev_date"],
                                 suffixes=("_minute", "_primary"))


def ticker_year_agreement(pairs: pd.DataFrame) -> pd.DataFrame:
    """Agreement statistics and class for every ticker-year."""
    p = pairs.assign(year=pairs["date"].dt.year,
                     diff=(pairs["ret_minute"] - pairs["ret_primary"]).abs())
    rows = []
    for (ticker, year), g in p.groupby(["ticker", "year"]):
        n = len(g)
        corr = g["ret_minute"].corr(g["ret_primary"]) if n > 2 else float("nan")
        agree = float((g["diff"] < AGREE_TOL).mean())
        n_outlier = int((g["diff"] > OUTLIER_TOL).sum())
        if n < MIN_YEAR_DAYS:
            label = "short"
        elif agree < IDENTITY_MAX_AGREE and corr < IDENTITY_MAX_CORR:
            label = "identity"
        elif n_outlier > 0:
            label = "outlier_days"
        else:
            label = "agree"
        rows.append({"ticker": ticker, "year": int(year), "n_days": n,
                     "return_correlation": corr, "share_agree": agree,
                     "n_outlier_days": n_outlier, "class": label})
    return pd.DataFrame(rows, columns=["ticker", "year", "n_days", "return_correlation",
                                       "share_agree", "n_outlier_days", "class"])


def build_minute_bars(tickers: list[str], years: tuple[int, ...]) -> pd.DataFrame:
    """Session-filtered, split-adjusted daily bars from the 1-minute store."""
    import duckdb

    from src.data.recover_delisted_prices import (
        ONE_MIN_DIR, apply_split_adjustment, detect_split_factors, session_daily_bars)

    con = duckdb.connect()
    out = []
    for year in years:
        parts = []
        for month in range(1, 13):
            path = ONE_MIN_DIR / f"ohlcv_{year}-{month:02d}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"1-minute store file missing: {path}")
            parts.append(session_daily_bars(con, path, tickers))
        year_bars = pd.concat(parts, ignore_index=True)
        year_bars["date"] = pd.to_datetime(year_bars["date"])
        # Split detection runs per ticker over one continuous year, as it does
        # over a recovered ticker's continuous history.
        for _, g in year_bars.groupby("ticker"):
            out.append(apply_split_adjustment(g, detect_split_factors(g)))
        print(f"  {year}: {year_bars['ticker'].nunique()} tickers", flush=True)
    return pd.concat(out, ignore_index=True)


def cross_source_table(panel: pd.DataFrame, member_days: pd.DataFrame,
                       refresh: bool) -> pd.DataFrame:
    if CROSS_SOURCE_CACHE.exists() and not refresh:
        return pd.read_csv(CROSS_SOURCE_CACHE)
    primary = panel[(panel["source"] != MINUTE_SOURCE)
                    & panel["date"].dt.year.isin(YEARS)][["ticker", "date", "close"]]
    primary = on_member_days(primary, member_days)
    minute = on_member_days(
        build_minute_bars(sorted(primary["ticker"].unique()), YEARS), member_days)
    table = ticker_year_agreement(paired_returns(minute, primary))
    table.to_csv(CROSS_SOURCE_CACHE, index=False)
    return table


def cross_source_summary(table: pd.DataFrame, member_days_by_ticker_year: pd.Series
                         ) -> dict[str, float]:
    """Manifest facts from the ticker-year table.

    ``member_days_by_ticker_year`` counts the panel's yfinance member-days per
    (ticker, year); the identity share is quoted against its total.
    """
    classed = table[table["class"] != "short"]
    agree = classed[classed["class"] == "agree"]["return_correlation"]
    identity = classed[classed["class"] == "identity"]
    identity_days = int(member_days_by_ticker_year.reindex(
        pd.MultiIndex.from_frame(identity[["ticker", "year"]])).fillna(0).sum())
    return {
        "n_tickers": int(classed["ticker"].nunique()),
        "n_ticker_years": int(len(classed)),
        "corr_median": float(classed["return_correlation"].median()),
        "n_agree_ticker_years": int(len(agree)),
        "agree_corr_p05": float(agree.quantile(0.05)),
        "n_outlier_ticker_years": int((classed["class"] == "outlier_days").sum()),
        "n_identity_ticker_years": int(len(identity)),
        "n_identity_tickers": int(identity["ticker"].nunique()),
        "identity_member_days": identity_days,
        "identity_member_days_pct": 100.0 * identity_days
        / float(member_days_by_ticker_year.sum()),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true",
                        help="recompute the cross-source check from the 1-minute store")
    args = parser.parse_args(argv)

    panel = pd.read_parquet(PANEL, columns=["ticker", "date", "close", "source"])
    panel["date"] = pd.to_datetime(panel["date"])
    member_days = pd.read_parquet(MEMBERSHIP)
    member_days["date"] = pd.to_datetime(member_days["date"])

    facts = source_counts(panel)
    facts.update(coverage_facts(pd.read_csv(COVERAGE), first=2010, last=2024))
    facts["n_unrecoverable"] = int(len(pd.read_csv(UNRECOVERABLE)))
    facts["n_split_adjustments"] = int(len(pd.read_csv(SPLITS)))
    for name, value in facts.items():
        manifest.record(f"data.price_panel.{name}", value, stage=STAGE)

    table = cross_source_table(panel, member_days, args.refresh)
    yf_member = on_member_days(
        panel[(panel["source"] != MINUTE_SOURCE) & panel["date"].dt.year.isin(YEARS)],
        member_days)
    per_ticker_year = yf_member.groupby(["ticker", yf_member["date"].dt.year]).size()
    per_ticker_year.index = per_ticker_year.index.set_names(["ticker", "year"])
    summary = cross_source_summary(table, per_ticker_year)
    for name, value in summary.items():
        manifest.record(f"data.cross_source.{name}", value, stage=STAGE,
                        meta={"years": [YEARS[0], YEARS[-1]]})

    for name, value in {**facts, **summary}.items():
        print(f"{name:28s} {value}")
    identity = table[table["class"] == "identity"]
    if not identity.empty:
        print("\nidentity mismatches (ticker: years):")
        for ticker, g in identity.groupby("ticker"):
            print(f"  {ticker}: {', '.join(str(y) for y in sorted(g['year']))}")


if __name__ == "__main__":
    main()
