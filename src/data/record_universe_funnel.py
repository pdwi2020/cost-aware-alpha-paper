"""Record the universe funnel and the survivorship statistics to the manifest.

R1-4f / R1-6a: one object (the point-in-time S&P 500 universe) was described by
three ticker counts (661, 706, 851), three panel sizes, and a survivorship
overstatement of 25.6%, 39.2% and 35.0%. They are different quantities:

* **overstatement** = non-member cells / member cells (what a naive union panel
  adds on top of the point-in-time panel);
* **non-member share** = non-member cells / union cells = overstatement /
  (1 + overstatement), e.g. 0.392 / 1.392 = 28.2%.

Each is computed here from the data on disk and recorded as its own named key
with a one-line definition in ``meta``. Membership in the survivorship counts is
the event-dated membership of the cell's own date (no lag); Screen 0
eligibility uses the one-day lag.

Not reproducible from v3 data (Array-era annual-snapshot pipeline, panel gone):
661 downloadable tickers, 25.6% overstatement, 302 partial members,
2,157,444 stock-days. They are recorded as a text note, not as numbers.

Run:
    python3 -u src/data/record_universe_funnel.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.data import universe_v3  # noqa: E402

IS_START, IS_END = "2013-01-01", "2021-12-31"
FEATURES = ROOT / "data" / "processed" / "features_all.parquet"
SOURCE = "universe_v3: membership_daily.parquet, daily_ohlcv_v3.parquet, features_all.parquet"


def membership_flags(cells: pd.DataFrame, mem: pd.DataFrame) -> np.ndarray:
    """True where the (ticker, date) cell is a same-day index member."""
    member_cells = set(zip(mem["ticker"], mem["date"]))
    return np.fromiter(((t, d) in member_cells
                        for t, d in zip(cells["ticker"], cells["date"])),
                       dtype=bool, count=len(cells))


def survivorship_counts(cells: pd.DataFrame, mem: pd.DataFrame) -> dict:
    """Overstatement and non-member share of a union panel against membership."""
    is_mem = membership_flags(cells, mem)
    union = int(len(cells))
    member = int(is_mem.sum())
    non = union - member
    over = non / member
    return {
        "union_cells": union, "member_cells": member, "nonmember_cells": non,
        "overstatement_pct": 100.0 * over,
        "nonmember_share_pct": 100.0 * non / union,
        "nonmember_share_from_overstatement_pct": 100.0 * over / (1.0 + over),
        "tickers_union": int(cells["ticker"].nunique()),
        "tickers_member_with_prices": int(cells.loc[is_mem, "ticker"].nunique()),
        "partial_member_tickers": int(
            len(set(cells.loc[is_mem, "ticker"]) & set(cells.loc[~is_mem, "ticker"]))),
    }


def _window(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    return df[(df["date"] >= pd.Timestamp(a)) & (df["date"] <= pd.Timestamp(b))]


def main() -> int:
    mem_all = universe_v3.load_membership(start="1990-01-01", end="2100-01-01")
    panel = pd.read_parquet(universe_v3.PANEL_PATH, columns=["ticker", "date"])
    panel["date"] = pd.to_datetime(panel["date"])
    feat = pd.read_parquet(FEATURES, columns=["s0_eligible"]).reset_index()
    feat["date"] = pd.to_datetime(feat["date"])

    mem_is = _window(mem_all, IS_START, IS_END)
    panel_is = _window(panel, IS_START, IS_END)
    feat_is = _window(feat, IS_START, IS_END)

    sv_is = survivorship_counts(panel_is, mem_is)
    sv_full = survivorship_counts(feat, mem_all)

    F = {  # stage -> (tickers, stock-days)
        "membership_history": (mem_all["ticker"].nunique(), len(mem_all)),
        "price_panel_full": (panel["ticker"].nunique(), len(panel)),
        "features_panel_full": (feat["ticker"].nunique(), len(feat)),
        "eligible_full": (feat.loc[feat.s0_eligible, "ticker"].nunique(),
                          int(feat.s0_eligible.sum())),
        "is_membership": (mem_is["ticker"].nunique(), len(mem_is)),
        "is_member_with_prices": (sv_is["tickers_member_with_prices"], sv_is["member_cells"]),
        "is_price_panel_union": (sv_is["tickers_union"], sv_is["union_cells"]),
        "is_features_panel": (feat_is["ticker"].nunique(), len(feat_is)),
        "is_eligible": (feat_is.loc[feat_is.s0_eligible, "ticker"].nunique(),
                        int(feat_is.s0_eligible.sum())),
    }
    defs = {
        "membership_history": "tickers / member-days in the event-dated daily membership file, 2009-12 to 2026-09",
        "price_panel_full": "tickers / stock-days in daily_ohlcv_v3.parquet, 2008-10 to 2026-09 (members and non-members)",
        "features_panel_full": "tickers / rows of features_all.parquet, 2010-2026 (after feature build)",
        "eligible_full": "tickers with at least one / total Screen-0-eligible stock-days, 2010-2026",
        "is_membership": "PIT constituents at any point in 2013-2021 / member-days (event-dated, no lag)",
        "is_member_with_prices": "of those, tickers with a price row on a member day / member stock-days with a price",
        "is_price_panel_union": "all tickers priced in 2013-2021 (members or not) / union stock-days",
        "is_features_panel": "tickers / rows of features_all.parquet in 2013-2021",
        "is_eligible": "tickers with at least one / total Screen-0-eligible stock-days in 2013-2021 (member t-1, price >= $5, ADV >= $1M)",
    }
    for stage, (n_t, n_d) in F.items():
        meta = {"definition": defs[stage], "source": SOURCE}
        manifest.record(f"universe.funnel.{stage}.tickers", int(n_t), stage="universe", meta=meta)
        manifest.record(f"universe.funnel.{stage}.stock_days", int(n_d), stage="universe", meta=meta)
    manifest.record("universe.funnel.is_trading_days",
                    int(feat_is["date"].nunique()), stage="universe",
                    meta={"definition": "distinct trading dates in features_all.parquet, 2013-2021"})
    n_is_days = feat_is["date"].nunique()
    days_per_ticker = mem_is.groupby("ticker").size()
    for key, n, text in (
        ("is_membership_partial_tickers", int((days_per_ticker < n_is_days).sum()),
         "of the PIT constituents, those that are members on fewer days than the whole 2013-2021 window"),
        ("is_membership_full_window_tickers", int((days_per_ticker == n_is_days).sum()),
         "of the PIT constituents, those that are members on every trading day of 2013-2021"),
    ):
        manifest.record(f"universe.funnel.{key}", n, stage="universe",
                        meta={"definition": text})
        print(f"  {key} = {n}")
    manifest.record("universe.funnel.is_median_eligible_per_day",
                    float(feat_is[feat_is.s0_eligible].groupby("date").size().median()),
                    stage="universe",
                    meta={"definition": "median number of Screen-0-eligible names per day, 2013-2021"})

    sdef = {
        "overstatement_pct": "100 * non-member cells / member cells: by how much a naive union panel overstates the PIT panel",
        "nonmember_share_pct": "100 * non-member cells / union cells",
        "nonmember_share_from_overstatement_pct": "100 * o / (1 + o) with o = overstatement; must equal nonmember_share_pct",
        "union_cells": "(ticker, date) cells in the union panel",
        "member_cells": "union cells that are same-day index members",
        "nonmember_cells": "union_cells - member_cells",
        "tickers_union": "distinct tickers in the union panel",
        "tickers_member_with_prices": "distinct tickers with at least one member cell",
        "partial_member_tickers": "tickers with both member and non-member cells in the window",
    }
    for tag, sv, panel_desc in (
        ("is_window", sv_is, "daily_ohlcv_v3.parquet restricted to 2013-2021"),
        ("full_feature_panel", sv_full, "features_all.parquet, 2010-2026"),
    ):
        for k, v in sv.items():
            manifest.record(f"universe.survivorship.{tag}.{k}", float(v), stage="universe",
                            meta={"definition": sdef[k], "panel": panel_desc})
    manifest.record(
        "universe.survivorship.legacy_array_note",
        "661 tickers, 2,157,444 stock-days, 25.6% overstatement and 302 partial members "
        "come from the Array-era annual-snapshot yfinance-only pipeline; not reproducible "
        "from v3 data and not recorded as numbers.",
        stage="universe")

    for tag, sv in (("IS window", sv_is), ("full features panel", sv_full)):
        print(f"  {tag}: overstatement {sv['overstatement_pct']:.2f}%  "
              f"non-member share {sv['nonmember_share_pct']:.2f}% "
              f"(= {sv['nonmember_share_from_overstatement_pct']:.2f}%)  "
              f"partial {sv['partial_member_tickers']}")
    for stage, (n_t, n_d) in F.items():
        print(f"  {stage:<24s} {n_t:>5d} tickers {n_d:>10,d} stock-days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
