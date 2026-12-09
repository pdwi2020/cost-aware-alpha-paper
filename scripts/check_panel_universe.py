"""Gate: the panel's Screen 0 follows event-dated daily S&P 500 membership.

Panels built before 2026-12-09 took Screen 0 from the retired annual snapshot
files. Nothing failed: 2026 simply had no eligible name, and 2013-2021 missed
16% of member-days while admitting 50,738 non-member days. These checks catch
that class of error before any model is trained on the panel:

  1. every trading date the membership file covers has eligible names;
  2. in every year, at least MIN_COVERAGE of the member-days that have a
     panel row are eligible (the price and ADV filters remove only a few);
  3. in every year, at most MAX_NON_MEMBER of the eligible rows are not index
     members that day (only the one-day membership lag produces any).

Run:
    python3 -u scripts/check_panel_universe.py [--panel PATH]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "processed" / "features_all.parquet"
MEMBERSHIP = ROOT / "datasets" / "sp500_daily_pit" / "membership_daily.parquet"

FIRST_CHECKED = pd.Timestamp("2010-03-01")  # after the 21-day ADV warm-up
MIN_COVERAGE = 0.90
MAX_NON_MEMBER = 0.01


def universe_report(panel: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Per-year eligibility against daily membership on the panel's rows."""
    p = panel[["ticker", "date", "s0_eligible"]].copy()
    p["date"] = pd.to_datetime(p["date"])
    m = membership[["ticker", "date"]].drop_duplicates().assign(member=True)
    m["date"] = pd.to_datetime(m["date"])
    last = min(p["date"].max(), m["date"].max())
    p = p[(p["date"] >= FIRST_CHECKED) & (p["date"] <= last)]
    p = p.merge(m, on=["ticker", "date"], how="left")
    p["member"] = p["member"].astype("boolean").fillna(False).astype(bool)
    p["eligible"] = p["s0_eligible"].astype("boolean").fillna(False).astype(bool)
    p["year"] = p["date"].dt.year

    def per_year(g: pd.DataFrame) -> pd.Series:
        members, eligible = g["member"], g["eligible"]
        per_date = g.loc[members].groupby("date")["eligible"].sum()
        return pd.Series({
            "member_days": int(members.sum()),
            "eligible_days": int(eligible.sum()),
            "coverage": (eligible & members).sum() / max(members.sum(), 1),
            "non_member_share": (eligible & ~members).sum() / max(eligible.sum(), 1),
            "member_dates": int(per_date.size),
            "dates_without_eligible": int((per_date == 0).sum()),
            "min_eligible_per_date": int(per_date.min()) if per_date.size else 0,
        })

    return p.groupby("year").apply(per_year, include_groups=False)


def failures(report: pd.DataFrame) -> list[str]:
    out = []
    for year, r in report.iterrows():
        if r["dates_without_eligible"] > 0:
            out.append(f"{year}: {int(r['dates_without_eligible'])} member dates with no eligible name")
        if r["coverage"] < MIN_COVERAGE:
            out.append(f"{year}: only {r['coverage']:.1%} of member-days eligible (< {MIN_COVERAGE:.0%})")
        if r["non_member_share"] > MAX_NON_MEMBER:
            out.append(f"{year}: {r['non_member_share']:.1%} of eligible rows are not members (> {MAX_NON_MEMBER:.0%})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", type=Path, default=PANEL)
    args = ap.parse_args()
    panel = pd.read_parquet(args.panel, columns=["s0_eligible"]).reset_index()
    report = universe_report(panel, pd.read_parquet(MEMBERSHIP, columns=["ticker", "date"]))
    with pd.option_context("display.width", 160):
        print(report.round(4).to_string())
    bad = failures(report)
    for line in bad:
        print(f"FAIL {line}")
    print("panel universe check:", "FAILED" if bad else "passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
