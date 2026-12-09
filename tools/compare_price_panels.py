"""Compare two price panels ticker by ticker; fail if an unexpected ticker changed.

A price-source fix should change only the tickers it names. This tool lists
every ticker whose rows differ between two panels (added, removed, or with a
different close, volume or source on a common day) and exits 1 if any of them
is not in ``--allowed``.

Run:
    python3 tools/compare_price_panels.py OLD.parquet NEW.parquet --allowed A,B,C
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

COLUMNS = ["ticker", "date", "close", "volume", "source"]


def changed_tickers(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Per changed ticker: rows only in old, only in new, and changed on common days."""
    both = old[COLUMNS].merge(new[COLUMNS], on=["ticker", "date"], how="outer",
                              suffixes=("_old", "_new"), indicator=True)
    common = both["_merge"] == "both"
    close_diff = ~np.isclose(both["close_old"], both["close_new"], rtol=1e-9, equal_nan=True)
    volume_diff = ~np.isclose(both["volume_old"], both["volume_new"], rtol=1e-9, equal_nan=True)
    source_diff = both["source_old"].astype(str) != both["source_new"].astype(str)
    both["changed"] = common & (close_diff | volume_diff | source_diff)
    summary = both.groupby("ticker").agg(
        only_old=("_merge", lambda s: int((s == "left_only").sum())),
        only_new=("_merge", lambda s: int((s == "right_only").sum())),
        changed=("changed", "sum"),
    )
    summary = summary[(summary[["only_old", "only_new", "changed"]] != 0).any(axis=1)]
    return summary.astype(int).reset_index()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--allowed", default="", help="comma-separated tickers allowed to change")
    args = parser.parse_args(argv)

    allowed = {t.strip() for t in args.allowed.split(",") if t.strip()}
    old = pd.read_parquet(args.old, columns=COLUMNS)
    new = pd.read_parquet(args.new, columns=COLUMNS)
    for df in (old, new):
        df["date"] = pd.to_datetime(df["date"])

    summary = changed_tickers(old, new)
    print(f"rows: old {len(old):,}, new {len(new):,}; tickers changed: {len(summary)}")
    if not summary.empty:
        print(summary.to_string(index=False))
    unexpected = sorted(set(summary["ticker"]) - allowed)
    if unexpected:
        print(f"UNEXPECTED changes in {len(unexpected)} ticker(s): {', '.join(unexpected)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
